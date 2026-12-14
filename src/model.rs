//! Whole pipeline: 16 kHz pcm, split at quiet points into chunks of at most 35 s, each encoded and decoded greedily.

use crate::decoder::Decoder;
use crate::encoder::Encoder;
use crate::frontend;
use crate::pool::Pool;
use crate::st::SafeTensors;
use crate::tokenizer::Tokenizer;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const RATE: usize = 16000;
const CHUNK: usize = 35 * RATE;
const SEARCH: usize = 5 * RATE;
const WINDOW: usize = 1600;
/// Shorter audio gives "": nano hallucinates a full 512 tokens on a few ms of input.
pub const MIN_SAMPLES: usize = RATE / 4;
/// See `silent`. Headset and phone mics with noise suppression sit near -80 dBFS between sentences.
const SILENT: f32 = 1e-3;
const MIN_LOUD: usize = RATE / 10;

/// Fewer than 0.1 s worth of samples stray from the mean by -60 dBFS: digital silence, a DC offset (with the
/// resampler's ramps at its ends) or lone clicks. Such audio gives "" without running the model; on it nano says
/// "I'm gonna go ahead and do this."
pub fn silent(pcm: &[f32]) -> bool {
    let mean = (pcm.iter().map(|&v| v as f64).sum::<f64>() / pcm.len().max(1) as f64) as f32;
    pcm.iter().filter(|&&v| (v - mean).abs() >= SILENT).take(MIN_LOUD).count() < MIN_LOUD
}

#[derive(Default, Clone, Copy)]
pub struct Times {
    pub frontend: f64,
    pub encoder: f64,
    pub decoder: f64,
    pub speech: f64,
    pub tokens: usize,
}

/// The loaded model. Not shared between threads: `transcribe` and streams take `&mut self`. Park a stream to use the
/// model for something else, then resume it.
pub struct Model {
    #[doc(hidden)]
    pub pool: Arc<Pool>,
    #[doc(hidden)]
    pub enc: Encoder,
    #[doc(hidden)]
    pub dec: Decoder,
    #[doc(hidden)]
    pub tok: Tokenizer,
    prompt: Vec<u32>,
    #[doc(hidden)]
    pub times: Times,
    /// Chunks of one long recording decoded together.
    #[doc(hidden)]
    pub batch: usize,
    _trim: Trim,
}

/// Last field, so it drops after the weights. glibc keeps freed heap pages (the load's large temporaries raise its
/// mmap threshold, so most weights land on the heap): without a trim a dropped model stays resident.
struct Trim;
impl Drop for Trim {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            unsafe extern "C" {
                fn malloc_trim(pad: usize) -> i32;
            }
            malloc_trim(0);
        }
    }
}

impl Model {
    /// From `weights::dir()`: the folder in COHEARME_MODEL_DIR, else the Hugging Face cache, where missing files are
    /// downloaded first.
    pub fn new(pool: Arc<Pool>) -> io::Result<Model> {
        Model::load(&crate::weights::dir()?, pool)
    }

    /// From a folder holding model.safetensors and tokenizer.json. Nothing is downloaded.
    pub fn load(dir: &Path, pool: Arc<Pool>) -> io::Result<Model> {
        Model::load_with(dir, pool, true, 0)
    }

    /// Bench switches: `int8: false` keeps f32 linears (the reference check); `q4` 1 or 2 makes decoder linears int4
    /// (slower, see NOTES.md).
    #[doc(hidden)]
    pub fn load_with(dir: &Path, pool: Arc<Pool>, int8: bool, q4: u8) -> io::Result<Model> {
        if !crate::simd::supported() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "cohearme needs an x86-64 CPU with AVX2, FMA and F16C",
            ));
        }
        let path = dir.join("model.safetensors");
        let st = SafeTensors::open(&path)?;
        if st.header_sha != crate::weights::HEADER_SHA {
            return Err(crate::st::bad(format!(
                "{}: not the safetensors layout of {} at revision {}",
                path.display(),
                crate::weights::REPO,
                crate::weights::REVISION
            )));
        }
        let tok = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let prompt = ["\u{2581}", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|en|>"]
            .iter()
            .map(|p| tok.id(p))
            .collect::<io::Result<_>>()?;
        Ok(Model {
            enc: Encoder::load(&st, int8)?,
            dec: Decoder::load(&st, int8, q4)?,
            tok,
            prompt,
            pool,
            times: Times::default(),
            batch: 8,
            _trim: Trim,
        })
    }

    /// A whole recording, mono, at any rate from `MIN_RATE` (lower gives ""). Non-finite samples count as 0.
    pub fn transcribe(&mut self, pcm: &[f32], rate: u32) -> String {
        if rate < crate::MIN_RATE {
            return String::new();
        }
        let mut pcm =
            if rate == RATE as u32 { pcm.to_vec() } else { crate::resample::resample(pcm, rate, RATE as u32) };
        for v in &mut pcm {
            *v = if v.is_finite() { v.clamp(-1e6, 1e6) } else { 0.0 };
        }
        let mut parts = Vec::new();
        for group in chunks(&pcm).chunks(self.batch) {
            parts.extend(self.chunks(group).into_iter().filter(|t| !t.is_empty()));
        }
        parts.join(" ")
    }

    /// Per 80 ms frame of 16 kHz pcm, how much the CTC head favors a word over a gap (see Encoder::speech).
    #[doc(hidden)]
    pub fn speech(&mut self, pcm: &[f32]) -> Vec<f32> {
        let t = Instant::now();
        let (mel, _, valid) = frontend::log_mel(&self.pool, pcm);
        let m = self.enc.speech(&self.pool, &mel[..valid * frontend::MELS], valid);
        self.times.speech += t.elapsed().as_secs_f64();
        m
    }

    /// Encodes each chunk, then decodes them as one batch. Chunks too short or silent to hold words give "".
    #[doc(hidden)]
    pub fn chunks(&mut self, pcms: &[&[f32]]) -> Vec<String> {
        let live: Vec<usize> = (0..pcms.len()).filter(|&i| pcms[i].len() >= MIN_SAMPLES && !silent(pcms[i])).collect();
        let mut out = vec![String::new(); pcms.len()];
        if live.is_empty() {
            return out;
        }
        let pool = &*self.pool;
        let mut encs = Vec::new();
        for pcm in live.iter().map(|&i| pcms[i]) {
            let t0 = Instant::now();
            let (mel, _, valid) = frontend::log_mel(pool, pcm);
            let t1 = Instant::now();
            encs.push(self.enc.encode(pool, &mel[..valid * frontend::MELS], valid));
            self.times.frontend += (t1 - t0).as_secs_f64();
            self.times.encoder += t1.elapsed().as_secs_f64();
        }
        let t2 = Instant::now();
        let ids = self.dec.greedy(pool, &encs, &self.prompt);
        self.times.decoder += t2.elapsed().as_secs_f64();
        self.times.tokens += ids.iter().map(|i| i.len()).sum::<usize>();
        for (&i, ids) in live.iter().zip(&ids) {
            out[i] = self.tok.decode(ids);
        }
        out
    }
}

/// The reference's split: audio up to 30 s is one chunk; longer audio is cut at the quietest 0.1 s window in the
/// last 5 s of each 35 s span.
pub fn chunks(pcm: &[f32]) -> Vec<&[f32]> {
    if pcm.len() <= CHUNK - SEARCH {
        return vec![pcm];
    }
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < pcm.len() {
        if idx + CHUNK >= pcm.len() {
            out.push(&pcm[idx..]);
            break;
        }
        let (s, e) = (idx + CHUNK - SEARCH, idx + CHUNK);
        let seg = &pcm[s..e];
        let mut split = (s + e) / 2;
        if seg.len() > WINDOW {
            let mut best = f32::INFINITY;
            for i in (0..seg.len() - WINDOW).step_by(WINDOW) {
                let w = &seg[i..i + WINDOW];
                let energy = (w.iter().map(|x| x * x).sum::<f32>() / WINDOW as f32).sqrt();
                if energy < best {
                    best = energy;
                    split = s + i;
                }
            }
        }
        out.push(&pcm[idx..split]);
        idx = split;
    }
    out
}
