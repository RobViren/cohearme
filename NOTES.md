# cohearme notes

cohearme: a hand-written Rust CPU engine for CohereLabs/cohere-transcribe-2.0-nano, English transcription only.
x86-64 AVX2 + FMA + F16C, AVX-VNNI used for int8 when present (COHEARME_ISA=base or vnni forces it). Kernels enable
their features per function, so the crate builds for baseline x86-64 and needs no flags from a consumer: the same
speed as -C target-cpu=x86-64-v3 (RTF 0.0069 both, interleaved runs), and Model::new and Model::load return Unsupported on a CPU
without AVX2/FMA/F16C instead of dying on an illegal instruction. Weight quantization is a target_feature function
too: baseline rounding is a libm call per weight, which made load 2.7 s. Only dependency: ureq (feature `download`).
ffmpeg/ffprobe decode input files for the CLI. Public face: README.md.

## Decisions

- Constructor shape follows Speako. `Model::new(pool)` resolves the model folder (below) and downloads into the hub
  cache when needed; `Model::load(dir, pool)` takes a folder as it is and never downloads. The int8 and int4 bench
  switches are off the public API: `Model::load_with(dir, pool, int8, q4)` is doc-hidden and reached through the CLI's
  `--f32` and `--q4`. The type stays `Model`, and `transcribe` and `stream` keep `&mut self`: one model is not shared
  between threads; `park` and `resume` interleave streams on it.
- Minimal public surface: `Model`, `Stream`, `Parked`, `Segment`, `StreamOpts`, `MIN_RATE`, `Pool` (`new`, `n`), the
  `weights` module (repo, revision, pinned sizes and hashes, `locate`, `dir`, `missing`, `hub_cache`) and
  `std::io::Error`. dense, int4, int8, kernels, lin, pool internals, sha256 and stream internals are crate-private. The
  modules the CLI, tests and fuzz targets need (audio, decoder, encoder, frontend, json, model, prof, resample, simd,
  st, tokenizer, wer) and the bench fields of `Model` are `#[doc(hidden)]` and not part of the API.
- Model folder precedence, first match wins: an explicit folder (`Model::load`, CLI `-m`), then COHEARME_MODEL_DIR,
  then the Hugging Face hub cache. Only the hub cache downloads. Pinned revision; downloads are checked by size and
  SHA-256 before the rename; every load checks the SHA-256 of the safetensors header.
- x86_64 only: `compile_error!` on any other target. AVX2, FMA and F16C are checked at run time (`Unsupported` error).
- CLI like Speako: explicit subcommands (`transcribe`, `stream`, `paths`, plus the bench commands), `--help`, `-m`
  for the model folder, `-t` for threads, one-line errors with exit code 2 instead of panics. `paths` prints where the
  folder resolves, which rule chose it and whether the files are there, without downloading.
- One pool per crate. cohearme and Speako each own a `Pool` pinned to the P-cores; Rob never runs hearing and speaking
  at the same time, so they do not contend. Workers spin about 3000 pause loops after a call, then park. Measured
  2026-12-14 with the model loaded on 8 threads: 0.000 s CPU over 30 s idle after a transcription and over 30 s with
  an open stream, and 0.000 s in the 200 ms after a stream check.
- Tests that need the weights are `#[ignore]`.

## Model

450M parameters, bf16 safetensors, Apache-2.0.

Frontend: NeMo log-mel, 16 kHz, 512 FFT, 400 window, 160 hop, 128 mels, preemphasis 0.97, per-mel normalization.
  Same as Parakeet, so frontend.rs is HearAndSpeak's. The reference's 1e-5 dither is skipped.
Encoder: FastConformer. Subsampler conv2d 3x3 s2 (1->256) + 2x (depthwise 3x3 s2 + pointwise), SiLU, linear
  4096->768 (8x, 80 ms frames). 24 macaron blocks, d=768, 8 heads of 96: SwiGLU FF (2304, bias, x0.5), full
  attention with per-head RMSNorm on q,k then RoPE (rotate_half, theta 1e4), conv module (GLU pointwise,
  depthwise k=9, BatchNorm, SiLU, pointwise), SwiGLU FF x0.5. RMSNorm everywhere (eps 2^-32), final RMSNorm,
  then a 768->1024 bridge.
Decoder: 4 layers, d=1024, causal GQA self-attention 8q/4kv heads of 128 with QK-norm and RoPE, cross-attention
  (8 heads, QK-norm, no RoPE), SwiGLU 3072 without bias. Logits tied to the 16384 token embedding.
Prompt: [U+2581, <|startofcontext|>, <|startoftranscript|>, <|pnc|>, <|verbatim|>, <|en|>], greedy to
  <|endoftext|> or 512 tokens. Verbatim keeps fillers and repetitions.
Long audio: up to 30 s is one chunk; longer is cut at the quietest 0.1 s window in the last 5 s of each 35 s span
  (the reference processor's rule), chunks transcribed independently and joined with spaces.
Unused here: the CTC word timestamp head and word boundary head (aux_ctc.*), language detection.

## Layout

src/frontend.rs encoder.rs decoder.rs tokenizer.rs model.rs (chunking, batching), stream.rs, lin.rs (f32 or int8 linear),
int8.rs kernels.rs dense.rs pool.rs simd*.rs (from HearAndSpeak), audio.rs (ffmpeg + own resampler), wer.rs,
weights.rs + sha256.rs (download).
ref/: uv project with the transformers reference (ref.py transcribes the bench set, dump.py dumps intermediates
for `cohearme check`). bench/: set.txt (16 clips from ~/Documents/cotg_audio, 2.8 s to 276 s, 16/24/48 kHz flac and
48 kHz opus webm, 931 s total), ref.tsv (reference transcripts, the WER ground truth; untracked, like the audio it transcribes), quiet.sh (waits for an
idle CPU before timing), crisp.sh (CrispASR runner).

## Weights

model.safetensors and tokenizer.json of CohereLabs/cohere-transcribe-2.0-nano at revision 5c711e69, size and
sha256 pinned in weights.rs. Model::new and the CLI without -m use weights::dir(): COHEARME_MODEL_DIR as is, else the
hub snapshot dir (HF_HUB_CACHE, HF_HOME/hub, ~/.cache/huggingface/hub) in huggingface_hub's layout, so python and this
share a copy.
A missing or wrong-size file streams to NAME.incomplete, is checked, then renamed. 912 MB took 17 s here. The local
copy for benches is models/nano (gitignored): COHEARME_MODEL_DIR=models/nano.

```
cargo build --release
target/release/cohearme transcribe FILE...            one line per file
bench/quiet.sh 10 target/release/cohearme bench       RTF and WER vs bench/ref.tsv, hypotheses to out/hyp.tsv
target/release/cohearme score bench/ref.tsv X.tsv     score another runtime's output
target/release/cohearme stream --tag T [--min 20] [--block 100] FILE...   simulated real-time streaming, out/stream/T.tsv
target/release/cohearme stream --tag whole --whole FILE...                the same files whole-file
python3 bench/streamcmp.py out/stream/whole.tsv out/stream/T.tsv GEMINI_DIR   streamed vs whole-file
```

## Results

(i7-14700F, 8 P-cores, 931 s of Rob's speech, each run started when the CPU averaged under 10% busy

over 10 s; other jobs on the box come and go, so expect about 10% noise)
                                       RTF all   RTF <=30 s clips   WER vs reference
  transformers fp32, torch 20 threads  0.0403    0.0544             0 (it is the reference)
  CrispASR (ggml) q8_0, 8 threads      0.0241    0.0257             0.09% (2/2162)
  CrispASR (ggml) f16, 8 threads       0.0371    0.0467             0.09%
  cohearme int8, 8 threads             0.0061    0.0084             0.23% (5/2162)
  cohearme, AVX2 without VNNI          0.0140                       0.23%
All word differences are in one 276 s clip on words the model is unsure of ("format" vs "fourmon"). The f32
build (--f32) matches the reference transcript on the dumped test clip; mel max error 1e-4, subsampler 3e-6.
llama.cpp has no support for this model; CrispASR (github.com/CrispStrobe/CrispASR, cstr GGUFs) was the GGML
comparison, checked out in ~/Documents/CrispASR with models in ~/Documents/CrispASR-models.
Bespoke beats ggml here by 3x on short clips and 3.6x overall, and 6x over transformers.

Where the time goes (931 s): encoder 3.7 s (int8 linears about 2.6, attention 0.45, subsampler 0.29),
decoder 2.0 s over 1319 batched steps (`cohearme dbench`: 1.0 ms a step at batch 1, 2.0 ms at batch 4, mostly the
25 linear calls of about 36 us each). Without VNNI the encoder takes 10.5 s and the decoder 2.4 s.

## Int4 decoder

(--q4 1: layer linears, --q4 2: also logits; per row and 32-column subgroup, symmetric, unpacked

to int8 for vpdpbusd or maddubs). Not a win, so int8 stays the default:
                         decoder s   RTF      WER       no-VNNI decoder s / RTF
  int8                   1.99        0.0061   0.23%     2.43 / 0.0140
  int4 layers            2.03        0.0066   0.32%     2.56 / 0.0139
  int4 layers + logits   2.06        0.0069   0.69%     2.45 / 0.0140
Half the weight bytes saves only about 10% of the single-row linear time (0.62 s to 0.55 s over the set): the
decoder linears are not DRAM bound after all, and the nibble unpacking and per-subgroup scaling eat the rest.

## What worked

- Int8 everywhere a matrix is: encoder, subsampler pointwise convs, decoder and logits. Weights per output row
  and 128 column group, activations per row and group, vpdpbusd (HearAndSpeak's kernels). Costs about 2 words
  in 2162.
- Decoding all chunks of a long file as one batch: each weight read serves every unfinished chunk. Decoder time
  fell from 3.7 s to 2.5 s.
- Cross-attention keys and values stored f16 and split over (sequence, head) on the pool: they are re-read every
  step (14 MB a step at f32 for a 35 s chunk). Decoder 7.2 s to 3.8 s.
- Single-row GEMV with small tiles so 1024-row layers spread over all cores, activations quantized on the
  calling thread.
- Subsampler: conv0 computed per block of depthwise rows in a thread-local L2 buffer instead of a 143 MB map.
- 8 threads pinned to P-cores beats 12 or 20 (E-cores add nothing; the decoder is bandwidth bound).
- Decoder self-attention vectorized and split over (sequence, head): it was scalar, and at batch 4 it took as
  long as the linears. Decoder 2.5 s to 2.0 s.
Not tried: restricting logits to Latin-script tokens (30% of the logits matrix).

## Resources

(8 threads; probe in the session scratchpad, not kept: /proc/self/status, mallinfo2, /proc/self/stat)

Load 0.88 s warm, 1.43 s cold (page cache dropped for the file, NVMe btrfs). Allocated after load 615 MB (int8 weights,
their scales, f32 norms, CTC head kept f32 for exact shortlist logits), RSS 600 MB. Transcribing adds 40 to 80 MB
(activations, cross-attention caches, per-thread scratch), RSS 680 MB, peak 720 MB on a 276 s file. Per-thread stacks
and scratch about 8 MB. Pool workers spin about 3000 pause loops after a call and then park: a loaded model with an
open stream and no audio uses 0.00 s CPU in 30 s. Dropping the Model returns RSS to 19 MB: Model's last field calls
malloc_trim, because load temporaries raise glibc's mmap threshold so most weights land on the heap, and freed heap
stayed resident (573 MB) without it. Reload 0.9 s, first transcription after it normal speed.

## Streaming

(lib target; Model::stream(rate) -> push / finish / park, Model::resume, Segment { text, start, end, .. },

the same shape as HearAndSpeak's Asr::stream so RantCoding's asr_loop can swap engines)
Speech detector: the model's own CTC word timestamp head on the output of encoder block 9 (index 8, `aux_ctc.heads.8`),
per 80 ms frame word versus blank. Chosen over energy and over a standalone VAD because it marks the gaps between
the words this model hears: a quick mumbled aside is quiet, so an energy rule cuts right into it (the whole-file
rule cut TripPrep at 198.4 s inside "what is it"). The head is meant for forced alignment only: class 8834 wins
every frame and is ignored, and the head has 14965 rows, so it is padded to 14968 for the int8 kernel (which drops
rows past a multiple of 8). Int8 logits pick 8 candidates, exact f32 logits decide; int8 alone flips frames near 0.
Routine checks scan the last 8 s; the 30 s cap and finish scan the whole open buffer.
Cuts: close at the middle of a 0.6 s gap once the segment is 20 s long (min_seconds), else past 30 s at the longest
gap in its second half. Each segment is transcribed with about 3 s of the audio before it, starting at a gap, and
its leading words that align with the last 30 committed words (hyphen pieces, match +1, edit -1) are removed.
Nano drops quiet words near the start of its input and the outcome depends on the window: "what is it" in TripPrep
comes and goes with a second of difference in where the window starts or ends.
Results on neon_bench (10 clips, 3513 s, 7721 words; 100 ms blocks unless noted; Gemini on 9 clips, fillers kept):
                         segs  diffs vs whole (S/D/I)  at stream cuts  WER vs Gemini  fillers  pause latency p50/max  finish mean/max
  whole-file              114  -                       -               2.78%          202      -                      -
  no context, min 0       269  40/26/20                23              2.94%          201      0.88/1.71 s            0.09/0.24 s
  context 3 s, min 0      278  43/31/28                35              2.78%          204      0.93/1.65 s            0.12/0.29 s
  context 3 s, min 20     166  34/15/23                16              2.71%          202      1.04/1.32 s            0.23/0.51 s
  same, 2.5 s blocks      166  33/22/24                17              2.84%          203      1.00/1.32 s            0.27/0.34 s
Pause latency is end of the last word to its text (0.6 s pause plus up to one check plus transcription); finish is
end of audio to the last text, what RantCoding waits on. The CPU averaged under 15% busy before each run.
Silence gate (model::silent): when under 0.1 s worth of open samples stray from their mean by -60 dBFS, the check
trims without the encoder. Rob's phone recordings
sit near -84 dBFS between sentences (quietest 5% of 100 ms windows). A 30 s open stream of such silence costs 0.01 s
CPU (10.4 s before); at -40 dBFS noise it is still 10.3 s, the checks running the encoder over ~1.5 s at 8-way.
Same results with the gate (2.74% vs Gemini, 63 pause cuts, p50 1.08 s, finish 0.22 s). Checking only every 2 s
while no cut is possible halved the noisy cost but doubled deletions vs whole (15 to 30) and WER to 2.89%: the
longer leading silence changes what nano drops. Not kept.
Busy time for 3513 s: whole-file 35 s; streaming 228 s at 100 ms blocks (190 s of it speech checks every 0.5 s),
86 s at 2.5 s blocks. Remaining cut errors are mostly the context dedup keeping a re-transcribed word that changed
spelling ("their request in" -> "they're requesting"), and some recoveries the whole-file run lost.

## Hostile input

(tests/hostile.rs, fuzz/; the model tests are #[ignore] since they need the weights:

COHEARME_MODEL_DIR=models/nano cargo test --release -- --ignored; fuzz: cargo +nightly fuzz run -a TARGET)
Nano invents text when it hears nothing: a few ms of audio gave 506 tokens of "Can you tell us a little bit more about
that, Mr. President?", digital silence (and NaN or inf samples, which become 0) "I'm gonna go ahead and do this.", and a
DC offset resampled from 1 or 8 kHz the same line repeated to the token limit. White noise, clipping and in-place DC
gave "". So Model::chunks returns "" for audio under 0.25 s or `silent`, the decoder stops at 16 tokens plus one per
80 ms frame (12.5 a second; the densest real chunk on the bench set is 4.3), and the stream checks at most every 80 ms
(check_every 0 with one-sample pushes ran the encoder per sample: 54 s for 40 s of audio), and context is held to
max_seconds / 4 (fuzzing found that with context past max_seconds / 2 a length cut can land inside the context, and
the stream closed empty segments forever). Stream options that are
NaN or negative take defaults. Model::load refuses any model.safetensors whose JSON header differs from the pinned
one (weights::HEADER_SHA), so tensor shapes need no checks; SafeTensors::open bounds the header and every tensor by
the file size. The JSON parser stops at 64 levels of nesting rather than recursing until the stack overflows, tokenizer.json errors
replace panics on missing or huge ids, and decode skips unknown ids. Noise is not silence: with pause 0 and min 0 a
stream of white noise still closes short "Yeah." and "Thank you." segments; with default options it gives none.
