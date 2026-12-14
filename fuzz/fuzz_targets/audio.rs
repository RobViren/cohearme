#![no_main]

use cohearme::audio::f32le;
use cohearme::resample::{Resampler, resample};
use libfuzzer_sys::fuzz_target;

/// Real and edge rates. Raw u32 rates are mostly coprime pairs whose filter tables take about a second to build.
const RATES: [u32; 14] = [0, 1, 7, 1000, 8000, 11025, 16000, 22050, 44100, 44101, 48000, 96000, 192000, u32::MAX];

fn rate(r: u32) -> u32 {
    if r & 1 == 0 { RATES[(r >> 1) as usize % RATES.len()] } else { r >> 1 }
}

fuzz_target!(|x: (u32, u32, Vec<u16>, &[u8])| {
    let (from, to, cuts, bytes) = x;
    let (from, to) = (rate(from), rate(to));
    let pcm = f32le(bytes);
    let whole = resample(&pcm, from, to);
    let mut r = Resampler::new(from, to);
    let mut out = Vec::new();
    let mut rest = &pcm[..];
    for c in cuts {
        let (a, b) = rest.split_at((c as usize).min(rest.len()));
        r.push(a, &mut out);
        rest = b;
    }
    r.push(rest, &mut out);
    r.finish(&mut out);
    if from == to {
        return;
    }
    assert_eq!(out.len(), whole.len());
    if from > 0 && to > 0 && (to as u64) <= 16000 * from as u64 {
        let want = (pcm.len() as u64 * to as u64).div_ceil(from as u64) as f64;
        assert!((out.len() as f64 - want).abs() <= 1.0 + want * 1e-4, "{} outputs, want {want}", out.len());
    }
});
