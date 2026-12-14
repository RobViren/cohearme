#![no_main]

use cohearme::{Model, Pool, StreamOpts};
use libfuzzer_sys::fuzz_target;
use std::sync::{LazyLock, Mutex};

static MODEL: LazyLock<Mutex<Model>> = LazyLock::new(|| Mutex::new(Model::new(Pool::new(2)).unwrap()));

const RATES: [u32; 12] = [16000, 0, 1, 7, 999, 8000, 11025, 44100, 48000, 96001, 1_000_000, u32::MAX];

/// A block of `len` samples of one kind, so a few bytes describe seconds of hostile audio.
fn block(kind: u8, len: u16, seed: &mut u32, out: &mut Vec<f32>) {
    let mut noise = || {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    out.extend((0..len as usize).map(|i| match kind % 11 {
        0 => 0.0,
        1 => (i as f32 * (len % 997 + 1) as f32 * 0.01).sin(),
        2 => noise(),
        3 => f32::NAN,
        4 => [f32::INFINITY, f32::NEG_INFINITY][i % 2],
        5 => 1e30 * noise(),
        6 => noise().signum(),
        7 => 1e-40,
        8 => f32::MAX,
        9 => 0.5,
        _ => noise() * 32768.0,
    }));
}

fuzz_target!(|x: (u8, [f32; 5], u8, Vec<(u8, u16)>)| {
    let (rate_pick, o, mode, blocks) = x;
    let rate = RATES[rate_pick as usize % RATES.len()];
    let (mut seed, mut pcm, mut ends) = (1, Vec::new(), Vec::new());
    for (kind, len) in blocks {
        if pcm.len() > 16000 * 45 {
            break;
        }
        block(kind, len, &mut seed, &mut pcm);
        ends.push(pcm.len());
    }
    let mut m = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if mode & 1 == 1 {
        m.transcribe(&pcm, rate);
        return;
    }
    let opts = StreamOpts { pause: o[0], min_seconds: o[1], max_seconds: o[2], check_every: o[3], context: o[4] };
    let mut s = if mode & 2 == 2 { m.stream(rate) } else { m.stream_with(rate, opts) };
    let mut at = 0;
    for (i, end) in ends.into_iter().enumerate() {
        for g in s.push(&pcm[at..end]) {
            assert!(g.start.is_finite() && g.end >= g.start && !g.text.is_empty());
        }
        at = end;
        if mode & 4 == 4 && i % 3 == 2 {
            let p = s.park();
            s = m.resume(p);
        }
    }
    for g in s.finish() {
        assert!(g.start.is_finite() && g.end >= g.start && !g.text.is_empty());
    }
});
