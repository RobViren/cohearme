//! Hostile input: nothing may panic or hang, and silence must not turn into words.
//! Tests that need the weights are ignored by default: cargo test --release -- --ignored

use cohearme::resample::resample;
use cohearme::st::SafeTensors;
use cohearme::tokenizer::Tokenizer;
use cohearme::{Model, Pool, StreamOpts};
use std::time::Instant;

fn noise(n: usize, amp: f32) -> Vec<f32> {
    let mut s = 1u32;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1 << 23) as f32 - 1.0) * amp
        })
        .collect()
}

fn tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("cohearme-test-{}-{name}", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    p
}

#[test]
fn json_nesting_and_garbage() {
    assert!(cohearme::json::Json::parse(&"[".repeat(100_000)).is_none());
    for s in ["", "{", "{\"a\"", "\"\\ud800\\u0041\"", "[1,", "tru", "{\"a\":}", "\u{0}"] {
        cohearme::json::Json::parse(s);
    }
}

#[test]
fn tokenizer_garbage() {
    for s in [
        "",
        "{}",
        "{\"model\":{\"vocab\":{\"a\":-1}}}",
        "{\"model\":{\"vocab\":{\"a\":1e300}}}",
        "{\"model\":{\"vocab\":{\"a\":\"x\"}}}",
        "{\"added_tokens\":[{\"id\":5}]}",
        "{\"added_tokens\":[{\"content\":\"x\"}]}",
    ] {
        assert!(Tokenizer::parse(s).is_err(), "{s}");
    }
    let t = Tokenizer::parse("{\"model\":{\"vocab\":{\"<0xZZ>\":0,\"<0xC3>\":1,\"\u{2581}hi\":2}}}").unwrap();
    assert_eq!(t.decode(&[2, 0, 1, u32::MAX, 3]), "hi<0xZZ>\u{fffd}");
    assert!(t.id("<|en|>").is_err());
}

#[test]
fn safetensors_corrupt() {
    let header = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let file = |n: u64, h: &[u8], data: usize| [&n.to_le_bytes()[..], h, &vec![0u8; data]].concat();
    let cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![1, 2, 3],
        u64::MAX.to_le_bytes().to_vec(),
        file(header.len() as u64, header, 4),
        file(header.len() as u64 + 1, header, 0),
        file(5, b"{{{{{", 0),
        file(60, br#"{"a":{"dtype":"F32","data_offsets":[8,0]}}"#, 60),
    ];
    for (i, c) in cases.iter().enumerate() {
        assert!(SafeTensors::open(&tmp(&format!("st{i}"), c)).is_err(), "case {i}");
    }
    let ok = SafeTensors::open(&tmp("stok", &file(header.len() as u64, header, 8))).unwrap();
    assert_eq!(ok.f32("a").unwrap(), [0.0, 0.0]);
}

#[test]
fn model_dir_corrupt() {
    let dir = std::env::temp_dir().join(format!("cohearme-test-{}-dir", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let header = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let st = [&(header.len() as u64).to_le_bytes()[..], header, &[0u8; 8]].concat();
    std::fs::write(dir.join("model.safetensors"), st).unwrap();
    std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
    assert!(Model::load(&dir, Pool::new(1), true, 0).is_err());
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    assert!(Model::load(&dir, Pool::new(1), true, 0).is_err());
}

#[test]
fn resample_absurd_rates() {
    let pcm = noise(1000, 0.5);
    for (from, to) in [(0, 16000), (16000, 0), (1, 16000), (u32::MAX, 16000), (1_264_013, 16000), (7, 3)] {
        let t = Instant::now();
        let out = resample(&pcm, from, to);
        assert!(out.iter().all(|v| v.is_finite()), "{from} {to}");
        assert!(t.elapsed().as_secs() < 10, "{from} {to}");
    }
    assert_eq!(cohearme::audio::f32le(&[0, 0, 128, 63, 1, 2]), [1.0]);
}

fn model() -> Model {
    Model::new(Pool::new(4)).unwrap()
}

/// Every whole-file edge case, at every rate, gives text within the decoder's cap and in bounded time.
#[test]
#[ignore]
fn transcribe_edges() {
    let mut m = model();
    let r = 16000;
    let quiet = |name: &str| {
        matches!(
            name,
            "empty"
                | "one"
                | "short"
                | "zeros"
                | "zeros 10 min"
                | "below -60 dBFS"
                | "dc"
                | "dc full scale"
                | "nan"
                | "inf"
                | "-inf"
        )
    };
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("empty", vec![]),
        ("one", vec![0.5]),
        ("short", noise(400, 0.5)),
        ("zeros", vec![0.0; 2 * r]),
        ("zeros 10 min", vec![0.0; 600 * r]),
        ("below -60 dBFS", noise(5 * r, 9e-4)),
        ("dc", vec![0.5; 5 * r]),
        ("dc full scale", vec![1.0; 5 * r]),
        ("white noise", noise(5 * r, 0.3)),
        ("white noise 3 min", noise(180 * r, 0.3)),
        ("clipped", noise(5 * r, 50.0).iter().map(|v| v.clamp(-1.0, 1.0)).collect()),
        ("nan", vec![f32::NAN; 2 * r]),
        ("inf", vec![f32::INFINITY; 2 * r]),
        ("-inf", vec![f32::NEG_INFINITY; 2 * r]),
        ("max", vec![f32::MAX; 2 * r]),
        ("mixed", (0..2 * r).map(|i| [f32::NAN, 1e30, -f32::INFINITY, 0.3][i % 4]).collect()),
    ];
    for (name, pcm) in &cases {
        for rate in [16000, 0, 1, 999, 1000, 8000, 48000, 1_000_000, u32::MAX] {
            let t = Instant::now();
            let text = m.transcribe(pcm, rate);
            let secs = t.elapsed().as_secs_f64();
            eprintln!("{name}\t{rate}\t{secs:.2}s\t{text:?}");
            if quiet(name) || rate < 1000 {
                assert_eq!(text, "", "{name} at {rate}");
            }
            let audio = pcm.len() as f64 / rate.max(1) as f64;
            assert!(text.split_whitespace().count() as f64 <= 20.0 + 12.5 * audio, "{name} at {rate}: {text}");
            assert!(secs < 30.0 + audio * 0.1, "{name} at {rate} took {secs:.1}s");
        }
    }
}

/// Streams: short, empty, hostile options, park and resume, odd block sizes; segment times stay ordered and finite.
#[test]
#[ignore]
fn stream_edges() {
    let mut m = model();
    let r = 16000;
    assert!(m.stream(16000).finish().is_empty());
    assert!(m.stream(0).finish().is_empty());
    let mut s = m.stream(48000);
    assert!(s.push(&[]).is_empty());
    assert!(s.push(&[0.1]).is_empty());
    assert!(s.finish().is_empty());
    let mut s = m.stream(16000);
    s.push(&vec![0.0; 60 * r]);
    assert!(s.finish().is_empty(), "silence");
    let p = m.stream(16000).park();
    assert!(m.resume(p).finish().is_empty());
    let pcms: Vec<(&str, Vec<f32>)> = vec![
        ("zeros", vec![0.0; 3 * r]),
        ("nan", vec![f32::NAN; 3 * r]),
        ("dc", vec![-0.7; 25 * r]),
        ("noise", noise(40 * r, 0.3)),
        ("mixed", (0..3 * r).map(|i| [f32::NAN, 1e30, -f32::INFINITY, 0.3][i % 4]).collect()),
    ];
    let opts = [
        StreamOpts::default(),
        StreamOpts { pause: 1e-9, min_seconds: 1e-9, max_seconds: 1e-9, check_every: 22.0, context: 3.0 },
        StreamOpts { max_seconds: 10.0, context: 10.0, ..StreamOpts::default() },
        StreamOpts {
            pause: f32::NAN,
            min_seconds: -1.0,
            max_seconds: f32::INFINITY,
            check_every: f32::INFINITY,
            context: f32::NAN,
        },
        StreamOpts { pause: 0.0, min_seconds: 0.0, max_seconds: 0.0, check_every: 0.0, context: 0.0 },
        StreamOpts { pause: f32::MAX, min_seconds: f32::MAX, max_seconds: 1e-9, check_every: 1e-9, context: f32::MAX },
    ];
    for (name, pcm) in &pcms {
        for rate in [16000, 1, 44100, u32::MAX] {
            for o in opts {
                let t = Instant::now();
                let mut s = m.stream_with(rate, o);
                let mut segs = Vec::new();
                for (i, c) in pcm.chunks(1 + (pcm.len() / 7)).enumerate() {
                    for b in c.chunks([1, 160, 4000, 7919][i % 4]) {
                        segs.extend(s.push(b));
                    }
                    if i % 2 == 1 {
                        let p = s.park();
                        s = m.resume(p);
                    }
                }
                segs.extend(s.finish());
                let secs = t.elapsed().as_secs_f64();
                let texts: Vec<&str> = segs.iter().map(|g| g.text.as_str()).collect();
                eprintln!("{name}\t{rate}\t{o:?}\t{secs:.2}s\t{texts:?}");
                assert!(secs < 120.0);
                for g in &segs {
                    assert!(g.start.is_finite() && g.end >= g.start && !g.text.is_empty(), "{name} {rate} {o:?}");
                }
                if matches!(*name, "zeros" | "nan" | "dc") {
                    assert!(segs.is_empty(), "{name} {rate} {o:?}: {segs:?}");
                }
            }
        }
    }
}
