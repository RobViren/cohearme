//! cohearme FILE...                        transcribe
//! cohearme bench [SET] [REF.tsv]          RTF and WER over a list of files in ~/Documents/cotg_audio
//! cohearme check DUMP.safetensors         compare against reference intermediates
//! cohearme dbench                         decoder step time on a synthetic 35 s encoding, batch 1 and 4
//! cohearme score REF.tsv HYP.tsv          WER of any runtime's tsv (name, secs, compute secs, text) and its RTF
//! cohearme speech FILE                    the CTC head's word (#) and gap (_) frames, 80 ms each
//! cohearme stream [--tag T] [--block MS] [--pause S] [--min S] [--max S] [--every S] [--context S] [--whole] FILE...
//!                                         feed files in blocks on a simulated real-time clock; segments, latency and
//!                                         text to out/stream/T.tsv (segments joined by " | "). --whole: whole-file chunks.
//! Options: -t threads, --f32 (no int8), -b chunks decoded together (8), --q4 N (decoder
//! int4: 1 layer linears, 2 also logits), -m model dir (default: weights::dir()).

use cohearme::model::{self, Model};
use cohearme::{Segment, StreamOpts};
use cohearme::{audio, frontend, pool, prof, simd, st, weights, wer};
use std::path::PathBuf;
use std::time::Instant;

fn fail(e: std::io::Error) -> ! {
    eprintln!("cohearme: {e}");
    std::process::exit(1)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = 0;
    let mut int8 = true;
    let mut batch = 8;
    let mut q4 = 0;
    let mut dir = None;
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-t" => (threads, i) = (args[i + 1].parse().unwrap(), i + 1),
            "-m" => (dir, i) = (Some(PathBuf::from(&args[i + 1])), i + 1),
            "--f32" => int8 = false,
            "--q4" => (q4, i) = (args[i + 1].parse().unwrap(), i + 1),
            "-b" => (batch, i) = (args[i + 1].parse().unwrap(), i + 1),
            _ => rest.push(std::mem::take(&mut args[i])),
        }
        i += 1;
    }
    if rest.first().map(|s| s.as_str()) == Some("score") {
        return score(&rest[1], &rest[2]);
    }
    if !simd::supported() {
        fail(std::io::Error::other("needs an x86-64 CPU with AVX2, FMA and F16C"));
    }
    let dir = dir.map_or_else(weights::dir, Ok).unwrap_or_else(|e| fail(e));
    let pool = pool::Pool::new(threads);
    let t0 = Instant::now();
    let mut m = Model::load(&dir, pool.clone(), int8, q4).unwrap_or_else(|e| fail(e));
    m.batch = batch;
    eprintln!(
        "load {:.2}s threads {} int8 {int8} q4 {q4} vnni {}",
        t0.elapsed().as_secs_f64(),
        pool.n,
        simd::has_dot()
    );
    match rest.first().map(|s| s.as_str()) {
        Some("bench") => bench(&mut m, &rest[1..]),
        Some("check") => check(&mut m, &rest[1]),
        Some("stream") => stream(&mut m, &rest[1..]),
        Some("speech") => {
            let (pcm, _) = audio::load(&rest[1]).unwrap_or_else(|e| fail(e));
            let t = Instant::now();
            let line: String = m.speech(&pcm).iter().map(|&v| if v > 0.0 { '#' } else { '_' }).collect();
            eprintln!("speech {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            for (i, c) in line.as_bytes().chunks(125).enumerate() {
                println!("{:4}s {}", i * 10, std::str::from_utf8(c).unwrap());
            }
        }
        Some("dbench") => {
            let t = 438;
            let enc: Vec<f32> = (0..t * 1024).map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0).collect();
            for b in [1, 4] {
                let mut states: Vec<_> = (0..b).map(|_| m.dec.start(&m.pool, &enc, t)).collect();
                let n = 300;
                let tm = Instant::now();
                for k in 0..n {
                    let mut ss: Vec<&mut _> = states.iter_mut().collect();
                    m.dec.step(&m.pool, &mut ss, &vec![100 + k as u32; b]);
                }
                println!("batch {b}: {:.3} ms/step {}", tm.elapsed().as_secs_f64() * 1e3 / n as f64, prof::report());
            }
        }
        _ => {
            let mut failed = false;
            for f in &rest {
                let (pcm, _) = match audio::load(f) {
                    Ok(a) => a,
                    Err(e) => {
                        eprintln!("cohearme: {e}");
                        failed = true;
                        continue;
                    }
                };
                let t = Instant::now();
                let text = m.transcribe(&pcm, 16000);
                let secs = pcm.len() as f64 / 16000.0;
                eprintln!("{f} {secs:.1}s {:.3}s", t.elapsed().as_secs_f64());
                println!("{text}");
            }
            if failed {
                std::process::exit(1);
            }
        }
    }
}

fn bench(m: &mut Model, args: &[String]) {
    let root = env!("CARGO_MANIFEST_DIR");
    let set = args.first().cloned().unwrap_or(format!("{root}/bench/set.txt"));
    let reference = args.get(1).cloned().unwrap_or(format!("{root}/bench/ref.tsv"));
    let refs: std::collections::HashMap<String, String> = std::fs::read_to_string(&reference)
        .unwrap()
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Some((f[0].to_string(), f.get(3)?.to_string()))
        })
        .collect();
    let audio_dir = format!("{}/Documents/cotg_audio", std::env::var("HOME").unwrap());
    let (mut secs, mut busy, mut edits, mut words) = (0.0, 0.0, 0, 0);
    let mut hyps = String::new();
    println!("file\trate\tsecs\ttime\trtf\twer\tedits/words");
    for name in std::fs::read_to_string(&set).unwrap().split_whitespace() {
        let (pcm, rate) = audio::load(&format!("{audio_dir}/{name}")).unwrap_or_else(|e| fail(e));
        let s = pcm.len() as f64 / 16000.0;
        let t = Instant::now();
        let text = m.transcribe(&pcm, 16000);
        let dt = t.elapsed().as_secs_f64();
        let (e, w) = wer::errors(refs.get(name).map_or("", |s| s.as_str()), &text);
        println!("{name}\t{rate}\t{s:.1}\t{dt:.3}\t{:.4}\t{:.3}\t{e}/{w}", dt / s, e as f64 / w.max(1) as f64);
        hyps += &format!("{name}\t{s:.2}\t{dt:.3}\t{text}\n");
        (secs, busy, edits, words) = (secs + s, busy + dt, edits + e, words + w);
    }
    let tm = m.times;
    println!(
        "total\t-\t{secs:.1}\t{busy:.2}\t{:.4}\t{:.4}\t{edits}/{words}\tfe {:.2} enc {:.2} dec {:.2} tokens {} ({:.1} ms/tok)",
        busy / secs,
        edits as f64 / words.max(1) as f64,
        tm.frontend,
        tm.encoder,
        tm.decoder,
        tm.tokens,
        1000.0 * tm.decoder / tm.tokens.max(1) as f64
    );
    println!("stages\t{}", prof::report());
    std::fs::create_dir_all(format!("{root}/out")).unwrap();
    std::fs::write(format!("{root}/out/hyp.tsv"), hyps).unwrap();
}

fn stream(m: &mut Model, args: &[String]) {
    let (mut opts, mut block, mut tag, mut whole, mut files) =
        (StreamOpts::default(), 0.1, String::new(), false, vec![]);
    let mut i = 0;
    while i < args.len() {
        let v = || args[i + 1].parse::<f32>().unwrap();
        match args[i].as_str() {
            "--block" => block = v() / 1000.0,
            "--pause" => opts.pause = v(),
            "--min" => opts.min_seconds = v(),
            "--max" => opts.max_seconds = v(),
            "--every" => opts.check_every = v(),
            "--context" => opts.context = v(),
            "--tag" => tag = args[i + 1].clone(),
            "--whole" => (whole, i) = (true, i - 1),
            f => (files.push(f.to_string()), i = i - 1).0,
        }
        i += 2;
    }
    if tag.is_empty() {
        tag = if whole {
            "whole".into()
        } else {
            format!("p{}m{}x{}c{}b{}", opts.pause, opts.min_seconds, opts.max_seconds, opts.context, block)
        };
    }
    let dir = format!("{}/out/stream", env!("CARGO_MANIFEST_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let (mut hyp, mut segs_tsv) = (String::new(), String::new());
    let (mut lats, mut fins, mut busy_all, mut secs_all) = (Vec::new(), Vec::new(), 0.0, 0.0);
    println!("file\tsecs\tbusy\tsegs\tlat_mean\tlat_max\tfinish");
    for f in &files {
        let name = std::path::Path::new(f).file_stem().unwrap().to_string_lossy().to_string();
        let (pcm, _) = audio::load(f).unwrap_or_else(|e| fail(e));
        let secs = pcm.len() as f64 / 16000.0;
        let t0 = Instant::now();
        let mut texts = Vec::new();
        let (mut busy, mut file_lats, mut fin) = (0.0, Vec::new(), 0.0);
        if whole {
            let chunks = model::chunks(&pcm);
            texts = chunks.iter().map(|c| m.chunks(&[c]).remove(0)).collect();
            busy = t0.elapsed().as_secs_f64();
        } else {
            let n = (block * 16000.0) as usize;
            let mut clock = 0f64;
            let mut s = m.stream_with(16000, opts);
            let mut record = |segs: Vec<Segment>, clock: f64, texts: &mut Vec<String>, lats: &mut Vec<f64>| {
                for g in segs {
                    segs_tsv += &format!(
                        "{name}\t{:.2}\t{:.2}\t{:.2}\t{:.3}\t{}\n",
                        g.start,
                        g.end,
                        g.speech_end,
                        clock - g.speech_end,
                        g.text
                    );
                    if g.pause {
                        lats.push(clock - g.speech_end);
                    }
                    texts.push(g.text);
                }
            };
            for (k, c) in pcm.chunks(n).enumerate() {
                clock = clock.max(((k * n + c.len()) as f64) / 16000.0);
                let t = Instant::now();
                let segs = s.push(c);
                let dt = t.elapsed().as_secs_f64();
                (clock, busy) = (clock + dt, busy + dt);
                record(segs, clock, &mut texts, &mut file_lats);
            }
            let t = Instant::now();
            let segs = s.finish();
            fin = t.elapsed().as_secs_f64();
            busy += fin;
            clock = clock.max(secs) + fin;
            let before = file_lats.len();
            record(segs, clock, &mut texts, &mut file_lats);
            file_lats.truncate(before);
            fin += clock - secs - fin;
        }
        let mean = file_lats.iter().sum::<f64>() / file_lats.len().max(1) as f64;
        let max = file_lats.iter().cloned().fold(0.0, f64::max);
        println!("{name}\t{secs:.1}\t{busy:.3}\t{}\t{mean:.3}\t{max:.3}\t{fin:.3}", texts.len());
        hyp += &format!("{name}\t{secs:.2}\t{busy:.3}\t{}\n", texts.join(" | "));
        (busy_all, secs_all) = (busy_all + busy, secs_all + secs);
        lats.extend(file_lats);
        fins.push(fin);
    }
    lats.sort_by(f64::total_cmp);
    let pct = |q: f64| lats.get(((lats.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
    println!(
        "total\t{secs_all:.1}\t{busy_all:.3}\t{}\tp50 {:.3} p90 {:.3} max {:.3}\tfinish mean {:.3} max {:.3}\tspeech {:.2}s",
        lats.len(),
        pct(0.5),
        pct(0.9),
        pct(1.0),
        fins.iter().sum::<f64>() / fins.len().max(1) as f64,
        fins.iter().cloned().fold(0.0, f64::max),
        m.times.speech
    );
    std::fs::write(format!("{dir}/{tag}.tsv"), hyp).unwrap();
    if !whole {
        std::fs::write(format!("{dir}/{tag}.seg.tsv"), segs_tsv).unwrap();
    }
}

fn check(m: &mut Model, path: &str) {
    let st = st::SafeTensors::open(path.as_ref()).unwrap();
    let pcm = st.f32("pcm").unwrap();
    let want_mel = st.f32("mel").unwrap();
    let (mel, _, valid) = frontend::log_mel(&m.pool, &pcm);
    let diff = |name: &str, a: &[f32], b: &[f32]| {
        let n = a.len().min(b.len());
        let (mut md, mut mx) = (0f32, 0f32);
        for i in 0..n {
            md = md.max((a[i] - b[i]).abs());
            mx = mx.max(b[i].abs());
        }
        eprintln!("{name}: n {} vs {} max abs diff {md:.2e} (ref max {mx:.2})", a.len(), b.len());
    };
    diff("mel", &mel[..valid * 128], &want_mel[..valid * 128]);
    let (sub, t) = m.enc.subsample(&m.pool, &want_mel[..valid * 128], valid);
    diff("sub", &sub, &st.f32("sub").unwrap()[..t * 768]);
    let ids: Vec<u32> = st.f32("ids").unwrap().iter().map(|&x| x as u32).collect();
    let text = m.chunks(&[&pcm[..]]).remove(0);
    eprintln!("ref: {}", m.tok.decode(&ids));
    eprintln!("got: {text}");
}

fn score(reference: &str, hyp: &str) {
    let read = |p: &str| -> Vec<Vec<String>> {
        std::fs::read_to_string(p).unwrap().lines().map(|l| l.split('\t').map(String::from).collect()).collect()
    };
    let refs: std::collections::HashMap<String, String> =
        read(reference).into_iter().map(|r| (r[0].clone(), r.get(3).cloned().unwrap_or_default())).collect();
    let (mut secs, mut busy, mut edits, mut words) = (0.0, 0.0, 0, 0);
    for r in read(hyp) {
        let (e, w) = wer::errors(&refs[&r[0]], r.get(3).map_or("", |s| s.as_str()));
        let (s, t): (f64, f64) = (r[1].parse().unwrap_or(0.0), r[2].parse().unwrap_or(0.0));
        println!("{}\t{s:.1}\t{t:.3}\t{:.4}\t{e}/{w}", r[0], t / s);
        (secs, busy, edits, words) = (secs + s, busy + t, edits + e, words + w);
    }
    println!(
        "total\t{secs:.1}\t{busy:.2}\trtf {:.4}\twer {:.4} ({edits}/{words})",
        busy / secs,
        edits as f64 / words as f64
    );
}
