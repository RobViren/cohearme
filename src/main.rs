const USAGE: &str = "cohearme: Cohere Transcribe 2.0 nano speech to text

cohearme transcribe FILE...       one line of text per file, any audio or video ffmpeg reads
cohearme stream [opts] FILE...    feed files in blocks on a simulated real-time clock; one line per segment:
                                  file, start, end, latency, text. Per-file latency to stderr.
    --block MS    block size (default 100)
    --pause S  --min S  --max S  --every S  --context S
                  StreamOpts: closing pause, minimum and maximum segment, check interval, left context
    --tag T       also write out/stream/T.tsv and T.seg.tsv
    --whole       whole-file chunks instead of streaming, for comparison
cohearme paths                    where the model folder resolves and whether its files are there

Bench, in the repo:
cohearme bench [SET] [REF.tsv]    RTF and WER over bench/set.txt (clips in ~/Documents/cotg_audio), out/hyp.tsv
cohearme score REF.tsv HYP.tsv    WER and RTF of any runtime's tsv (name, secs, compute secs, text)
cohearme check DUMP.safetensors   compare against the reference's intermediates (ref/dump.py)
cohearme dbench                   decoder step time on a synthetic 35 s encoding, batch 1 and 4
cohearme speech FILE              the CTC head's word (#) and gap (_) frames, 80 ms each

Common: -m DIR model folder (else COHEARME_MODEL_DIR, else the Hugging Face cache), -t N threads (0 = P-cores).
Bench: --f32 f32 linears, --q4 N int4 decoder (1 layers, 2 also logits), -b N chunks decoded together (8).";

use cohearme::model::{self, Model};
use cohearme::{Pool, Segment, StreamOpts};
use cohearme::{audio, frontend, prof, simd, st, weights, wer};
use std::path::PathBuf;
use std::process::exit;
use std::str::FromStr;
use std::time::Instant;

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("cohearme: {msg}");
    exit(2)
}

fn num<T: FromStr>(flag: &str, v: &str) -> T {
    v.parse().unwrap_or_else(|_| die(format!("{flag} takes a number, got {v:?}")))
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| die(format!("{path}: {e}")))
}

fn need(rest: &[String], n: usize, usage: &str) {
    if rest.len() < n {
        die(format!("usage: {usage}"))
    }
}

struct Opts {
    threads: usize,
    int8: bool,
    q4: u8,
    batch: usize,
    dir: Option<PathBuf>,
}

fn main() {
    let mut argv = std::env::args().skip(1);
    let mut o = Opts { threads: 0, int8: true, q4: 0, batch: 8, dir: None };
    let mut rest = Vec::new();
    while let Some(a) = argv.next() {
        let mut val = || argv.next().unwrap_or_else(|| die(format!("{a} needs a value")));
        match a.as_str() {
            "-t" => o.threads = num("-t", &val()),
            "-m" => o.dir = Some(PathBuf::from(val())),
            "-b" => o.batch = num::<usize>("-b", &val()).max(1),
            "--q4" => o.q4 = num("--q4", &val()),
            "--f32" => o.int8 = false,
            "-h" | "--help" => {
                println!("{USAGE}");
                exit(0)
            }
            _ => rest.push(a),
        }
    }
    let cmd = if rest.is_empty() { String::new() } else { rest.remove(0) };
    match cmd.as_str() {
        "help" => println!("{USAGE}"),
        "paths" => paths(&o),
        "score" => {
            need(&rest, 2, "cohearme score REF.tsv HYP.tsv");
            score(&rest[0], &rest[1])
        }
        "transcribe" => {
            need(&rest, 1, "cohearme transcribe FILE...");
            transcribe(&mut load(&o), &rest)
        }
        "stream" => stream(&o, &rest),
        "bench" => bench(&mut load(&o), &rest),
        "check" => {
            need(&rest, 1, "cohearme check DUMP.safetensors");
            check(&mut load(&o), &rest[0])
        }
        "speech" => {
            need(&rest, 1, "cohearme speech FILE");
            speech(&mut load(&o), &rest[0])
        }
        "dbench" => dbench(&mut load(&o)),
        "" => {
            eprintln!("{USAGE}");
            exit(2)
        }
        c => die(format!("unknown command {c:?}; cohearme --help lists them")),
    }
}

/// Model folder and the rule that chose it: -m, then COHEARME_MODEL_DIR, then the hub cache.
fn locate(o: &Opts) -> (PathBuf, &'static str) {
    o.dir.clone().map_or_else(weights::locate, |d| (d, "-m"))
}

fn load(o: &Opts) -> Model {
    let dir = match &o.dir {
        Some(d) => d.clone(),
        None => weights::dir().unwrap_or_else(|e| die(e)),
    };
    let t0 = Instant::now();
    let mut m = Model::load_with(&dir, Pool::new(o.threads), o.int8, o.q4)
        .unwrap_or_else(|e| die(format!("loading {}: {e}", dir.display())));
    m.batch = o.batch;
    eprintln!(
        "load {:.2}s threads {} int8 {} q4 {} vnni {}",
        t0.elapsed().as_secs_f64(),
        m.pool.n,
        o.int8,
        o.q4,
        simd::has_dot()
    );
    m
}

fn paths(o: &Opts) {
    let (dir, from) = locate(o);
    let missing = weights::missing(&dir);
    let state = match (missing.is_empty(), from) {
        (true, _) => "complete".to_string(),
        (false, "hub cache") => format!("missing {}, downloaded on first use", missing.join(" ")),
        (false, _) => format!("missing {}", missing.join(" ")),
    };
    println!("model\t{}\t{from}\t{state}", dir.display());
    println!("hub\t{}", weights::hub_cache().display());
    println!("revision\t{} {}", weights::REPO, weights::REVISION);
}

fn transcribe(m: &mut Model, files: &[String]) {
    let mut failed = false;
    for f in files {
        let pcm = match audio::load(f) {
            Ok((pcm, _)) => pcm,
            Err(e) => {
                eprintln!("cohearme: {e}");
                failed = true;
                continue;
            }
        };
        let t = Instant::now();
        let text = m.transcribe(&pcm, 16000);
        eprintln!("{f} {:.1}s {:.3}s", pcm.len() as f64 / 16000.0, t.elapsed().as_secs_f64());
        println!("{text}");
    }
    if failed {
        exit(2);
    }
}

fn speech(m: &mut Model, file: &str) {
    let (pcm, _) = audio::load(file).unwrap_or_else(|e| die(e));
    let t = Instant::now();
    let line: String = m.speech(&pcm).iter().map(|&v| if v > 0.0 { '#' } else { '_' }).collect();
    eprintln!("speech {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    for (i, c) in line.as_bytes().chunks(125).enumerate() {
        println!("{:4}s {}", i * 10, std::str::from_utf8(c).unwrap_or_default());
    }
}

fn dbench(m: &mut Model) {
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

fn bench(m: &mut Model, args: &[String]) {
    let root = env!("CARGO_MANIFEST_DIR");
    let set = args.first().cloned().unwrap_or(format!("{root}/bench/set.txt"));
    let reference = args.get(1).cloned().unwrap_or(format!("{root}/bench/ref.tsv"));
    let refs: std::collections::HashMap<String, String> = read(&reference)
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Some((f[0].to_string(), f.get(3)?.to_string()))
        })
        .collect();
    let audio_dir = format!("{}/Documents/cotg_audio", std::env::var("HOME").unwrap_or_default());
    let (mut secs, mut busy, mut edits, mut words) = (0.0, 0.0, 0, 0);
    let mut hyps = String::new();
    println!("file\trate\tsecs\ttime\trtf\twer\tedits/words");
    for name in read(&set).split_whitespace() {
        let (pcm, rate) = audio::load(&format!("{audio_dir}/{name}")).unwrap_or_else(|e| die(e));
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
    write(&format!("{root}/out/hyp.tsv"), &hyps);
}

fn write(path: &str, text: &str) {
    if let Some(d) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(d).unwrap_or_else(|e| die(format!("{}: {e}", d.display())));
    }
    std::fs::write(path, text).unwrap_or_else(|e| die(format!("{path}: {e}")));
}

fn stream(o: &Opts, args: &[String]) {
    let (mut opts, mut block, mut tag, mut whole, mut files) = (StreamOpts::default(), 0.1, None, false, vec![]);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().map(|v| num::<f32>(a, v)).unwrap_or_else(|| die(format!("{a} needs a value")));
        match a.as_str() {
            "--block" => block = v() / 1000.0,
            "--pause" => opts.pause = v(),
            "--min" => opts.min_seconds = v(),
            "--max" => opts.max_seconds = v(),
            "--every" => opts.check_every = v(),
            "--context" => opts.context = v(),
            "--tag" => tag = Some(it.next().unwrap_or_else(|| die("--tag needs a value")).clone()),
            "--whole" => whole = true,
            f => files.push(f.to_string()),
        }
    }
    need(&files, 1, "cohearme stream [opts] FILE...");
    if block <= 0.0 {
        die("--block must be positive");
    }
    let m = &mut load(o);
    let (mut hyp, mut segs_tsv) = (String::new(), String::new());
    let (mut lats, mut fins, mut busy_all, mut secs_all) = (Vec::new(), Vec::new(), 0.0, 0.0);
    eprintln!("file\tsecs\tbusy\tsegs\tlat_mean\tlat_max\tfinish");
    for f in &files {
        let name = std::path::Path::new(f).file_stem().map_or(f.clone(), |s| s.to_string_lossy().into_owned());
        let (pcm, _) = audio::load(f).unwrap_or_else(|e| die(e));
        let secs = pcm.len() as f64 / 16000.0;
        let t0 = Instant::now();
        let mut texts = Vec::new();
        let (mut busy, mut file_lats, mut fin) = (0.0, Vec::new(), 0.0);
        if whole {
            let chunks = model::chunks(&pcm);
            texts = chunks.iter().map(|c| m.chunks(&[c]).remove(0)).collect();
            busy = t0.elapsed().as_secs_f64();
        } else {
            let n = ((block * 16000.0) as usize).max(1);
            let mut clock = 0f64;
            let mut s = m.stream_with(16000, opts);
            let mut record = |segs: Vec<Segment>, clock: f64, texts: &mut Vec<String>, lats: &mut Vec<f64>| {
                for g in segs {
                    let line = format!(
                        "{name}\t{:.2}\t{:.2}\t{:.2}\t{:.3}\t{}\n",
                        g.start,
                        g.end,
                        g.speech_end,
                        clock - g.speech_end,
                        g.text
                    );
                    print!("{line}");
                    segs_tsv += &line;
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
        if whole {
            println!("{name}\t{}", texts.join(" | "));
        }
        let mean = file_lats.iter().sum::<f64>() / file_lats.len().max(1) as f64;
        let max = file_lats.iter().cloned().fold(0.0, f64::max);
        eprintln!("{name}\t{secs:.1}\t{busy:.3}\t{}\t{mean:.3}\t{max:.3}\t{fin:.3}", texts.len());
        hyp += &format!("{name}\t{secs:.2}\t{busy:.3}\t{}\n", texts.join(" | "));
        (busy_all, secs_all) = (busy_all + busy, secs_all + secs);
        lats.extend(file_lats);
        fins.push(fin);
    }
    lats.sort_by(f64::total_cmp);
    let pct = |q: f64| lats.get(((lats.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
    eprintln!(
        "total\t{secs_all:.1}\t{busy_all:.3}\t{}\tp50 {:.3} p90 {:.3} max {:.3}\tfinish mean {:.3} max {:.3}\tspeech {:.2}s",
        lats.len(),
        pct(0.5),
        pct(0.9),
        pct(1.0),
        fins.iter().sum::<f64>() / fins.len().max(1) as f64,
        fins.iter().cloned().fold(0.0, f64::max),
        m.times.speech
    );
    if let Some(tag) = tag {
        write(&format!("out/stream/{tag}.tsv"), &hyp);
        if !whole {
            write(&format!("out/stream/{tag}.seg.tsv"), &segs_tsv);
        }
    }
}

fn check(m: &mut Model, path: &str) {
    let st = st::SafeTensors::open(path.as_ref()).unwrap_or_else(|e| die(format!("{path}: {e}")));
    let get = |name: &str| st.f32(name).unwrap_or_else(|e| die(format!("{path}: {e}")));
    let pcm = get("pcm");
    let want_mel = get("mel");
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
    let valid = valid.min(want_mel.len() / frontend::MELS);
    diff("mel", &mel[..valid * 128], &want_mel[..valid * 128]);
    let (sub, t) = m.enc.subsample(&m.pool, &want_mel[..valid * 128], valid);
    let want_sub = get("sub");
    diff("sub", &sub, &want_sub[..(t * 768).min(want_sub.len())]);
    let ids: Vec<u32> = get("ids").iter().map(|&x| x as u32).collect();
    let text = m.chunks(&[&pcm[..]]).remove(0);
    eprintln!("ref: {}", m.tok.decode(&ids));
    eprintln!("got: {text}");
}

fn score(reference: &str, hyp: &str) {
    let rows =
        |p: &str| -> Vec<Vec<String>> { read(p).lines().map(|l| l.split('\t').map(String::from).collect()).collect() };
    let refs: std::collections::HashMap<String, String> =
        rows(reference).into_iter().map(|r| (r[0].clone(), r.get(3).cloned().unwrap_or_default())).collect();
    let (mut secs, mut busy, mut edits, mut words) = (0.0, 0.0, 0, 0);
    for r in rows(hyp) {
        let Some(want) = refs.get(&r[0]) else { die(format!("{hyp}: {} is not in {reference}", r[0])) };
        let (e, w) = wer::errors(want, r.get(3).map_or("", |s| s.as_str()));
        let num = |i: usize| r.get(i).and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let (s, t): (f64, f64) = (num(1), num(2));
        println!("{}\t{s:.1}\t{t:.3}\t{:.4}\t{e}/{w}", r[0], t / s);
        (secs, busy, edits, words) = (secs + s, busy + t, edits + e, words + w);
    }
    println!(
        "total\t{secs:.1}\t{busy:.2}\trtf {:.4}\twer {:.4} ({edits}/{words})",
        busy / secs,
        edits as f64 / words.max(1) as f64
    );
}
