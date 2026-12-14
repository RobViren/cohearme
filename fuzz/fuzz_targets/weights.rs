#![no_main]

use cohearme::st::SafeTensors;
use cohearme::tokenizer::Tokenizer;
use cohearme::{Model, Pool};
use libfuzzer_sys::fuzz_target;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::LazyLock;

/// A scratch dir holding the fuzzed files, and the real ones for a model whose other file is fuzzed.
static DIRS: LazyLock<(PathBuf, PathBuf)> = LazyLock::new(|| {
    let real = cohearme::weights::dir().unwrap();
    let base = std::env::temp_dir().join(format!("cohearme-fuzz-{}", std::process::id()));
    let (a, b) = (base.join("a"), base.join("b"));
    std::fs::create_dir_all(&a).unwrap();
    std::fs::create_dir_all(&b).unwrap();
    let _ = std::os::unix::fs::symlink(real.join("tokenizer.json"), a.join("tokenizer.json"));
    let _ = std::os::unix::fs::symlink(real.join("model.safetensors"), b.join("model.safetensors"));
    (a, b)
});

static REAL_HEAD: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let f = std::fs::File::open(cohearme::weights::dir().unwrap().join("model.safetensors")).unwrap();
    let mut v = vec![0u8; 8 + 109568 + 4096];
    f.read_exact_at(&mut v, 0).unwrap();
    v
});

/// mode 0: the bytes are the file. 1: the real file's head truncated at `at`. 2: the real head with the bytes written
/// over it at `at`.
fn file(mode: u8, at: u32, bytes: &[u8]) -> Vec<u8> {
    let head = &REAL_HEAD[..];
    match mode % 3 {
        0 => bytes.to_vec(),
        1 => head[..at as usize % head.len()].to_vec(),
        _ => {
            let mut v = head.to_vec();
            let at = at as usize % v.len();
            let n = bytes.len().min(v.len() - at);
            v[at..at + n].copy_from_slice(&bytes[..n]);
            v
        }
    }
}

fuzz_target!(|x: (u8, u32, &[u8])| {
    let (mode, at, bytes) = x;
    let (a, b) = &*DIRS;
    let st = file(mode, at, bytes);
    std::fs::write(a.join("model.safetensors"), &st).unwrap();
    if let Ok(s) = SafeTensors::open(&a.join("model.safetensors")) {
        for name in s.t.keys().take(64) {
            let _ = s.f32(name);
        }
    }
    assert!(Model::load(a, Pool::new(1), true, 0).is_err());
    std::fs::write(b.join("tokenizer.json"), bytes).unwrap();
    let _ = Tokenizer::load(&b.join("tokenizer.json"));
    assert!(Model::load(b, Pool::new(1), true, 0).is_err());
});
