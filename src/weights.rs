//! Model files: model.safetensors and tokenizer.json from CohereLabs/cohere-transcribe-2.0-nano at a pinned revision.
//! The model folder is, first match wins: a folder given explicitly (`Model::load`, the CLI's `-m`), then
//! COHEARME_MODEL_DIR, then the Hugging Face hub cache. Given folders are used as they are. In the hub cache the files
//! are laid out as huggingface_hub lays out a snapshot, so either tool reuses the other's copy, and a missing or
//! wrong-size file is downloaded, checked by size and SHA-256, then renamed into place.

use std::io;
use std::path::PathBuf;

pub const REPO: &str = "CohereLabs/cohere-transcribe-2.0-nano";
pub const REVISION: &str = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8";
/// (name, bytes, sha256) at REVISION.
pub const FILES: [(&str, u64, &str); 2] = [
    ("model.safetensors", 912147414, "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"),
    ("tokenizer.json", 1816684, "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
];
/// sha256 of model.safetensors' JSON header at REVISION. Model::load refuses any other layout, so tensor shapes need
/// no checks of their own.
pub const HEADER_SHA: &str = "5c73e1faac2bb2311932fb600e7f5d31b1c5f74aa5c54eadaf206e74d2555bcf";

fn var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// HF_HUB_CACHE, else HF_HOME/hub, else XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub.
pub fn hub_cache() -> PathBuf {
    var("HF_HUB_CACHE").or_else(|| var("HF_HOME").map(|h| h.join("hub"))).unwrap_or_else(|| {
        var("XDG_CACHE_HOME").unwrap_or_else(|| var("HOME").unwrap_or_default().join(".cache")).join("huggingface/hub")
    })
}

pub fn snapshot() -> PathBuf {
    hub_cache().join(format!("models--{}", REPO.replace('/', "--"))).join("snapshots").join(REVISION)
}

/// The model folder when none is given, and the rule that chose it: "COHEARME_MODEL_DIR" or "hub cache".
pub fn locate() -> (PathBuf, &'static str) {
    match var("COHEARME_MODEL_DIR") {
        Some(d) => (d, "COHEARME_MODEL_DIR"),
        None => (snapshot(), "hub cache"),
    }
}

/// Names in FILES that `dir` lacks or holds at the wrong size.
pub fn missing(dir: &std::path::Path) -> Vec<&'static str> {
    FILES.iter().filter(|f| std::fs::metadata(dir.join(f.0)).map_or(true, |m| m.len() != f.1)).map(|f| f.0).collect()
}

/// `locate`'s folder; in the hub cache, any file that is missing or the wrong size is downloaded first.
pub fn dir() -> io::Result<PathBuf> {
    let (dir, from) = locate();
    if from != "hub cache" {
        return Ok(dir);
    }
    for (name, size, sha) in FILES {
        if std::fs::metadata(dir.join(name)).map_or(true, |m| m.len() != size) {
            fetch(&dir, name, size, sha)?;
        }
    }
    Ok(dir)
}

/// Streams to NAME.incomplete, checks size and sha256, then renames into place, so an interrupted or corrupt download
/// never looks like a cached file.
#[cfg(feature = "download")]
fn fetch(dir: &std::path::Path, name: &str, size: u64, sha: &str) -> io::Result<()> {
    use std::io::{Read, Write};
    let url = format!("https://huggingface.co/{REPO}/resolve/{REVISION}/{name}");
    std::fs::create_dir_all(dir)?;
    let part = dir.join(format!("{name}.incomplete"));
    eprintln!("cohearme: fetching {url} ({} MB) to {}", size >> 20, dir.display());
    let t = std::time::Instant::now();
    let resp = ureq::get(&url).call().map_err(|e| io::Error::other(format!("{url}: {e}")))?;
    let mut body = resp.into_body().into_reader();
    let mut f = std::fs::File::create(&part)?;
    let (mut hash, mut buf, mut got) = (crate::sha256::Sha256::default(), vec![0u8; 1 << 20], 0u64);
    loop {
        let n = body.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        f.write_all(&buf[..n])?;
        got += n as u64;
    }
    let digest = hash.hex();
    if got != size || digest != sha {
        let _ = std::fs::remove_file(&part);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{url}: got {got} bytes with sha256 {digest}, expected {size} bytes with sha256 {sha}"),
        ));
    }
    f.sync_all()?;
    std::fs::rename(&part, dir.join(name))?;
    eprintln!("cohearme: fetched {name} in {:.1}s", t.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(not(feature = "download"))]
fn fetch(dir: &std::path::Path, name: &str, _: u64, _: &str) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "{} missing; get it from https://huggingface.co/{REPO}/blob/{REVISION}/{name}",
            dir.join(name).display()
        ),
    ))
}
