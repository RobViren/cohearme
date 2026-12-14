//! Audio in: any file ffmpeg reads, decoded at its native rate to mono f32, then resampled here to 16 kHz.

use crate::resample::resample;
use std::io;
use std::process::Command;

fn run(cmd: &str, args: &[&str]) -> io::Result<Vec<u8>> {
    let out = Command::new(cmd).args(args).output().map_err(|e| io::Error::new(e.kind(), format!("{cmd}: {e}")))?;
    if !out.status.success() {
        return Err(io::Error::other(format!("{cmd}: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    Ok(out.stdout)
}

pub fn native_rate(path: &str) -> io::Result<u32> {
    let out = run(
        "ffprobe",
        &["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path],
    )?;
    let text = String::from_utf8_lossy(&out);
    text.trim().parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: no audio stream")))
}

/// Little-endian f32 samples; a trailing partial sample is dropped.
pub fn f32le(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// (16 kHz mono samples, native rate)
pub fn load(path: &str) -> io::Result<(Vec<f32>, u32)> {
    let rate = native_rate(path)?;
    let pcm = f32le(&run("ffmpeg", &["-v", "error", "-i", path, "-ac", "1", "-f", "f32le", "-"])?);
    Ok((if rate == 16000 { pcm } else { resample(&pcm, rate, 16000) }, rate))
}
