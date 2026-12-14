//! Audio in: any file ffmpeg reads, decoded at its native rate to mono f32, then resampled here to 16 kHz.

use crate::resample::resample;
use std::process::Command;

pub fn native_rate(path: &str) -> u32 {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path])
        .output()
        .expect("ffprobe");
    String::from_utf8_lossy(&out.stdout).trim().parse().expect("sample rate")
}

/// (16 kHz mono samples, native rate)
pub fn load(path: &str) -> (Vec<f32>, u32) {
    let rate = native_rate(path);
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-ac", "1", "-f", "f32le", "-"])
        .output()
        .expect("ffmpeg");
    let pcm: Vec<f32> = out.stdout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    (if rate == 16000 { pcm } else { resample(&pcm, rate, 16000) }, rate)
}
