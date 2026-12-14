import subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

root = Path(__file__).resolve().parent.parent
model_dir = root / "models/nano"
audio_dir = Path.home() / "Documents/cotg_audio"
dtype = getattr(torch, sys.argv[1]) if len(sys.argv) > 1 else torch.float32
out = root / "bench" / (sys.argv[2] if len(sys.argv) > 2 else "ref.tsv")

def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()

processor = AutoProcessor.from_pretrained(model_dir)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=dtype).eval()
print(f"threads {torch.get_num_threads()} dtype {dtype}", flush=True)
rows, tot_audio, tot_time = [], 0.0, 0.0
for name in (root / "bench/set.txt").read_text().split():
    pcm = load(audio_dir / name)
    secs = len(pcm) / 16000
    t0 = time.perf_counter()
    inputs = processor.apply_transcription_request(pcm, language="en").to(dtype=dtype)
    with torch.inference_mode():
        ids = model.generate(**inputs)
    text = processor.decode(ids, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
    dt = time.perf_counter() - t0
    tot_audio += secs; tot_time += dt
    print(f"{name} {secs:.1f}s {dt:.2f}s rtf {dt/secs:.3f}", flush=True)
    rows.append(f"{name}\t{secs:.2f}\t{dt:.3f}\t{text}")
out.write_text("\n".join(rows) + "\n")
print(f"total audio {tot_audio:.1f}s time {tot_time:.1f}s rtf {tot_time/tot_audio:.4f}")
