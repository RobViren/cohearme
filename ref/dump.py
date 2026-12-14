import subprocess, sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

root = Path(__file__).resolve().parent.parent
wav, out = sys.argv[1], sys.argv[2]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
pcm = np.frombuffer(raw, dtype=np.float32).copy()
processor = AutoProcessor.from_pretrained(root / "models/nano")
processor.feature_extractor.dither = 0.0
model = AutoModelForSpeechSeq2Seq.from_pretrained(root / "models/nano", dtype=torch.float32).eval()
inputs = processor.apply_transcription_request(pcm, language="en")
print("prompt", inputs["decoder_input_ids"].tolist(), "mel", tuple(inputs["input_features"].shape), "mask", int(inputs["attention_mask"].sum()))
enc = model.model.encoder
with torch.inference_mode():
    sub = enc.subsampler(inputs["input_features"], inputs["attention_mask"])
    eo = enc(inputs["input_features"], attention_mask=inputs["attention_mask"], output_hidden_states=True)
    ids = model.generate(**inputs)
print("ids", ids[0].tolist())
print(processor.decode(ids, skip_special_tokens=True)[0])
save_file({"pcm": torch.from_numpy(pcm), "mel": inputs["input_features"][0].contiguous(), "sub": sub[0].contiguous(),
           "layer0": eo.hidden_states[1][0].contiguous(), "enc": eo.last_hidden_state[0].contiguous(),
           "ids": ids[0].to(torch.int32)}, out)
