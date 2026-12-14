# cohearme

English speech to text on the CPU with [Cohere Transcribe 2.0 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), in pure Rust with hand written AVX2 kernels. No ONNX, no Python, no GPU.

Give it mono audio at any sample rate from 1 kHz. It resamples to 16 kHz, cuts long recordings at quiet points and transcribes them verbatim, keeping fillers and repetitions, with punctuation and capitals. A streaming mode takes audio in blocks as it arrives and hands back finished segments when the speaker pauses. The weights download on first use.

## Use

```toml
cohearme = "0.2"
```

```rust
use cohearme::{Model, Pool};
use std::path::Path;

let pool = Pool::new(0); // 0 = one thread per fast physical core, pinned
let mut model = Model::new(pool)?; // downloads the weights on first use
// or Model::load(Path::new("/models/nano"), pool)? for a folder you manage

// A whole recording: mono f32 at any rate
let text = model.transcribe(&pcm, 44100);

// Streaming: push blocks of any size as they arrive
let mut stream = model.stream(48000);
for seg in stream.push(&block) {
    println!("{:.1}-{:.1} s: {}", seg.start, seg.end, seg.text);
}
for seg in stream.finish() {
    println!("{}", seg.text);
}
```

`stream.park()` detaches a stream and `model.resume(parked)` picks it up again, so one model serves several interleaved streams. `Model::stream_with` takes `StreamOpts`: pause length, minimum and maximum segment length, check interval and left context. By default a segment closes at the first 0.6 s pause after it reaches 20 s, or at its longest pause by 30 s. Errors are `std::io::Error`.

Hostile input is safe: silence, NaN and infinite samples, audio under 0.25 s and rates below 1 kHz give empty text, the decoder stops at 12.5 tokens per second of audio, and corrupt weight or tokenizer files give an error.

## Command line

The `cohearme` binary reads any audio or video file through ffmpeg.

```sh
cargo install cohearme
cohearme transcribe talk.flac meeting.webm   # one line of text per file
cohearme stream --block 100 talk.flac        # simulated real-time streaming, one line per segment
cohearme paths                               # where the model folder resolves and whether it is complete
cohearme -m ~/models/nano -t 4 transcribe talk.flac   # model folder, four threads
cohearme --help
```

Errors print one line and exit with code 2.

## Hardware

- **x86-64 with AVX2, FMA and F16C** (Intel Haswell, AMD Zen and later), Linux. AVX-VNNI is used for the int8 matmuls when present and roughly doubles speed.
- No build flags needed: kernels enable AVX2 per function and check the CPU at run time. Without AVX2, `Model::new` returns an `Unsupported` error instead of crashing. Other architectures fail to compile.
- English only. The model knows 14 languages; this engine always asks for English.

## Numbers

931 s of conversational English (16 clips, 2.8 s to 276 s), i7-14700F, 8 threads on the P-cores. WER is against the reference transformers output.

| runtime                          | real time factor | RTF, clips up to 30 s | WER vs reference |
|----------------------------------|------------------|-----------------------|------------------|
| transformers fp32, 20 threads    | 0.0403           | 0.0544                | reference        |
| CrispASR (ggml) q8_0, 8 threads  | 0.0241           | 0.0257                | 0.09%            |
| **cohearme int8, AVX-VNNI**      | **0.0061**       | **0.0084**            | 0.23% (5/2162)   |
| cohearme int8, AVX2 without VNNI | 0.0140           |                       | 0.23%            |

An hour of audio takes about 22 seconds. Streaming 58 minutes of dictation scores the same as whole-file transcription (2.74% vs 2.78% WER against a Gemini transcript), and a segment's text arrives about 1.1 s after its last word.

Load takes 0.9 s. Resident memory is 600 MB after load and peaks near 720 MB while transcribing. A loaded model with an open stream and no audio uses no CPU, and dropping the model returns its memory.

## Weights

The model is `model.safetensors` (bf16, quantized to int8 at load, 912 MB) and `tokenizer.json` from CohereLabs/cohere-transcribe-2.0-nano at a pinned revision, checked by size and SHA-256. The model folder is the first of:

1. A folder you give: `Model::load(dir, pool)` or `cohearme -m DIR`. Used as it is.
2. `COHEARME_MODEL_DIR`. Used as it is.
3. The Hugging Face hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) in huggingface_hub's layout, so Python tools and cohearme share one copy. Missing files download here.

`COHEARME_ISA=base` turns off AVX-VNNI, to measure the plain AVX2 path.

Downloads stream to a temporary file and are renamed into place only after the checks pass. Turn off the default `download` feature to drop the HTTP client; missing files are then an error.

## Tests

```sh
cargo test --release                                    # parsers, corrupt files, absurd resample rates
COHEARME_MODEL_DIR=DIR cargo test --release -- --ignored   # with the weights: every whole-file and stream edge case
cargo +nightly fuzz run -a stream -- -max_total_time=60     # targets: audio, stream, tokenizer, weights
```

## License and credits

Apache-2.0. The model is [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) by Cohere Labs, Apache-2.0; its weights are downloaded, not bundled. The mel frontend, int8 kernels and thread pool come from [hearandspeak](https://github.com/RobViren/hearandspeak). [CrispASR](https://github.com/CrispStrobe/CrispASR) was the ggml comparison.
