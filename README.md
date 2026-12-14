# TinyCoherence

English speech to text on the CPU with [Cohere Transcribe 2.0 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), in Rust, with hand written AVX2 kernels. No ONNX, no Python, no GPU.

Give it mono audio at roughly any sample rate. It resamples to 16 kHz, cuts long recordings at quiet points, and transcribes them. A streaming mode takes audio in blocks as it arrives and hands back finished segments when the speaker pauses. The weights download on first use.

It is narrow on purpose:

- **English only.** The model knows 14 languages; this engine always asks it for English, verbatim (fillers and repetitions kept) with punctuation and capitals.
- **x86-64 with AVX2, FMA and F16C** (Intel Haswell, AMD Zen and later). AVX-VNNI is used for the int8 matmuls when the CPU has it, which roughly doubles speed. Without AVX2 the model refuses to load with a clear error.
- **CPU only, Linux.** Threads are pinned to the fast physical cores.

## Speed and accuracy

931 s of conversational English (16 clips, 2.8 s to 276 s) on an i7-14700F, 8 threads on the P-cores. WER is against the reference transformers output.

| runtime                               | real time factor | RTF, clips up to 30 s | WER vs reference |
|---------------------------------------|------------------|-----------------------|------------------|
| transformers fp32, torch, 20 threads  | 0.0403           | 0.0544                | 0 (reference)    |
| CrispASR (ggml) q8_0, 8 threads       | 0.0241           | 0.0257                | 0.09%            |
| CrispASR (ggml) f16, 8 threads        | 0.0371           | 0.0467                | 0.09%            |
| **TinyCoherence int8, AVX-VNNI**      | **0.0061**       | **0.0084**            | 0.23% (5/2162)   |
| TinyCoherence int8, AVX2 without VNNI | 0.0140           |                       | 0.23%            |

An hour of audio takes about 22 seconds. The few word differences are all on words the model itself is unsure of.

Streaming over 58 minutes of dictation (10 clips, 7721 words) scores 2.74% WER against a Gemini transcript, the same as transcribing each file whole (2.78%). A segment closes at the first pause after it reaches 20 s, and its text arrives about 1.1 s after its last word; after the audio ends, the final text arrives within about 0.2 s on average.

## Resources

Measured on the same machine with 8 threads.

| what                                              | value                                    |
|---------------------------------------------------|------------------------------------------|
| download (first use)                              | 914 MB                                   |
| load, weights in page cache                       | 0.9 s                                    |
| load, cold cache (NVMe)                           | 1.4 s                                    |
| resident memory after load                        | 600 MB, almost all of it int8 weights    |
| resident memory while transcribing                | 620 to 680 MB, peak 720 MB               |
| CPU at idle, model loaded, stream open, no audio  | 0.00 s per 30 s                          |
| CPU, open stream fed silence below -60 dBFS       | 0.01 s per 30 s                          |
| CPU, open stream fed noise at -40 dBFS            | 10 s per 30 s (spread over 8 threads)    |
| resident memory after dropping the model          | 19 MB                                    |
| reload after dropping                             | 0.9 s                                    |

Idle worker threads spin for a few microseconds after each call and then sleep, so a loaded model costs nothing while nothing is happening. An open stream checks for words every 0.5 s of new audio by running part of the encoder; audio that is near digital silence (as phone and headset mics with noise suppression deliver between sentences) is skipped without running the model. Steady room noise above that costs about a third of one core while a stream is open. Dropping a `Model` returns its memory to the system, so a caller can unload it between uses and reload in under a second.

## Use

```toml
[dependencies]
tinycoherence = { git = "https://github.com/RobViren/cohearme" }
```

No special build flags are needed. The kernels enable AVX2 per function and check the CPU at run time, so a plain `cargo build --release` runs as fast as one built with `-C target-cpu=x86-64-v3`. Building the whole program with `target-cpu=x86-64-v3` or `native` also works, but then the compiler may use AVX anywhere and an old CPU crashes with an illegal instruction instead of getting the error.

```rust
use tinycoherence::{Model, Pool};

let pool = Pool::new(0); // one thread per fast physical core, pinned (the calling thread too)
let mut model = Model::new(pool)?; // downloads the weights on first use

// A whole recording: mono f32 at any rate from 1 kHz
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

`stream.park()` detaches a stream from the model and `model.resume(parked)` picks it up again, so one model can serve several interleaved streams. `Model::stream_with` takes `StreamOpts` (pause length, minimum and maximum segment length, check interval, left context). `Model::load(dir, pool, true, 0)` loads from a directory you manage. `Model::new` and `Model::load` return an `io::ErrorKind::Unsupported` error on a CPU without AVX2, FMA and F16C.

### Weights

`Model::new` loads `model.safetensors` (bf16, quantized to int8 at load) and `tokenizer.json` from CohereLabs/cohere-transcribe-2.0-nano, pinned to one revision. They are kept in the Hugging Face hub cache, in the same layout huggingface_hub uses, so either tool reuses the other's download:

- `TC_MODEL_DIR`: a directory that already holds both files. Nothing is downloaded.
- otherwise `$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`.

A download is streamed to a temporary file, checked against its size and SHA-256, and only then renamed into place, so an interrupted download never leaves a broken cache. Turn off the default `download` feature to drop the HTTP client (`ureq` with rustls); missing files are then an error.

## Command line

The `tc` binary uses ffmpeg to read any audio or video file.

```sh
cargo build --release
target/release/tc talk.flac meeting.webm          # transcribe, one line of text per file
target/release/tc stream --block 100 talk.flac   # simulated real-time streaming, segments and latency
target/release/tc -t 4 talk.flac                  # four threads
```

`tc bench`, `tc score` and `tc stream` drive the measurements above; see the comment at the top of `src/main.rs` and the `NOTES` file for how the engine is built and what was tried.

## Credits

- The model is [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) by Cohere Labs, Apache-2.0. Its weights are downloaded, not bundled.
- The mel frontend, int8 kernels and thread pool come from [hearandspeak](https://github.com/RobViren/hearandspeak).
- [CrispASR](https://github.com/CrispStrobe/CrispASR) was the ggml comparison.

## License

Apache-2.0.
