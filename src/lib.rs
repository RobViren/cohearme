//! TinyCoherence: Cohere Transcribe 2.0 nano on x86-64 AVX2. Model::transcribe for whole recordings,
//! Model::stream for audio arriving in blocks.

pub mod audio;
pub mod decoder;
pub mod dense;
pub mod encoder;
pub mod frontend;
pub mod int4;
pub mod int8;
pub mod json;
pub mod kernels;
pub mod lin;
pub mod model;
pub mod pool;
pub mod prof;
pub mod resample;
pub mod sha256;
pub mod simd;
pub mod st;
pub mod stream;
pub mod tokenizer;
pub mod weights;
pub mod wer;

pub use model::Model;
pub use pool::Pool;
pub use stream::{Parked, Segment, Stream, StreamOpts};
