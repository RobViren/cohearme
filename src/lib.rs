//! Cohere Transcribe 2.0 nano speech to text on x86-64 with AVX2, FMA and F16C. `Model::transcribe` for whole
//! recordings, `Model::stream` for audio arriving in blocks. `weights` says where the model files come from.

// Kernels index several arrays per loop and take many raw arguments on purpose.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

#[cfg(not(target_arch = "x86_64"))]
compile_error!("cohearme supports only x86_64 (AVX2, FMA and F16C, checked at run time)");

mod dense;
mod int4;
mod int8;
mod kernels;
mod lin;
mod pool;
mod sha256;
mod stream;
pub mod weights;

#[doc(hidden)]
pub mod audio;
#[doc(hidden)]
pub mod decoder;
#[doc(hidden)]
pub mod encoder;
#[doc(hidden)]
pub mod frontend;
#[doc(hidden)]
pub mod json;
#[doc(hidden)]
pub mod model;
#[doc(hidden)]
pub mod prof;
#[doc(hidden)]
pub mod resample;
#[doc(hidden)]
pub mod simd;
#[doc(hidden)]
pub mod st;
#[doc(hidden)]
pub mod tokenizer;
#[doc(hidden)]
pub mod wer;

pub use model::Model;
pub use pool::Pool;
pub use stream::{MIN_RATE, Parked, Segment, Stream, StreamOpts};
