//! SIMD helpers: AVX2 + FMA + F16C. Hot kernels are `#[target_feature]` functions; these inline into them.
#![allow(clippy::missing_safety_doc)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

#[path = "simd_x86.rs"]
mod x86;
pub use x86::*;

/// Zeroed, 64-byte aligned, fixed length.
pub struct Buf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
}
unsafe impl<T: Copy + Send> Send for Buf<T> {}
unsafe impl<T: Copy + Sync> Sync for Buf<T> {}

impl<T: Copy> Buf<T> {
    pub fn new(len: usize) -> Self {
        if len == 0 {
            return Buf { ptr: NonNull::dangling(), len };
        }
        let layout = Layout::from_size_align(len * size_of::<T>(), 64).unwrap();
        let p = unsafe { alloc_zeroed(layout) } as *mut T;
        Buf { ptr: NonNull::new(p).expect("out of memory"), len }
    }
}

impl<T: Copy> Drop for Buf<T> {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, Layout::from_size_align(self.len * size_of::<T>(), 64).unwrap())
            }
        }
    }
}

impl<T: Copy> Deref for Buf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}
impl<T: Copy> DerefMut for Buf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> Default for Buf<T> {
    fn default() -> Self {
        Self::new(0)
    }
}

pub fn f16(h: u16) -> f32 {
    let (e, m) = ((h >> 10) & 31, (h & 1023) as u32);
    let v = match e {
        0 => m as f32 * f32::from_bits(103 << 23),
        31 => {
            if m != 0 {
                f32::NAN
            } else {
                f32::INFINITY
            }
        }
        _ => f32::from_bits((e as u32 + 112) << 23 | m << 13),
    };
    if h & 0x8000 != 0 { -v } else { v }
}

pub fn bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
