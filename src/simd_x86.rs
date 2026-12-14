//! AVX2 + FMA + F16C.

use std::arch::x86_64::*;

pub type F8 = __m256;

/// The kernels need AVX2, FMA and F16C (x86-64-v3, Haswell or later).
pub fn supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
}

/// AVX-VNNI for the int8 kernels; COHEARME_ISA=vnni or COHEARME_ISA=base forces the choice.
pub fn has_dot() -> bool {
    static DOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DOT.get_or_init(|| {
        std::env::var("COHEARME_ISA").map_or_else(|_| is_x86_feature_detected!("avxvnni"), |v| v == "vnni")
    })
}

#[inline(always)]
pub unsafe fn ld(p: *const f32) -> F8 {
    unsafe { _mm256_loadu_ps(p) }
}
#[inline(always)]
pub unsafe fn st(p: *mut f32, v: F8) {
    unsafe { _mm256_storeu_ps(p, v) }
}
/// Eight f16 values widened to f32.
#[inline(always)]
pub unsafe fn ldh(p: *const u16) -> F8 {
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)) }
}
#[inline(always)]
pub unsafe fn set(x: f32) -> F8 {
    unsafe { _mm256_set1_ps(x) }
}
#[inline(always)]
pub unsafe fn zero() -> F8 {
    unsafe { _mm256_setzero_ps() }
}
#[inline(always)]
pub unsafe fn add(a: F8, b: F8) -> F8 {
    unsafe { _mm256_add_ps(a, b) }
}
#[inline(always)]
pub unsafe fn sub(a: F8, b: F8) -> F8 {
    unsafe { _mm256_sub_ps(a, b) }
}
#[inline(always)]
pub unsafe fn mul(a: F8, b: F8) -> F8 {
    unsafe { _mm256_mul_ps(a, b) }
}
#[inline(always)]
pub unsafe fn div(a: F8, b: F8) -> F8 {
    unsafe { _mm256_div_ps(a, b) }
}
#[inline(always)]
pub unsafe fn max(a: F8, b: F8) -> F8 {
    unsafe { _mm256_max_ps(a, b) }
}
#[inline(always)]
pub unsafe fn min(a: F8, b: F8) -> F8 {
    unsafe { _mm256_min_ps(a, b) }
}
/// a * b + c in one rounding.
#[inline(always)]
pub unsafe fn fma(a: F8, b: F8, c: F8) -> F8 {
    unsafe { _mm256_fmadd_ps(a, b, c) }
}
/// c - a * b in one rounding.
#[inline(always)]
pub unsafe fn fnma(a: F8, b: F8, c: F8) -> F8 {
    unsafe { _mm256_fnmadd_ps(a, b, c) }
}

/// Nearest integer, ties to even.
#[inline(always)]
pub unsafe fn round(a: F8) -> F8 {
    unsafe { _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a) }
}
/// 2^n for integral n in the normal exponent range.
#[inline(always)]
pub unsafe fn pow2(n: F8) -> F8 {
    unsafe {
        _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127))))
    }
}
#[inline(always)]
pub unsafe fn neg(a: F8) -> F8 {
    unsafe { _mm256_xor_ps(a, set(-0.0)) }
}

/// ((t0 + t4) + (t2 + t6)) + ((t1 + t5) + (t3 + t7)).
#[inline(always)]
pub unsafe fn sum8(a: F8) -> f32 {
    unsafe {
        let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let mut t = [0f32; 4];
        _mm_storeu_ps(t.as_mut_ptr(), s);
        (t[0] + t[2]) + (t[1] + t[3])
    }
}

#[inline(always)]
pub unsafe fn peak8(a: F8) -> f32 {
    unsafe {
        let mut t = [0f32; 8];
        _mm256_storeu_ps(t.as_mut_ptr(), a);
        t.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }
}
