//! Raw intrinsic kernels. AVX2, with AVX-VNNI for `tile_dot`.

use crate::int8::GROUP;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn quantize_rows(x: *const f32, c: usize, q: *mut u8, sx: *mut f32, t0: usize, t1: usize) {
    unsafe {
        let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        let fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let off = _mm256_set1_epi8(0x80u8 as i8);
        let g_n = c / GROUP;
        for t in t0..t1 {
            for g in 0..g_n {
                let p = x.add(t * c + g * GROUP);
                let mut m = _mm256_setzero_ps();
                for i in (0..GROUP).step_by(8) {
                    m = _mm256_max_ps(m, _mm256_and_ps(absmask, _mm256_loadu_ps(p.add(i))));
                }
                let mut m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
                m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                let mx = _mm_cvtss_f32(_mm_max_ss(m4, _mm_shuffle_ps::<1>(m4, m4)));
                let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                *sx.add(t * g_n + g) = s;
                let inv = _mm256_set1_ps(1.0 / s);
                let cv = |i: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(i)), inv));
                for i in (0..GROUP).step_by(32) {
                    let b = _mm256_packs_epi16(
                        _mm256_packs_epi32(cv(i), cv(i + 8)),
                        _mm256_packs_epi32(cv(i + 16), cv(i + 24)),
                    );
                    _mm256_storeu_si256(
                        q.add(t * c + g * GROUP + i) as *mut __m256i,
                        _mm256_xor_si256(_mm256_permutevar8x32_epi32(b, fix), off),
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn out_rows<const R: usize>(a: &[__m256i; R], scale: *const f32, sx: *const f32, y: *mut f32, first: bool) {
    unsafe {
        let sxb = _mm256_broadcast_ss(&*sx);
        for r in 0..R {
            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(a[r]), _mm256_loadu_ps(scale.add(r * 8)));
            let yr = y.add(r * 8);
            _mm256_storeu_ps(
                yr,
                if first { _mm256_mul_ps(v, sxb) } else { _mm256_fmadd_ps(v, sxb, _mm256_loadu_ps(yr)) },
            );
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn tile_dot<const R: usize>(a: &Tile) {
    unsafe {
        let (mut x, mut sx, mut y) = (a.x, a.sx, a.y);
        for _ in 0..a.t {
            let mut acc = [_mm256_setzero_si256(); R];
            for (r, v) in acc.iter_mut().enumerate() {
                *v = _mm256_loadu_si256(a.init.add(r * 8) as *const __m256i);
            }
            for s in 0..32 {
                let xb = _mm256_set1_epi32((x.add(4 * s) as *const i32).read_unaligned());
                for (r, v) in acc.iter_mut().enumerate() {
                    *v = _mm256_dpbusd_avx_epi32(
                        *v,
                        xb,
                        _mm256_load_si256(a.w.add(r * 1024 + s * 32) as *const __m256i),
                    );
                }
            }
            out_rows(&acc, a.scale, sx, y, a.first);
            x = x.add(a.xstride);
            sx = sx.add(a.sxstride);
            y = y.add(a.ystride);
        }
    }
}

// Dense int8 weights overflow the 16-bit pair sums of maddubs against unsigned codes. Signed codes (q - 128,
// within +-127) times |w| stay under 32767, so each step widens to int32 and the +128 offset needs no init term.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn tile_base<const R: usize>(a: &Tile) {
    unsafe {
        let (mut x, mut sx, mut y) = (a.x, a.sx, a.y);
        let ones = _mm256_set1_epi16(1);
        let off = _mm256_set1_epi8(0x80u8 as i8);
        for _ in 0..a.t {
            let mut acc = [_mm256_setzero_si256(); R];
            for s in 0..32 {
                let xb = _mm256_set1_epi32((x.add(4 * s) as *const i32).read_unaligned());
                let xs = _mm256_xor_si256(xb, off);
                for (r, v) in acc.iter_mut().enumerate() {
                    let wv = _mm256_load_si256(a.w.add(r * 1024 + s * 32) as *const __m256i);
                    let pr = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xs, wv));
                    *v = _mm256_add_epi32(*v, _mm256_madd_epi16(pr, ones));
                }
            }
            out_rows(&acc, a.scale, sx, y, a.first);
            x = x.add(a.xstride);
            sx = sx.add(a.sxstride);
            y = y.add(a.ystride);
        }
    }
}

#[inline(always)]
pub unsafe fn prefetch(p: *const i8) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p) }
}

#[inline(always)]
pub unsafe fn butterflies(r: *mut f64, m: *mut f64, wr: *const f64, wi: *const f64, half: usize) {
    unsafe {
        for i in (0..half).step_by(4) {
            let b = half + i;
            let (xr, xi) = (_mm256_loadu_pd(r.add(b)), _mm256_loadu_pd(m.add(b)));
            let (cr, ci) = (_mm256_loadu_pd(wr.add(i)), _mm256_loadu_pd(wi.add(i)));
            let tr = _mm256_sub_pd(_mm256_mul_pd(xr, cr), _mm256_mul_pd(xi, ci));
            let ti = _mm256_add_pd(_mm256_mul_pd(xr, ci), _mm256_mul_pd(xi, cr));
            let (yr, yi) = (_mm256_loadu_pd(r.add(i)), _mm256_loadu_pd(m.add(i)));
            _mm256_storeu_pd(r.add(i), _mm256_add_pd(yr, tr));
            _mm256_storeu_pd(m.add(i), _mm256_add_pd(yi, ti));
            _mm256_storeu_pd(r.add(b), _mm256_sub_pd(yr, tr));
            _mm256_storeu_pd(m.add(b), _mm256_sub_pd(yi, ti));
        }
    }
}

/// R blocks of 8 output rows by `t` frames of one 128-column group; layouts as in `Int8W` and `QAct`.
pub struct Tile {
    pub w: *const i8,
    pub init: *const i32,
    pub scale: *const f32,
    pub x: *const u8,
    pub xstride: usize,
    pub sx: *const f32,
    pub sxstride: usize,
    pub y: *mut f32,
    pub ystride: usize,
    pub t: usize,
    pub first: bool,
}

/// R blocks of 8 output rows by `t` frames of one 128-column group of `Int4W`.
pub struct Tile4 {
    pub w: *const u8,
    pub init: *const i32,
    pub scale: *const f32,
    pub x: *const u8,
    pub xstride: usize,
    pub sx: *const f32,
    pub sxstride: usize,
    pub y: *mut f32,
    pub ystride: usize,
    pub t: usize,
    pub first: bool,
}

// Codes are 0..255 and weights -8..7, so maddubs pair sums stay far inside 16 bits without the dot instruction.
macro_rules! tile4 {
    ($name:ident, $feat:literal, $dp:expr) => {
        #[target_feature(enable = $feat)]
        pub unsafe fn $name<const R: usize>(a: &Tile4) {
            unsafe {
                let mask = _mm256_set1_epi8(0x0f);
                let eight = _mm256_set1_epi8(8);
                let (mut x, mut sx, mut y) = (a.x, a.sx, a.y);
                for _ in 0..a.t {
                    let sxb = _mm256_broadcast_ss(&*sx);
                    let mut f = [_mm256_setzero_ps(); R];
                    if !a.first {
                        for (r, v) in f.iter_mut().enumerate() {
                            *v = _mm256_loadu_ps(y.add(r * 8));
                        }
                    }
                    for s in 0..4 {
                        let mut acc = [_mm256_setzero_si256(); R];
                        for (r, v) in acc.iter_mut().enumerate() {
                            *v = _mm256_loadu_si256(a.init.add(r * 32 + s * 8) as *const __m256i);
                        }
                        for p in 0..4 {
                            let k = s * 32 + p * 8;
                            let x0 = _mm256_set1_epi32((x.add(k) as *const i32).read_unaligned());
                            let x1 = _mm256_set1_epi32((x.add(k + 4) as *const i32).read_unaligned());
                            for (r, v) in acc.iter_mut().enumerate() {
                                let b = _mm256_load_si256(a.w.add(r * 512 + s * 128 + p * 32) as *const __m256i);
                                let lo = _mm256_sub_epi8(_mm256_and_si256(b, mask), eight);
                                let hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16::<4>(b), mask), eight);
                                *v = $dp(*v, x0, lo);
                                *v = $dp(*v, x1, hi);
                            }
                        }
                        for r in 0..R {
                            let sc = _mm256_mul_ps(_mm256_loadu_ps(a.scale.add(r * 32 + s * 8)), sxb);
                            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[r]), sc, f[r]);
                        }
                    }
                    for (r, v) in f.iter().enumerate() {
                        _mm256_storeu_ps(y.add(r * 8), *v);
                    }
                    x = x.add(a.xstride);
                    sx = sx.add(a.sxstride);
                    y = y.add(a.ystride);
                }
            }
        }
    };
}

tile4!(tile4_dot, "avx2,fma,avxvnni", |acc, x, w| _mm256_dpbusd_avx_epi32(acc, x, w));
tile4!(tile4_base, "avx2,fma", |acc, x, w| _mm256_add_epi32(
    acc,
    _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1))
));
