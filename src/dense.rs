//! Float GEMM on packed panels, f16 GEMV for the decoder, and the row ops of the encoder.

use crate::pool::{P, Pool};
use crate::simd::*;

/// Right operand of c = a * B, B [K][N], stored as ceil(N / 16) panels of [K][16] (zero padded) so the kernel
/// streams one panel while 6 rows x 16 columns of c sit in registers. A linear layer is B = weight^T plus bias.
#[derive(Default)]
pub struct Packed {
    pub k: usize,
    pub n: usize,
    pub p: Buf<f32>,
    pub bias: Option<Buf<f32>>,
}

impl Packed {
    pub fn panels(&self) -> usize {
        self.n.div_ceil(16)
    }
    fn resize(&mut self, k: usize, n: usize) {
        self.k = k;
        self.n = n;
        let need = n.div_ceil(16) * k * 16;
        if need > self.p.len() {
            self.p = Buf::new(need);
        }
    }
    /// B[k][n] = src[k * sk + n * sn]. A linear weight [N][K] is (sk 1, sn K); a matrix [K][N] is (sk N, sn 1).
    pub unsafe fn pack(&mut self, k: usize, n: usize, src: *const f32, sk: usize, sn: usize, bias: Option<&[f32]>) {
        self.resize(k, n);
        let mut o = 0;
        for n0 in (0..n).step_by(16) {
            for kk in 0..k {
                for j in 0..16 {
                    self.p[o + j] = if n0 + j < n { unsafe { *src.add(kk * sk + (n0 + j) * sn) } } else { 0.0 };
                }
                o += 16;
            }
        }
        if let Some(b) = bias {
            let mut buf = Buf::new(self.panels() * 16);
            buf[..n].copy_from_slice(&b[..n]);
            self.bias = Some(buf);
        }
    }
    pub fn linear(w: &[f32], bias: &[f32]) -> Packed {
        let mut p = Packed::default();
        let k = w.len() / bias.len();
        unsafe { p.pack(k, bias.len(), w.as_ptr(), 1, k, Some(bias)) };
        p
    }
}

/// R rows of a against one panel. U independent accumulator sets over k keep a single row from being bound by the
/// FMA latency chain.
#[inline(always)]
unsafe fn kernel<const R: usize, const U: usize>(
    p: *const f32,
    k: usize,
    a: *const f32,
    astride: usize,
    bias: *const f32,
    out: *mut f32,
) {
    unsafe {
        let mut acc = [[[zero(); 2]; R]; U];
        if !bias.is_null() {
            for r in 0..R {
                acc[0][r] = [ld(bias), ld(bias.add(8))];
            }
        }
        let mut kk = 0;
        while kk + U <= k {
            for u in 0..U {
                let w0 = ld(p.add((kk + u) * 16));
                let w1 = ld(p.add((kk + u) * 16 + 8));
                for r in 0..R {
                    let x = set(*a.add(r * astride + kk + u));
                    acc[u][r][0] = fma(x, w0, acc[u][r][0]);
                    acc[u][r][1] = fma(x, w1, acc[u][r][1]);
                }
            }
            kk += U;
        }
        while kk < k {
            let w0 = ld(p.add(kk * 16));
            let w1 = ld(p.add(kk * 16 + 8));
            for r in 0..R {
                let x = set(*a.add(r * astride + kk));
                acc[0][r][0] = fma(x, w0, acc[0][r][0]);
                acc[0][r][1] = fma(x, w1, acc[0][r][1]);
            }
            kk += 1;
        }
        for r in 0..R {
            for h in 0..2 {
                let mut s = acc[0][r][h];
                for u in acc.iter().skip(1) {
                    s = add(s, u[r][h]);
                }
                st(out.add(r * 16 + h * 8), s);
            }
        }
    }
}

/// Single thread: c[m][16 * p0 .. 16 * p1) for m < rows, clipped to N columns.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
pub unsafe fn gemm(
    b: &Packed,
    a: *const f32,
    astride: usize,
    rows: usize,
    c: *mut f32,
    cstride: usize,
    p0: usize,
    p1: usize,
) {
    unsafe {
        let mut out = [0f32; 96];
        let o = out.as_mut_ptr();
        const BLOCK: usize = 48;
        let bias_base = b.bias.as_ref().map_or(std::ptr::null(), |x| x.as_ptr());
        for mb in (0..rows).step_by(BLOCK) {
            for p in p0..p1 {
                let w = b.p.as_ptr().add(p * b.k * 16);
                let bias = if bias_base.is_null() { bias_base } else { bias_base.add(p * 16) };
                let n = 16.min(b.n - p * 16);
                let me = rows.min(mb + BLOCK);
                let mut m = mb;
                while m + 6 <= me {
                    kernel::<6, 1>(w, b.k, a.add(m * astride), astride, bias, o);
                    for r in 0..6 {
                        std::ptr::copy_nonoverlapping(o.add(r * 16), c.add((m + r) * cstride + p * 16), n);
                    }
                    m += 6;
                }
                while m < me {
                    kernel::<1, 4>(w, b.k, a.add(m * astride), astride, bias, o);
                    std::ptr::copy_nonoverlapping(o, c.add(m * cstride + p * 16), n);
                    m += 1;
                }
            }
        }
    }
}

/// c [M][N] = a [M][K] * B + bias, threaded over rows, or over panels when M is small.
pub fn linear(pool: &Pool, b: &Packed, a: *const f32, rows: usize, c: *mut f32) {
    let (np, n) = (b.panels(), pool.n);
    let (a, c) = (P(a as *mut f32), P(c));
    if rows >= 6 * n {
        let cut = |i: usize| if i == n { rows } else { rows * i / n / 6 * 6 };
        pool.run(|i| unsafe {
            let m0 = cut(i);
            gemm(b, a.at(m0 * b.k), b.k, cut(i + 1) - m0, c.at(m0 * b.n), b.n, 0, np);
        });
    } else {
        pool.run(|i| unsafe { gemm(b, a.ptr(), b.k, rows, c.ptr(), b.n, np * i / n, np * (i + 1) / n) });
    }
}

#[inline(always)]
pub unsafe fn exp8(x: F8) -> F8 {
    unsafe {
        let x = min(max(x, set(-87.33654)), set(88.0));
        let n = round(mul(x, set(1.442_695_040_888_963_4)));
        let mut r = fnma(n, set(0.693359375), x);
        r = fnma(n, set(-2.12194440e-4), r);
        let mut p = set(1.9875691500e-4);
        p = fma(p, r, set(1.3981999507e-3));
        p = fma(p, r, set(8.3334519073e-3));
        p = fma(p, r, set(4.1665795894e-2));
        p = fma(p, r, set(1.6666665459e-1));
        p = fma(p, r, set(5.0000001201e-1));
        p = add(fma(p, mul(r, r), r), set(1.0));
        mul(p, pow2(n))
    }
}

#[inline(always)]
pub unsafe fn sigmoid8(x: F8) -> F8 {
    unsafe { div(set(1.0), add(set(1.0), exp8(neg(x)))) }
}

/// First index of the largest value.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
pub unsafe fn argmax(x: &[f32]) -> usize {
    let mut peak = f32::NEG_INFINITY;
    for &v in x {
        peak = peak.max(v);
    }
    x.iter().position(|&v| v == peak).unwrap_or(0)
}

// n is a multiple of 8 in all of these.
/// x += scale * y, a product then a sum.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
pub unsafe fn residual(x: *mut f32, y: *const f32, scale: f32, n: usize) {
    unsafe {
        for i in (0..n).step_by(8) {
            st(x.add(i), add(ld(x.add(i)), mul(set(scale), ld(y.add(i)))));
        }
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
pub unsafe fn silu(x: *mut f32, n: usize) {
    unsafe {
        for i in (0..n).step_by(8) {
            let v = ld(x.add(i));
            st(x.add(i), mul(v, sigmoid8(v)));
        }
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
pub unsafe fn glu(value: *const f32, gate: *const f32, y: *mut f32, n: usize) {
    unsafe {
        for i in (0..n).step_by(8) {
            st(y.add(i), mul(ld(value.add(i)), sigmoid8(ld(gate.add(i)))));
        }
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
pub unsafe fn softmax(x: *mut f32, n: usize) {
    unsafe {
        let mut m = ld(x);
        for i in (8..n).step_by(8) {
            m = max(m, ld(x.add(i)));
        }
        let peak = set(peak8(m));
        let mut sum = zero();
        for i in (0..n).step_by(8) {
            let e = exp8(sub(ld(x.add(i)), peak));
            sum = add(sum, e);
            st(x.add(i), e);
        }
        let inv = set(1.0 / sum8(sum));
        for i in (0..n).step_by(8) {
            st(x.add(i), mul(ld(x.add(i)), inv));
        }
    }
}
