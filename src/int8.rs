//! Int8 linear layers. Weights are quantized per output row and 128-column group; activations per frame and
//! 128-column group, with a +128 offset so one `vpdpbusd` multiplies unsigned codes by signed weights.

use crate::kernels::{Tile, prefetch, quantize_rows, tile_base, tile_dot};
use crate::pool::{P, Pool};
use crate::simd::Buf;

pub const GROUP: usize = 128;
const ROWS: usize = 8;
const CHUNK: usize = 48;

/// Rows go in blocks of 8 so one 32-byte vector holds 4 consecutive input columns for each of 8 output rows.
/// w: [G][out/8][32][8][4]. init: [G][out/8][8] = -128 * sum of the group's weights, cancelling the +128 on the
/// activations. scale: [G][out/8][8].
#[derive(Default)]
pub struct Int8W {
    pub out: usize,
    pub inp: usize,
    pub g: usize,
    pub w: Buf<i8>,
    pub init: Buf<i32>,
    pub scale: Buf<f32>,
}

impl Int8W {
    pub fn alloc(out: usize, inp: usize) -> Int8W {
        let g = inp / GROUP;
        Int8W { out, inp, g, w: Buf::new(out * inp), init: Buf::new(g * out), scale: Buf::new(g * out) }
    }

    /// weight [out][in].
    pub fn quantize(weight: &[f32], out: usize, inp: usize) -> Int8W {
        // Baseline x86-64 has no vector rounding: without AVX2 enabled here each weight is a libm call, 3x the load.
        unsafe { Self::quantize_avx2(weight, out, inp) }
    }

    #[target_feature(enable = "avx2,fma")]
    fn quantize_avx2(weight: &[f32], out: usize, inp: usize) -> Int8W {
        let mut p = Int8W::alloc(out, inp);
        let rb = out / ROWS;
        let mut w = vec![0f32; inp];
        let mut values = vec![0i8; inp];
        for i in 0..out {
            w.copy_from_slice(&weight[i * inp..(i + 1) * inp]);
            for g in 0..p.g {
                let grp = &w[g * GROUP..(g + 1) * GROUP];
                let mx = grp.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                for k in 0..GROUP {
                    values[g * GROUP + k] = (grp[k] / scale).round_ties_even() as i8;
                }
                let o = g * rb + i / ROWS;
                let mut sum = 0i32;
                for s in 0..32 {
                    let c = &values[g * GROUP + s * 4..g * GROUP + s * 4 + 4];
                    let at = o * 1024 + s * 32 + (i % ROWS) * 4;
                    for (d, &v) in p.w[at..at + 4].iter_mut().zip(c) {
                        *d = v;
                    }
                    sum += c.iter().map(|&v| v as i32).sum::<i32>();
                }
                p.init[o * 8 + i % ROWS] = -128 * sum;
                p.scale[o * 8 + i % ROWS] = scale;
            }
        }
        p
    }
}

/// Activations quantized per (frame, 128-column group): q = round(x / sx) + 128.
#[derive(Default)]
pub struct QAct {
    pub t: usize,
    pub c: usize,
    pub q: Buf<u8>,
    pub sx: Buf<f32>,
}

impl QAct {
    pub fn reserve(&mut self, t: usize, c: usize) {
        self.t = t;
        self.c = c;
        if t * c > self.q.len() {
            self.q = Buf::new(t * c);
            self.sx = Buf::new(t * c / GROUP);
        }
    }
}

pub fn quantize(pool: &Pool, x: *const f32, a: &mut QAct) {
    let (q, sx, c, t) = (P(a.q.as_mut_ptr()), P(a.sx.as_mut_ptr()), a.c, a.t);
    let x = P(x as *mut f32);
    pool.for_each(t.div_ceil(16), 1, |i| unsafe {
        quantize_rows(x.ptr(), c, q.ptr(), sx.ptr(), i * 16, t.min(i * 16 + 16))
    });
}

/// Rows [rb, rb + R) of 8-row blocks, frames [t0, t1). R is 12, 4 or 1.
unsafe fn gemm_tile(w: &Int8W, a: &QAct, y: *mut f32, rb: usize, r: usize, t0: usize, t1: usize, dot: bool) {
    unsafe {
        let rbn = w.out / ROWS;
        for g in 0..w.g {
            let o = g * rbn + rb;
            if g + 1 < w.g {
                let next = w.w.as_ptr().add((o + rbn) * 1024);
                for i in (0..r * 1024).step_by(64) {
                    prefetch(next.add(i));
                }
            }
            let args = Tile {
                w: w.w.as_ptr().add(o * 1024),
                init: w.init.as_ptr().add(o * 8),
                scale: w.scale.as_ptr().add(o * 8),
                x: a.q.as_ptr().add(t0 * a.c + g * GROUP),
                xstride: a.c,
                sx: a.sx.as_ptr().add(t0 * w.g + g),
                sxstride: w.g,
                y: y.add(t0 * w.out + rb * ROWS),
                ystride: w.out,
                t: t1 - t0,
                first: g == 0,
            };
            match (dot, r) {
                (true, 12) => tile_dot::<12>(&args),
                (true, 4) => tile_dot::<4>(&args),
                (true, _) => tile_dot::<1>(&args),
                (false, 12) => tile_base::<12>(&args),
                (false, 4) => tile_base::<4>(&args),
                (false, _) => tile_base::<1>(&args),
            }
        }
    }
}

/// y [T][out] = dequantized a * w. Work items are (row tile, frame chunk), tile-major, so the cores sharing a tile
/// pull its weights from L3 once.
pub fn gemm(pool: &Pool, w: &Int8W, a: &QAct, y: *mut f32, dot: bool) {
    let rbn = w.out / ROWS;
    // A few rows stream each weight once; small tiles spread them over every core.
    let (n12, n4, n1) = if a.t <= 16 { (0, rbn / 4, rbn % 4) } else { (rbn / 12, rbn % 12 / 4, rbn % 4) };
    let chunks = a.t.div_ceil(CHUNK);
    let y = P(y);
    pool.for_each((n12 + n4 + n1) * chunks, 1, |j| {
        let tile = j / chunks;
        let t0 = j % chunks * CHUNK;
        let t1 = a.t.min(t0 + CHUNK);
        let (r, rb) = if tile < n12 {
            (12, tile * 12)
        } else if tile < n12 + n4 {
            (4, n12 * 12 + (tile - n12) * 4)
        } else {
            (1, n12 * 12 + n4 * 4 + tile - n12 - n4)
        };
        unsafe { gemm_tile(w, a, y.ptr(), rb, r, t0, t1, dot) };
    });
}
