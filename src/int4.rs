//! 4-bit decoder linears, for single-row and small-batch products bound by weight bytes. Weights are symmetric
//! int4 per output row and 32-column subgroup (stored +8, two per byte); activations are the int8 codes of `QAct`.

use crate::int8::{GROUP, QAct};
use crate::kernels::{Tile4, tile4_base, tile4_dot};
use crate::pool::{P, Pool};
use crate::simd::Buf;

const ROWS: usize = 8;
const SUB: usize = 32;

/// For block o = g * (out / 8) + row block, subgroup s: w at (o * 4 + s) * 128 bytes holds 4 pairs of steps; byte
/// j of pair p has step 2p in its low nibble and step 2p + 1 in its high nibble, each step being [8 rows][4 cols].
/// init and scale at (o * 4 + s) * 8 + row: -128 * sum of the subgroup's codes, and its scale.
pub struct Int4W {
    pub out: usize,
    pub inp: usize,
    pub g: usize,
    pub w: Buf<u8>,
    pub init: Buf<i32>,
    pub scale: Buf<f32>,
}

impl Int4W {
    /// weight [out][in]
    pub fn quantize(weight: &[f32], out: usize, inp: usize) -> Int4W {
        let g = inp / GROUP;
        let n = out * inp / SUB;
        let mut p = Int4W { out, inp, g, w: Buf::new(out * inp / 2), init: Buf::new(n), scale: Buf::new(n) };
        let rbn = out / ROWS;
        for i in 0..out {
            let row = &weight[i * inp..(i + 1) * inp];
            for k0 in (0..inp).step_by(SUB) {
                let sg = &row[k0..k0 + SUB];
                let mx = sg.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = if mx > 0.0 { mx / 7.0 } else { 1.0 };
                let (gi, s) = (k0 / GROUP, k0 % GROUP / SUB);
                let o = (gi * rbn + i / ROWS) * 4 + s;
                let mut sum = 0i32;
                for (c, &v) in sg.iter().enumerate() {
                    let q = (v / scale).round_ties_even().clamp(-8.0, 7.0) as i32;
                    sum += q;
                    let step = c / 4;
                    let at = o * 128 + step / 2 * 32 + (i % ROWS) * 4 + c % 4;
                    p.w[at] |= ((q + 8) as u8) << (4 * (step % 2));
                }
                p.init[o * 8 + i % ROWS] = -128 * sum;
                p.scale[o * 8 + i % ROWS] = scale;
            }
        }
        p
    }
}

/// y [T][out] = dequantized a * w, work items are tiles of 4 (or 1) row blocks over all frames.
pub fn gemm(pool: &Pool, w: &Int4W, a: &QAct, y: *mut f32, dot: bool) {
    let rbn = w.out / ROWS;
    let (n4, n1) = (rbn / 4, rbn % 4);
    let y = P(y);
    pool.for_each(n4 + n1, 1, |tile| {
        let (r, rb) = if tile < n4 { (4, tile * 4) } else { (1, n4 * 4 + tile - n4) };
        for g in 0..w.g {
            let o = g * rbn + rb;
            let args = Tile4 {
                w: unsafe { w.w.as_ptr().add(o * 512) },
                init: unsafe { w.init.as_ptr().add(o * 32) },
                scale: unsafe { w.scale.as_ptr().add(o * 32) },
                x: unsafe { a.q.as_ptr().add(g * GROUP) },
                xstride: a.c,
                sx: unsafe { a.sx.as_ptr().add(g) },
                sxstride: w.g,
                y: y.at(rb * ROWS),
                ystride: w.out,
                t: a.t,
                first: g == 0,
            };
            unsafe {
                match (dot, r) {
                    (true, 4) => tile4_dot::<4>(&args),
                    (true, _) => tile4_dot::<1>(&args),
                    (false, 4) => tile4_base::<4>(&args),
                    (false, _) => tile4_base::<1>(&args),
                }
            }
        }
    });
}
