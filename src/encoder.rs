//! FastConformer encoder: conv subsampler (8x), 24 macaron blocks with RoPE, QK-norm, SwiGLU and RMSNorm, then the
//! bridge to the decoder width.

use crate::dense::{self, Packed};
use crate::frontend::MELS;
use crate::lin::Lin;
use crate::pool::{P, Pool};
use crate::st::SafeTensors;
use std::cell::RefCell;
use std::io;

pub const LAYERS: usize = 24;
pub const H: usize = 768;
const HEADS: usize = 8;
const HD: usize = 96;
const FF: usize = 2304;
const KERNEL: usize = 9;
const SUB: usize = 256;
pub const DEC: usize = 1024;
const EPS: f32 = 2.441_406_2e-10;
const ATT_BLOCK: usize = 48;
/// The CTC word timestamp head reads the output of this many blocks. Its class JUNK wins every frame (the reference
/// only uses the head for forced alignment over a transcript's own tokens), so speech is read as blank versus the
/// best class other than JUNK.
const CTC_BLOCKS: usize = 9;
const CTC_CLASSES: usize = 14965;
/// Rows padded to the int8 kernel's blocks of 8.
const CTC_ROWS: usize = 14968;
const BLANK: usize = 14964;
const JUNK: usize = 8834;

struct Layer {
    ff1_in: Lin, // [gate; up]
    ff1_out: Lin,
    qkv: Lin,
    o: Lin,
    pw1: Lin,
    pw2: Lin,
    ff2_in: Lin,
    ff2_out: Lin,
    n_ff1: Vec<f32>,
    n_att: Vec<f32>,
    n_conv: Vec<f32>,
    n_ff2: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    dw: Vec<f32>, // [KERNEL][H], BatchNorm folded in
    dw_bias: Vec<f32>,
}

pub struct Encoder {
    layers: Vec<Layer>,
    conv0: Vec<f32>, // [9][SUB]
    conv0_bias: Vec<f32>,
    sub_dw: [Vec<f32>; 2],
    sub_dw_bias: [Vec<f32>; 2],
    sub_pw: [Lin; 2],
    sub_out: Lin,
    final_norm: Vec<f32>,
    bridge: Lin,
    ctc: Lin,
    ctc_f32: Vec<f32>, // [CTC_ROWS][H], for the exact logits of the shortlist
    ctc_bias: Vec<f32>,
}

fn cat(a: Vec<f32>, b: Vec<f32>) -> Vec<f32> {
    let mut a = a;
    a.extend(b);
    a
}

impl Encoder {
    pub fn load(st: &SafeTensors, int8: bool) -> io::Result<Encoder> {
        let f = |n: &str| st.f32(n);
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let p = format!("encoder.layers.{l}.");
            let g = |n: &str| f(&format!("{p}{n}"));
            let ff_in = |m: &str| -> io::Result<Lin> {
                Ok(Lin::new(
                    &cat(g(&format!("{m}.gate_proj.weight"))?, g(&format!("{m}.up_proj.weight"))?),
                    Some(&cat(g(&format!("{m}.gate_proj.bias"))?, g(&format!("{m}.up_proj.bias"))?)),
                    2 * FF,
                    H,
                    int8,
                ))
            };
            let lin = |m: &str, out: usize, inp: usize, bias: bool| -> io::Result<Lin> {
                let b = if bias { Some(g(&format!("{m}.bias"))?) } else { None };
                Ok(Lin::new(&g(&format!("{m}.weight"))?, b.as_deref(), out, inp, int8))
            };
            let qkv = cat(
                cat(g("self_attn.linear_q.weight")?, g("self_attn.linear_k.weight")?),
                g("self_attn.linear_v.weight")?,
            );
            let w = g("conv.depthwise_conv.weight")?;
            let b = g("conv.depthwise_conv.bias")?;
            let gamma = g("conv.batch_norm.weight")?;
            let beta = g("conv.batch_norm.bias")?;
            let mean = g("conv.batch_norm.running_mean")?;
            let var = g("conv.batch_norm.running_var")?;
            let mut dw = vec![0f32; KERNEL * H];
            let mut dw_bias = vec![0f32; H];
            for c in 0..H {
                let s = gamma[c] / (var[c] + 1e-5).sqrt();
                dw_bias[c] = (b[c] - mean[c]) * s + beta[c];
                for j in 0..KERNEL {
                    dw[j * H + c] = w[c * KERNEL + j] * s;
                }
            }
            layers.push(Layer {
                ff1_in: ff_in("feed_forward1")?,
                ff1_out: lin("feed_forward1.down_proj", H, FF, true)?,
                qkv: Lin::new(&qkv, None, 3 * H, H, int8),
                o: lin("self_attn.linear_out", H, H, true)?,
                pw1: lin("conv.pointwise_conv1", 2 * H, H, true)?,
                pw2: lin("conv.pointwise_conv2", H, H, true)?,
                ff2_in: ff_in("feed_forward2")?,
                ff2_out: lin("feed_forward2.down_proj", H, FF, true)?,
                n_ff1: g("norm_feed_forward1.weight")?,
                n_att: g("norm_self_att.weight")?,
                n_conv: g("norm_conv.weight")?,
                n_ff2: g("norm_feed_forward2.weight")?,
                q_norm: g("self_attn.q_norm.weight")?,
                k_norm: g("self_attn.k_norm.weight")?,
                dw,
                dw_bias,
            });
        }
        let taps = |n: &str| -> io::Result<Vec<f32>> {
            let w = f(n)?;
            let mut t = vec![0f32; 9 * SUB];
            for c in 0..SUB {
                for k in 0..9 {
                    t[k * SUB + c] = w[c * 9 + k];
                }
            }
            Ok(t)
        };
        let pe = "encoder.pre_encode.";
        let sub_out = {
            // The reference flattens [channel][mel]; activations here are [mel][channel].
            let w = f(&format!("{pe}out.weight"))?;
            let mut t = vec![0f32; w.len()];
            for o in 0..H {
                for c in 0..SUB {
                    for m in 0..16 {
                        t[o * 4096 + m * SUB + c] = w[o * 4096 + c * 16 + m];
                    }
                }
            }
            Lin::new(&t, Some(&f(&format!("{pe}out.bias"))?), H, 4096, int8)
        };
        let pw = |i: usize| -> io::Result<Lin> {
            Ok(Lin::new(&f(&format!("{pe}conv.{i}.weight"))?, Some(&f(&format!("{pe}conv.{i}.bias"))?), SUB, SUB, int8))
        };
        let (mut ctc_w, mut ctc_b) = (f("aux_ctc.heads.8.net.1.weight")?, f("aux_ctc.heads.8.net.1.bias")?);
        ctc_w.resize(CTC_ROWS * H, 0.0);
        ctc_b.resize(CTC_ROWS, 0.0);
        Ok(Encoder {
            layers,
            conv0: taps(&format!("{pe}conv.0.weight"))?,
            conv0_bias: f(&format!("{pe}conv.0.bias"))?,
            sub_dw: [taps(&format!("{pe}conv.2.weight"))?, taps(&format!("{pe}conv.5.weight"))?],
            sub_dw_bias: [f(&format!("{pe}conv.2.bias"))?, f(&format!("{pe}conv.5.bias"))?],
            sub_pw: [pw(3)?, pw(6)?],
            sub_out,
            final_norm: f("encoder.final_norm.weight")?,
            bridge: Lin::new(&f("transf_decoder._decoder.encoder_bridge.weight")?, None, DEC, H, int8),
            ctc: Lin::new(&ctc_w, Some(&ctc_b), CTC_ROWS, H, int8),
            ctc_f32: ctc_w,
            ctc_bias: ctc_b,
        })
    }

    /// mel [t0][128] (valid frames only) to [t3][H]. Maps are [time][freq][channel]; rows outside the valid range
    /// are zero, which is what the reference's length masks give.
    pub fn subsample(&self, pool: &Pool, mel: &[f32], t0: usize) -> (Vec<f32>, usize) {
        let c = SUB;
        let (t1, t2) = (t0.div_ceil(2), t0.div_ceil(4));
        let t3 = t2.div_ceil(2);
        // conv0 maps are 64 KB a row, so each block of dw1 rows computes the 2 * BLK + 1 conv0 rows it reads in a
        // thread local buffer instead of the whole map going through memory.
        const BLK: usize = 8;
        thread_local! {
            static ROWS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        let w1 = 64 * c;
        let mut d1 = vec![0f32; t2 * 32 * c];
        let pd1 = P::new(&mut d1);
        pool.for_each(t2.div_ceil(BLK), 1, |blk| {
            ROWS.with_borrow_mut(|m1| unsafe {
                m1.resize((2 * BLK + 1) * w1, 0.0);
                let a = blk * BLK;
                let n = BLK.min(t2 - a);
                let lo = 2 * a as isize - 1;
                for i in 0..2 * n + 1 {
                    let r = lo + i as isize;
                    let o = &mut m1[i * w1..(i + 1) * w1];
                    if r < 0 || r >= t1 as isize {
                        o.fill(0.0);
                    } else {
                        self.conv0_row(mel, t0, r as usize, o);
                    }
                }
                for i in 0..n {
                    let rows = [&m1[2 * i * w1..], &m1[(2 * i + 1) * w1..], &m1[(2 * i + 2) * w1..]];
                    self.dw_row(&rows, 64, 0, pd1.slice((a + i) * 32 * c, 32 * c));
                }
            });
        });
        let mut m2 = vec![0f32; t2 * 32 * c];
        self.sub_pw[0].apply(pool, d1.as_ptr(), t2 * 32, m2.as_mut_ptr());
        let pm2 = P::new(&mut m2);
        pool.for_each(t2, 1, |r| unsafe { dense::silu(pm2.at(r * 32 * c), 32 * c) });
        let mut d2 = vec![0f32; t3 * 16 * c];
        let pd2 = P::new(&mut d2);
        let w2 = 32 * c;
        let zero = vec![0f32; w2];
        pool.for_each(t3, 1, |r| unsafe {
            let row = |y: isize| if y < 0 || y >= t2 as isize { &zero[..] } else { &m2[y as usize * w2..] };
            let y = 2 * r as isize;
            self.dw_row(&[row(y - 1), row(y), row(y + 1)], 32, 1, pd2.slice(r * 16 * c, 16 * c));
        });
        let mut m3 = vec![0f32; t3 * 16 * c];
        self.sub_pw[1].apply(pool, d2.as_ptr(), t3 * 16, m3.as_mut_ptr());
        let pm3 = P::new(&mut m3);
        pool.for_each(t3, 1, |r| unsafe { dense::silu(pm3.at(r * 16 * c), 16 * c) });
        let mut out = vec![0f32; t3 * H];
        self.sub_out.apply(pool, m3.as_ptr(), t3, out.as_mut_ptr());
        (out, t3)
    }

    /// conv0 (1 to 256 channels, 3x3, stride 2) and SiLU for output row r: [64][SUB].
    fn conv0_row(&self, mel: &[f32], t0: usize, r: usize, o: &mut [f32]) {
        let c = SUB;
        for w in 0..64 {
            let o = &mut o[w * c..(w + 1) * c];
            o.copy_from_slice(&self.conv0_bias);
            for ky in 0..3 {
                let y = (2 * r + ky) as isize - 1;
                if y < 0 || y >= t0 as isize {
                    continue;
                }
                for kx in 0..3 {
                    let x = (2 * w + kx) as isize - 1;
                    if !(0..MELS as isize).contains(&x) {
                        continue;
                    }
                    let v = mel[y as usize * MELS + x as usize];
                    let tp = &self.conv0[(ky * 3 + kx) * c..(ky * 3 + kx + 1) * c];
                    for ch in 0..c {
                        o[ch] += v * tp[ch];
                    }
                }
            }
            unsafe { dense::silu(o.as_mut_ptr(), c) };
        }
    }

    /// One output row [win / 2][SUB] of a stride 2 depthwise 3x3 from its three input rows [win][SUB].
    fn dw_row(&self, rows: &[&[f32]; 3], win: usize, i: usize, o: &mut [f32]) {
        let c = SUB;
        for w in 0..win / 2 {
            let o = &mut o[w * c..(w + 1) * c];
            o.copy_from_slice(&self.sub_dw_bias[i]);
            for (ky, row) in rows.iter().enumerate() {
                for kx in 0..3 {
                    let x = (2 * w + kx) as isize - 1;
                    if x < 0 || x >= win as isize {
                        continue;
                    }
                    let s = &row[x as usize * c..][..c];
                    let tp = &self.sub_dw[i][(ky * 3 + kx) * c..][..c];
                    for ch in 0..c {
                        o[ch] += s[ch] * tp[ch];
                    }
                }
            }
        }
    }

    /// mel [t0][128] to the bridged encoder output [t][DEC].
    pub fn encode(&self, pool: &Pool, mel: &[f32], t0: usize) -> (Vec<f32>, usize) {
        let (mut x, t) = self.blocks(pool, mel, t0, LAYERS);
        let mut n = vec![0f32; t * H];
        let (xp, np) = (P::new(&mut x), P::new(&mut n));
        pool.for_each(t, 0, |i| unsafe { rms_norm(xp.at(i * H), &self.final_norm, np.at(i * H), H) });
        let mut out = vec![0f32; t * DEC];
        self.bridge.apply(pool, n.as_ptr(), t, out.as_mut_ptr());
        (out, t)
    }

    /// Per 80 ms frame, the CTC head's best non-blank logit minus its blank logit: above 0 is a word, below a gap.
    /// The int8 logits pick the SHORTLIST best classes, whose exact f32 logits decide: int8 alone flips frames near 0.
    pub fn speech(&self, pool: &Pool, mel: &[f32], t0: usize) -> Vec<f32> {
        const SHORTLIST: usize = 8;
        let (x, t) = self.blocks(pool, mel, t0, CTC_BLOCKS);
        let mut lg = vec![0f32; t * CTC_ROWS];
        self.ctc.apply(pool, x.as_ptr(), t, lg.as_mut_ptr());
        let exact = |i: usize, k: usize| {
            let (row, w) = (&x[i * H..(i + 1) * H], &self.ctc_f32[k * H..(k + 1) * H]);
            row.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + self.ctc_bias[k]
        };
        let mut out = vec![0f32; t];
        let op = P::new(&mut out);
        pool.for_each(t, 8, |i| {
            let mut top = [(f32::NEG_INFINITY, 0usize); SHORTLIST];
            for (k, &v) in lg[i * CTC_ROWS..i * CTC_ROWS + CTC_CLASSES].iter().enumerate() {
                if v > top[SHORTLIST - 1].0 && k != BLANK && k != JUNK {
                    top[SHORTLIST - 1] = (v, k);
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                }
            }
            let best = top.iter().map(|&(_, k)| exact(i, k)).fold(f32::NEG_INFINITY, f32::max);
            unsafe { *op.at(i) = best - exact(i, BLANK) };
        });
        out
    }

    /// The residual stream after the subsampler and the first `layers` blocks, [t][H].
    fn blocks(&self, pool: &Pool, mel: &[f32], t0: usize, layers: usize) -> (Vec<f32>, usize) {
        let (mut x, t) = crate::prof::time("subsample", || self.subsample(pool, mel, t0));
        let mut n = vec![0f32; t * H];
        let mut y = vec![0f32; t * H];
        let mut wide = vec![0f32; t * 2 * FF];
        let mut mid = vec![0f32; t * FF];
        let mut qkv = vec![0f32; t * 3 * H];
        let (xp, np, yp, wp, mp, qp) =
            (P::new(&mut x), P::new(&mut n), P::new(&mut y), P::new(&mut wide), P::new(&mut mid), P::new(&mut qkv));
        let half = HD / 2;
        let mut rope = vec![0f32; t * HD];
        for i in 0..t {
            for k in 0..half {
                let a = i as f32 * (1.0 / 10000f32.powf(2.0 * k as f32 / HD as f32));
                rope[i * HD + k] = a.cos();
                rope[i * HD + half + k] = a.sin();
            }
        }
        let norm = |w: &[f32], src: P<f32>, dst: P<f32>| {
            pool.for_each(t, 0, |i| unsafe { rms_norm(src.at(i * H), w, dst.at(i * H), H) });
        };
        let add = |scale: f32| {
            pool.for_each(t, 0, |i| unsafe { dense::residual(xp.at(i * H), yp.at(i * H), scale, H) });
        };
        let ffn = |l: &Layer, first: bool| {
            let (w_in, w_out, nw) =
                if first { (&l.ff1_in, &l.ff1_out, &l.n_ff1) } else { (&l.ff2_in, &l.ff2_out, &l.n_ff2) };
            norm(nw, xp, np);
            w_in.apply(pool, np.ptr(), t, wp.ptr());
            pool.for_each(t, 0, |i| unsafe {
                let g = wp.at(i * 2 * FF);
                dense::silu(g, FF);
                let m = mp.slice(i * FF, FF);
                for k in 0..FF {
                    m[k] = *g.add(k) * *g.add(FF + k);
                }
            });
            w_out.apply(pool, mp.ptr(), t, yp.ptr());
            add(0.5);
        };
        for l in &self.layers[..layers] {
            ffn(l, true);

            norm(&l.n_att, xp, np);
            l.qkv.apply(pool, np.ptr(), t, qp.ptr());
            pool.for_each(t * 2 * HEADS, 0, |j| unsafe {
                let (i, hh) = (j / (2 * HEADS), j % (2 * HEADS));
                let v = qp.at(i * 3 * H + hh * HD);
                rms_norm(v, if hh < HEADS { &l.q_norm } else { &l.k_norm }, v, HD);
                let (c, s) = (&rope[i * HD..i * HD + half], &rope[i * HD + half..(i + 1) * HD]);
                for k in 0..half {
                    let (a, b) = (*v.add(k), *v.add(half + k));
                    *v.add(k) = a * c[k] - b * s[k];
                    *v.add(half + k) = b * c[k] + a * s[k];
                }
            });
            crate::prof::time("attention", || attention(pool, qp.ptr(), t, np.ptr()));
            l.o.apply(pool, np.ptr(), t, yp.ptr());
            add(1.0);

            norm(&l.n_conv, xp, np);
            l.pw1.apply(pool, np.ptr(), t, wp.ptr());
            pool.for_each(t, 0, |i| unsafe { dense::glu(wp.at(i * 2 * H), wp.at(i * 2 * H + H), mp.at(i * H), H) });
            pool.for_each(t, 0, |i| unsafe {
                let o = np.slice(i * H, H);
                o.copy_from_slice(&l.dw_bias);
                for j in 0..KERNEL {
                    let s = i as isize + j as isize - 4;
                    if s < 0 || s >= t as isize {
                        continue;
                    }
                    let src = std::slice::from_raw_parts(mp.at(s as usize * H), H);
                    let w = &l.dw[j * H..(j + 1) * H];
                    for c in 0..H {
                        o[c] += src[c] * w[c];
                    }
                }
                dense::silu(o.as_mut_ptr(), H);
            });
            l.pw2.apply(pool, np.ptr(), t, yp.ptr());
            add(1.0);

            ffn(l, false);
        }
        (x, t)
    }
}

pub unsafe fn rms_norm(x: *const f32, w: &[f32], y: *mut f32, n: usize) {
    unsafe {
        let x = std::slice::from_raw_parts(x, n);
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / n as f32 + EPS).sqrt();
        for i in 0..n {
            *y.add(i) = x[i] * inv * w[i];
        }
    }
}

/// Full bidirectional attention over qkv [t][q | k | v], into out [t][H].
fn attention(pool: &Pool, qkv: *mut f32, t: usize, out: *mut f32) {
    thread_local! {
        static SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }
    let mut packs: Vec<(Packed, Packed)> = (0..HEADS).map(|_| Default::default()).collect();
    let (pk, qkv, out) = (P::new(&mut packs), P(qkv), P(out));
    let s3 = 3 * H;
    pool.for_each(HEADS, 1, |h| unsafe {
        let (k, v) = &mut *pk.at(h);
        k.pack(HD, t, qkv.at(H + h * HD), 1, s3, None);
        v.pack(t, HD, qkv.at(2 * H + h * HD), s3, 1, None);
    });
    let tp = (t + 15) & !15;
    let blocks = t.div_ceil(ATT_BLOCK);
    let scale = 1.0 / (HD as f32).sqrt();
    let packs = &packs;
    pool.for_each(HEADS * blocks, 1, |j| {
        SCORES.with_borrow_mut(|s| unsafe {
            s.resize(ATT_BLOCK * tp, 0.0);
            let (h, i0) = (j / blocks, j % blocks * ATT_BLOCK);
            let m = ATT_BLOCK.min(t - i0);
            let (k, v) = &packs[h];
            dense::gemm(k, qkv.at(i0 * s3 + h * HD), s3, m, s.as_mut_ptr(), tp, 0, k.panels());
            for i in 0..m {
                let r = &mut s[i * tp..(i + 1) * tp];
                for x in r[..t].iter_mut() {
                    *x *= scale;
                }
                for x in r[t..].iter_mut() {
                    *x = f32::NEG_INFINITY;
                }
                dense::softmax(r.as_mut_ptr(), tp);
            }
            dense::gemm(v, s.as_ptr(), tp, m, out.at(i0 * H + h * HD), H, 0, v.panels());
        });
    });
}
