//! Transformer decoder: 4 pre-RMSNorm layers of causal GQA self-attention with RoPE and QK-norm, cross-attention to
//! the bridged encoder output, SwiGLU; logits tied to the token embedding. Greedy, one token per step.

use crate::dense;
use crate::encoder::rms_norm;
use crate::lin::Lin;
use crate::pool::{P, Pool};
use crate::st::SafeTensors;
use std::io;

const LAYERS: usize = 4;
const D: usize = 1024;
const HEADS: usize = 8;
const KV_HEADS: usize = 4;
const HD: usize = 128;
const KV: usize = KV_HEADS * HD;
const FF: usize = 3072;
pub const VOCAB: usize = 16384;
pub const EOS: u32 = 3;
pub const MAX_LEN: usize = 512;
/// Tokens per chunk are capped at this plus one per 80 ms frame (12.5 a second; dense speech runs near 4), so noise
/// cannot keep the decoder looping.
const MAX_TOKENS_BASE: usize = 16;

struct Layer {
    qkv: Lin, // [q 1024; k 512; v 512]
    o: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    cq: Lin,
    ck: Lin,
    cv: Lin,
    co: Lin,
    cq_norm: Vec<f32>,
    ck_norm: Vec<f32>,
    ff_in: Lin, // [gate; up]
    ff_out: Lin,
    n_self: Vec<f32>,
    n_cross: Vec<f32>,
    n_ff: Vec<f32>,
}

pub struct Decoder {
    layers: Vec<Layer>,
    embed: Vec<f32>,
    logits: Lin,
    final_norm: Vec<f32>,
    inv_freq: Vec<f32>,
}

/// Per utterance: the self-attention cache and the cross-attention keys and values.
pub struct State {
    pos: usize,
    k: Vec<Vec<f32>>, // [layer][pos][KV]
    v: Vec<Vec<f32>>,
    ck: Vec<Vec<u16>>, // [layer][t][D] as f16: read whole every step, so half the bytes is half the time
    cv: Vec<Vec<u16>>,
    t: usize,
}

impl Decoder {
    /// q4: 0 keeps int8, 1 puts the layer linears in int4, 2 the logits too. The cross-attention keys and values are
    /// projected once per chunk, so they stay int8.
    pub fn load(st: &SafeTensors, int8: bool, q4: u8) -> io::Result<Decoder> {
        let mk = |w: &[f32], out: usize, inp: usize, four: bool| {
            if four && int8 { Lin::int4(w, out, inp) } else { Lin::new(w, None, out, inp, int8) }
        };
        let l4 = q4 >= 1;
        let f = |n: &str| st.f32(n);
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let p = format!("transf_decoder._decoder.layers.{l}.");
            let g = |n: &str| f(&format!("{p}{n}"));
            let lin = |n: &str, out: usize, inp: usize| -> io::Result<Lin> {
                Ok(mk(&g(&format!("{n}.weight"))?, out, inp, l4 && !n.ends_with("k_proj") && !n.ends_with("v_proj")))
            };
            let mut qkv = g("self_attention.q_proj.weight")?;
            qkv.extend(g("self_attention.k_proj.weight")?);
            qkv.extend(g("self_attention.v_proj.weight")?);
            let mut ff = g("ffn.gate_proj.weight")?;
            ff.extend(g("ffn.up_proj.weight")?);
            layers.push(Layer {
                qkv: mk(&qkv, D + 2 * KV, D, l4),
                o: lin("self_attention.o_proj", D, D)?,
                q_norm: g("self_attention.q_norm.weight")?,
                k_norm: g("self_attention.k_norm.weight")?,
                cq: lin("cross_attention.q_proj", D, D)?,
                ck: lin("cross_attention.k_proj", D, D)?,
                cv: lin("cross_attention.v_proj", D, D)?,
                co: lin("cross_attention.o_proj", D, D)?,
                cq_norm: g("cross_attention.q_norm.weight")?,
                ck_norm: g("cross_attention.k_norm.weight")?,
                ff_in: mk(&ff, 2 * FF, D, l4),
                ff_out: lin("ffn.down_proj", D, FF)?,
                n_self: g("self_norm.weight")?,
                n_cross: g("cross_norm.weight")?,
                n_ff: g("ffn_norm.weight")?,
            });
        }
        let embed = f("transf_decoder._decoder.embedding.token_embedding.weight")?;
        Ok(Decoder {
            layers,
            logits: mk(&embed, VOCAB, D, q4 >= 2),
            embed,
            final_norm: f("transf_decoder._decoder.final_norm.weight")?,
            inv_freq: (0..HD / 2).map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / HD as f32)).collect(),
        })
    }

    /// enc: bridged encoder output [t][D].
    pub fn start(&self, pool: &Pool, enc: &[f32], t: usize) -> State {
        let mut s = State { pos: 0, k: vec![], v: vec![], ck: vec![], cv: vec![], t };
        for l in &self.layers {
            let mut k = vec![0f32; t * D];
            let mut v = vec![0f32; t * D];
            l.ck.apply(pool, enc.as_ptr(), t, k.as_mut_ptr());
            l.cv.apply(pool, enc.as_ptr(), t, v.as_mut_ptr());
            let kp = P::new(&mut k);
            pool.for_each(t * HEADS, 0, |j| unsafe { rms_norm(kp.at(j * HD), &l.ck_norm, kp.at(j * HD), HD) });
            s.ck.push(to_f16(&k));
            s.cv.push(to_f16(&v));
            s.k.push(Vec::with_capacity(MAX_LEN * KV));
            s.v.push(Vec::with_capacity(MAX_LEN * KV));
        }
        s
    }

    fn rope(&self, x: &mut [f32], pos: usize) {
        let half = HD / 2;
        for k in 0..half {
            let (s, c) = (pos as f32 * self.inv_freq[k]).sin_cos();
            let (a, b) = (x[k], x[half + k]);
            x[k] = a * c - b * s;
            x[half + k] = b * c + a * s;
        }
    }

    /// Feeds one token to each sequence, returning their logits for the next [B][VOCAB]. Batched sequences share
    /// each weight read.
    pub fn step(&self, pool: &Pool, ss: &mut [&mut State], tokens: &[u32]) -> Vec<f32> {
        let bn = tokens.len();
        let mut x: Vec<f32> =
            tokens.iter().flat_map(|&t| self.embed[t as usize * D..(t as usize + 1) * D].iter().copied()).collect();
        let mut n = vec![0f32; bn * D];
        let mut y = vec![0f32; bn * D];
        let mut a = vec![0f32; bn * D];
        let mut qkv = vec![0f32; bn * (D + 2 * KV)];
        let mut wide = vec![0f32; bn * 2 * FF];
        let mut m = vec![0f32; bn * FF];
        let norm = |x: &[f32], w: &[f32], n: &mut [f32]| {
            for b in 0..bn {
                unsafe { rms_norm(x[b * D..].as_ptr(), w, n[b * D..].as_mut_ptr(), D) };
            }
        };
        for (li, l) in self.layers.iter().enumerate() {
            norm(&x, &l.n_self, &mut n);
            l.qkv.apply(pool, n.as_ptr(), bn, qkv.as_mut_ptr());
            for (b, s) in ss.iter_mut().enumerate() {
                let r = &mut qkv[b * (D + 2 * KV)..(b + 1) * (D + 2 * KV)];
                for h in 0..HEADS + KV_HEADS {
                    let v = &mut r[h * HD..(h + 1) * HD];
                    unsafe { rms_norm(v.as_ptr(), if h < HEADS { &l.q_norm } else { &l.k_norm }, v.as_mut_ptr(), HD) };
                    self.rope(v, s.pos);
                }
                s.k[li].extend_from_slice(&r[D..D + KV]);
                s.v[li].extend_from_slice(&r[D + KV..]);
            }
            crate::prof::time("self", || {
                let (o, ss) = (P::new(&mut a), &*ss);
                let qkv = &qkv;
                pool.for_each(bn * HEADS, 1, |j| unsafe {
                    let (b, h) = (j / HEADS, j % HEADS);
                    let s = &ss[b];
                    let q = &qkv[b * (D + 2 * KV) + h * HD..][..HD];
                    let off = h / (HEADS / KV_HEADS) * HD;
                    self_head(q, &s.k[li], &s.v[li], s.pos + 1, off, o.slice(j * HD, HD));
                });
            });
            l.o.apply(pool, a.as_ptr(), bn, y.as_mut_ptr());
            add(&mut x, &y);

            norm(&x, &l.n_cross, &mut n);
            l.cq.apply(pool, n.as_ptr(), bn, y.as_mut_ptr());
            for h in 0..bn * HEADS {
                let v = &mut y[h * HD..(h + 1) * HD];
                unsafe { rms_norm(v.as_ptr(), &l.cq_norm, v.as_mut_ptr(), HD) };
            }
            crate::prof::time("cross", || cross_attend(pool, &y, ss, li, &mut a));
            l.co.apply(pool, a.as_ptr(), bn, y.as_mut_ptr());
            add(&mut x, &y);

            norm(&x, &l.n_ff, &mut n);
            l.ff_in.apply(pool, n.as_ptr(), bn, wide.as_mut_ptr());
            for b in 0..bn {
                let w = &mut wide[b * 2 * FF..(b + 1) * 2 * FF];
                unsafe { dense::silu(w.as_mut_ptr(), FF) };
                for k in 0..FF {
                    m[b * FF + k] = w[k] * w[FF + k];
                }
            }
            l.ff_out.apply(pool, m.as_ptr(), bn, y.as_mut_ptr());
            add(&mut x, &y);
        }
        norm(&x, &self.final_norm, &mut n);
        let mut logits = vec![0f32; bn * VOCAB];
        self.logits.apply(pool, n.as_ptr(), bn, logits.as_mut_ptr());
        for s in ss.iter_mut() {
            s.pos += 1;
        }
        logits
    }

    /// Greedy decoding of several encoded chunks together, one row each while it is unfinished.
    pub fn greedy(&self, pool: &Pool, encs: &[(Vec<f32>, usize)], prompt: &[u32]) -> Vec<Vec<u32>> {
        let mut states: Vec<State> = encs.iter().map(|(e, t)| self.start(pool, e, *t)).collect();
        let mut outs: Vec<Vec<u32>> = vec![Vec::new(); encs.len()];
        let mut live: Vec<usize> = (0..encs.len()).collect();
        let mut logits = Vec::new();
        for &p in prompt {
            let mut ss: Vec<&mut State> = states.iter_mut().collect();
            logits = self.step(pool, &mut ss, &vec![p; live.len()]);
        }
        let limit: Vec<usize> = encs.iter().map(|e| (MAX_TOKENS_BASE + e.1).min(MAX_LEN - prompt.len())).collect();
        while !live.is_empty() {
            let mut next = Vec::new();
            let mut keep = Vec::new();
            for (b, &i) in live.iter().enumerate() {
                let tok = unsafe { dense::argmax(&logits[b * VOCAB..(b + 1) * VOCAB]) } as u32;
                if tok != EOS && outs[i].len() < limit[i] {
                    outs[i].push(tok);
                    if outs[i].len() < limit[i] {
                        keep.push(i);
                        next.push(tok);
                    }
                }
            }
            live = keep;
            if live.is_empty() {
                break;
            }
            let mut ss: Vec<&mut State> =
                states.iter_mut().enumerate().filter(|(i, _)| live.contains(i)).map(|(_, s)| s).collect();
            logits = crate::prof::time("step", || self.step(pool, &mut ss, &next));
        }
        outs
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// One query head against n cached f32 rows [n][KV] of keys and values at column offset `off`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn self_head(q: &[f32], k: &[f32], v: &[f32], n: usize, off: usize, out: &mut [f32]) {
    use crate::simd::*;
    unsafe {
        let scale = 1.0 / (HD as f32).sqrt();
        let mut sc = vec![0f32; n];
        let mut peak = f32::NEG_INFINITY;
        for j in 0..n {
            let kr = k.as_ptr().add(j * KV + off);
            let mut acc = [zero(); 4];
            for i in 0..HD / 8 {
                acc[i % 4] = fma(ld(q.as_ptr().add(i * 8)), ld(kr.add(i * 8)), acc[i % 4]);
            }
            sc[j] = sum8(add(add(acc[0], acc[1]), add(acc[2], acc[3]))) * scale;
            peak = peak.max(sc[j]);
        }
        let mut sum = 0f32;
        for x in sc.iter_mut() {
            *x = (*x - peak).exp();
            sum += *x;
        }
        let mut acc = [zero(); HD / 8];
        for j in 0..n {
            let w = set(sc[j] / sum);
            let vr = v.as_ptr().add(j * KV + off);
            for (i, a) in acc.iter_mut().enumerate() {
                *a = fma(w, ld(vr.add(i * 8)), *a);
            }
        }
        for (i, a) in acc.iter().enumerate() {
            st(out.as_mut_ptr().add(i * 8), *a);
        }
    }
}

fn to_f16(x: &[f32]) -> Vec<u16> {
    use std::arch::x86_64::*;
    let mut out = vec![0u16; x.len()];
    for (o, c) in out.as_chunks_mut::<8>().0.iter_mut().zip(x.as_chunks::<8>().0.iter()) {
        unsafe {
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(c.as_ptr()));
            _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, h);
        }
    }
    out
}

/// Cross-attention for q [B][D], one (sequence, head) per work item, keys and values in f16.
fn cross_attend(pool: &Pool, q: &[f32], ss: &[&mut State], layer: usize, out: &mut [f32]) {
    let o = P::new(out);
    pool.for_each(ss.len() * HEADS, 1, |j| unsafe {
        let s = &ss[j / HEADS];
        let h = j % HEADS;
        cross_head(&q[j * HD..(j + 1) * HD], &s.ck[layer], &s.cv[layer], s.t, h * HD, o.slice(j * HD, HD))
    });
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn cross_head(q: &[f32], k: &[u16], v: &[u16], n: usize, off: usize, out: &mut [f32]) {
    use crate::simd::*;
    unsafe {
        let scale = 1.0 / (HD as f32).sqrt();
        let mut sc = vec![0f32; n];
        let mut qv = [zero(); HD / 8];
        for (i, x) in qv.iter_mut().enumerate() {
            *x = ld(q.as_ptr().add(i * 8));
        }
        let mut peak = f32::NEG_INFINITY;
        for j in 0..n {
            let kr = k.as_ptr().add(j * D + off);
            let mut acc = [zero(); 4];
            for i in 0..HD / 8 {
                acc[i % 4] = fma(qv[i], ldh(kr.add(i * 8)), acc[i % 4]);
            }
            sc[j] = sum8(add(add(acc[0], acc[1]), add(acc[2], acc[3]))) * scale;
            peak = peak.max(sc[j]);
        }
        let mut sum = 0f32;
        for x in sc.iter_mut() {
            *x = (*x - peak).exp();
            sum += *x;
        }
        let mut acc = [zero(); HD / 8];
        for j in 0..n {
            let w = set(sc[j] / sum);
            let vr = v.as_ptr().add(j * D + off);
            for (i, a) in acc.iter_mut().enumerate() {
                *a = fma(w, ldh(vr.add(i * 8)), *a);
            }
        }
        for (i, a) in acc.iter().enumerate() {
            st(out.as_mut_ptr().add(i * 8), *a);
        }
    }
}
