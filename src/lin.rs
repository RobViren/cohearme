//! A linear layer y = x W^T + b over rows of x, as packed f32, int8, or int4 (decoder only, no bias).

use crate::dense::{self, Packed};
use crate::int4::{self, Int4W};
use crate::int8::{self, Int8W, QAct};
use crate::kernels::quantize_rows;
use crate::pool::{P, Pool};
use std::cell::RefCell;

pub enum Lin {
    F32(Packed),
    Int8(Int8W, Vec<f32>),
    Int4(Int4W),
}

thread_local! {
    static ACT: RefCell<QAct> = RefCell::new(QAct::default());
}

impl Lin {
    /// w [out][inp]
    pub fn new(w: &[f32], bias: Option<&[f32]>, out: usize, inp: usize, int8: bool) -> Lin {
        let zero = vec![0f32; out];
        let b = bias.unwrap_or(&zero);
        if int8 { Lin::Int8(Int8W::quantize(w, out, inp), b.to_vec()) } else { Lin::F32(Packed::linear(w, b)) }
    }

    /// w [out][inp], no bias
    pub fn int4(w: &[f32], out: usize, inp: usize) -> Lin {
        Lin::Int4(Int4W::quantize(w, out, inp))
    }

    /// y [rows][out] = x [rows][inp] W^T + b
    pub fn apply(&self, pool: &Pool, x: *const f32, rows: usize, y: *mut f32) {
        crate::prof::time(if rows == 1 { "gemv" } else { "gemm" }, || self.run(pool, x, rows, y))
    }

    fn run(&self, pool: &Pool, x: *const f32, rows: usize, y: *mut f32) {
        match self {
            Lin::F32(p) => dense::linear(pool, p, x, rows, y),
            Lin::Int4(w) => ACT.with_borrow_mut(|a| {
                quantize(pool, x, rows, w.inp, a);
                int4::gemm(pool, w, a, y, crate::simd::has_dot());
            }),
            Lin::Int8(w, b) => ACT.with_borrow_mut(|a| {
                quantize(pool, x, rows, w.inp, a);
                int8::gemm(pool, w, a, y, crate::simd::has_dot());
                let (yp, n) = (P(y), w.out);
                if b.iter().any(|v| *v != 0.0) {
                    pool.for_each(rows, 0, |i| unsafe {
                        let r = yp.slice(i * n, n);
                        for k in 0..n {
                            r[k] += b[k];
                        }
                    });
                }
            }),
        }
    }
}

fn quantize(pool: &Pool, x: *const f32, rows: usize, inp: usize, a: &mut QAct) {
    a.reserve(rows, inp);
    if rows == 1 {
        unsafe { quantize_rows(x, inp, a.q.as_mut_ptr(), a.sx.as_mut_ptr(), 0, 1) };
    } else {
        int8::quantize(pool, x, a);
    }
}
