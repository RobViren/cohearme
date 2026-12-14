//! Accumulated wall time per named stage, printed by bench.

use std::sync::Mutex;
use std::time::Instant;

static TIMES: Mutex<Vec<(&'static str, f64, usize)>> = Mutex::new(Vec::new());

pub fn time<R>(name: &'static str, f: impl FnOnce() -> R) -> R {
    let t = Instant::now();
    let r = f();
    let dt = t.elapsed().as_secs_f64();
    let mut v = TIMES.lock().unwrap();
    match v.iter_mut().find(|e| e.0 == name) {
        Some(e) => (e.1, e.2) = (e.1 + dt, e.2 + 1),
        None => v.push((name, dt, 1)),
    }
    r
}

pub fn report() -> String {
    TIMES.lock().unwrap().iter().map(|(n, t, c)| format!("{n} {t:.2}/{c}")).collect::<Vec<_>>().join(" ")
}
