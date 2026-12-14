#![no_main]

use cohearme::tokenizer::Tokenizer;
use libfuzzer_sys::fuzz_target;
use std::sync::LazyLock;

static REAL: LazyLock<Tokenizer> =
    LazyLock::new(|| Tokenizer::load(&cohearme::weights::dir().unwrap().join("tokenizer.json")).unwrap());

fuzz_target!(|x: (Vec<u32>, &str)| {
    let (ids, json) = x;
    REAL.decode(&ids);
    if let Ok(t) = Tokenizer::parse(json) {
        t.decode(&ids);
        let _ = t.id("<|en|>");
    }
});
