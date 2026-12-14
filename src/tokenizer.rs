//! SentencePiece-style BPE vocabulary from tokenizer.json, for prompt lookup and decoding only.

use crate::json::Json;
use std::io;
use std::path::Path;

pub struct Tokenizer {
    pieces: Vec<String>,
    special: Vec<bool>,
}

impl Tokenizer {
    pub fn load(path: &Path) -> io::Result<Tokenizer> {
        let j = Json::parse(&std::fs::read_to_string(path)?).ok_or_else(|| crate::st::bad("tokenizer.json"))?;
        let vocab = j.get("model").and_then(|m| m.get("vocab")).map(|v| v.obj()).unwrap_or(&[]);
        let mut pieces = vec![String::new(); vocab.len()];
        let mut special = vec![false; vocab.len()];
        for (p, id) in vocab {
            pieces[id.num() as usize] = p.clone();
        }
        for a in j.get("added_tokens").map(|a| a.arr()).unwrap_or(&[]) {
            let id = a.get("id").unwrap().num() as usize;
            if id >= pieces.len() {
                pieces.resize(id + 1, String::new());
                special.resize(id + 1, false);
            }
            pieces[id] = a.get("content").unwrap().str().to_string();
            special[id] = a.get("special").is_some_and(|s| s.bool());
        }
        Ok(Tokenizer { pieces, special })
    }

    pub fn id(&self, piece: &str) -> u32 {
        self.pieces.iter().position(|p| p == piece).unwrap_or_else(|| panic!("no token {piece}")) as u32
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &i in ids {
            let i = i as usize;
            if self.special[i] {
                continue;
            }
            let p = &self.pieces[i];
            if p.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
                bytes.push(u8::from_str_radix(&p[3..5], 16).unwrap());
            } else {
                bytes.extend(p.replace('\u{2581}', " ").bytes());
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}
