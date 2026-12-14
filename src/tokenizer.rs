//! SentencePiece-style BPE vocabulary from tokenizer.json, for prompt lookup and decoding only.

use crate::json::Json;
use crate::st::bad;
use std::io;
use std::path::Path;

/// Token ids at or past this are refused, so a corrupt file cannot ask for a huge table.
const MAX_ID: usize = 1 << 20;

pub struct Tokenizer {
    pieces: Vec<String>,
    special: Vec<bool>,
}

impl Tokenizer {
    pub fn load(path: &Path) -> io::Result<Tokenizer> {
        let text =
            std::fs::read_to_string(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Tokenizer::parse(&text).map_err(|e| bad(format!("{}: {e}", path.display())))
    }

    pub fn parse(text: &str) -> io::Result<Tokenizer> {
        let j = Json::parse(text).ok_or_else(|| bad("tokenizer.json is not JSON"))?;
        let vocab = j.get("model").and_then(|m| m.get("vocab")).map(|v| v.obj()).unwrap_or(&[]);
        let added = j.get("added_tokens").map(|a| a.arr()).unwrap_or(&[]);
        let id = |v: Option<&Json>| match v {
            Some(Json::Num(n)) if *n >= 0.0 && (*n as usize) < MAX_ID => Ok(*n as usize),
            _ => Err(bad("tokenizer.json: token id missing or out of range")),
        };
        let mut t = Tokenizer { pieces: Vec::new(), special: Vec::new() };
        let mut set = |i: usize, piece: &str, special: bool| {
            if i >= t.pieces.len() {
                t.pieces.resize(i + 1, String::new());
                t.special.resize(i + 1, false);
            }
            t.pieces[i] = piece.to_string();
            t.special[i] = special;
        };
        for (p, v) in vocab {
            set(id(Some(v))?, p, false);
        }
        for a in added {
            let content = match a.get("content") {
                Some(Json::Str(s)) => s.as_str(),
                _ => return Err(bad("tokenizer.json: added token without content")),
            };
            set(id(a.get("id"))?, content, a.get("special").is_some_and(|s| s.bool()));
        }
        if t.pieces.is_empty() {
            return Err(bad("tokenizer.json: no vocabulary"));
        }
        Ok(t)
    }

    pub fn id(&self, piece: &str) -> io::Result<u32> {
        self.pieces.iter().position(|p| p == piece).map(|i| i as u32).ok_or_else(|| bad(format!("no token {piece}")))
    }

    /// Ids past the vocabulary are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &i in ids {
            let i = i as usize;
            if i >= self.pieces.len() || self.special[i] {
                continue;
            }
            let p = &self.pieces[i];
            let byte = p.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).filter(|h| h.len() == 2);
            match byte.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                Some(b) => bytes.push(b),
                None => bytes.extend(p.replace('\u{2581}', " ").bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}
