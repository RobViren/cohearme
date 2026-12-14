//! safetensors, read tensor by tensor with positioned reads so the whole file is never resident.

use crate::json::Json;
use crate::simd::{bf16, f16};
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub struct Tensor {
    pub dtype: String,
    pub start: u64,
    pub end: u64,
}

pub struct SafeTensors {
    file: File,
    base: u64,
    pub t: HashMap<String, Tensor>,
    /// sha256 of the JSON header, which fixes every tensor's name, dtype, shape and place in the file.
    pub header_sha: String,
}

pub fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

impl SafeTensors {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let mut n = [0u8; 8];
        file.read_exact_at(&mut n, 0)?;
        let n = u64::from_le_bytes(n);
        let len = file.metadata()?.len();
        if n > len - 8 || n > 1 << 28 {
            return Err(bad(format!("{}: header of {n} bytes in a file of {len}", path.display())));
        }
        let mut h = vec![0u8; n as usize];
        file.read_exact_at(&mut h, 8)?;
        let mut sha = crate::sha256::Sha256::default();
        sha.update(&h);
        let header = Json::parse(std::str::from_utf8(&h).map_err(|_| bad("safetensors header"))?)
            .ok_or_else(|| bad("safetensors header"))?;
        let mut t = HashMap::new();
        for (name, v) in header.obj() {
            if name == "__metadata__" {
                continue;
            }
            let off = v.get("data_offsets").map(|o| o.arr()).unwrap_or(&[]);
            let (start, end) = (off.first().map_or(0, |x| x.num() as u64), off.get(1).map_or(0, |x| x.num() as u64));
            if start > end || end > len - 8 - n {
                return Err(bad(format!("{}: {name} at bytes {start}..{end} is past the end", path.display())));
            }
            t.insert(name.clone(), Tensor { dtype: v.get("dtype").map_or("", |d| d.str()).to_string(), start, end });
        }
        Ok(SafeTensors { file, base: 8 + n, t, header_sha: sha.hex() })
    }

    pub fn get(&self, name: &str) -> io::Result<&Tensor> {
        self.t.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))
    }

    /// Raw bytes into dst, which must be exactly the tensor's size.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> io::Result<()> {
        let t = self.get(name)?;
        if (t.end - t.start) as usize != dst.len() {
            return Err(bad(format!("{name}: {} bytes, expected {}", t.end - t.start, dst.len())));
        }
        self.file.read_exact_at(dst, self.base + t.start)
    }

    pub fn bytes(&self, name: &str) -> io::Result<Vec<u8>> {
        let t = self.get(name)?;
        let mut v = vec![0u8; (t.end - t.start) as usize];
        self.read_into(name, &mut v)?;
        Ok(v)
    }

    /// F16, BF16, F32 or I32 as f32.
    pub fn f32(&self, name: &str) -> io::Result<Vec<f32>> {
        let b = self.bytes(name)?;
        match self.get(name)?.dtype.as_str() {
            "F32" => Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            "F16" => Ok(b.as_chunks::<2>().0.iter().map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect()),
            "BF16" => Ok(b.as_chunks::<2>().0.iter().map(|c| bf16(u16::from_le_bytes([c[0], c[1]]))).collect()),
            "I32" => Ok(b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect()),
            d => Err(bad(format!("{name}: dtype {d}"))),
        }
    }
}
