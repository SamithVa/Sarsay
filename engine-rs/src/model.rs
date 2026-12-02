//! Model file reader. Layout (written by `pipeline/export_native.py`):
//! `b"SRSYMDL1"`, u32 section count, then per section a 24-byte NUL-padded name,
//! u64 offset and u64 length. All numbers are little-endian.

use std::collections::HashMap;
use std::fmt;

#[derive(Debug)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

pub type Result<T> = std::result::Result<T, ModelError>;

pub(crate) fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(ModelError(msg.into()))
}

/// Raw sections of a model file.
pub struct Sections<'a> {
    map: HashMap<String, &'a [u8]>,
}

impl<'a> Sections<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 12 || &data[..8] != b"SRSYMDL1" {
            return err("not a Sarsay model file (bad magic)");
        }
        let n = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let mut map = HashMap::new();
        for s in 0..n {
            let at = 12 + s * 40;
            let ent = data.get(at..at + 40).ok_or_else(|| ModelError("truncated section table".into()))?;
            let name_end = ent[..24].iter().position(|&b| b == 0).unwrap_or(24);
            let name = String::from_utf8_lossy(&ent[..name_end]).into_owned();
            let off = u64::from_le_bytes(ent[24..32].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(ent[32..40].try_into().unwrap()) as usize;
            let body = data
                .get(off..off + len)
                .ok_or_else(|| ModelError(format!("section {name} out of bounds")))?;
            map.insert(name, body);
        }
        Ok(Sections { map })
    }

    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn bytes(&self, name: &str) -> Result<&'a [u8]> {
        self.map.get(name).copied().ok_or_else(|| ModelError(format!("missing section {name}")))
    }

    pub fn u32s(&self, name: &str) -> Result<Vec<u32>> {
        Ok(self.bytes(name)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn u16s(&self, name: &str) -> Result<Vec<u16>> {
        Ok(self.bytes(name)?.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.bytes(name)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn text(&self, name: &str) -> Result<&'a str> {
        std::str::from_utf8(self.bytes(name)?).map_err(|_| ModelError(format!("section {name} is not UTF-8")))
    }
}

/// `key=value` lines of the `params` section.
pub struct Params(HashMap<String, String>);

impl Params {
    pub fn parse(text: &str) -> Self {
        Params(
            text.lines()
                .filter_map(|l| l.split_once('='))
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        )
    }

    pub fn f64(&self, key: &str) -> Result<f64> {
        self.0
            .get(key)
            .and_then(|v| v.parse::<f64>().ok())
            .ok_or_else(|| ModelError(format!("missing or bad param {key}")))
    }

    pub fn usize(&self, key: &str) -> Result<usize> {
        Ok(self.f64(key)? as usize)
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(|s| s.as_str())
    }
}
