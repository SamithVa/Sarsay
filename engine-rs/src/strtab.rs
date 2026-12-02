//! Sorted string table, front-coded in blocks (see `string_table` in the exporter).
//! Each key is stored as `u8 shared-prefix length, u8 suffix length, suffix bytes`;
//! the first key of every block has no shared prefix, so blocks can be binary-searched.

use crate::model::{Result, Sections};

pub struct StrTab {
    blk: Vec<u32>,
    dat: Vec<u8>,
    n: usize,
    block: usize,
}

impl StrTab {
    pub fn load(s: &Sections, name: &str, n: usize, block: usize) -> Result<Self> {
        Ok(StrTab { blk: s.u32s(&format!("{name}.blk"))?, dat: s.bytes(&format!("{name}.dat"))?.to_vec(), n, block })
    }

    pub fn len(&self) -> usize {
        self.n
    }

    fn head(&self, b: usize) -> &[u8] {
        let at = self.blk[b] as usize;
        let len = self.dat[at + 1] as usize;
        &self.dat[at + 2..at + 2 + len]
    }

    /// Index of the first key >= q (len() when there is none).
    pub fn lower_bound(&self, q: &[u8]) -> usize {
        let nblk = self.blk.len() - 1;
        if nblk == 0 {
            return 0;
        }
        // last block whose head <= q
        let (mut lo, mut hi) = (0usize, nblk);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.head(mid) <= q {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return 0;
        }
        let b = lo - 1;
        let mut at = self.blk[b] as usize;
        let end = self.blk[b + 1] as usize;
        let mut key: Vec<u8> = Vec::with_capacity(48);
        let mut i = b * self.block;
        while at < end {
            let shared = self.dat[at] as usize;
            let len = self.dat[at + 1] as usize;
            key.truncate(shared);
            key.extend_from_slice(&self.dat[at + 2..at + 2 + len]);
            if key.as_slice() >= q {
                return i;
            }
            at += 2 + len;
            i += 1;
        }
        i.min(self.n)
    }

    pub fn find(&self, q: &[u8]) -> Option<usize> {
        let i = self.lower_bound(q);
        if i < self.n && self.key(i) == q {
            Some(i)
        } else {
            None
        }
    }

    /// The i-th key.
    pub fn key(&self, i: usize) -> Vec<u8> {
        let b = i / self.block;
        let mut at = self.blk[b] as usize;
        let mut key = Vec::with_capacity(48);
        for _ in 0..=(i % self.block) {
            let shared = self.dat[at] as usize;
            let len = self.dat[at + 1] as usize;
            key.truncate(shared);
            key.extend_from_slice(&self.dat[at + 2..at + 2 + len]);
            at += 2 + len;
        }
        key
    }

    /// Indices of keys that start with `p`, as a half-open range.
    pub fn prefix_range(&self, p: &[u8]) -> (usize, usize) {
        let lo = self.lower_bound(p);
        let mut q = p.to_vec();
        q.push(0x7f); // keys are lowercase ASCII letters and digits
        (lo, self.lower_bound(&q))
    }
}
