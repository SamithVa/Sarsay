//! Syllable n-gram LM in backoff form, stored as a forward trie.
//!
//! Level k holds the k-grams sorted by (w1..wk). Node n of level k has its children
//! (the (k+1)-grams that extend it) at `child[n]..child[n+1]` of level k+1, sorted by
//! last word, so a lookup is one binary search per word. Level 1 is indexed by word id.
//! Probabilities and backoff weights are float32 or quantized codes into a table.

use crate::model::{err, Params, Result, Sections};

pub const UNK: u16 = 0;
pub const BOS: u16 = 1;
pub const EOS: u16 = 2;
pub const LAT: u16 = 3;
pub const NUM: u16 = 4;

/// LM state: the last (order - 1) tokens, oldest first.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct State {
    len: u8,
    t: [u16; 3],
}

impl State {
    pub fn bos() -> Self {
        State { len: 1, t: [BOS, 0, 0] }
    }

    pub fn empty() -> Self {
        State { len: 0, t: [0; 3] }
    }

    pub fn tokens(&self) -> &[u16] {
        &self.t[..self.len as usize]
    }

    fn push(&self, w: u16, keep: usize) -> State {
        let mut v: [u16; 4] = [0; 4];
        let n = self.len as usize;
        v[..n].copy_from_slice(&self.t[..n]);
        v[n] = w;
        let total = n + 1;
        let start = total.saturating_sub(keep);
        let mut s = State::empty();
        for (j, &x) in v[start..total].iter().enumerate() {
            s.t[j] = x;
        }
        s.len = (total - start) as u8;
        s
    }
}

enum Values {
    F32(Vec<f32>),
    Q8(Vec<u8>, Vec<f32>),
    Q16(Vec<u16>, Vec<f32>),
}

impl Values {
    fn load(s: &Sections, name: &str, centers: &str, n: usize) -> Result<Values> {
        if !s.has(centers) {
            return Ok(Values::F32(s.f32s(name)?));
        }
        let c = s.f32s(centers)?;
        let raw = s.bytes(name)?;
        if raw.len() == n {
            Ok(Values::Q8(raw.to_vec(), c))
        } else {
            Ok(Values::Q16(s.u16s(name)?, c))
        }
    }

    #[inline]
    fn get(&self, i: usize) -> f64 {
        match self {
            Values::F32(v) => v[i] as f64,
            Values::Q8(v, c) => c[v[i] as usize] as f64,
            Values::Q16(v, c) => c[v[i] as usize] as f64,
        }
    }
}

struct Level {
    w: Vec<u16>,          // last word of each k-gram (empty for level 1: index = word id)
    p: Values,            // log p(w | context)
    b: Option<Values>,    // backoff weight of this k-gram as a context
    child: Vec<u32>,      // children range (len n + 1), empty for the top level
}

pub struct Lm {
    pub order: usize,
    pub vocab_size: usize,
    levels: Vec<Level>,
    unk_penalty: f64,
}

impl Lm {
    pub fn load(s: &Sections, p: &Params) -> Result<Lm> {
        let order = p.usize("order")?;
        let vocab_size = p.usize("vocab")?;
        if !(1..=4).contains(&order) {
            return err(format!("unsupported LM order {order}"));
        }
        let mut levels = Vec::with_capacity(order);
        for k in 1..=order {
            let w = if k == 1 { Vec::new() } else { s.u16s(&format!("lm{k}.w"))? };
            let n = if k == 1 { vocab_size } else { w.len() };
            let pv = Values::load(s, &format!("lm{k}.p"), &format!("lm{k}.pc"), n)?;
            let (b, child) = if k < order {
                (Some(Values::load(s, &format!("lm{k}.b"), &format!("lm{k}.bc"), n)?), s.u32s(&format!("lm{k}.c"))?)
            } else {
                (None, Vec::new())
            };
            if k < order && child.len() != n + 1 {
                return err(format!("lm{k}.c has the wrong length"));
            }
            levels.push(Level { w, p: pv, b, child });
        }
        Ok(Lm { order, vocab_size, levels, unk_penalty: p.f64("unk_penalty").unwrap_or(-8.0) })
    }

    /// Node index of `ctx` + `w` at level len(ctx)+1, given ctx's node at level len(ctx).
    #[inline]
    fn child(&self, level: usize, node: usize, w: u16) -> Option<usize> {
        let l = &self.levels[level - 1];
        let (lo, hi) = (l.child[node] as usize, l.child[node + 1] as usize);
        let ws = &self.levels[level].w[lo..hi];
        ws.binary_search(&w).ok().map(|i| lo + i)
    }

    /// Node of the n-gram `toks` (1 <= len <= order), if stored.
    #[inline]
    fn node(&self, toks: &[u16]) -> Option<usize> {
        let first = toks[0] as usize;
        if first >= self.vocab_size {
            return None;
        }
        let mut n = first;
        for (j, &w) in toks[1..].iter().enumerate() {
            n = self.child(j + 1, n, w)?;
        }
        Some(n)
    }

    /// log P(w | ctx) with backoff, as `NgramLM.score` in engine/lm.py.
    pub fn score(&self, ctx: &State, w: u16) -> f64 {
        let mut acc = if w == UNK { self.unk_penalty } else { 0.0 };
        let toks = ctx.tokens();
        let n = toks.len();
        for k in (0..=n).rev() {
            if k == 0 {
                let wi = (w as usize).min(self.vocab_size - 1);
                return acc + self.levels[0].p.get(wi);
            }
            let h = &toks[n - k..];
            if let Some(hn) = self.node(h) {
                if k < self.order {
                    if let Some(c) = self.child(k, hn, w) {
                        return acc + self.levels[k].p.get(c);
                    }
                }
                if let Some(b) = &self.levels[k - 1].b {
                    acc += b.get(hn);
                }
            }
        }
        acc
    }

    /// Score a token sequence after `ctx`: (logp, new state).
    pub fn advance(&self, ctx: &State, toks: &[u16]) -> (f64, State) {
        let mut total = 0.0;
        let mut st = *ctx;
        let keep = self.order - 1;
        for &w in toks {
            total += self.score(&st, w);
            st = st.push(w, keep);
        }
        (total, st)
    }
}
