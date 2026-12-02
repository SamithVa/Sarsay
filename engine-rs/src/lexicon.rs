//! Lexicon: Latin key -> Khmer candidates (exact and loose indexes), end-of-buffer
//! completions, Latin word frequencies and punctuation rules.

use std::rc::Rc;

use crate::model::{err, Params, Result, Sections};
use crate::strtab::StrTab;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Lex,
    Loose,
    Prefix,
    Pass,
    Num,
    Punct,
    Space,
}

/// One lattice edge label: Khmer (or Latin) output, its LM tokens and its cost.
#[derive(Clone, Debug)]
pub struct Entry {
    pub text: Rc<str>,
    pub toks: Rc<[u16]>,
    pub cost: f64,
    pub kind: Kind,
}

impl Entry {
    pub fn new(text: &str, toks: &[u16], cost: f64, kind: Kind) -> Entry {
        Entry { text: Rc::from(text), toks: Rc::from(toks), cost, kind }
    }

    /// Output starts with an ASCII character (Latin word kept as typed).
    pub fn is_ascii_text(&self) -> bool {
        self.text.chars().next().map_or(false, |c| c.is_ascii())
    }
}

struct EntryIndex {
    keys: StrTab,
    off: Vec<u32>,
    item: Vec<u32>,
    cost: Vec<u16>,
}

impl EntryIndex {
    fn load(s: &Sections, name: &str, block: usize) -> Result<Self> {
        let cnt = s.bytes(&format!("{name}.n"))?;
        let mut off = Vec::with_capacity(cnt.len() + 1);
        let mut acc = 0u32;
        off.push(0);
        for &c in cnt {
            acc += c as u32;
            off.push(acc);
        }
        let item: Vec<u32> =
            s.bytes(&format!("{name}.i"))?.chunks_exact(3).map(|b| u32::from_le_bytes([b[0], b[1], b[2], 0])).collect();
        let cost = s.u16s(&format!("{name}.c"))?;
        if item.len() != acc as usize || cost.len() != acc as usize {
            return err(format!("{name}: entry arrays disagree"));
        }
        Ok(EntryIndex { keys: StrTab::load(s, name, cnt.len(), block)?, off, item, cost })
    }
}

pub struct Lexicon {
    exact: EntryIndex,
    loose: EntryIndex,
    rank: Vec<u32>,
    big: StrTab,
    big_keys: Vec<u32>,
    items_off: Vec<u32>,
    items: Vec<u8>,
    vocab_off: Vec<u32>,
    vocab: Vec<u8>,
    latin: StrTab,
    latin_count: Vec<u32>,
    pub lat_total: f64,
    pub maxlen: usize,
    pub loose_level: u32,
    pub prefix_m: usize,
    cost_scale: f64,
    pub punct: Vec<(char, Entry)>,
}

impl Lexicon {
    pub fn load(s: &Sections, p: &Params) -> Result<Lexicon> {
        let block = p.usize("block")?;
        let big_keys = s.u32s("cp.k")?;
        let latin_count = s.u32s("lw.c")?;
        let mut lex = Lexicon {
            exact: EntryIndex::load(s, "ex", block)?,
            loose: EntryIndex::load(s, "lo", block)?,
            rank: s.u32s("ex.rank")?,
            big: StrTab::load(s, "cp", big_keys.len() / 4, block)?,
            big_keys,
            items_off: s.u32s("items.o")?,
            items: s.bytes("items.dat")?.to_vec(),
            vocab_off: s.u32s("vocab.off")?,
            vocab: s.bytes("vocab.dat")?.to_vec(),
            latin: StrTab::load(s, "lw", latin_count.len(), block)?,
            latin_count,
            lat_total: p.f64("lat_total")?,
            maxlen: p.usize("maxlen")?,
            loose_level: p.usize("loose_level")? as u32,
            prefix_m: p.usize("prefix_m")?,
            cost_scale: p.f64("cost_scale")?,
            punct: Vec::new(),
        };
        if lex.rank.len() != lex.exact.keys.len() {
            return err("ex.rank has the wrong length");
        }
        for line in s.text("punct")?.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 4 {
                continue;
            }
            let ch = match f[0].chars().next() {
                Some(c) => c,
                None => continue,
            };
            let toks: Vec<u16> = f[3].split(',').filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect();
            let cost: f64 = f[2].parse().unwrap_or(0.0);
            lex.punct.push((ch, Entry::new(f[1], &toks, cost, Kind::Punct)));
        }
        Ok(lex)
    }

    fn vocab_str(&self, t: u16) -> &str {
        let (a, b) = (self.vocab_off[t as usize] as usize, self.vocab_off[t as usize + 1] as usize);
        std::str::from_utf8(&self.vocab[a..b]).unwrap_or("")
    }

    /// Decode candidate item `i` into (text, tokens).
    fn item(&self, i: u32) -> (String, Vec<u16>) {
        let at = self.items_off[i as usize] as usize;
        let d = &self.items[at..];
        let n = d[0] as usize;
        let raw = d[1] & 1 != 0;
        let toks: Vec<u16> = (0..n).map(|j| u16::from_le_bytes([d[2 + 2 * j], d[3 + 2 * j]])).collect();
        let text = if raw {
            let p = 2 + 2 * n;
            let len = u16::from_le_bytes([d[p], d[p + 1]]) as usize;
            String::from_utf8_lossy(&d[p + 2..p + 2 + len]).into_owned()
        } else {
            toks.iter().map(|&t| self.vocab_str(t)).collect()
        };
        (text, toks)
    }

    fn entries(&self, idx: &EntryIndex, k: usize, kind: Kind, extra_cost: f64) -> Vec<Entry> {
        let (a, b) = (idx.off[k] as usize, idx.off[k + 1] as usize);
        (a..b)
            .map(|j| {
                let (text, toks) = self.item(idx.item[j]);
                Entry {
                    text: Rc::from(text.as_str()),
                    toks: Rc::from(toks.as_slice()),
                    cost: idx.cost[j] as f64 / self.cost_scale + extra_cost,
                    kind,
                }
            })
            .collect()
    }

    pub fn lookup(&self, key: &str) -> Vec<Entry> {
        match self.exact.keys.find(key.as_bytes()) {
            Some(k) => self.entries(&self.exact, k, Kind::Lex, 0.0),
            None => Vec::new(),
        }
    }

    pub fn lookup_loose(&self, key: &str) -> Vec<Entry> {
        let lk = crate::normalize::loose_key(key, self.loose_level);
        match self.loose.keys.find(lk.as_bytes()) {
            Some(k) => self.entries(&self.loose, k, Kind::Loose, 0.0),
            None => Vec::new(),
        }
    }

    /// Best few keys that extend `p` (strictly longer), best first; each as the
    /// key's best entry with `penalty` added, kind Prefix.
    pub fn complete(&self, p: &str, penalty: f64) -> Vec<Entry> {
        let keys: Vec<usize> = if let Some(b) = self.big.find(p.as_bytes()) {
            self.big_keys[4 * b..4 * b + 4].iter().filter(|&&k| k != u32::MAX).map(|&k| k as usize).collect()
        } else {
            let (lo, hi) = self.exact.keys.prefix_range(p.as_bytes());
            let mut best: Vec<usize> = Vec::with_capacity(self.prefix_m + 1);
            for k in lo..hi {
                if best.len() == self.prefix_m && self.rank[k] >= self.rank[best[self.prefix_m - 1]] {
                    continue;
                }
                if k == lo && self.exact.keys.key(k).len() == p.len() {
                    continue; // the key itself is not a completion
                }
                let pos = best.iter().position(|&b| self.rank[k] < self.rank[b]).unwrap_or(best.len());
                best.insert(pos, k);
                best.truncate(self.prefix_m);
            }
            best
        };
        keys.into_iter()
            .filter_map(|k| self.entries(&self.exact, k, Kind::Prefix, penalty).into_iter().next())
            .collect()
    }

    /// log P(word | <lat>); unseen words get a floor that falls with length.
    pub fn lat_logp(&self, word: &str) -> f64 {
        let lw = word.to_lowercase();
        if let Some(i) = self.latin.find(lw.as_bytes()) {
            let c = self.latin_count[i];
            if c > 0 {
                return (c as f64 / self.lat_total).ln();
            }
        }
        (1.0 / self.lat_total).ln() - 1.5 * word.chars().count() as f64
    }
}
