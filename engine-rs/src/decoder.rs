//! Beam search over the lattice and the candidate bar (engine/decoder.py).
//!
//!   Score(W) = sum_k lm_w * log P_LM(w_k | history) - lam_v * cost(w_k) - lam_s
//!
//! Beams for nodes 0..N-1 are kept between keystrokes, so a keystroke only scores
//! the edges that end at the new node.

use std::collections::HashMap;
use std::rc::Rc;

use crate::lattice::{Edge, Lattice, LatticeParams};
use crate::lexicon::{Entry, Kind, Lexicon};
use crate::lm::{Lm, State, EOS};
use crate::model::{Params, Result};

#[derive(Clone, Copy, Debug)]
pub struct DecoderParams {
    pub beam: usize,
    pub lm_w: f64,
    pub lam_v: f64,
    pub lam_s: f64,
    pub prefix_penalty: f64,
}

impl DecoderParams {
    pub fn load(p: &Params) -> Result<Self> {
        Ok(DecoderParams {
            beam: p.usize("beam")?,
            lm_w: p.f64("lm_w")?,
            lam_v: p.f64("lam_v")?,
            lam_s: p.f64("lam_s")?,
            prefix_penalty: p.f64("prefix_penalty")?,
        })
    }
}

#[derive(Clone)]
struct Hyp {
    score: f64,
    state: State,
    prev: u32, // index into the arena, NONE for the start
    entry: Option<Entry>,
}

const NONE: u32 = u32::MAX;

#[derive(PartialEq, Eq, Hash)]
enum Key {
    State(State),
    StateText(State, Rc<str>),
}

/// One candidate for the front of the buffer: picking it commits `text` and keeps
/// the buffer after the first `used` characters.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub text: String,
    pub used: usize,
    pub full: bool,
}

pub struct Decoder {
    pub lm: Lm,
    pub lex: Lexicon,
    pub p: DecoderParams,
    lat: Lattice,
    arena: Vec<Hyp>,
    beams: Vec<Vec<u32>>,
    marks: Vec<usize>, // arena length before each node's beam was built
}

impl Decoder {
    pub fn new(lm: Lm, lex: Lexicon, p: DecoderParams, lp: LatticeParams) -> Self {
        let mut d = Decoder { lm, lex, p, lat: Lattice::new(lp), arena: Vec::new(), beams: Vec::new(), marks: Vec::new() };
        d.reset();
        d
    }

    pub fn reset(&mut self) {
        self.lat.reset();
        self.arena.clear();
        self.arena.push(Hyp { score: 0.0, state: State::bos(), prev: NONE, entry: None });
        self.beams = vec![vec![0]];
        self.marks = vec![0];
    }

    pub fn len(&self) -> usize {
        self.lat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lat.is_empty()
    }

    pub fn text(&self) -> String {
        self.lat.text.iter().collect()
    }

    pub fn push(&mut self, ch: char) {
        self.lat.push(ch, &self.lex);
        let mark = self.arena.len();
        let edges = std::mem::take(self.lat.edges_in.last_mut().unwrap());
        let beam = self.expand(&edges, &[]);
        *self.lat.edges_in.last_mut().unwrap() = edges;
        self.beams.push(beam);
        self.marks.push(mark);
    }

    pub fn pop(&mut self) {
        if !self.lat.is_empty() {
            self.lat.pop();
            self.beams.pop();
            let mark = self.marks.pop().unwrap();
            self.arena.truncate(mark);
        }
    }

    pub fn set_text(&mut self, s: &str) {
        self.reset();
        for ch in s.chars() {
            self.push(ch);
        }
    }

    /// Move to `text` with the fewest pops and pushes (common prefix is kept).
    pub fn sync(&mut self, text: &str) {
        let new: Vec<char> = text.chars().collect();
        let k = self.lat.text.iter().zip(new.iter()).take_while(|(a, b)| a == b).count();
        while self.lat.len() > k {
            self.pop();
        }
        for &ch in &new[k..] {
            self.push(ch);
        }
    }

    /// Best hypotheses for the edges into one node, plus `extra` hypotheses.
    /// Appends the survivors to the arena and returns their indices.
    fn expand(&mut self, edges: &[Edge], extra: &[u32]) -> Vec<u32> {
        let (lm_w, lam_v, lam_s) = (self.p.lm_w, self.p.lam_v, self.p.lam_s);
        let mut best: HashMap<Key, usize> = HashMap::new();
        let mut list: Vec<Hyp> = Vec::new();
        let put = |key: Key, h: Hyp, best: &mut HashMap<Key, usize>, list: &mut Vec<Hyp>| match best.get(&key) {
            Some(&j) => {
                if h.score > list[j].score {
                    list[j] = h;
                }
            }
            None => {
                best.insert(key, list.len());
                list.push(h);
            }
        };
        for (i, e) in edges {
            let seg = lam_v * e.cost + if e.toks.is_empty() { 0.0 } else { lam_s };
            for &hi in &self.beams[*i] {
                let h = &self.arena[hi as usize];
                let (lp, st) = if e.toks.is_empty() { (0.0, h.state) } else { self.lm.advance(&h.state, &e.toks) };
                let sc = h.score + lm_w * lp - seg;
                let key = if e.toks.is_empty() { Key::StateText(st, e.text.clone()) } else { Key::State(st) };
                put(key, Hyp { score: sc, state: st, prev: hi, entry: Some(e.clone()) }, &mut best, &mut list);
            }
        }
        for &hi in extra {
            let h = self.arena[hi as usize].clone();
            put(Key::State(h.state), h, &mut best, &mut list);
        }
        // stable sort, best first (ties keep insertion order, as Python's sorted)
        list.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        list.truncate(self.p.beam);
        let start = self.arena.len() as u32;
        let n = list.len() as u32;
        self.arena.extend(list);
        (start..start + n).collect()
    }

    fn path(&self, mut h: u32) -> Vec<&Entry> {
        let mut out = Vec::new();
        while h != NONE {
            let hyp = &self.arena[h as usize];
            match &hyp.entry {
                Some(e) => out.push(e),
                None => break,
            }
            h = hyp.prev;
        }
        out.reverse();
        out
    }

    fn render(ents: &[&Entry]) -> String {
        let mut out = String::new();
        let mut prev_latin = false;
        for e in ents {
            let t: &str = &e.text;
            let first = match t.chars().next() {
                Some(c) => c,
                None => continue,
            };
            let latin = first.is_ascii() && first.is_alphanumeric();
            if !out.is_empty() && (latin || prev_latin) && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(t);
            prev_latin = latin;
        }
        out
    }

    /// Top-k distinct full-buffer conversions as (text, score).
    pub fn nbest(&mut self, k: usize, eos: bool, with_prefix: bool) -> Vec<(String, f64)> {
        if self.lat.is_empty() {
            return Vec::new();
        }
        let mark = self.arena.len();
        let mut hyps = self.beams.last().unwrap().clone();
        if with_prefix {
            let pe = self.lat.prefix_edges(&self.lex, self.p.prefix_penalty);
            if !pe.is_empty() {
                hyps = self.expand(&pe, &hyps);
            }
        }
        let mut scored: Vec<(f64, u32)> = hyps
            .iter()
            .map(|&h| {
                let hyp = &self.arena[h as usize];
                let e = if eos { self.p.lm_w * self.lm.score(&hyp.state, EOS) } else { 0.0 };
                (hyp.score + e, h)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut out: Vec<(String, f64)> = Vec::new();
        for (sc, h) in scored {
            let t = Self::render(&self.path(h));
            if !out.iter().any(|(x, _)| *x == t) {
                out.push((t, sc));
            }
            if out.len() == k {
                break;
            }
        }
        self.arena.truncate(mark);
        out
    }

    /// Words / phrases that start at node 0 (commit piece by piece), longest first:
    /// (text, chars consumed, score).
    pub fn prefix_candidates(&self, n: usize, exclude: &[String]) -> Vec<(String, usize, f64)> {
        let mut cands: Vec<(String, usize, f64)> = Vec::new();
        let mut pos: HashMap<Rc<str>, usize> = HashMap::new();
        for j in 1..self.lat.edges_in.len() {
            for (i, e) in &self.lat.edges_in[j] {
                if *i != 0 || e.text.is_empty() || e.kind == Kind::Pass {
                    continue;
                }
                let sc = self.lm.advance(&State::bos(), &e.toks).0 - self.p.lam_v * e.cost;
                match pos.get(&e.text) {
                    None => {
                        pos.insert(e.text.clone(), cands.len());
                        cands.push((e.text.to_string(), j, sc));
                    }
                    Some(&x) => {
                        let c = &mut cands[x];
                        if c.1 < j || (c.1 == j && c.2 < sc) {
                            *c = (e.text.to_string(), j, sc);
                        }
                    }
                }
            }
        }
        let mut res: Vec<(String, usize, f64)> = cands.into_iter().filter(|c| !exclude.contains(&c.0)).collect();
        res.sort_by(|a, b| {
            b.1.cmp(&a.1).then(b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
        });
        res.truncate(n);
        res
    }

    /// The candidate bar: `n_full` full conversions, then prefix words.
    pub fn candidates(&mut self, n_full: usize, n_prefix: usize) -> Vec<Candidate> {
        let full = self.nbest(n_full, true, true);
        let texts: Vec<String> = full.iter().map(|(t, _)| t.clone()).collect();
        let pref = self.prefix_candidates(n_prefix, &texts);
        let n = self.len();
        let mut out: Vec<Candidate> = texts.into_iter().map(|t| Candidate { text: t, used: n, full: true }).collect();
        out.extend(pref.into_iter().map(|(t, j, _)| Candidate { text: t, used: j, full: false }));
        out
    }
}
