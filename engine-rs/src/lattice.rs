//! Incremental word lattice over the typed Latin buffer (engine/lattice.py).
//!
//! Node j sits after the j-th typed character. Each keystroke adds node N and every
//! edge i -> N the new character completes; edges into earlier nodes never change.

use crate::lexicon::{Entry, Kind, Lexicon};
use crate::lm::{LAT, NUM};

pub struct LatticeParams {
    pub pass_cost: f64,
    pub pass_char: f64,
    pub cap_bonus: f64,
    pub loose_always: bool,
    pub max_pass: usize,
}

pub type Edge = (usize, Entry);

pub struct Lattice {
    pub text: Vec<char>, // as typed
    s: Vec<char>,        // lowercased
    pub edges_in: Vec<Vec<Edge>>,
    p: LatticeParams,
}

fn is_alpha(c: char) -> bool {
    c.is_alphabetic()
}

fn all_alpha(cs: &[char]) -> bool {
    !cs.is_empty() && cs.iter().all(|&c| is_alpha(c))
}

fn is_cased(c: char) -> bool {
    c.is_uppercase() || c.is_lowercase()
}

/// Python str.isupper(): at least one cased character and all cased ones uppercase.
fn py_isupper(cs: &[char]) -> bool {
    cs.iter().any(|&c| is_cased(c)) && cs.iter().filter(|&&c| is_cased(c)).all(|c| c.is_uppercase())
}

fn py_islower(cs: &[char]) -> bool {
    cs.iter().any(|&c| is_cased(c)) && cs.iter().filter(|&&c| is_cased(c)).all(|c| c.is_lowercase())
}

const NUM_JOIN: &[char] = &['.', ',', ':', '/'];

impl Lattice {
    pub fn new(p: LatticeParams) -> Self {
        Lattice { text: Vec::new(), s: Vec::new(), edges_in: vec![Vec::new()], p }
    }

    pub fn reset(&mut self) {
        self.text.clear();
        self.s.clear();
        self.edges_in.truncate(1);
        self.edges_in[0].clear();
    }

    pub fn len(&self) -> usize {
        self.s.len()
    }

    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }

    pub fn pop(&mut self) {
        if !self.s.is_empty() {
            self.text.pop();
            self.s.pop();
            self.edges_in.pop();
        }
    }

    fn string(cs: &[char]) -> String {
        cs.iter().collect()
    }

    pub fn push(&mut self, ch: char, lex: &Lexicon) {
        self.text.push(ch);
        self.s.push(ch.to_lowercase().next().unwrap_or(ch));
        let n = self.s.len();
        let s = &self.s;
        let mut edges: Vec<Edge> = Vec::new();
        let c = s[n - 1];
        if c == ' ' {
            edges.push((n - 1, Entry::new("", &[], 0.0, Kind::Space)));
        } else if c.is_ascii_digit() {
            let mut i = n - 1;
            while i > 0
                && (s[i - 1].is_ascii_digit() || (NUM_JOIN.contains(&s[i - 1]) && i > 1 && s[i - 2].is_ascii_digit()))
            {
                i -= 1;
            }
            let t = Self::string(&self.text[i..n]);
            edges.push((i, Entry::new(&t, &[NUM], 0.0, Kind::Num)));
        } else if !c.is_alphanumeric() {
            for (pc, e) in &lex.punct {
                if *pc == c {
                    edges.push((n - 1, e.clone()));
                }
            }
        }
        if is_alpha(c) {
            let lo = n.saturating_sub(lex.maxlen);
            for i in (lo..n).rev() {
                if !is_alpha(s[i]) {
                    break;
                }
                let sub = Self::string(&s[i..n]);
                let hits = lex.lookup(&sub);
                let have: Vec<std::rc::Rc<str>> = hits.iter().map(|e| e.text.clone()).collect();
                let nhits = hits.len();
                for mut e in hits {
                    if e.is_ascii_text() {
                        // Latin word: keep it as typed
                        e.text = std::rc::Rc::from(Self::string(&self.text[i..n]).as_str());
                    }
                    edges.push((i, e));
                }
                let span = n - i;
                if span >= 2 && (nhits == 0 || (self.p.loose_always && span >= 3)) {
                    for e in lex.lookup_loose(&sub) {
                        if !have.iter().any(|h| **h == *e.text) {
                            edges.push((i, e));
                        }
                    }
                }
            }
            // raw Latin passthrough (English words, names, anything unmatched)
            let stop = n.saturating_sub(self.p.max_pass);
            for i in (stop..n).rev() {
                if !is_alpha(s[i]) {
                    break;
                }
                let at_word_start = i == 0 || s[i - 1] == ' ';
                let low = Self::string(&s[i..n]);
                let mut cost = self.p.pass_cost - lex.lat_logp(&low) - if at_word_start { self.p.pass_char } else { 0.0 };
                let raw = &self.text[i..n];
                if raw[0].is_uppercase() {
                    // Shift = literal Latin (names, brands)
                    if py_isupper(raw) || py_islower(&raw[1..]) || raw.len() == 1 {
                        cost -= self.p.cap_bonus + if i > 0 { 2.0 } else { 0.0 };
                    } else {
                        cost += 6.0; // "ITCanh": an acronym followed by more typing
                    }
                } else if raw.iter().any(|c| c.is_uppercase()) {
                    cost += 6.0; // span runs into the next capitalized word
                }
                edges.push((i, Entry::new(&Self::string(raw), &[LAT], cost, Kind::Pass)));
            }
        }
        if edges.is_empty() {
            let t = self.text[n - 1].to_string();
            edges.push((n - 1, Entry::new(&t, &[LAT], self.p.pass_cost, Kind::Pass)));
        }
        self.edges_in.push(edges);
    }

    /// Edges i -> N that complete a partially typed key at the end of the buffer.
    pub fn prefix_edges(&self, lex: &Lexicon, prefix_penalty: f64) -> Vec<Edge> {
        let n = self.s.len();
        let mut out = Vec::new();
        if n == 0 || !is_alpha(self.s[n - 1]) {
            return out;
        }
        let lo = n.saturating_sub(lex.maxlen);
        for i in (lo..n).rev() {
            if !all_alpha(&self.s[i..n]) {
                break;
            }
            let sub = Self::string(&self.s[i..n]);
            for e in lex.complete(&sub, prefix_penalty) {
                out.push((i, e));
            }
        }
        out
    }
}
