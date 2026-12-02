//! Sarsay: Khmer phonetic input engine (native port of the Python engine in `engine/`).
//!
//! Type Khmer in Latin letters without spaces; the engine turns every keystroke into a
//! word lattice (lexicon lookups, loose phonetic matches, numbers, punctuation, Latin
//! passthrough) and ranks paths with a syllable n-gram LM by beam search.
//!
//! ```no_run
//! let mut eng = sarsay::Engine::open("sarsay.bin").unwrap();
//! for c in eng.decode("knhomjongtov") {
//!     println!("{} (covers {} chars)", c.text, c.used);
//! }
//! ```

mod decoder;
mod ffi;
mod lattice;
mod lexicon;
mod lm;
mod model;
mod normalize;
mod strtab;

pub use decoder::{Candidate, Decoder};
pub use model::ModelError;
pub use normalize::{latin_key, loose_key};

use lattice::LatticeParams;
use model::{Params, Sections};

/// Longest buffer the engine converts (the IME commits long before this).
pub const MAX_BUFFER: usize = 200;
pub const N_FULL: usize = 3;
pub const N_PREFIX: usize = 6;
pub const MAX_CANDIDATES: usize = 9;

pub struct Engine {
    dec: Decoder,
    pub info: String,
}

impl Engine {
    pub fn open(path: &str) -> Result<Engine, ModelError> {
        let data = std::fs::read(path).map_err(|e| ModelError(format!("cannot read {path}: {e}")))?;
        Engine::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Engine, ModelError> {
        let s = Sections::parse(data)?;
        let p = Params::parse(s.text("params")?);
        let lm = lm::Lm::load(&s, &p)?;
        let lex = lexicon::Lexicon::load(&s, &p)?;
        let dp = decoder::DecoderParams::load(&p)?;
        let lp = LatticeParams {
            pass_cost: p.f64("pass_cost")?,
            pass_char: p.f64("pass_char")?,
            cap_bonus: p.f64("cap_bonus")?,
            loose_always: p.f64("loose_always")? != 0.0,
            max_pass: 14,
        };
        let info = format!(
            "tag={} order={} theta={} qbits={}",
            p.str("tag").unwrap_or("?"),
            lm.order,
            p.str("theta").unwrap_or("?"),
            p.str("qbits").unwrap_or("?")
        );
        Ok(Engine { dec: Decoder::new(lm, lex, dp, lp), info })
    }

    /// Candidates for the whole uncommitted Latin buffer: up to 3 full conversions
    /// (`used == buffer length`), then prefix words for piece-by-piece commit.
    /// Consecutive calls with a growing / shrinking buffer only redo the changed tail.
    pub fn decode(&mut self, buffer: &str) -> Vec<Candidate> {
        let text: String = buffer.chars().take(MAX_BUFFER).collect();
        self.dec.sync(&text);
        let mut c = self.dec.candidates(N_FULL, N_PREFIX);
        c.truncate(MAX_CANDIDATES);
        c
    }

    pub fn decoder(&mut self) -> &mut Decoder {
        &mut self.dec
    }
}
