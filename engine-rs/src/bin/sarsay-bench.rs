//! sarsay-bench MODEL INPUT.tsv OUTPUT.tsv
//!
//! INPUT: `id <TAB> latin` per line (pipeline/score_native.py writes it from the bench).
//! For every item, types the input one key at a time, building the full candidate bar
//! after each key (as the IME does), then writes
//! `id <TAB> top-5 full conversions joined by \x1f <TAB> per-key ms, comma separated`.
//! The final conversions are taken without end-of-buffer completions, as pipeline/evaluate.py.
use std::io::{BufRead, BufWriter, Write};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: sarsay-bench MODEL INPUT.tsv OUTPUT.tsv");
        std::process::exit(2);
    }
    let t = Instant::now();
    let mut eng = sarsay::Engine::open(&args[1]).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let input = std::fs::File::open(&args[2]).expect("input");
    let mut out = BufWriter::new(std::fs::File::create(&args[3]).expect("output"));
    writeln!(out, "#load_ms\t{load_ms:.1}\t{}", eng.info).unwrap();
    let t_all = Instant::now();
    let mut nkeys = 0usize;
    for line in std::io::BufReader::new(input).lines().map_while(Result::ok) {
        let Some((id, latin)) = line.split_once('\t') else { continue };
        // drive the decoder directly: Engine::decode caps the buffer at MAX_BUFFER chars,
        // the bench (like pipeline/evaluate.py) converts whole inputs
        let dec = eng.decoder();
        dec.reset();
        let mut times = Vec::new();
        for ch in latin.chars() {
            let t = Instant::now();
            dec.push(ch);
            let _ = dec.candidates(sarsay::N_FULL, sarsay::N_PREFIX);
            times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        nkeys += times.len();
        let top: Vec<String> = eng.decoder().nbest(5, true, false).into_iter().map(|(t, _)| t).collect();
        let ts: Vec<String> = times.iter().map(|x| format!("{x:.4}")).collect();
        writeln!(out, "{id}\t{}\t{}", top.join("\x1f"), ts.join(",")).unwrap();
    }
    eprintln!("{nkeys} keys in {:.1} s", t_all.elapsed().as_secs_f64());
}
