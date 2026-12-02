//! sarsay-cli MODEL [TEXT...]: candidates per input (or per stdin line), with timings.
use std::io::BufRead;
use std::time::Instant;

fn show(eng: &mut sarsay::Engine, s: &str, keys: bool) {
    eng.decoder().reset();
    let mut times = Vec::new();
    let mut buf = String::new();
    let mut last = Vec::new();
    for ch in s.chars() {
        buf.push(ch);
        let t = Instant::now();
        last = eng.decode(&buf);
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        if keys {
            let row: Vec<String> = last.iter().take(5).enumerate().map(|(k, c)| format!("{}.{}", k + 1, c.text)).collect();
            println!("{:<24} {}", buf, row.join("  "));
        }
    }
    println!("\n{s}");
    let n = s.chars().count();
    for (k, c) in last.iter().enumerate() {
        let tail = if c.used == n { String::new() } else { format!("   (+ '{}' stays)", s.chars().skip(c.used).collect::<String>()) };
        println!("  {}. {}{}", k + 1, c.text, tail);
    }
    if !times.is_empty() {
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let max = times.iter().cloned().fold(0.0, f64::max);
        println!("  per-key ms: mean {mean:.3}  max {max:.3}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: sarsay-cli MODEL [--keys] [TEXT...]   (no TEXT: read lines from stdin)");
        std::process::exit(2);
    }
    let t = Instant::now();
    let mut eng = sarsay::Engine::open(&args[1]).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    eprintln!("loaded {} in {:.0} ms", eng.info, t.elapsed().as_secs_f64() * 1000.0);
    let keys = args.iter().any(|a| a == "--keys");
    let texts: Vec<&String> = args[2..].iter().filter(|a| *a != "--keys").collect();
    if texts.is_empty() {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if !line.is_empty() {
                show(&mut eng, &line, keys);
            }
        }
    } else {
        for s in texts {
            show(&mut eng, s, keys);
        }
    }
}
