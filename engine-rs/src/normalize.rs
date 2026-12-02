//! Latin key normalization (engine/normalizer.py: latin_key, loose_key).

/// Exact-index key: lowercase ASCII letters and digits only.
pub fn latin_key(s: &str) -> String {
    s.chars()
        .flat_map(|c| c.to_lowercase())
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

fn collapse_runs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev = None;
    for c in s.chars() {
        if Some(c) != prev {
            out.push(c);
        }
        prev = Some(c);
    }
    out
}

const LOOSE: &[(&str, &str)] = &[
    ("kh", "k"), ("ph", "p"), ("th", "t"), ("ch", "j"), ("gn", "nh"), ("ny", "nh"),
    ("oo", "u"), ("ou", "u"), ("ea", "e"), ("ei", "i"), ("ey", "i"), ("ee", "i"),
    ("ae", "e"), ("ay", "ai"), ("w", "v"), ("c", "k"), ("q", "k"), ("g", "k"), ("z", "s"),
    ("x", "s"),
];

const LOOSE2: &[(&str, &str)] = &[
    ("y", "i"), ("gh", "k"), ("dh", "d"), ("bh", "b"), ("ue", "u"), ("ua", "u"), ("uo", "u"), ("oa", "o"),
    ("oe", "e"), ("eu", "e"), ("ia", "e"), ("ie", "e"), ("ai", "e"), ("ao", "o"), ("au", "o"),
];

fn is_vowel(c: u8) -> bool {
    matches!(c, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Drop `x` where it follows a vowel and is not followed by one (`(?<=[aeiou])x(?![aeiou])`).
fn drop_after_vowel(s: &str, x: u8) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    for i in 0..b.len() {
        if b[i] == x && i > 0 && is_vowel(b[i - 1]) && !(i + 1 < b.len() && is_vowel(b[i + 1])) {
            continue;
        }
        out.push(b[i]);
    }
    String::from_utf8(out).unwrap_or_default()
}

/// Phonetically collapsed key for the loose (fallback) index.
pub fn loose_key(s: &str, level: u32) -> String {
    let mut s = collapse_runs(&latin_key(s));
    if level >= 2 {
        for (x, y) in LOOSE2 {
            s = s.replace(x, y);
        }
        s = drop_after_vowel(&s, b'r');
        s = drop_after_vowel(&s, b'h');
    }
    for (x, y) in LOOSE {
        s = s.replace(x, y);
    }
    if level >= 3 {
        let mut out = String::with_capacity(s.len());
        let mut in_vowel = false;
        for c in s.chars() {
            if is_vowel(c as u8) && c.is_ascii() {
                if !in_vowel {
                    out.push('a');
                }
                in_vowel = true;
            } else {
                out.push(c);
                in_vowel = false;
            }
        }
        s = out;
    }
    collapse_runs(&s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys() {
        assert_eq!(latin_key("Knh-om'"), "knhom");
        // expected values from engine/normalizer.py
        assert_eq!(loose_key("khnhoom", 1), "knhom");
        assert_eq!(loose_key("chhaeng", 1), "jenk");
        assert_eq!(loose_key("karr", 2), "ka");
        assert_eq!(loose_key("chom", 3), "jam");
        assert_eq!(loose_key("sronoskhyeahr", 2), "sronosker");
        assert_eq!(loose_key("phtheahwheah", 3), "ptavha");
    }
}
