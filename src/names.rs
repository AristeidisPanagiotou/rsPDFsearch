//! Deterministic document-name expansion for semantic filename search.
//!
//! A PDF's basename is indexed as a standalone trailing chunk whose text is an
//! expanded form of the stem: the original spelling, a lowercased and
//! accent-folded copy, separator-normalized tokens, and Greek→Latin
//! transliteration variants. This gives both the dense embedder and the
//! lexical FTS5 index multiple spellings to match against, so a Latin query
//! token (e.g. `taytoteta`) can hit a Greek-named file and the multilingual
//! embedder sees the real name instead of nothing.

use crate::db::normalize_for_fts;

/// Prefix marking a synthetic filename chunk / fallback candidate in result
/// snippets and traces (kept identical to the legacy fallback tier).
pub const FILENAME_MATCH_SNIPPET_PREFIX: &str = "[filename match]";

/// Max characters for one expanded filename chunk.
const MAX_EXPANDED_CHARS: usize = 600;

/// Expand a basename stem into a single space-joined alias string suitable for
/// indexing as a standalone filename chunk. Variants are deduplicated and
/// capped in length; the result is always non-empty for a non-empty stem.
pub fn expand_document_name(stem: &str) -> String {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut out: Vec<String> = Vec::new();
    let mut push = |s: String| {
        let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if !s.is_empty() && seen.insert(s.clone()) {
            out.push(s);
        }
    };

    let trimmed = stem.trim();
    push(trimmed.to_string());
    let lower = trimmed.to_lowercase();
    push(lower.clone());
    push(normalize_for_fts(&lower));

    // Separator-normalized tokens (underscores/hyphens/dots → spaces).
    let spaced: String = trimmed
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    push(spaced.clone());
    push(normalize_for_fts(&spaced.to_lowercase()));

    // Per-token Greek transliterations (only for tokens that contain Greek).
    for tok in tokenize(trimmed) {
        let folded = normalize_for_fts(&tok.to_lowercase());
        if folded.chars().any(is_greek) {
            for v in greek_translit_variants(&folded) {
                push(v);
            }
        }
    }

    let mut joined = out.join(" ");
    if joined.chars().count() > MAX_EXPANDED_CHARS {
        joined = joined.chars().take(MAX_EXPANDED_CHARS).collect();
    }
    joined
}

fn tokenize(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn is_greek(c: char) -> bool {
    ('α'..='ω').contains(&c) || ('Α'..='Ω').contains(&c)
}

/// Spelling-style Greek→Latin map (academic, letter-for-letter).
fn spelling_map(ch: char) -> Option<&'static str> {
    Some(match ch {
        'α' => "a",
        'β' => "b",
        'γ' => "g",
        'δ' => "d",
        'ε' => "e",
        'ζ' => "z",
        'η' => "e",
        'θ' => "th",
        'ι' => "i",
        'κ' => "k",
        'λ' => "l",
        'μ' => "m",
        'ν' => "n",
        'ξ' => "x",
        'ο' => "o",
        'π' => "p",
        'ρ' => "r",
        'σ' | 'ς' => "s",
        'τ' => "t",
        'υ' => "y",
        'φ' => "ph",
        'χ' => "ch",
        'ψ' => "ps",
        'ω' => "o",
        _ => return None,
    })
}

/// Phonemic-style single-letter map (modern pronunciation).
fn phonemic_map(ch: char) -> Option<&'static str> {
    Some(match ch {
        'α' => "a",
        'β' => "v",
        'γ' => "g",
        'δ' => "d",
        'ε' => "e",
        'ζ' => "z",
        'η' => "i",
        'θ' => "th",
        'ι' => "i",
        'κ' => "k",
        'λ' => "l",
        'μ' => "m",
        'ν' => "n",
        'ξ' => "x",
        'ο' => "o",
        'π' => "p",
        'ρ' => "r",
        'σ' | 'ς' => "s",
        'τ' => "t",
        'υ' => "i",
        'φ' => "f",
        'χ' => "ch",
        'ψ' => "ps",
        'ω' => "o",
        _ => return None,
    })
}

/// Digraph substitutions applied before the single-letter phonemic map.
const DIGRAPHS: &[(&str, &str)] = &[
    ("αυ", "af"),
    ("ευ", "ef"),
    ("ου", "ou"),
    ("αι", "e"),
    ("ει", "i"),
    ("οι", "i"),
    ("γγ", "ng"),
    ("γκ", "gk"),
    ("μπ", "b"),
    ("ντ", "d"),
    ("τσ", "ts"),
    ("τζ", "tz"),
];

fn apply_map(token: &str, map: fn(char) -> Option<&'static str>) -> String {
    let mut out = String::new();
    for ch in token.chars() {
        match map(ch) {
            Some(s) => out.push_str(s),
            None => out.push(ch),
        }
    }
    out
}

/// Up to two transliteration variants for one **folded**, lowercased Greek
/// token (spelling + phonemic). Non-Greek tokens yield nothing.
fn greek_translit_variants(folded_token: &str) -> Vec<String> {
    let mut variants = Vec::new();
    let spelling = apply_map(folded_token, spelling_map);
    if !spelling.is_empty() && spelling != folded_token {
        variants.push(spelling);
    }
    let mut phonemic = folded_token.to_string();
    for (dig, sub) in DIGRAPHS {
        phonemic = phonemic.replace(dig, sub);
    }
    let phonemic = apply_map(&phonemic, phonemic_map);
    if !phonemic.is_empty() && !variants.contains(&phonemic) && phonemic != folded_token {
        variants.push(phonemic);
    }
    variants
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greek_stem_expands_with_transliteration_variants() {
        let expanded = expand_document_name("Ταυτότητα 04-12-2025 15.16");
        // Original, folded Greek, and both transliteration styles.
        assert!(expanded.contains("Ταυτότητα"));
        assert!(expanded.contains("ταυτοτητα"), "{expanded}");
        assert!(expanded.contains("taytoteta"), "{expanded}");
        assert!(expanded.contains("taftotita"), "{expanded}");
        // Separator-normalized tokens survive.
        assert!(expanded.contains("04 12 2025"), "{expanded}");
        assert!(expanded.contains("15 16"), "{expanded}");
    }

    #[test]
    fn latin_stem_is_normalized_without_fake_aliases() {
        let expanded = expand_document_name("solar_pv_systems");
        assert!(expanded.contains("solar_pv_systems"), "{expanded}");
        assert!(expanded.contains("solar pv systems"), "{expanded}");
        assert!(!expanded.contains("taytoteta"), "{expanded}");
    }

    #[test]
    fn mixed_stem_keeps_both_scripts() {
        let expanded = expand_document_name("Δελτίο ID 2025");
        assert!(expanded.contains("δελτιο"), "{expanded}");
        assert!(expanded.contains("deltio"), "{expanded}");
        assert!(expanded.contains("id"), "{expanded}");
    }

    #[test]
    fn alias_free_greek_stem_keeps_only_orthographic_variants() {
        let expanded = expand_document_name("α α α α α");
        assert!(expanded.chars().count() <= MAX_EXPANDED_CHARS);
        // Same token repeated → a single variant.
        assert_eq!(expanded.matches('a').count(), 1, "{expanded}");
    }

    #[test]
    fn empty_stem_expands_empty() {
        assert_eq!(expand_document_name(""), "");
        assert_eq!(expand_document_name("   "), "");
    }
}
