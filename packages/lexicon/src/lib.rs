#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Embedded English word list for OCR quality checks and dehyphenation.
//!
//! The list is SCOWL size 60 (American and British spellings), lowercased,
//! with possessive `'s` forms folded into their base word.

use std::sync::OnceLock;

/// Newline-separated, byte-sorted, deduplicated lowercase words.
const WORDS: &str = include_str!("../data/words.txt");

fn words() -> &'static [&'static str] {
    static INDEX: OnceLock<Vec<&'static str>> = OnceLock::new();
    INDEX.get_or_init(|| WORDS.lines().collect())
}

/// Number of words in the list.
#[must_use]
pub fn len() -> usize {
    words().len()
}

/// Whether the list is empty (never, for the embedded list).
#[must_use]
pub fn is_empty() -> bool {
    words().is_empty()
}

/// Whether `word` is an English word, ignoring case, surrounding punctuation
/// and a trailing possessive (`'s` / `’s`).
#[must_use]
pub fn is_word(word: &str) -> bool {
    let trimmed = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’');
    let trimmed = trimmed.trim_matches(|c| c == '\'' || c == '’');
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.replace('’', "'").to_lowercase();
    let base = lower.strip_suffix("'s").unwrap_or(&lower);
    contains(base) || contains(&lower)
}

fn contains(word: &str) -> bool {
    words().binary_search(&word).is_ok()
}

/// Whether `word` consists of letters (and apostrophes/hyphens) only, i.e.
/// whether a dictionary check is meaningful for it.
#[must_use]
pub fn is_alphabetic(word: &str) -> bool {
    let trimmed = word.trim_matches(|c: char| !c.is_alphanumeric());
    !trimmed.is_empty()
        && trimmed
            .chars()
            .all(|c| c.is_alphabetic() || c == '\'' || c == '’' || c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_is_sorted_for_binary_search() {
        assert!(words().windows(2).all(|pair| pair[0] < pair[1]));
        assert!(len() > 80_000);
    }

    #[test]
    fn recognizes_words_ignoring_case_and_punctuation() {
        for word in [
            "the",
            "The",
            "lighthouse,",
            "\"Hello!\"",
            "colour",
            "color",
            "captain's",
            "don't",
        ] {
            assert!(is_word(word), "{word}");
        }
    }

    #[test]
    fn rejects_ocr_garbage() {
        for word in ["1ighthouse", "tbe", "qzxv", "", "...", "rn0ther"] {
            assert!(!is_word(word), "{word}");
        }
    }

    #[test]
    fn alphabetic_check() {
        assert!(is_alphabetic("well-known"));
        assert!(!is_alphabetic("142"));
        assert!(!is_alphabetic("—"));
    }
}
