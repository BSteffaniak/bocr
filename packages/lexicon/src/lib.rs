#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Embedded English word list for OCR quality checks and dehyphenation.
//!
//! The list is SCOWL size 60 (American and British spellings), lowercased,
//! with possessive `'s` forms folded into their base word.
//!
//! [`assess_word`] and [`assess_line`] score how plausible OCR'd text is (dictionary,
//! numbers, Roman numerals, names spelled like English, typical OCR damage), so garbled
//! lines can be detected and the better of several readings chosen.

use std::sync::OnceLock;

mod plausibility;

pub use plausibility::{
    CONFIDENT_WORD, DONE_SUSPECT_FRACTION, IMPLAUSIBLE_WORD, LineAssessment,
    MAX_SUSPECT_LINES_DONE, SUSPECT_LINE_BADNESS, SUSPECT_LINE_CONFIDENCE, UNCONFIDENT_WORD,
    WordAssessment, WordKind, assess_line, assess_word, text_is_clean,
};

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

/// Exact-membership test: a lookup in the hash table of the word list (64-bit FNV-1a; a
/// collision with a non-word is ~1e-14 likely per lookup).
fn contains(word: &str) -> bool {
    table().contains(fnv(word.bytes()))
}

/// FNV-1a over bytes (0 is remapped: it marks empty table slots).
fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    let hash = bytes
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    hash.max(1)
}

/// Open-addressing set of word hashes (linear probing, load below 0.7): one or two cache
/// lines per lookup instead of a binary search's ~17 over the whole list.
struct Table {
    slots: Vec<u64>,
    mask: usize,
}

impl Table {
    fn new(hashes: impl ExactSizeIterator<Item = u64>) -> Self {
        let capacity = (hashes.len() * 3 / 2).next_power_of_two().max(16);
        let mut table = Self {
            slots: vec![0; capacity],
            mask: capacity - 1,
        };
        for hash in hashes {
            let mut index = table.index(hash);
            while table.slots[index] != 0 && table.slots[index] != hash {
                index = (index + 1) & table.mask;
            }
            table.slots[index] = hash;
        }
        table
    }

    #[allow(clippy::cast_possible_truncation)] // masked to the table size
    const fn index(&self, hash: u64) -> usize {
        (hash ^ (hash >> 29)) as usize & self.mask
    }

    fn contains(&self, hash: u64) -> bool {
        let mut index = self.index(hash);
        loop {
            match self.slots[index] {
                0 => return false,
                slot if slot == hash => return true,
                _ => index = (index + 1) & self.mask,
            }
        }
    }
}

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| Table::new(words().iter().map(|word| fnv(word.bytes()))))
}

/// Whether the concatenation of `parts` is a word, without allocating.
fn contains_parts(parts: &[&[u8]]) -> bool {
    table().contains(fnv(parts.iter().flat_map(|part| part.iter().copied())))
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
    fn list_is_sorted_and_fully_indexed() {
        assert!(words().windows(2).all(|pair| pair[0] < pair[1]));
        assert!(len() > 80_000);
        assert!(words().iter().all(|word| contains(word)));
        assert!(!contains("qzxvk") && !contains(""));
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
