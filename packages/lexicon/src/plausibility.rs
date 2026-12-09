//! Plausibility of OCR'd English text, per word and per line.
//!
//! OCR errors on real phone photos rarely produce random strings: they produce near-words
//! (`tbe`, `rnorning`), letter/digit mixes (`tl1e`, `1ighthouse`), stray symbols (`~`, `|`,
//! `_`), broken case (`tHe`) and fragments. Real text, on the other hand, contains many words
//! a dictionary does not know: names, places, numbers, Roman numerals, dialogue punctuation.
//! [`assess_word`] separates the two:
//!
//! * dictionary words, numbers (`1847`, `14th`, `3s.`), Roman numerals and common
//!   punctuation tokens are plausible;
//! * unknown words are scored with a character-trigram model of the word list (English
//!   spelling): capitalized unknown words that spell like English are taken as names;
//! * near-misses of dictionary words under typical OCR confusions (`rn`/`m`, `h`/`b`,
//!   `l`/`1`, `e`/`c`, ...) are implausible, as are letter/digit mixes, symbols inside words
//!   and mixed case.
//!
//! [`assess_line`] combines the word scores with the recognizer's word confidences into a
//! line score and a `suspect` flag (see [`SUSPECT_LINE_BADNESS`]).

use std::sync::OnceLock;

/// Alphabet of the trigram model: `a`-`z` plus a word-boundary symbol.
const SYMBOLS: usize = 27;
const BOUNDARY: usize = 26;

/// Average trigram log-probability (natural log) at which an unknown lowercase word scores
/// 0.5.
const NGRAM_MIDPOINT: f32 = -2.65;
/// Average trigram log-probability spread of the logistic mapping to a score.
const NGRAM_SPREAD: f32 = 0.35;
/// Score bonus for capitalized unknown words (names are often unusual spellings).
const NAME_BONUS: f32 = 0.6;
/// Fewest letters of a name a clean line vouches for (see [`assess_line`]).
const MIN_NAME_LETTERS: usize = 4;
/// Lowest word confidence (0-100) of a name a clean line vouches for: garbage that happens
/// to be capitalized ("Eypvesias") is read with near-zero confidence, real names with 70+.
pub const NAME_CONFIDENCE: f32 = 65.0;
/// Score a vouched-for name gets.
const VOUCHED_NAME: f32 = 0.9;

/// Word confidence (0-100) below which a word's goodness starts to drop.
pub const CONFIDENT_WORD: f32 = 60.0;
/// Word confidence (0-100) at which a word's goodness bottoms out at
/// [`LOW_CONFIDENCE_FACTOR`] of its plausibility.
pub const UNCONFIDENT_WORD: f32 = 20.0;
const LOW_CONFIDENCE_FACTOR: f32 = 0.35;

/// A line is suspect when more than this fraction of its characters are in implausible or
/// unconfident words (see [`LineAssessment::badness`]).
pub const SUSPECT_LINE_BADNESS: f32 = 0.12;
/// A line whose mean word confidence is below this is suspect regardless of its words.
pub const SUSPECT_LINE_CONFIDENCE: f32 = 45.0;
/// A word scoring below this counts as implausible.
pub const IMPLAUSIBLE_WORD: f32 = 0.35;

/// A page's text is clean enough to stop asking for it when at most this fraction of its
/// lines is suspect (see [`text_is_clean`]).
pub const DONE_SUSPECT_FRACTION: f32 = 0.05;
/// Most suspect lines a page may have and still be clean (see [`text_is_clean`]).
pub const MAX_SUSPECT_LINES_DONE: u32 = 1;

/// Whether a page's text is clean enough to call done.
///
/// The text has `lines` lines, `suspect` of them suspect; it is clean with at least one
/// line, at most [`MAX_SUSPECT_LINES_DONE`] suspect lines and at most
/// [`DONE_SUSPECT_FRACTION`] of the lines.
#[must_use]
pub fn text_is_clean(lines: u32, suspect: u32) -> bool {
    #[allow(clippy::cast_precision_loss)] // line counts are small
    let fraction = suspect as f32 / lines.max(1) as f32;
    lines > 0 && suspect <= MAX_SUSPECT_LINES_DONE && fraction <= DONE_SUSPECT_FRACTION
}

/// What a token looks like.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WordKind {
    /// A dictionary word.
    Word,
    /// A number, date, ordinal, amount or similar (`1847`, `14th`, `3s.`).
    Number,
    /// A valid Roman numeral (`XII`, `xiv`).
    Roman,
    /// An unknown capitalized word that spells like English (likely a name).
    Name,
    /// An unknown word scored by spelling alone.
    Unknown,
    /// A common punctuation token (`—`, `&`, `...`).
    Punctuation,
    /// Typical OCR damage: letter/digit mix, symbols, broken case, or a dictionary word
    /// under a typical OCR confusion.
    Junk,
}

/// Plausibility of one token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordAssessment {
    /// 0-1, higher is more plausible.
    pub score: f32,
    /// What the token looks like.
    pub kind: WordKind,
}

impl WordAssessment {
    const fn new(score: f32, kind: WordKind) -> Self {
        Self { score, kind }
    }
}

/// Plausibility of one OCR line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LineAssessment {
    /// 0-1 (higher is better): `1 - badness`.
    pub score: f32,
    /// Fraction of the line's characters in implausible or unconfident words, 0-1.
    pub badness: f32,
    /// Number of words.
    pub words: u32,
    /// Number of words scoring below [`IMPLAUSIBLE_WORD`].
    pub implausible_words: u32,
    /// Number of words that look like OCR damage ([`WordKind::Junk`] with letters or
    /// digits: near-misses of dictionary words, letter/digit mixes, broken case, a lone
    /// digit among words).
    pub damaged_words: u32,
    /// Mean word confidence 0-100.
    pub mean_confidence: f32,
    /// Whether the line is probably misread: a damaged word, badness above
    /// [`SUSPECT_LINE_BADNESS`] or mean confidence below [`SUSPECT_LINE_CONFIDENCE`].
    pub suspect: bool,
}

struct Model {
    /// `ln P(c | a b)` for each trigram index `(a * 27 + b) * 27 + c`.
    log_prob: Vec<f32>,
}

const fn symbol(c: char) -> Option<usize> {
    match c {
        'a'..='z' => Some(c as usize - 'a' as usize),
        _ => None,
    }
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let mut trigrams = vec![0_u32; SYMBOLS * SYMBOLS * SYMBOLS];
        let mut bigrams = vec![0_u32; SYMBOLS * SYMBOLS];
        let mut symbols = Vec::with_capacity(32);
        for word in crate::words() {
            symbols.clear();
            symbols.push(BOUNDARY);
            symbols.push(BOUNDARY);
            let mut valid = true;
            for c in word.chars() {
                match symbol(c) {
                    Some(s) => symbols.push(s),
                    None if c == '\'' => {}
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }
            symbols.push(BOUNDARY);
            for window in symbols.windows(3) {
                trigrams[(window[0] * SYMBOLS + window[1]) * SYMBOLS + window[2]] += 1;
                bigrams[window[0] * SYMBOLS + window[1]] += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)] // counts are far below 2^24
        let log_prob = trigrams
            .iter()
            .enumerate()
            .map(|(index, count)| {
                let context = bigrams[index / SYMBOLS] as f32;
                ((*count as f32 + 0.05) / 0.05f32.mul_add(SYMBOLS as f32, context)).ln()
            })
            .collect();
        Model { log_prob }
    })
}

/// Mean trigram log-probability of a lowercase ASCII word (with boundaries), or `None` for
/// words with other characters.
fn spelling(word: &str) -> Option<f32> {
    let model = model();
    let mut previous = (BOUNDARY, BOUNDARY);
    let mut sum = 0.0;
    let mut count = 0_u16;
    for c in word
        .chars()
        .filter(|c| *c != '\'')
        .chain(std::iter::once('$'))
    {
        let s = if c == '$' { BOUNDARY } else { symbol(c)? };
        sum += model.log_prob[(previous.0 * SYMBOLS + previous.1) * SYMBOLS + s];
        count += 1;
        previous = (previous.1, s);
    }
    Some(sum / f32::from(count.max(1)))
}

/// Logistic mapping of a spelling log-probability to 0-1.
fn spelling_score(log_prob: f32) -> f32 {
    1.0 / (1.0 + (-(log_prob - NGRAM_MIDPOINT) / NGRAM_SPREAD).exp())
}

/// Whether `word` (ASCII letters) is a valid Roman numeral in one case.
fn is_roman(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    if lower.is_empty()
        || lower.len() > 9
        || !(word == lower || word == word.to_ascii_uppercase())
        || !lower.chars().all(|c| "ivxlcdm".contains(c))
    {
        return false;
    }
    let value = |c: char| match c {
        'i' => 1,
        'v' => 5,
        'x' => 10,
        'l' => 50,
        'c' => 100,
        'd' => 500,
        _ => 1000,
    };
    let mut total = 0_u32;
    let chars: Vec<u32> = lower.chars().map(value).collect();
    for (index, current) in chars.iter().enumerate() {
        if chars.get(index + 1).is_some_and(|next| next > current) {
            total = total.wrapping_sub(*current);
        } else {
            total = total.wrapping_add(*current);
        }
    }
    total > 0 && total < 4000 && to_roman_lower(total) == lower
}

fn to_roman_lower(mut value: u32) -> String {
    const TABLE: [(u32, &str); 13] = [
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ];
    let mut out = String::new();
    for (unit, text) in TABLE {
        while value >= unit {
            out.push_str(text);
            value -= unit;
        }
    }
    out
}

/// Character confusions OCR makes on print (applied in both directions).
const CONFUSIONS: &[(&str, &str)] = &[
    ("rn", "m"),
    ("in", "m"),
    ("ni", "m"),
    ("cl", "d"),
    ("li", "h"),
    ("ii", "u"),
    ("ii", "n"),
    ("vv", "w"),
    ("b", "h"),
    ("c", "e"),
    ("l", "i"),
    ("t", "f"),
    ("n", "u"),
    ("a", "o"),
    ("e", "o"),
    ("s", "a"),
    ("tl", "d"),
    ("ri", "n"),
    ("y", "v"),
    ("j", "i"),
    ("rn", "in"),
    ("c", "o"),
    ("cl", "el"),
];

/// Whether lowercase `word` turns into a dictionary word under one OCR confusion (either
/// direction).
fn near_miss(word: &str) -> bool {
    let bytes = word.as_bytes();
    let both = CONFUSIONS
        .iter()
        .flat_map(|&(from, to)| [(from, to), (to, from)]);
    for (from, to) in both {
        let mut start = 0;
        while let Some(found) = word[start..].find(from) {
            let at = start + found;
            let (head, tail) = (&bytes[..at], &bytes[at + from.len()..]);
            let length = head.len() + to.len() + tail.len();
            if length > 1 && crate::contains_parts(&[head, to.as_bytes(), tail]) {
                return true;
            }
            start = at + from.len();
        }
    }
    false
}

/// Punctuation tokens that occur on their own in prose.
const PUNCTUATION_TOKENS: &[&str] = &[
    "\u{2014}", "\u{2013}", "-", "--", "&", "*", "...", "\u{2026}", "\"", "'", "\u{201c}",
    "\u{201d}", "\u{2018}", "\u{2019}", "(", ")", ";", ":", "!", "?", ",", ".", "§", "†",
];

const fn is_edge_punctuation(c: char) -> bool {
    matches!(
        c,
        '"' | '\''
            | '\u{2018}'
            | '\u{2019}'
            | '\u{201c}'
            | '\u{201d}'
            | ','
            | '.'
            | ';'
            | ':'
            | '!'
            | '?'
            | '('
            | ')'
            | '['
            | ']'
            | '\u{2014}'
            | '\u{2013}'
            | '-'
            | '\u{2026}'
            | '*'
    )
}

/// Whether a number-like core is plausible: digits with separators, optional currency or
/// percent, and an optional short letter suffix (`14th`, `1840s`, `3s`, `6d`).
fn is_number(core: &str) -> bool {
    let core = core
        .trim_start_matches(['$', '£', '€', '#'])
        .trim_end_matches('%');
    let digits_end = core
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_digit() || matches!(c, ',' | '.' | ':' | '/')))
        .map_or(core.len(), |(index, _)| index);
    let (number, suffix) = core.split_at(digits_end);
    if !number.starts_with(|c: char| c.is_ascii_digit())
        || !number.ends_with(|c: char| c.is_ascii_digit())
    {
        return false;
    }
    let lower = suffix.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "" | "st" | "nd" | "rd" | "th" | "s" | "d" | "am" | "pm" | "m" | "km" | "lb" | "ft"
    )
}

/// The word of `word,1` / `word.12` / `word’1`: a footnote reference set as a superscript
/// that OCR read inline after the word's punctuation.
fn footnoted(core: &str) -> Option<&str> {
    let digits = core.len() - core.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    if !(1..=2).contains(&digits) {
        return None;
    }
    let head = &core[..core.len() - digits];
    let word = head.trim_end_matches(is_edge_punctuation);
    (word.len() < head.len() && word.chars().count() >= 2 && word.chars().all(char::is_alphabetic))
        .then_some(word)
}

/// Plausibility of one alphabetic core (letters and apostrophes only, non-empty).
fn assess_letters(core: &str) -> WordAssessment {
    let letters = core.chars().filter(|c| c.is_alphabetic()).count();
    let lower = core.to_lowercase();
    let first_upper = core.chars().next().is_some_and(char::is_uppercase);
    let rest_lower = core.chars().skip(1).all(|c| !c.is_uppercase());
    let all_upper = core.chars().all(|c| !c.is_lowercase());
    if letters == 1 {
        // Single letters: the dictionary has all of them, prose uses few.
        return match core {
            "a" | "A" | "I" | "O" | "o" => WordAssessment::new(1.0, WordKind::Word),
            _ if first_upper => WordAssessment::new(0.6, WordKind::Unknown),
            _ => WordAssessment::new(0.2, WordKind::Junk),
        };
    }
    let case_ok = rest_lower || all_upper || has_name_prefix(core);
    if !case_ok {
        return WordAssessment::new(0.1, WordKind::Junk);
    }
    if crate::is_word(core) {
        return WordAssessment::new(1.0, WordKind::Word);
    }
    if core.is_ascii() && is_roman(core) && (all_upper || letters <= 4) {
        return WordAssessment::new(0.9, WordKind::Roman);
    }
    if lower.is_ascii() && stray_q(&lower) {
        return WordAssessment::new(0.08, WordKind::Junk);
    }
    if lower.is_ascii() && near_miss(&lower) {
        // A long capitalized word one confusion away from a dictionary word is as likely
        // a name ("Nyssa") as damage; it stays implausible unless its line vouches for it
        // (see [`assess_line`]).
        if first_upper && rest_lower && letters > MIN_NAME_LETTERS {
            return WordAssessment::new(0.3, WordKind::Name);
        }
        return WordAssessment::new(0.08, WordKind::Junk);
    }
    let Some(log_prob) = spelling(&lower) else {
        // Accented or non-Latin letters: rare in English prose, not damage per se.
        return WordAssessment::new(0.5, WordKind::Unknown);
    };
    let score = spelling_score(log_prob);
    if first_upper && letters >= 3 {
        let score = (NAME_BONUS * (1.0 - score))
            .mul_add(score.sqrt(), score)
            .min(1.0);
        WordAssessment::new(score, WordKind::Name)
    } else {
        WordAssessment::new(score, WordKind::Unknown)
    }
}

/// Whether a (non-dictionary) lowercase word has a `q` not followed by `u`: English
/// spells `qu`; a final or inner `q` is a misread `d`/`g` ("faileq", "attentjq").
fn stray_q(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    bytes
        .iter()
        .enumerate()
        .any(|(index, byte)| *byte == b'q' && bytes.get(index + 1) != Some(&b'u'))
}

/// Whether a word ends in doubled clause punctuation (`extre,,`, `word;,`): print never
/// sets two commas or semicolons in a row; OCR reads specks or a cut word end that way.
fn doubled_punctuation(token: &str) -> bool {
    let tail: Vec<char> = token
        .chars()
        .rev()
        .take_while(|c| !c.is_alphanumeric())
        .collect();
    tail.windows(2)
        .any(|pair| matches!(pair[0], ',' | ';') && matches!(pair[1], ',' | ';'))
}

/// `McX`, `MacX`, `O'X`, `D'X` style names.
fn has_name_prefix(core: &str) -> bool {
    let tail = core
        .strip_prefix("Mc")
        .or_else(|| core.strip_prefix("Mac"))
        .or_else(|| core.strip_prefix("O'"))
        .or_else(|| core.strip_prefix("O\u{2019}"))
        .or_else(|| core.strip_prefix("D'"));
    tail.is_some_and(|tail| {
        tail.chars().next().is_some_and(char::is_uppercase)
            && tail.chars().skip(1).all(char::is_lowercase)
    })
}

/// Fast path without allocation: a plain ASCII word of 2-32 letters in lowercase, title case
/// or all caps that is in the dictionary.
fn known_ascii_word(core: &str) -> Option<WordAssessment> {
    let bytes = core.as_bytes();
    if !(2..=32).contains(&bytes.len()) || !bytes.iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    let rest_lower = bytes[1..].iter().all(u8::is_ascii_lowercase);
    let all_upper = bytes.iter().all(u8::is_ascii_uppercase);
    if !(rest_lower || all_upper) {
        return None;
    }
    let mut buffer = [0_u8; 32];
    for (out, byte) in buffer.iter_mut().zip(bytes) {
        *out = byte.to_ascii_lowercase();
    }
    let lower = std::str::from_utf8(&buffer[..bytes.len()]).ok()?;
    crate::contains(lower).then_some(WordAssessment::new(1.0, WordKind::Word))
}

/// Plausibility of one OCR token (a whitespace-separated word, punctuation included).
#[must_use]
pub fn assess_word(token: &str) -> WordAssessment {
    let core = token.trim_matches(|c: char| c.is_whitespace() || is_edge_punctuation(c));
    if let Some(assessment) = known_ascii_word(core) {
        return assessment;
    }
    let token = token.trim();
    if token.is_empty() {
        return WordAssessment::new(0.0, WordKind::Junk);
    }
    if !core.is_empty() && doubled_punctuation(token) {
        return WordAssessment::new(0.1, WordKind::Junk);
    }
    if core.is_empty() {
        let plausible = PUNCTUATION_TOKENS.contains(&token)
            || token.chars().all(|c| matches!(c, '.' | '\u{2026}'))
            || (token.chars().count() <= 2 && token.chars().all(is_edge_punctuation));
        return if plausible {
            WordAssessment::new(0.9, WordKind::Punctuation)
        } else {
            WordAssessment::new(0.15, WordKind::Junk)
        };
    }
    // Possessives and contractions are handled by the dictionary; strip a trailing `'s`
    // for the shape checks below.
    let core = core
        .strip_suffix("'s")
        .or_else(|| core.strip_suffix("\u{2019}s"))
        .filter(|base| !base.is_empty())
        .unwrap_or(core);
    if core.chars().any(|c| c.is_ascii_digit()) {
        if let Some(word) = footnoted(core) {
            return assess_word(word);
        }
        return if is_number(core) {
            WordAssessment::new(1.0, WordKind::Number)
        } else {
            WordAssessment::new(0.05, WordKind::Junk)
        };
    }
    // Compounds and em-dash joins: every part must be plausible.
    if core.contains(['-', '\u{2014}', '\u{2013}']) {
        let parts: Vec<&str> = core
            .split(['-', '\u{2014}', '\u{2013}'])
            .filter(|part| !part.is_empty())
            .collect();
        if parts.is_empty() {
            return WordAssessment::new(0.15, WordKind::Junk);
        }
        return parts
            .into_iter()
            .map(assess_word)
            .min_by(|a, b| a.score.total_cmp(&b.score))
            .unwrap_or(WordAssessment::new(0.15, WordKind::Junk));
    }
    // Initials and abbreviations: `J.`, `Q.`, `U.S.`, `Mr.`.
    if core.contains('.') {
        let parts: Vec<&str> = core.split('.').collect();
        if parts.iter().all(|part| part.chars().count() <= 3) {
            return WordAssessment::new(0.8, WordKind::Name);
        }
        return WordAssessment::new(0.15, WordKind::Junk);
    }
    if !core
        .chars()
        .all(|c| c.is_alphabetic() || matches!(c, '\'' | '\u{2019}' | '\u{2018}'))
    {
        return WordAssessment::new(0.05, WordKind::Junk);
    }
    let normalized = core.replace(['\u{2019}', '\u{2018}'], "'");
    if normalized.starts_with('\'') || normalized.ends_with('\'') {
        let trimmed = normalized.trim_matches('\'');
        if trimmed.is_empty() {
            return WordAssessment::new(0.15, WordKind::Junk);
        }
        return assess_letters(trimmed);
    }
    assess_letters(&normalized)
}

#[allow(clippy::cast_precision_loss)] // character counts are small
fn weight(token: &str) -> f32 {
    let count = if token.is_ascii() {
        token.bytes().filter(u8::is_ascii_alphanumeric).count()
    } else {
        token.chars().filter(|c| c.is_alphanumeric()).count()
    };
    count.max(1) as f32
}

/// How much of a word's plausibility survives its confidence (1 at [`CONFIDENT_WORD`] and
/// above, [`LOW_CONFIDENCE_FACTOR`] at [`UNCONFIDENT_WORD`] and below).
fn confidence_factor(confidence: f32) -> f32 {
    let t = ((confidence - UNCONFIDENT_WORD) / (CONFIDENT_WORD - UNCONFIDENT_WORD)).clamp(0.0, 1.0);
    (1.0 - LOW_CONFIDENCE_FACTOR).mul_add(t, LOW_CONFIDENCE_FACTOR)
}

/// Assesses one OCR line from its words and their confidences (0-100).
///
/// Each word's goodness is its [`assess_word`] score times a confidence factor; the line's
/// badness is the character-weighted mean of `1 - goodness`. A lone digit between words is
/// damage (`2` for `a`) unless it reads as a footnote reference or a numbering
/// (`wealth, 1 the`, `1 Corinthians`, `chapter 7,`). Capitalized words that are not in the
/// dictionary ([`WordKind::Name`], at least 4 letters, confidence at least
/// [`NAME_CONFIDENCE`]) count as plausible names when the rest of the line vouches for
/// them: every other word plausible and not damaged, and at least as many other words as
/// names (Greek and Russian names spell unlike English: "Nazianzus", "Evdokimov"). The line
/// is suspect when a word looks damaged ([`LineAssessment::damaged_words`]), the badness
/// exceeds [`SUSPECT_LINE_BADNESS`] or the mean confidence is below
/// [`SUSPECT_LINE_CONFIDENCE`]. An empty line is suspect.
#[must_use]
pub fn assess_line<'a>(words: impl IntoIterator<Item = (&'a str, f32)>) -> LineAssessment {
    let words: Vec<(&str, f32)> = words.into_iter().collect();
    if words.is_empty() {
        return LineAssessment {
            score: 0.0,
            badness: 1.0,
            suspect: true,
            ..LineAssessment::default()
        };
    }
    let mut assessed: Vec<WordAssessment> = words
        .iter()
        .enumerate()
        .map(|(index, (text, _))| {
            let assessment = assess_word(text);
            let before = index.checked_sub(1).map(|prev| words[prev].0);
            let after = words.get(index + 1).map(|(next, _)| *next);
            if assessment.kind == WordKind::Number && is_stray_digit(before, text, after) {
                WordAssessment::new(0.1, WordKind::Junk)
            } else {
                assessment
            }
        })
        .collect();
    vouch_for_names(&words, &mut assessed);
    let (mut total, mut bad, mut confidence) = (0.0, 0.0, 0.0);
    let (mut implausible, mut damaged) = (0_u32, 0_u32);
    for ((text, word_confidence), assessment) in words.iter().zip(&assessed) {
        let w = weight(text);
        let goodness = assessment.score * confidence_factor(*word_confidence);
        total += w;
        bad = w.mul_add(1.0 - goodness, bad);
        confidence += word_confidence;
        implausible += u32::from(assessment.score < IMPLAUSIBLE_WORD);
        damaged +=
            u32::from(assessment.kind == WordKind::Junk && text.chars().any(char::is_alphanumeric));
    }
    let count = u32::try_from(words.len()).unwrap_or(u32::MAX);
    #[allow(clippy::cast_precision_loss)] // word counts are small
    let mean_confidence = confidence / words.len() as f32;
    let badness = (bad / total).clamp(0.0, 1.0);
    LineAssessment {
        score: 1.0 - badness,
        badness,
        words: count,
        implausible_words: implausible,
        damaged_words: damaged,
        mean_confidence,
        suspect: badness > SUSPECT_LINE_BADNESS
            || mean_confidence < SUSPECT_LINE_CONFIDENCE
            || damaged > 0,
    }
}

/// Raises confident capitalized names to [`VOUCHED_NAME`] when the rest of the line is
/// clean (see [`assess_line`]).
fn vouch_for_names(words: &[(&str, f32)], assessed: &mut [WordAssessment]) {
    let is_candidate = |(text, confidence): &(&str, f32), assessment: &WordAssessment| {
        assessment.kind == WordKind::Name
            && *confidence >= NAME_CONFIDENCE
            && text.chars().filter(|c| c.is_alphabetic()).count() >= MIN_NAME_LETTERS
    };
    let mut names = 0_usize;
    let mut others = 0_usize;
    for (word, assessment) in words.iter().zip(assessed.iter()) {
        if is_candidate(word, assessment) {
            names += 1;
        } else if assessment.score < IMPLAUSIBLE_WORD
            || (assessment.kind == WordKind::Junk && word.0.chars().any(char::is_alphanumeric))
            || word.1 < NAME_CONFIDENCE
        {
            return;
        } else {
            others += 1;
        }
    }
    if names == 0 || others < names {
        return;
    }
    for (word, assessment) in words.iter().zip(assessed.iter_mut()) {
        if is_candidate(word, assessment) {
            assessment.score = assessment.score.max(VOUCHED_NAME);
        }
    }
}

/// Whether `text` (a number) is a lone digit inside running words (`walk away like 2
/// dog`, `“1 believe`): OCR's reading of `a` or `I`, not a number. A digit at a line end
/// needs its one neighbour to be a word.
fn is_stray_digit(before: Option<&str>, text: &str, after: Option<&str>) -> bool {
    let core = text.trim_matches(is_edge_punctuation);
    if core.len() != 1 || !core.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let wordish = |text: &str| {
        let core = text.trim_matches(is_edge_punctuation);
        !core.is_empty() && core.chars().all(char::is_alphabetic)
    };
    // A footnote reference after punctuation ("wealth, 1 the"), a numbering after a
    // capitalized word ("Corinthians 7", "Chapter 7") or before one ("1 Corinthians"), or
    // a number closing a clause ("chapter 7, shows") is a number, not a misread letter.
    let after_punctuation =
        before.is_some_and(|before| before.ends_with(is_edge_punctuation) && wordish(before));
    let capitalized = |text: &str| {
        text.trim_matches(is_edge_punctuation)
            .chars()
            .next()
            .is_some_and(char::is_uppercase)
    };
    let numbering = before.is_some_and(|before| {
        capitalized(before)
            || NUMBERING_WORDS.contains(
                &before
                    .trim_matches(is_edge_punctuation)
                    .to_lowercase()
                    .as_str(),
            )
    }) || after.is_some_and(capitalized);
    if after_punctuation || numbering || text.ends_with(is_edge_punctuation) {
        return false;
    }
    match (before, after) {
        (Some(before), Some(after)) => wordish(before) && wordish(after),
        (None, Some(word)) | (Some(word), None) => wordish(word),
        (None, None) => false,
    }
}

/// Words a lone number may follow.
const NUMBERING_WORDS: &[&str] = &[
    "chapter", "chapters", "verse", "verses", "page", "pages", "part", "book", "volume", "vol",
    "no", "number", "homily", "homilies", "psalm", "psalms", "section", "act", "canto", "line",
    "lines", "figure", "fig", "table", "note", "notes", "letter", "sermon", "sermons",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_prose_tokens_are_plausible() {
        for token in [
            "the",
            "harbour,",
            "\u{201c}You",
            "course,\u{201d}",
            "Halloran",
            "Ferrand",
            "Pettigrew,",
            "Ashcombe",
            "1847,",
            "14th",
            "3s.",
            "6d.",
            "XII",
            "xiv",
            "forty-two",
            "muddle\u{2014}papers",
            "\u{2014}",
            "Mrs.",
            "J.",
            "wouldn\u{2019}t",
            "surveyor\u{2019}s",
            "SOUNDINGS.",
            "McAllister",
            "I",
            "a",
        ] {
            let assessment = assess_word(token);
            assert!(assessment.score >= 0.6, "{token}: {assessment:?}");
        }
    }

    #[test]
    fn ocr_damage_is_implausible() {
        for token in [
            "tl1e",
            "1ighthouse",
            "rn0ther",
            "tbe",
            "rnorning",
            "tHe",
            "extre,,",
            "faileq",
            "attentjq",
            "~",
            "_",
            "|",
            "wo~rd",
            "qzxv",
            "lbe",
            "rnade",
            "j",
            "}",
        ] {
            let assessment = assess_word(token);
            assert!(
                assessment.score < IMPLAUSIBLE_WORD,
                "{token}: {assessment:?}"
            );
        }
    }

    #[test]
    fn roman_numerals() {
        assert!(is_roman("XIV"));
        assert!(is_roman("xix"));
        assert!(!is_roman("IIII"));
        assert!(!is_roman("XiV"));
        assert!(!is_roman("VX"));
    }

    #[test]
    fn lines() {
        let clean = assess_line(
            "He thought of his sister, who had written again to ask when"
                .split(' ')
                .map(|w| (w, 92.0)),
        );
        assert!(!clean.suspect, "{clean:?}");
        let names = assess_line(
            "\u{201c}Is it far to Kestrel Bay?\u{201d} Tobias asked Mrs. Halloran."
                .split(' ')
                .map(|w| (w, 88.0)),
        );
        assert!(!names.suspect, "{names:?}");
        let garbled = assess_line(
            "Tl1e rnorning carne s1owly ovcr tbe watcr, aud"
                .split(' ')
                .map(|w| (w, 70.0)),
        );
        assert!(garbled.suspect, "{garbled:?}");
        let stray = assess_line("walk away like 2 dog".split(' ').map(|w| (w, 90.0)));
        assert!(stray.suspect && stray.damaged_words == 1, "{stray:?}");
        let year = assess_line("in 1847 the harbour".split(' ').map(|w| (w, 90.0)));
        assert!(!year.suspect, "{year:?}");
        let near_miss = assess_line(
            "are eating properiy. I told her you are not."
                .split(' ')
                .map(|w| (w, 90.0)),
        );
        assert!(near_miss.suspect, "{near_miss:?}");
        let greek = assess_line(
            "Basil of Caesarea, St Gregory of Nazianzus, St Gregory of Nyssa. The"
                .split(' ')
                .map(|w| (w, 92.0)),
        );
        assert!(!greek.suspect, "{greek:?}");
        let russian = assess_line(
            "Paul Evdokimov.\u{201d} The former sets forth briefly the history of Christian"
                .split(' ')
                .map(|w| {
                    (
                        w,
                        if w.starts_with("Evdokimov") {
                            70.0
                        } else {
                            94.0
                        },
                    )
                }),
        );
        assert!(!russian.suspect, "{russian:?}");
        let footnote = assess_line(
            "the proper use of wealth, 1 the correct attitude to popular"
                .split(' ')
                .map(|w| (w, 92.0)),
        );
        assert!(!footnote.suspect, "{footnote:?}");
        let attached = assess_line("use of wealth,1 the correct".split(' ').map(|w| (w, 92.0)));
        assert!(!attached.suspect, "{attached:?}");
        let numbering = assess_line(
            "Homily 19 on 1 Corinthians 7 deals with the role, chapter 7, shows"
                .split(' ')
                .map(|w| (w, 93.0)),
        );
        assert!(!numbering.suspect, "{numbering:?}");
        for garbage in [
            "and Eypvesias became 5",
            "based on the Jewigp, ag",
            "divorce except in the MOSt extre,,",
            "was recognized as a SIgn of",
            "wedding crowns.\u{201d} The rite of cro oy",
            "AUS VTEC The dy,",
        ] {
            let line = assess_line(garbage.split(' ').map(|w| {
                let confidence = match w {
                    "Eypvesias" | "Jewigp," | "SIgn" => 0.0,
                    _ => 90.0,
                };
                (w, confidence)
            }));
            assert!(line.suspect, "{garbage}: {line:?}");
        }
        let unconfident = assess_line("the boats lay still".split(' ').map(|w| (w, 30.0)));
        assert!(unconfident.suspect, "{unconfident:?}");
        assert!(assess_line(std::iter::empty()).suspect);
    }
}
