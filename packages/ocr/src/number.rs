//! Page-number token parsing (Arabic with OCR confusion repair, lowercase/uppercase Roman).

use bocr_ocr_models::{PageLabel, to_roman};

/// Largest Arabic page number accepted.
pub const MAX_ARABIC: u32 = 2000;
/// Arabic numbers above this are accepted with reduced plausibility (very long books).
const LONG_BOOK: u32 = 1200;
/// Largest Roman page number accepted (front matter rarely exceeds a few dozen pages).
pub const MAX_ROMAN: u32 = 60;
/// Plausibility lost per OCR confusion repaired (`l` -> `1`, `O` -> `0`, ...).
const CONFUSION_PENALTY: f32 = 0.15;

/// Parses a page-number token.
///
/// * Arabic: `"142"`; the OCR confusions `l`/`I`/`|`/`i` -> `1`, `O`/`o` -> `0`, `S`/`s` -> `5`,
///   `B` -> `8` and `Z`/`z` -> `2` are repaired only when the token also contains a real
///   digit and the repairs do not outnumber the digits. Values `1..=2000`; no leading zeros.
/// * Roman: `"xiv"` / `"XIV"`, canonical numerals only (`"iiii"` is rejected), value
///   `1..=60`. Single letters (`"i"`, `"v"`, `"x"`) are accepted with low plausibility since
///   they are often words or stray marks; mixed case is penalized.
///
/// Surrounding punctuation (`"- 142 -"`, `"[12]"`, `"142."`) is ignored. Returns the label
/// and a plausibility in `0.0..=1.0`.
#[must_use]
pub fn parse_page_number(raw: &str) -> Option<(PageLabel, f32)> {
    let token = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '|');
    if token.is_empty() || token.chars().count() > 6 {
        return None;
    }
    parse_arabic(token).or_else(|| parse_roman(token))
}

const fn confusable_digit(c: char) -> Option<char> {
    match c {
        'l' | 'I' | '|' | 'i' => Some('1'),
        'O' | 'o' => Some('0'),
        'S' | 's' => Some('5'),
        'B' => Some('8'),
        'Z' | 'z' => Some('2'),
        _ => None,
    }
}

fn parse_arabic(token: &str) -> Option<(PageLabel, f32)> {
    let mut digits = String::with_capacity(token.len());
    let (mut real, mut repaired) = (0_u32, 0_u32);
    for c in token.chars() {
        if c.is_ascii_digit() {
            digits.push(c);
            real += 1;
        } else {
            digits.push(confusable_digit(c)?);
            repaired += 1;
        }
    }
    if real == 0 || repaired > real || digits.len() > 4 || digits.starts_with('0') {
        return None;
    }
    let value: u32 = digits.parse().ok()?;
    if value == 0 || value > MAX_ARABIC {
        return None;
    }
    #[allow(clippy::cast_precision_loss)] // repaired <= 4
    let mut plausibility = (repaired as f32).mul_add(-CONFUSION_PENALTY, 1.0);
    if value > LONG_BOOK {
        plausibility *= 0.8;
    }
    Some((PageLabel::arabic(value), plausibility.clamp(0.0, 1.0)))
}

const fn roman_digit(c: char) -> Option<u32> {
    Some(match c {
        'i' => 1,
        'v' => 5,
        'x' => 10,
        'l' => 50,
        'c' => 100,
        'd' => 500,
        'm' => 1000,
        _ => return None,
    })
}

fn parse_roman(token: &str) -> Option<(PageLabel, f32)> {
    let lower = token.to_lowercase();
    let values = lower.chars().map(roman_digit).collect::<Option<Vec<_>>>()?;
    let value = roman_value(&values);
    if value == 0 || value > MAX_ROMAN || to_roman(value) != lower {
        return None;
    }
    let uniform_case = token == lower || token == lower.to_uppercase();
    let mut plausibility = match lower.len() {
        1 if lower == "l" => 0.3, // far more often a misread "1" or "I"
        1 => 0.5,
        _ => 0.9,
    };
    if !uniform_case {
        plausibility *= 0.6;
    }
    Some((PageLabel::roman(value), plausibility))
}

fn roman_value(values: &[u32]) -> u32 {
    let mut total = 0_i64;
    for (index, digit) in values.iter().enumerate() {
        match values.get(index + 1) {
            Some(next) if next > digit => total -= i64::from(*digit),
            _ => total += i64::from(*digit),
        }
    }
    u32::try_from(total).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label(raw: &str) -> Option<PageLabel> {
        parse_page_number(raw).map(|(label, _)| label)
    }

    #[test]
    fn plain_arabic() {
        assert_eq!(label("142"), Some(PageLabel::arabic(142)));
        assert_eq!(label("1"), Some(PageLabel::arabic(1)));
        assert_eq!(parse_page_number("142").unwrap().1, 1.0);
    }

    #[test]
    fn surrounding_punctuation_is_ignored() {
        assert_eq!(label("- 142 -"), Some(PageLabel::arabic(142)));
        assert_eq!(label("[12]"), Some(PageLabel::arabic(12)));
        assert_eq!(label("142."), Some(PageLabel::arabic(142)));
        assert_eq!(label("—7—"), Some(PageLabel::arabic(7)));
    }

    #[test]
    fn confusions_are_repaired_with_lower_plausibility() {
        assert_eq!(label("l42"), Some(PageLabel::arabic(142)));
        assert_eq!(label("I42"), Some(PageLabel::arabic(142)));
        assert_eq!(label("|42"), Some(PageLabel::arabic(142)));
        assert_eq!(label("1O4"), Some(PageLabel::arabic(104)));
        assert_eq!(label("2S"), Some(PageLabel::arabic(25)));
        assert_eq!(label("1B"), Some(PageLabel::arabic(18)));
        assert_eq!(label("Z1"), Some(PageLabel::arabic(21)));
        let (_, plausibility) = parse_page_number("l42").unwrap();
        assert!(plausibility < 1.0 && plausibility > 0.7);
    }

    #[test]
    fn rejects_non_numbers() {
        for raw in [
            "1O4a", "chapter", "", "--", "0", "042", "12345", "2001", "lO", "SO", "the", "a1",
        ] {
            assert_eq!(label(raw), None, "{raw:?}");
        }
    }

    #[test]
    fn roman_numerals() {
        assert_eq!(label("xiv"), Some(PageLabel::roman(14)));
        assert_eq!(label("XIV"), Some(PageLabel::roman(14)));
        assert_eq!(label("ix"), Some(PageLabel::roman(9)));
        assert_eq!(label("xl"), Some(PageLabel::roman(40)));
        assert_eq!(label("lix"), Some(PageLabel::roman(59)));
        assert_eq!(label("ii"), Some(PageLabel::roman(2)));
        let (_, single) = parse_page_number("v").unwrap();
        let (_, double) = parse_page_number("vi").unwrap();
        assert!(single < double);
        let (_, mixed) = parse_page_number("Xiv").unwrap();
        assert!(mixed < double);
    }

    #[test]
    fn rejects_invalid_roman() {
        for raw in [
            "iiii", "vx", "ic", "lxi", "mix", "civil", "did", "xxxxx", "il",
        ] {
            assert_eq!(label(raw), None, "{raw:?}");
        }
    }
}
