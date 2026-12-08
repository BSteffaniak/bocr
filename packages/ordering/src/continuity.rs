//! Text continuity across a page boundary.
//!
//! The score is a hand-calibrated lookup over a few robust signals:
//!
//! * how the previous page ends: terminal punctuation (`.`, `!`, `?`),
//!   clause punctuation (`,`, `;`, `:`, dash), a bare word (mid-sentence) or a
//!   trailing hyphen (word split across the pages),
//! * how the next page starts: lowercase, uppercase or other,
//! * for hyphen splits, whether the joined word is a dictionary word,
//! * a tiny function-word bigram check (`the` followed by `of` is implausible),
//! * open-quote balance (an open quote that the next page closes).
//!
//! Values: ~0.95 for a dictionary-confirmed hyphen join, ~0.85-0.93 for a
//! sentence continuing in lowercase, ~0.6 for a sentence end followed by a
//! capitalized start (neutral: a new sentence or paragraph), and ≤ 0.2 for
//! clear breaks (a sentence end followed by lowercase, a hyphen followed by a
//! capital).

/// How a page's text ends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Ending {
    /// No text.
    #[default]
    Empty,
    /// Ends with a word split by a hyphen (lowercase letters of the fragment).
    Hyphen(String),
    /// Ends with `.`, `!`, `?` or an ellipsis.
    Terminal,
    /// Ends with `,`, `;`, `:` or a dash.
    Clause,
    /// Ends with a bare word (lowercase letters).
    Word(String),
    /// Ends with something else (digits, symbols).
    Other,
}

/// How a page's text starts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Beginning {
    /// No text.
    #[default]
    Empty,
    /// Starts with a lowercase word (lowercase letters).
    Lower(String),
    /// Starts with a capitalized word (lowercase letters).
    Upper(String),
    /// Starts with something else.
    Other,
}

/// Precomputed boundary features of a page's text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Boundary {
    /// How the text ends.
    pub ending: Ending,
    /// Whether the end of the text is inside an open quotation.
    pub quote_open: bool,
    /// How the text starts.
    pub beginning: Beginning,
    /// Whether the start of the text closes a quotation before opening one.
    pub closes_quote: bool,
}

const CLOSERS: &[char] = &['"', '\'', '”', '’', ')', ']', '»'];
const OPENERS: &[char] = &['"', '\'', '“', '‘', '(', '[', '«', '—', '–', '-'];

/// Function words after which a sentence cannot end.
const FUNCTION_WORDS: &[&str] = &[
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "her", "his", "in", "into", "its",
    "of", "on", "or", "our", "that", "the", "their", "to", "with", "your",
];

/// Words that cannot directly follow an article.
const NOT_AFTER_ARTICLE: &[&str] = &[
    "a", "an", "and", "at", "but", "by", "for", "from", "in", "into", "is", "of", "on", "or",
    "the", "to", "was", "were", "with",
];

impl Boundary {
    /// Extracts the boundary features of a page's body text.
    #[must_use]
    pub fn new(text: &str) -> Self {
        let (ending, quote_open) = ending(text);
        let (beginning, closes_quote) = beginning(text);
        Self {
            ending,
            quote_open,
            beginning,
            closes_quote,
        }
    }
}

fn letters(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphabetic())
        .flat_map(char::to_lowercase)
        .collect()
}

fn ending(text: &str) -> (Ending, bool) {
    let tail_start = text
        .char_indices()
        .rev()
        .nth(600)
        .map_or(0, |(index, _)| index);
    let tail = &text[tail_start..];
    let curly = tail.matches('“').count() > tail.matches('”').count();
    let straight = tail.matches('"').count() % 2 == 1;
    let quote_open = curly || straight;

    let Some(last) = text.split_whitespace().next_back() else {
        return (Ending::Empty, false);
    };
    let trimmed = last.trim_end_matches(CLOSERS);
    let Some(last_char) = trimmed.chars().next_back() else {
        return (Ending::Other, quote_open);
    };
    let ending = match last_char {
        '-' | '\u{00ad}' | '‐' => {
            let fragment = letters(trimmed);
            if fragment.is_empty() {
                Ending::Clause
            } else {
                Ending::Hyphen(fragment)
            }
        }
        '.' | '!' | '?' | '…' => Ending::Terminal,
        ',' | ';' | ':' | '—' | '–' => Ending::Clause,
        c if c.is_alphabetic() => Ending::Word(letters(trimmed)),
        _ => Ending::Other,
    };
    (ending, quote_open)
}

fn beginning(text: &str) -> (Beginning, bool) {
    let head: String = text.chars().take(200).collect();
    let closes_quote = head
        .find(['“', '”'])
        .is_some_and(|index| head[index..].starts_with('”'));
    let Some(first) = text.split_whitespace().next() else {
        return (Beginning::Empty, false);
    };
    let trimmed = first.trim_start_matches(OPENERS);
    let beginning = match trimmed.chars().next() {
        Some(c) if c.is_lowercase() => Beginning::Lower(letters(trimmed)),
        Some(c) if c.is_uppercase() => Beginning::Upper(letters(trimmed)),
        _ => Beginning::Other,
    };
    (beginning, closes_quote)
}

/// Continuity 0-1 between the end of `prev` and the start of `next`.
#[must_use]
pub fn score(prev: &Boundary, next: &Boundary) -> f32 {
    let base: f32 = match (&prev.ending, &next.beginning) {
        (Ending::Empty, _) | (_, Beginning::Empty) => return 0.5,
        (Ending::Hyphen(fragment), Beginning::Lower(word)) => {
            let joined = format!("{fragment}{word}");
            if bocr_lexicon::is_word(&joined) {
                0.96
            } else if bocr_lexicon::is_word(fragment) && bocr_lexicon::is_word(word) {
                0.7
            } else {
                0.55
            }
        }
        (Ending::Hyphen(_), Beginning::Upper(_)) => 0.15,
        (Ending::Clause, Beginning::Lower(_)) => 0.9,
        (Ending::Clause, Beginning::Upper(_)) => 0.45,
        (Ending::Word(last), Beginning::Lower(first)) => {
            let article = matches!(last.as_str(), "a" | "an" | "the");
            if article && NOT_AFTER_ARTICLE.contains(&first.as_str()) {
                0.25
            } else if FUNCTION_WORDS.contains(&last.as_str()) {
                0.93
            } else {
                0.85
            }
        }
        (Ending::Word(last), Beginning::Upper(_)) => {
            if FUNCTION_WORDS.contains(&last.as_str()) {
                0.45
            } else {
                0.3
            }
        }
        (Ending::Terminal, Beginning::Lower(_)) => 0.12,
        (Ending::Terminal, Beginning::Upper(_)) => 0.6,
        _ => 0.5,
    };
    let quote = match (prev.quote_open, next.closes_quote) {
        (true, true) => 0.08,
        (false, true) => -0.1,
        _ => 0.0,
    };
    (base + quote).clamp(0.02, 0.98)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cont(prev: &str, next: &str) -> f32 {
        score(&Boundary::new(prev), &Boundary::new(next))
    }

    #[test]
    fn hyphen_forming_a_word_is_strong() {
        assert!(cont("it was a remark-", "able day for all") > 0.9);
        assert!(cont("it was a remark-", "Then he left") < 0.3);
    }

    #[test]
    fn mid_sentence_continues_lowercase() {
        assert!(cont("and then she walked to the", "harbor before dawn.") > 0.85);
        assert!(cont("and then, slowly,", "she turned") > 0.85);
    }

    #[test]
    fn sentence_end_then_lowercase_is_a_break() {
        assert!(cont("He left the room.", "harbor before dawn.") < 0.2);
        let neutral = cont("He left the room.", "The harbor was quiet.");
        assert!((0.4..0.7).contains(&neutral));
    }

    #[test]
    fn article_then_function_word_is_implausible() {
        assert!(cont("he saw the", "of course it rained") < 0.3);
    }

    #[test]
    fn empty_is_neutral() {
        assert!((cont("", "text") - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn quotes_shift_the_score() {
        let open = cont("“Come with me,” she said, “to the", "harbor,” he replied.");
        let closed = cont("she said to the", "harbor,” he replied.");
        assert!(open > closed);
    }
}
