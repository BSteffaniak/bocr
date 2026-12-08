//! Splitting text into synthesis-sized chunks.

/// Words that end with a period without ending the sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "vs", "e.g", "i.e", "no", "vol", "ch",
    "fig", "mt", "capt", "col", "gen", "lt", "sgt", "rev", "hon", "messrs", "mme", "mlle", "a.m",
    "p.m",
];

/// Splits text into chunks of at most `max_chars` characters for synthesis.
///
/// Whitespace runs (including OCR line breaks) collapse to single spaces.
/// Every sentence becomes its own chunk, so playback position maps to
/// sentences; short sentences are not merged. A sentence longer than
/// `max_chars` is split at clause punctuation (`, ; : — –`), then between
/// words, and a single word longer than `max_chars` is cut. Common
/// abbreviations (`Mr.`, `Dr.`, `e.g.`, ...) and initials (`J. R. R.`) do not
/// end sentences. `max_chars` of 0 is treated as 1.
#[must_use]
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    split_sentences(&normalized)
        .into_iter()
        .flat_map(|sentence| split_level(sentence, max_chars, 0))
        .collect()
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

const fn is_terminal(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

const fn is_closing(c: char) -> bool {
    matches!(c, '"' | '\'' | '”' | '’' | ')' | ']' | '»')
}

/// Splits whitespace-normalized text into sentences (trimmed, non-empty).
fn split_sentences(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut sentences = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < chars.len() {
        let (_, c) = chars[i];
        if !is_terminal(c) {
            i += 1;
            continue;
        }
        let terminal_start = chars[i].0;
        let mut end = i + 1;
        while end < chars.len() && (is_terminal(chars[end].1) || is_closing(chars[end].1)) {
            end += 1;
        }
        let at_boundary = end == chars.len() || chars[end].1 == ' ';
        let single_period = c == '.' && (end == i + 1 || !is_terminal(chars[i + 1].1));
        if at_boundary && !(single_period && is_abbreviation(&text[start..terminal_start])) {
            let byte_end = chars.get(end).map_or(text.len(), |(b, _)| *b);
            push_trimmed(&mut sentences, &text[start..byte_end]);
            start = byte_end;
        }
        i = end;
    }
    push_trimmed(&mut sentences, &text[start..]);
    sentences
}

fn push_trimmed<'a>(out: &mut Vec<&'a str>, piece: &'a str) {
    let piece = piece.trim();
    if !piece.is_empty() {
        out.push(piece);
    }
}

/// Whether the word right before a period is an abbreviation or an initial.
fn is_abbreviation(before: &str) -> bool {
    let word = before
        .rsplit(' ')
        .next()
        .unwrap_or("")
        .trim_start_matches(|c: char| !c.is_alphanumeric());
    let mut letters = word.chars();
    if let (Some(first), None) = (letters.next(), letters.next()) {
        return first.is_uppercase();
    }
    let lower = word.to_lowercase();
    ABBREVIATIONS.contains(&lower.as_str())
}

/// Splits after clause punctuation that is followed by a space.
fn split_clauses(sentence: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut iter = sentence.char_indices().peekable();
    while let Some((index, c)) = iter.next() {
        let clause = matches!(c, ',' | ';' | ':' | '—' | '–');
        if clause && iter.peek().is_some_and(|(_, next)| *next == ' ') {
            let end = index + c.len_utf8();
            push_trimmed(&mut pieces, &sentence[start..end]);
            start = end;
        }
    }
    push_trimmed(&mut pieces, &sentence[start..]);
    pieces
}

/// Level 0 splits at clauses, level 1 at words, level 2 cuts characters.
fn split_level(text: &str, max: usize, level: u8) -> Vec<String> {
    if char_len(text) <= max {
        return vec![text.to_owned()];
    }
    let pieces: Vec<&str> = match level {
        0 => split_clauses(text),
        1 => text.split(' ').filter(|w| !w.is_empty()).collect(),
        _ => {
            let chars: Vec<char> = text.chars().collect();
            return chars.chunks(max).map(|c| c.iter().collect()).collect();
        }
    };
    let units = pieces
        .into_iter()
        .flat_map(|piece| split_level(piece, max, level + 1));
    pack(units, max)
}

/// Greedily joins units with spaces while the result fits in `max`.
fn pack(units: impl IntoIterator<Item = String>, max: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_len = 0;
    for unit in units {
        let unit_len = char_len(&unit);
        if current.is_empty() {
            current = unit;
            current_len = unit_len;
        } else if current_len + 1 + unit_len <= max {
            current.push(' ');
            current.push_str(&unit);
            current_len += 1 + unit_len;
        } else {
            chunks.push(std::mem::replace(&mut current, unit));
            current_len = unit_len;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_and_normalizes_whitespace() {
        let chunks = chunk_text(
            "  It was a dark\nand stormy night.  The rain fell!\n\nWhy? \"Because,\" she said.  ",
            200,
        );
        assert_eq!(
            chunks,
            vec![
                "It was a dark and stormy night.",
                "The rain fell!",
                "Why?",
                "\"Because,\" she said.",
            ]
        );
    }

    #[test]
    fn keeps_abbreviations_initials_and_numbers() {
        let chunks = chunk_text(
            "Mr. Smith met Dr. Jones at 3.15 p.m. today. J. R. R. Tolkien wrote it, e.g. this. \
             Wait... really?! Yes.",
            200,
        );
        assert_eq!(
            chunks,
            vec![
                "Mr. Smith met Dr. Jones at 3.15 p.m. today.",
                "J. R. R. Tolkien wrote it, e.g. this.",
                "Wait...",
                "really?!",
                "Yes.",
            ]
        );
    }

    #[test]
    fn closing_quotes_stay_with_sentence() {
        assert_eq!(
            chunk_text("He said “stop.” Then left.", 100),
            vec!["He said “stop.”", "Then left."]
        );
    }

    #[test]
    fn long_sentences_split_at_clauses_then_words() {
        let text = "First clause here, second clause here; third clause here: fourth one.";
        let chunks = chunk_text(text, 40);
        assert_eq!(
            chunks,
            vec![
                "First clause here, second clause here;",
                "third clause here: fourth one.",
            ]
        );
        for chunk in chunk_text(text, 12) {
            assert!(char_len(&chunk) <= 12, "{chunk:?}");
        }
        assert_eq!(
            chunk_text("one two three four five", 9),
            vec!["one two", "three", "four five"]
        );
    }

    #[test]
    fn overlong_words_are_cut() {
        assert_eq!(chunk_text("abcdefghij", 4), vec!["abcd", "efgh", "ij"]);
        assert_eq!(chunk_text("ab", 0), vec!["a", "b"]);
    }

    #[test]
    fn every_chunk_respects_limit_and_preserves_words() {
        let text = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod \
                    tempor incididunt ut labore et dolore magna aliqua; ut enim ad minim veniam, \
                    quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo.";
        for max in [13, 25, 60, 500] {
            let chunks = chunk_text(text, max);
            assert!(chunks.iter().all(|c| char_len(c) <= max && !c.is_empty()));
            let rejoined = chunks.join(" ");
            let words: Vec<&str> = text.split_whitespace().collect();
            assert_eq!(rejoined.split(' ').collect::<Vec<_>>(), words, "max {max}");
        }
    }

    #[test]
    fn empty_input_has_no_chunks() {
        assert_eq!(chunk_text("", 100), Vec::<String>::new());
        assert_eq!(chunk_text(" \n\t ", 100), Vec::<String>::new());
    }
}
