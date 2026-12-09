//! Word/character error rates and line-level garble labels against ground truth.

/// Normalizes typography both OCR and truth may render differently.
pub fn normalize(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '`' | '\u{00b4}' => '\'',
            '\u{201c}' | '\u{201d}' | '\u{201e}' => '"',
            '\u{2014}' | '\u{2013}' | '\u{2012}' => '-',
            '\u{fb01}' => 'f', // rare ligature leak; counted as a 1-char error at most
            other => other,
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Levenshtein distance between two sequences.
pub fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    let mut current = vec![0; b.len() + 1];
    for (i, x) in a.iter().enumerate() {
        current[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let substitution = previous[j] + usize::from(x != y);
            current[j + 1] = substitution.min(previous[j + 1] + 1).min(current[j] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()]
}

/// Character error rate of `ocr` against `truth` (normalized), 0 for identical.
pub fn cer(truth: &str, ocr: &str) -> f32 {
    let t: Vec<char> = normalize(truth).chars().collect();
    let o: Vec<char> = normalize(ocr).chars().collect();
    edit_distance(&t, &o) as f32 / t.len().max(1) as f32
}

/// Error counts of one page.
#[derive(Clone, Copy, Debug, Default)]
pub struct Errors {
    pub word_errors: usize,
    pub words: usize,
    pub char_errors: usize,
    pub chars: usize,
}

impl Errors {
    pub fn add(&mut self, other: Self) {
        self.word_errors += other.word_errors;
        self.words += other.words;
        self.char_errors += other.char_errors;
        self.chars += other.chars;
    }

    pub fn wer(&self) -> f32 {
        self.word_errors as f32 / self.words.max(1) as f32
    }

    pub fn cer(&self) -> f32 {
        self.char_errors as f32 / self.chars.max(1) as f32
    }
}

/// Page-level errors of the OCR body lines against the visible truth lines.
pub fn page_errors(truth: &[String], ocr: &[String]) -> Errors {
    let truth = normalize(&truth.join(" "));
    let ocr = normalize(&ocr.join(" "));
    let tw: Vec<&str> = truth.split(' ').filter(|w| !w.is_empty()).collect();
    let ow: Vec<&str> = ocr.split(' ').filter(|w| !w.is_empty()).collect();
    let tc: Vec<char> = truth.chars().collect();
    let oc: Vec<char> = ocr.chars().collect();
    Errors {
        word_errors: edit_distance(&tw, &ow),
        words: tw.len(),
        char_errors: edit_distance(&tc, &oc),
        chars: tc.len(),
    }
}

/// Lowest CER of an OCR line against any truth line (1 when there is no truth).
pub fn line_cer(truth: &[String], line: &str) -> f32 {
    truth
        .iter()
        .map(|t| cer(t, line))
        .fold(1.0_f32, f32::min)
        .min(1.0)
}
