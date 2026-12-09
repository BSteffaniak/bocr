//! Header/footer separation and page-number extraction from OCR lines.

use bocr_ocr_models::{
    BBox, HorizontalPosition, MarginPosition, OcrLine, OcrWord, PageOcr, PageReading,
    PrintedPageNumber,
};
use bocr_vision_models::FrameMetrics;

use crate::number::parse_page_number;

/// Fraction of the page height at the top and bottom searched for headers and footers.
pub const MARGIN_ZONE: f32 = 0.10;
/// A margin row's centre-to-centre distance to the nearest body row must be at least this
/// many median body line pitches.
pub const ISOLATION_PITCHES: f32 = 1.5;
/// Relaxed isolation for short rows (at most [`SHORT_ROW_WORDS`] words).
pub const SHORT_ISOLATION_PITCHES: f32 = 1.2;
/// Relaxed isolation for a row that is just a page number.
pub const NUMBER_ISOLATION_PITCHES: f32 = 1.0;
/// Rows with at most this many words count as short.
pub const SHORT_ROW_WORDS: usize = 8;
/// Rows with more words than this are never margin rows.
pub const MAX_MARGIN_WORDS: usize = 12;
/// Margin rows considered per side.
const MAX_MARGIN_ROWS: usize = 2;
/// Page numbers below this confidence are dropped.
pub const MIN_NUMBER_CONFIDENCE: f32 = 0.2;
/// Elements whose centre is within this fraction of the width from an edge are left/right.
const EDGE_BAND: f32 = 1.0 / 3.0;
/// Words that make a following number a chapter/part number, not a page number.
const NUMBERED_HEADINGS: [&str; 6] = ["chapter", "part", "book", "section", "volume", "act"];
/// Fraction of a running title's letters that are capitals (running heads and feet are set
/// in capitals or small caps).
pub const RUNNING_TITLE_CAPITALS: f32 = 0.7;
/// Rows that look like a running title are searched in this fraction of the page height at
/// the top and bottom (a little more than [`MARGIN_ZONE`]: cut-outs often keep some margin).
pub const RUNNING_TITLE_ZONE: f32 = 0.13;
/// Outermost rows with a mean word confidence below this are noise (page edge, table,
/// fingers) when they touch the image edge or hold no page number.
pub const NOISE_CONFIDENCE: f32 = 50.0;
/// Outermost rows below this mean confidence are noise wherever they are.
const NOISE_CONFIDENCE_ANYWHERE: f32 = 35.0;
/// Margin rows shorter than this fraction of the median row height (with at most two
/// words) are specks of dirt or print read as characters, never page numbers.
pub const SPECK_HEIGHT: f32 = 0.4;
/// Noise rows peeled off per side.
const MAX_NOISE_ROWS: usize = 3;
/// An all-capitals top row at least this tall (relative to the median row) is a chapter
/// heading, part of the body, not a running header.
pub const HEADING_HEIGHT: f32 = 0.85;
/// Lowest OCR confidence (0-100) of a page number sharing a row with a running title away
/// from the row's outer corner (e.g. a centred "\[5\] TITLE").
pub const MIN_TITLE_NUMBER_CONFIDENCE: f32 = 70.0;
/// Lowest OCR confidence (0-100) of a page number that needed confusion repairs
/// (`"l42"`, `"5S"`): misreads of a bracket or a letter look the same.
pub const MIN_REPAIRED_NUMBER_CONFIDENCE: f32 = 80.0;
/// A one-character word below this confidence in a margin row with other words is a stray
/// mark, ignored when finding the row's ends.
const STRAY_CONFIDENCE: f32 = 60.0;

/// Lines with overlapping vertical extent, e.g. a running title and a page number that
/// Tesseract put in separate blocks.
#[derive(Debug)]
pub struct Row {
    /// Indices into the page's lines.
    pub lines: Vec<usize>,
    /// Union of the line boxes.
    pub bbox: BBox,
}

impl Row {
    fn centre(&self) -> f32 {
        centre_y(&self.bbox)
    }

    /// Words of all lines, left to right.
    pub fn words<'a>(&self, lines: &'a [OcrLine]) -> Vec<&'a OcrWord> {
        let mut words: Vec<&OcrWord> = self
            .lines
            .iter()
            .flat_map(|index| lines[*index].words.iter())
            .collect();
        words.sort_by_key(|word| word.bbox.left);
        words
    }
}

#[allow(clippy::cast_precision_loss)] // pixel coordinates are far below 2^24
fn centre_y(bbox: &BBox) -> f32 {
    (bbox.top + bbox.bottom) as f32 / 2.0
}

#[allow(clippy::cast_precision_loss)] // pixel coordinates are far below 2^24
fn centre_x(bbox: &BBox) -> f32 {
    (bbox.left + bbox.right) as f32 / 2.0
}

/// Groups lines into rows by vertical overlap (at least half the smaller height), top to
/// bottom.
#[must_use]
pub fn rows(lines: &[OcrLine]) -> Vec<Row> {
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by_key(|index| (lines[*index].bbox.top, lines[*index].bbox.left));
    let mut rows: Vec<Row> = Vec::new();
    for index in order {
        let bbox = lines[index].bbox;
        if let Some(row) = rows.last_mut() {
            let overlap = row.bbox.bottom.min(bbox.bottom) - row.bbox.top.max(bbox.top);
            let smaller = row.bbox.height().min(bbox.height()).max(1);
            if overlap * 2 >= smaller {
                row.lines.push(index);
                row.bbox = row.bbox.union(&bbox);
                continue;
            }
        }
        rows.push(Row {
            lines: vec![index],
            bbox,
        });
    }
    rows
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[values.len() / 2])
}

/// Median centre-to-centre distance between consecutive rows; falls back to 1.6x the median
/// row height for pages with very few rows.
fn body_pitch(rows: &[Row]) -> f32 {
    let mut deltas: Vec<f32> = rows
        .windows(2)
        .map(|pair| pair[1].centre() - pair[0].centre())
        .collect();
    #[allow(clippy::cast_precision_loss)] // pixel heights
    let mut heights: Vec<f32> = rows.iter().map(|row| row.bbox.height() as f32).collect();
    let fallback = median(&mut heights).unwrap_or(1.0) * 1.6;
    match median(&mut deltas) {
        Some(pitch) if deltas.len() >= 3 => pitch.max(1.0),
        _ => fallback.max(1.0),
    }
}

/// Whether a word carries text (not just punctuation or rules).
fn is_content(word: &OcrWord) -> bool {
    word.text.chars().any(|c| c.is_alphanumeric() || c == '|')
}

fn is_sole_number(words: &[&OcrWord]) -> bool {
    let content: Vec<_> = words.iter().filter(|word| is_content(word)).collect();
    content.len() == 1 && parse_page_number(&content[0].text).is_some()
}

/// A one-character low-confidence mark (a speck read as `"i"`).
fn is_stray(word: &OcrWord) -> bool {
    word.text.chars().count() == 1 && word.confidence < STRAY_CONFIDENCE
}

/// Content words of a margin row; stray marks are dropped when other words remain.
fn content_words<'a>(words: &[&'a OcrWord]) -> Vec<&'a OcrWord> {
    let content: Vec<&OcrWord> = words.iter().copied().filter(|w| is_content(w)).collect();
    let solid: Vec<&OcrWord> = content.iter().copied().filter(|w| !is_stray(w)).collect();
    if solid.is_empty() { content } else { solid }
}

/// Whether a token is (or was misread from) a page number rather than title text: no
/// letters, a digit, or brackets around it.
fn is_number_like(word: &OcrWord) -> bool {
    let text = word.text.as_str();
    !text.chars().any(char::is_alphabetic)
        || text.chars().any(|c| c.is_ascii_digit())
        || text.starts_with(['[', '(', '{'])
        || text.ends_with([']', '}'])
        || parse_page_number(text).is_some_and(|(_, plausibility)| plausibility > 0.6)
}

/// Fraction of capitals among the letters of `words`, `None` with fewer than 3 letters.
#[allow(clippy::cast_precision_loss)] // letter counts are small
fn capitals(words: &[&OcrWord]) -> Option<f32> {
    let (letters, upper) = words
        .iter()
        .flat_map(|word| word.text.chars())
        .filter(|c| c.is_alphabetic())
        .fold((0_usize, 0_usize), |(letters, upper), c| {
            (letters + 1, upper + usize::from(c.is_uppercase()))
        });
    (letters >= 3).then(|| upper as f32 / letters as f32)
}

/// Whether `words` (a margin row without its page number) read as a running title: a few
/// words, mostly capitals, not a numbered heading.
fn is_running_title(words: &[&OcrWord]) -> bool {
    let title: Vec<&OcrWord> = words
        .iter()
        .copied()
        .filter(|word| is_content(word) && !is_number_like(word))
        .collect();
    !title.is_empty()
        && title.len() <= SHORT_ROW_WORDS
        && capitals(&title).is_some_and(|fraction| fraction >= RUNNING_TITLE_CAPITALS)
        && !title.iter().any(|word| is_heading_word(word))
}

fn is_heading_word(word: &OcrWord) -> bool {
    let lower = word
        .text
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    NUMBERED_HEADINGS.contains(&lower.as_str())
}

/// Mean word confidence of a row.
#[allow(clippy::cast_precision_loss)] // word counts are small
fn mean_confidence(words: &[&OcrWord]) -> f32 {
    if words.is_empty() {
        return 0.0;
    }
    words.iter().map(|word| word.confidence).sum::<f32>() / words.len() as f32
}

/// Whether an outermost row is OCR noise rather than text: low confidence and touching the
/// image edge (page edge, table, fingers: a printed page number never touches the edge of
/// the page), or very low confidence anywhere except for a lone page number.
fn is_noise(words: &[&OcrWord], bbox: &BBox, width: f32, height: f32) -> bool {
    let confidence = mean_confidence(words);
    if words.is_empty() || confidence >= NOISE_CONFIDENCE {
        return words.is_empty();
    }
    #[allow(clippy::cast_precision_loss)] // pixel coordinates
    let touches = (bbox.top as f32) <= height * 0.01
        || (bbox.bottom as f32) >= height * 0.99
        || (bbox.left as f32) <= width * 0.005
        || (bbox.right as f32) >= width * 0.995;
    touches
        || (confidence < NOISE_CONFIDENCE_ANYWHERE
            && !(is_sole_number(words) && confidence >= MIN_NUMBER_CONFIDENCE * 100.0))
}

/// Whether a row is a speck: far shorter than text rows ([`SPECK_HEIGHT`]) with at most two
/// words.
#[allow(clippy::cast_precision_loss)] // pixel heights
fn is_speck(words: &[&OcrWord], bbox: &BBox, row_height: f32) -> bool {
    words.len() <= 2 && (bbox.height() as f32) < row_height * SPECK_HEIGHT
}

/// Which rows are running headers and footers.
#[derive(Debug, Default)]
pub struct MarginSplit {
    /// Header rows, top to bottom.
    pub header: Vec<Row>,
    /// Footer rows, top to bottom.
    pub footer: Vec<Row>,
    /// Indices of body lines, ascending (original reading order).
    pub body: Vec<u32>,
    /// Outermost rows that are OCR noise (neither body nor margin text).
    pub noise: Vec<Row>,
}

/// Removes noise rows from `rows`: up to [`MAX_NOISE_ROWS`] outermost noisy rows per side
/// in the [`RUNNING_TITLE_ZONE`], and specks anywhere in it. Returns the remaining rows,
/// the noise rows and the median height of the remaining rows.
fn drop_noise(
    mut rows: Vec<Row>,
    lines: &[OcrLine],
    width: f32,
    height: f32,
) -> (Vec<Row>, Vec<Row>, f32) {
    let title_zone = height * RUNNING_TITLE_ZONE;
    let noisy = |row: &Row| is_noise(&row.words(lines), &row.bbox, width, height);
    let mut leading = 0;
    while leading < MAX_NOISE_ROWS.min(rows.len())
        && rows[leading].centre() <= title_zone
        && noisy(&rows[leading])
    {
        leading += 1;
    }
    let mut trailing = 0;
    while trailing < MAX_NOISE_ROWS
        && leading + trailing < rows.len()
        && rows[rows.len() - 1 - trailing].centre() >= height - title_zone
        && noisy(&rows[rows.len() - 1 - trailing])
    {
        trailing += 1;
    }
    let mut dropped = rows.split_off(rows.len() - trailing);
    dropped.extend(rows.drain(..leading));
    #[allow(clippy::cast_precision_loss)] // pixel heights
    let row_height = median(
        &mut rows
            .iter()
            .map(|row| row.bbox.height() as f32)
            .collect::<Vec<_>>(),
    )
    .unwrap_or(1.0);
    let (specks, rows): (Vec<Row>, Vec<Row>) = rows.into_iter().partition(|row| {
        let in_zone = row.centre() <= title_zone || row.centre() >= height - title_zone;
        in_zone && is_speck(&row.words(lines), &row.bbox, row_height)
    });
    dropped.extend(specks);
    (rows, dropped, row_height)
}

/// Splits the page's lines into header rows, footer rows, noise rows and body lines.
#[must_use]
pub fn split_margins(ocr: &PageOcr) -> MarginSplit {
    let rows = rows(&ocr.lines);
    #[allow(clippy::cast_precision_loss)] // page sizes are far below 2^24
    let (width, height) = (
        if ocr.width > 0 {
            ocr.width as f32
        } else {
            rows.iter()
                .map(|row| row.bbox.right)
                .max()
                .unwrap_or(1)
                .max(1) as f32
        },
        if ocr.height > 0 {
            ocr.height as f32
        } else {
            rows.last().map_or(1.0, |row| row.bbox.bottom.max(1) as f32)
        },
    );
    let title_zone = height * RUNNING_TITLE_ZONE;
    let (mut rows, noise, row_height) = drop_noise(rows, &ocr.lines, width, height);
    let pitch = body_pitch(&rows);
    let zone = height * MARGIN_ZONE;
    let is_margin = |row: &Row, neighbour: Option<&Row>, top: bool, inner: bool| {
        let words = row.words(&ocr.lines);
        let most = if inner {
            SHORT_ROW_WORDS
        } else {
            MAX_MARGIN_WORDS
        };
        if words.is_empty() || words.len() > most {
            return false;
        }
        let distance = if top {
            row.centre()
        } else {
            height - row.centre()
        };
        let sole_number = is_sole_number(&words);
        let title = is_running_title(&words);
        if distance > zone && !(title && distance <= title_zone) {
            return false;
        }
        // A large all-capitals line on top is a chapter heading ("INTRODUCTION").
        #[allow(clippy::cast_precision_loss)] // pixel heights
        let tall = row.bbox.height() as f32 >= row_height * HEADING_HEIGHT;
        let has_number = words
            .iter()
            .any(|word| parse_page_number(&word.text).is_some());
        if top
            && tall
            && !has_number
            && capitals(&content_words(&words)).is_some_and(|fraction| fraction >= 0.9)
        {
            return false;
        }
        let ratio = neighbour.map_or(f32::INFINITY, |other| {
            (other.centre() - row.centre()).abs() / pitch
        });
        ratio >= ISOLATION_PITCHES
            || (words.len() <= SHORT_ROW_WORDS && ratio >= SHORT_ISOLATION_PITCHES)
            || ((sole_number || title) && ratio >= NUMBER_ISOLATION_PITCHES)
    };

    let mut header_count = 0;
    while header_count < MAX_MARGIN_ROWS.min(rows.len()) {
        let row = &rows[header_count];
        if !is_margin(row, rows.get(header_count + 1), true, header_count > 0) {
            break;
        }
        header_count += 1;
    }
    let mut footer_count = 0;
    while footer_count < MAX_MARGIN_ROWS && header_count + footer_count < rows.len() {
        let index = rows.len() - 1 - footer_count;
        let neighbour = index.checked_sub(1).and_then(|prev| rows.get(prev));
        let row = &rows[index];
        if !is_margin(row, neighbour, false, footer_count > 0) {
            break;
        }
        footer_count += 1;
    }

    let footer = rows.split_off(rows.len() - footer_count);
    let body_rows = rows.split_off(header_count);
    let header = rows;
    let mut body: Vec<u32> = body_rows
        .iter()
        .flat_map(|row| row.lines.iter())
        .filter_map(|index| u32::try_from(*index).ok())
        .collect();
    body.sort_unstable();
    MarginSplit {
        header,
        footer,
        body,
        noise,
    }
}

/// Classifies a box's horizontal position on a page of `width` pixels.
#[must_use]
pub fn horizontal(bbox: &BBox, width: u32) -> HorizontalPosition {
    #[allow(clippy::cast_precision_loss)] // page widths are far below 2^24
    let fraction = centre_x(bbox) / width.max(1) as f32;
    if fraction < EDGE_BAND {
        HorizontalPosition::Left
    } else if fraction > 1.0 - EDGE_BAND {
        HorizontalPosition::Right
    } else {
        HorizontalPosition::Center
    }
}

/// Page number and remaining text read from margin rows.
#[derive(Debug, Default)]
pub struct MarginText {
    /// Best page-number candidate.
    pub number: Option<PrintedPageNumber>,
    /// Header text without the page number.
    pub header_text: Option<String>,
    /// Footer text without the page number.
    pub footer_text: Option<String>,
    /// Mean confidence (0-100) of all margin words.
    pub confidence: f32,
}

struct Candidate {
    number: PrintedPageNumber,
    side: MarginPosition,
    row: usize,
    word: usize,
}

/// Position plausibility of a number at `index` among a row's content words: alone on its
/// row, at the row's outer end (first word on the left, last on the right), or at either
/// end of a running title ("\[5\] ON MARRIAGE", "TITLE 5"). `None` for other positions and
/// for numbered headings ("Chapter 5").
fn position_score(content: &[&OcrWord], index: usize, place: HorizontalPosition) -> Option<f32> {
    if content.len() == 1 {
        return Some(1.0);
    }
    let first = index == 0;
    let last = index + 1 == content.len();
    if !(first || last) {
        return None;
    }
    let neighbour = if first {
        content.get(1)
    } else {
        content.get(index - 1)
    };
    if neighbour.is_some_and(|word| is_heading_word(word)) {
        return None;
    }
    if (first && place == HorizontalPosition::Left) || (last && place == HorizontalPosition::Right)
    {
        return Some(0.95);
    }
    let rest: Vec<&OcrWord> = content
        .iter()
        .enumerate()
        .filter(|(other, _)| *other != index)
        .map(|(_, word)| *word)
        .collect();
    (is_running_title(&rest) && content[index].confidence >= MIN_TITLE_NUMBER_CONFIDENCE)
        .then_some(0.9)
}

/// Whether a token's brackets or parentheses are unbalanced (`"2]"`): part of it was misread.
fn unbalanced(text: &str) -> bool {
    let count = |c: char| text.chars().filter(|x| *x == c).count();
    count('[') != count(']') || count('(') != count(')')
}

fn row_candidates(
    words: &[&OcrWord],
    side: MarginPosition,
    row: usize,
    width: u32,
    out: &mut Vec<Candidate>,
) {
    let content = content_words(words);
    for (content_index, word) in content.iter().enumerate() {
        let Some((label, mut plausibility)) = parse_page_number(&word.text) else {
            continue;
        };
        if plausibility < 1.0
            && label.style == bocr_ocr_models::NumeralStyle::Arabic
            && word.confidence < MIN_REPAIRED_NUMBER_CONFIDENCE
        {
            continue;
        }
        if unbalanced(&word.text) {
            plausibility *= 0.5;
        }
        let place = horizontal(&word.bbox, width);
        let Some(mut position) = position_score(&content, content_index, place) else {
            continue;
        };
        // Verso (left) pages are even, recto (right) pages odd.
        let parity_ok = match place {
            HorizontalPosition::Left => !label.is_recto(),
            HorizontalPosition::Right => label.is_recto(),
            HorizontalPosition::Center => true,
        };
        if !parity_ok {
            position *= 0.75;
        }
        let ocr = (word.confidence / 100.0).clamp(0.0, 1.0);
        let confidence = (0.7_f32.mul_add(ocr, 0.3) * plausibility * position).clamp(0.0, 1.0);
        if confidence < MIN_NUMBER_CONFIDENCE {
            continue;
        }
        let Some(word_index) = words.iter().position(|other| std::ptr::eq(*other, *word)) else {
            continue;
        };
        out.push(Candidate {
            number: PrintedPageNumber {
                label,
                raw: word.text.clone(),
                confidence,
                position: side,
                horizontal: place,
            },
            side,
            row,
            word: word_index,
        });
    }
}

/// A margin row's text: content words without the page number; a running title also loses
/// misread numbers, brackets and stray marks at its ends (`"[5S] ON MARRIAGE"` ->
/// `"ON MARRIAGE"`).
fn row_text(words: &[&OcrWord]) -> String {
    let mut content = content_words(words);
    if is_running_title(&content) {
        let keep_number = |content: &[&OcrWord], index: usize| {
            index
                .checked_sub(1)
                .and_then(|prev| content.get(prev))
                .is_some_and(|word| is_heading_word(word))
        };
        while content.last().is_some_and(|word| is_number_like(word))
            && !keep_number(&content, content.len() - 1)
        {
            content.pop();
        }
        let start = content
            .iter()
            .position(|word| !is_number_like(word))
            .unwrap_or(content.len());
        content.drain(..start);
    }
    content
        .iter()
        .map(|word| word.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn join_text<'a>(rows: impl Iterator<Item = Vec<&'a OcrWord>>) -> Option<String> {
    let text = rows
        .map(|words| row_text(&words))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    (!text.is_empty()).then_some(text)
}

/// Reads the page number and header/footer text from margin rows (each row's words left to
/// right). The best number candidate across both sides wins and is removed from the text.
#[must_use]
pub fn read_margins(header: &[Vec<&OcrWord>], footer: &[Vec<&OcrWord>], width: u32) -> MarginText {
    let mut candidates = Vec::new();
    for (side, rows) in [
        (MarginPosition::Header, header),
        (MarginPosition::Footer, footer),
    ] {
        for (row, words) in rows.iter().enumerate() {
            row_candidates(words, side, row, width, &mut candidates);
        }
    }
    let best = candidates
        .into_iter()
        .max_by(|a, b| a.number.confidence.total_cmp(&b.number.confidence));
    let without = |side: MarginPosition, rows: &[Vec<&'_ OcrWord>]| {
        let best = best.as_ref();
        join_text(rows.iter().enumerate().map(|(row, words)| {
            words
                .iter()
                .enumerate()
                .filter(|(index, _)| {
                    !best.is_some_and(|c| c.side == side && c.row == row && c.word == *index)
                })
                .map(|(_, word)| *word)
                .collect()
        }))
    };
    let header_text = without(MarginPosition::Header, header);
    let footer_text = without(MarginPosition::Footer, footer);
    let confidences: Vec<f32> = header
        .iter()
        .chain(footer)
        .flatten()
        .map(|word| word.confidence)
        .collect();
    #[allow(clippy::cast_precision_loss)] // word counts are small
    let confidence = if confidences.is_empty() {
        0.0
    } else {
        confidences.iter().sum::<f32>() / confidences.len() as f32
    };
    MarginText {
        number: best.map(|candidate| candidate.number),
        header_text,
        footer_text,
        confidence,
    }
}

/// Splits margins from body, parses the page number and grades quality. Pure: no Tesseract.
///
/// * Outermost rows in the top/bottom [`RUNNING_TITLE_ZONE`] with a mean confidence below
///   [`NOISE_CONFIDENCE`] that touch the image edge (or are far below it anywhere) are OCR
///   noise from page edges, the table or fingers: neither body nor margin text.
/// * Header/footer rows are rows (lines with overlapping vertical extent) whose centre lies
///   in the top/bottom [`MARGIN_ZONE`] of the page and that are isolated from the nearest
///   body row by at least [`ISOLATION_PITCHES`] median line pitches (less for short rows,
///   a bare page number or a running title: a few words, mostly capitals, which is also
///   searched in the wider [`RUNNING_TITLE_ZONE`]). At most two rows per side; rows with
///   more than [`MAX_MARGIN_WORDS`] words are always body, and a tall all-capitals top row
///   without a number is a chapter heading (body).
/// * A page number is a margin token that parses with [`parse_page_number`] and is alone
///   on its row, at the row's outer end (first word on the left, last on the right), or at
///   either end of a running title (`"[5] ON MARRIAGE AND FAMILY LIFE"`, centred; OCR
///   confidence at least [`MIN_TITLE_NUMBER_CONFIDENCE`]). Numbered headings ("Chapter 5")
///   never give page numbers; repaired tokens (`"5S"`) need [`MIN_REPAIRED_NUMBER_CONFIDENCE`]
///   and unbalanced brackets (`"2]"`) halve the plausibility. Its confidence multiplies OCR
///   confidence, parse plausibility and position (penalized when the parity disagrees with
///   the side: verso/left pages are even).
/// * Header/footer text is the running title without the page number and, for a running
///   title, without misread numbers or brackets at its ends.
/// * Body lines get [`OcrLine::layout_suspect`] from [`crate::layout_suspects`] before
///   grading, so [`crate::assess_line`] sees holes and mixed rows.
#[must_use]
pub fn interpret(ocr: PageOcr, metrics: &FrameMetrics) -> PageReading {
    interpret_with(ocr, metrics, &[])
}

/// [`interpret`] for a shot partly hidden by `occluded` (hand, fingers; pixels of the page
/// image).
///
/// First [`crate::apply_occlusion`] drops words under the occluders and splits and
/// cut-marks the lines they interrupt, and [`crate::mark_edge_cuts`] marks lines cut by the
/// image's side edges; then the page is interpreted with
/// [`crate::layout_suspects_with`] and [`crate::grade_with`], so holes and missing text
/// explained by the occluders are not counted as misreads. Occluders over readable text are
/// dropped first ([`crate::trusted_occluders`]); the rest are recorded on
/// [`PageReading::occluded`].
#[must_use]
pub fn interpret_with(mut ocr: PageOcr, metrics: &FrameMetrics, occluded: &[BBox]) -> PageReading {
    let trusted = crate::occlusion::trusted_occluders(&ocr, occluded);
    let occluded = trusted.as_slice();
    crate::occlusion::apply_occlusion(&mut ocr, occluded);
    crate::occlusion::mark_edge_cuts(&mut ocr);
    // Layout analysis in a levelled frame when rows slope (a page photographed at an
    // angle): sloped line boxes would overlap their neighbours.
    let (mut frame, frame_occluded) = crate::straighten::level(&ocr, occluded)
        .unwrap_or_else(|| (ocr.clone(), occluded.to_vec()));
    let split = split_margins(&frame);
    for (index, suspect) in split.body.iter().zip(crate::assess::layout_suspects_with(
        &frame,
        &split.body,
        &frame_occluded,
    )) {
        for lines in [&mut ocr.lines, &mut frame.lines] {
            if let Some(line) = lines.get_mut(*index as usize) {
                line.layout_suspect = suspect;
            }
        }
    }
    let header: Vec<Vec<&OcrWord>> = split
        .header
        .iter()
        .map(|row| row.words(&frame.lines))
        .collect();
    let footer: Vec<Vec<&OcrWord>> = split
        .footer
        .iter()
        .map(|row| row.words(&frame.lines))
        .collect();
    let margins = read_margins(&header, &footer, frame.width);
    let quality = crate::quality::grade_with(
        &frame,
        &split.body,
        margins.number.is_some(),
        metrics,
        &frame_occluded,
    );
    log::debug!(
        "ocr.interpret lines={} body={} noise={} number={:?} header={:?} footer={:?} grade={:?}",
        ocr.lines.len(),
        split.body.len(),
        split.noise.len(),
        margins.number.as_ref().map(|number| number.label),
        margins.header_text,
        margins.footer_text,
        quality.grade
    );
    PageReading {
        body_lines: split.body,
        header_text: margins.header_text,
        footer_text: margins.footer_text,
        printed_number: margins.number,
        quality,
        ocr,
        occluded: occluded.to_vec(),
        pipeline_version: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::*;
    use bocr_ocr_models::{PageLabel, QualityGrade, QualityIssue};

    const HEADER_TOP: i32 = 140;
    const FOOTER_TOP: i32 = 2545;

    fn metrics() -> FrameMetrics {
        FrameMetrics {
            sharpness: 300.0,
            ..FrameMetrics::default()
        }
    }

    /// A running title in capitals: shorter than body lines (no ascenders/descenders).
    fn caps(mut line: OcrLine) -> OcrLine {
        for word in &mut line.words {
            word.bbox.bottom = word.bbox.top + LINE_HEIGHT * 3 / 4;
        }
        line.bbox.bottom = line.bbox.top + LINE_HEIGHT * 3 / 4;
        line
    }

    fn title_line() -> OcrLine {
        caps(text_line(&["THE", "LIGHTHOUSE"], 700, HEADER_TOP, 93.0))
    }

    #[test]
    fn header_title_with_corner_number() {
        let mut lines = vec![
            title_line(),
            line(vec![word("143", 1500, HEADER_TOP, RIGHT, 95.0)]),
        ];
        lines.extend(body(25, BODY_TOP, 92.0));
        let reading = interpret(page(lines), &metrics());
        let number = reading.printed_number.as_ref().unwrap();
        assert_eq!(number.label, PageLabel::arabic(143));
        assert_eq!(number.position, MarginPosition::Header);
        assert_eq!(number.horizontal, HorizontalPosition::Right);
        assert!(number.confidence > 0.85, "{number:?}");
        assert_eq!(reading.header_text.as_deref(), Some("THE LIGHTHOUSE"));
        assert_eq!(reading.footer_text, None);
        assert_eq!(reading.body_lines, (2..27).collect::<Vec<u32>>());
        assert_eq!(reading.quality.grade, QualityGrade::Good);
    }

    #[test]
    fn parity_mismatch_lowers_confidence() {
        let build = |text: &str| {
            let mut lines = vec![
                title_line(),
                line(vec![word(text, 1500, HEADER_TOP, RIGHT, 95.0)]),
            ];
            lines.extend(body(25, BODY_TOP, 92.0));
            interpret(page(lines), &metrics()).printed_number.unwrap()
        };
        assert!(build("142").confidence < build("143").confidence);
    }

    #[test]
    fn centered_footer_number() {
        let mut lines = body(30, BODY_TOP, 92.0);
        lines.push(line(vec![word("57", 878, FOOTER_TOP, 922, 90.0)]));
        let reading = interpret(page(lines), &metrics());
        let number = reading.printed_number.as_ref().unwrap();
        assert_eq!(number.label, PageLabel::arabic(57));
        assert_eq!(number.position, MarginPosition::Footer);
        assert_eq!(number.horizontal, HorizontalPosition::Center);
        assert_eq!(reading.header_text, None);
        assert_eq!(reading.footer_text, None);
        assert_eq!(reading.body_lines.len(), 30);
    }

    #[test]
    fn number_combined_with_header_title() {
        let mut header = vec![word("142", LEFT, HEADER_TOP, 290, 94.0)];
        header.extend(text_line(&["THE", "LIGHTHOUSE"], 700, HEADER_TOP, 93.0).words);
        let mut lines = vec![line(header)];
        lines.extend(body(25, BODY_TOP, 92.0));
        let reading = interpret(page(lines), &metrics());
        let number = reading.printed_number.as_ref().unwrap();
        assert_eq!(number.label, PageLabel::arabic(142));
        assert_eq!(number.horizontal, HorizontalPosition::Left);
        assert_eq!(number.raw, "142");
        assert_eq!(reading.header_text.as_deref(), Some("THE LIGHTHOUSE"));
        assert_eq!(reading.body_lines.len(), 25);
    }

    #[test]
    fn header_without_number() {
        let mut lines = vec![title_line()];
        lines.extend(body(25, BODY_TOP, 92.0));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(reading.printed_number, None);
        assert_eq!(reading.header_text.as_deref(), Some("THE LIGHTHOUSE"));
        assert_eq!(reading.body_lines.len(), 25);
        assert!(reading.quality.issues.contains(&QualityIssue::NoPageNumber));
        assert_eq!(reading.quality.grade, QualityGrade::Good);
    }

    #[test]
    fn chapter_number_in_header_is_not_a_page_number() {
        let mut lines = vec![text_line(&["CHAPTER", "12"], 760, HEADER_TOP, 93.0)];
        lines.extend(body(25, BODY_TOP, 92.0));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(reading.printed_number, None);
        assert_eq!(reading.header_text.as_deref(), Some("CHAPTER 12"));
    }

    #[test]
    fn chapter_opener_with_footer_number() {
        let mut lines = vec![text_line(&["CHAPTER", "SEVEN"], 700, 900, 93.0)];
        lines.extend(body(15, 1050, 92.0));
        lines.push(line(vec![word("37", 878, FOOTER_TOP, 922, 91.0)]));
        let reading = interpret(page(lines), &metrics());
        let number = reading.printed_number.as_ref().unwrap();
        assert_eq!(number.label, PageLabel::arabic(37));
        assert_eq!(number.position, MarginPosition::Footer);
        assert_eq!(reading.header_text, None);
        assert_eq!(reading.body_lines, (0..16).collect::<Vec<u32>>());
        assert!(reading.body_text().starts_with("CHAPTER SEVEN"));
    }

    #[test]
    fn short_last_body_line_in_bottom_zone_stays_body() {
        let mut lines = body(36, BODY_TOP, 92.0);
        let last_top = BODY_TOP + PITCH * 36;
        lines.push(text_line(&["said", "he."], LEFT, last_top, 92.0));
        assert!(
            last_top + LINE_HEIGHT / 2 > 2430,
            "fixture must reach the footer zone"
        );
        let reading = interpret(page(lines), &metrics());
        assert_eq!(reading.body_lines.len(), 37);
        assert_eq!(reading.footer_text, None);
        assert_eq!(reading.printed_number, None);
    }

    #[test]
    fn number_inside_first_body_line_is_ignored() {
        let mut lines = body(25, BODY_TOP, 92.0);
        lines[0] = text_line(
            &[
                "In", "1942", "the", "keeper", "came", "home", "again", "to", "the", "town",
            ],
            LEFT,
            BODY_TOP,
            92.0,
        );
        let reading = interpret(page(lines), &metrics());
        assert_eq!(reading.printed_number, None);
        assert_eq!(reading.body_lines.len(), 25);
    }

    #[test]
    fn lines_split_into_rows_by_overlap() {
        let lines = vec![
            title_line(),
            line(vec![word("143", 1500, HEADER_TOP + 3, RIGHT, 95.0)]),
            text_line(&["body"], LEFT, BODY_TOP, 90.0),
        ];
        let rows = rows(&lines);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].lines, vec![0, 1]);
    }

    /// A centred running foot: `number` then a capitals title, as one row.
    fn running_foot(number: &str, confidence: f32) -> OcrLine {
        let mut words = vec![word(number, 760, FOOTER_TOP, 830, confidence)];
        words.extend(
            caps(text_line(
                &["ON", "MARRIAGE", "AND", "FAMILY", "LIFE"],
                850,
                FOOTER_TOP,
                96.0,
            ))
            .words,
        );
        caps(line(words))
    }

    #[test]
    fn number_before_centred_running_title() {
        let mut lines = body(30, BODY_TOP, 92.0);
        lines.push(running_foot("[5]", 94.0));
        let reading = interpret(page(lines), &metrics());
        let number = reading.printed_number.as_ref().expect("page number");
        assert_eq!(number.label, PageLabel::arabic(5));
        assert_eq!(number.position, MarginPosition::Footer);
        assert_eq!(number.horizontal, HorizontalPosition::Center);
        assert_eq!(
            reading.footer_text.as_deref(),
            Some("ON MARRIAGE AND FAMILY LIFE")
        );
        assert_eq!(reading.body_lines.len(), 30);
    }

    #[test]
    fn number_after_centred_running_title() {
        let mut lines = vec![caps(text_line(
            &["ST.", "JOHN", "CHRYSOSTOM", "6"],
            700,
            HEADER_TOP,
            95.0,
        ))];
        lines.extend(body(25, BODY_TOP, 92.0));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(
            reading.printed_number.as_ref().map(|n| n.label),
            Some(PageLabel::arabic(6))
        );
        assert_eq!(reading.header_text.as_deref(), Some("ST. JOHN CHRYSOSTOM"));
    }

    #[test]
    fn misread_numbers_in_running_titles_are_rejected_but_the_title_is_kept() {
        for raw in ["[5S]", "2]"] {
            let mut lines = body(30, BODY_TOP, 92.0);
            lines.push(running_foot(raw, 55.0));
            // Page-edge noise under the footer.
            lines.push(line(vec![word("o—", 1700, 2620, 1760, 0.0)]));
            let reading = interpret(page(lines), &metrics());
            assert_eq!(reading.printed_number, None, "{raw}");
            assert_eq!(
                reading.footer_text.as_deref(),
                Some("ON MARRIAGE AND FAMILY LIFE"),
                "{raw}"
            );
            assert_eq!(
                reading.body_lines.len(),
                30,
                "{raw}: footer and noise are not body"
            );
        }
    }

    #[test]
    fn stray_mark_before_the_number_is_ignored() {
        let mut lines = body(30, BODY_TOP, 92.0);
        let mut foot = running_foot("[9]", 91.0);
        foot.words.insert(0, word("i", 420, FOOTER_TOP, 432, 53.0));
        lines.push(line(foot.words));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(
            reading.printed_number.as_ref().map(|n| n.label),
            Some(PageLabel::arabic(9))
        );
    }

    #[test]
    fn lowercase_short_row_with_a_number_is_not_a_running_title() {
        let mut lines = body(30, BODY_TOP, 92.0);
        lines.push(text_line(
            &["in", "398", "he", "was", "taken."],
            700,
            FOOTER_TOP,
            95.0,
        ));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(reading.printed_number, None);
    }

    #[test]
    fn numbered_part_heading_is_not_a_page_number() {
        let mut lines = vec![caps(text_line(&["PART", "II"], 800, HEADER_TOP, 95.0))];
        lines.extend(body(25, BODY_TOP, 92.0));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(reading.printed_number, None);
    }

    #[test]
    fn tall_capitals_top_line_is_a_chapter_heading() {
        let mut lines = vec![text_line(&["INTRODUCTION"], 700, HEADER_TOP, 96.0)];
        lines.extend(body(25, BODY_TOP, 92.0));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(reading.header_text, None);
        assert_eq!(reading.body_lines.len(), 26);
        assert!(reading.body_text().starts_with("INTRODUCTION"));
    }

    #[test]
    fn speck_is_not_a_page_number() {
        let mut lines = body(30, BODY_TOP, 92.0);
        let mut speck = word("3", 1600, FOOTER_TOP - 15, 1606, 90.0);
        speck.bbox.bottom = speck.bbox.top + 10;
        lines.push(line(vec![speck]));
        lines.push(running_foot("[6]", 94.0));
        let reading = interpret(page(lines), &metrics());
        assert_eq!(
            reading.printed_number.as_ref().map(|n| n.label),
            Some(PageLabel::arabic(6))
        );
    }

    #[test]
    fn hand_hides_words_without_garbling_the_page() {
        let lines = body(30, BODY_TOP, 92.0);
        let hand = BBox {
            left: 900,
            top: BODY_TOP + 10 * PITCH,
            right: 1300,
            bottom: BODY_TOP + 20 * PITCH,
        };
        let mut ocr = page(lines);
        crate::fixtures::smudge(&mut ocr, &hand);
        let reading = interpret_with(ocr, &metrics(), &[hand]);
        assert_eq!(reading.occluded, vec![hand]);
        assert!(reading.body().all(|line| !line.layout_suspect));
        assert!(reading.body().filter(|line| line.cut_end).count() >= 10);
        assert!(!reading.quality.issues.contains(&QualityIssue::Garbled));
        assert!(reading.quality.issues.contains(&QualityIssue::Clipped));
        assert_eq!(reading.quality.grade, QualityGrade::Acceptable);
        // Without the occluder the same holes would be suspect.
        let mut holed = page(body(30, BODY_TOP, 92.0));
        crate::fixtures::smudge(&mut holed, &hand);
        crate::occlusion::apply_occlusion(&mut holed, &[hand]);
        let rejoined: Vec<OcrLine> = rows(&holed.lines)
            .iter()
            .map(|row| {
                let mut words: Vec<OcrWord> =
                    row.words(&holed.lines).into_iter().cloned().collect();
                words.sort_by_key(|word| word.bbox.left);
                line(words)
            })
            .collect();
        let blind = interpret(page(rejoined), &metrics());
        assert!(blind.body().filter(|line| line.layout_suspect).count() >= 5);
    }

    #[test]
    fn empty_page() {
        let reading = interpret(page(Vec::new()), &metrics());
        assert_eq!(reading.body_lines, Vec::<u32>::new());
        assert_eq!(reading.printed_number, None);
        assert_eq!(reading.quality.grade, QualityGrade::Poor);
    }
}
