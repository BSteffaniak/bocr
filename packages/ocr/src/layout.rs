//! Header/footer separation and page-number extraction from OCR lines.

use bocr_ocr_models::{
    BBox, HorizontalPosition, MarginPosition, OcrLine, OcrWord, PageOcr, PageReading,
    PrintedPageNumber,
};
use bocr_vision_models::FrameMetrics;

use crate::number::parse_page_number;
use crate::quality::grade;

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

/// Which rows are running headers and footers.
#[derive(Debug, Default)]
pub struct MarginSplit {
    /// Header rows, top to bottom.
    pub header: Vec<Row>,
    /// Footer rows, top to bottom.
    pub footer: Vec<Row>,
    /// Indices of body lines, ascending (original reading order).
    pub body: Vec<u32>,
}

/// Splits the page's lines into header rows, footer rows and body lines.
#[must_use]
pub fn split_margins(ocr: &PageOcr) -> MarginSplit {
    let rows = rows(&ocr.lines);
    #[allow(clippy::cast_precision_loss)] // page heights are far below 2^24
    let height = if ocr.height > 0 {
        ocr.height as f32
    } else {
        rows.last().map_or(1.0, |row| row.bbox.bottom.max(1) as f32)
    };
    let pitch = body_pitch(&rows);
    let zone = height * MARGIN_ZONE;
    let is_margin = |row: &Row, neighbour: Option<&Row>, in_zone: bool| {
        let words = row.words(&ocr.lines);
        if !in_zone || words.is_empty() || words.len() > MAX_MARGIN_WORDS {
            return false;
        }
        let ratio = neighbour.map_or(f32::INFINITY, |other| {
            (other.centre() - row.centre()).abs() / pitch
        });
        ratio >= ISOLATION_PITCHES
            || (words.len() <= SHORT_ROW_WORDS && ratio >= SHORT_ISOLATION_PITCHES)
            || (is_sole_number(&words) && ratio >= NUMBER_ISOLATION_PITCHES)
    };

    let mut header_count = 0;
    while header_count < MAX_MARGIN_ROWS.min(rows.len()) {
        let row = &rows[header_count];
        if !is_margin(row, rows.get(header_count + 1), row.centre() <= zone) {
            break;
        }
        header_count += 1;
    }
    let mut footer_count = 0;
    while footer_count < MAX_MARGIN_ROWS && header_count + footer_count < rows.len() {
        let index = rows.len() - 1 - footer_count;
        let neighbour = index.checked_sub(1).and_then(|prev| rows.get(prev));
        let row = &rows[index];
        if !is_margin(row, neighbour, row.centre() >= height - zone) {
            break;
        }
        footer_count += 1;
    }

    let mut rows = rows;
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

/// Position plausibility of a number at `index` among a row's content words.
fn position_score(content: &[&OcrWord], index: usize, place: HorizontalPosition) -> Option<f32> {
    if content.len() == 1 {
        return Some(1.0);
    }
    let first = index == 0 && place == HorizontalPosition::Left;
    let last = index + 1 == content.len() && place == HorizontalPosition::Right;
    if !(first || last) {
        return None;
    }
    let neighbour = if first {
        content.get(1)
    } else {
        content.get(index - 1)
    };
    let heading = neighbour.is_some_and(|word| {
        let lower = word
            .text
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        NUMBERED_HEADINGS.contains(&lower.as_str())
    });
    if heading { None } else { Some(0.95) }
}

fn row_candidates(
    words: &[&OcrWord],
    side: MarginPosition,
    row: usize,
    width: u32,
    out: &mut Vec<Candidate>,
) {
    let content: Vec<(usize, &OcrWord)> = words
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, word)| is_content(word))
        .collect();
    let content_words: Vec<&OcrWord> = content.iter().map(|(_, word)| *word).collect();
    for (content_index, (word_index, word)) in content.iter().enumerate() {
        let Some((label, plausibility)) = parse_page_number(&word.text) else {
            continue;
        };
        let place = horizontal(&word.bbox, width);
        let Some(mut position) = position_score(&content_words, content_index, place) else {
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
            word: *word_index,
        });
    }
}

fn join_text<'a>(rows: impl Iterator<Item = Vec<&'a OcrWord>>) -> Option<String> {
    let text = rows
        .map(|words| {
            words
                .iter()
                .filter(|word| is_content(word))
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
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
/// * Header/footer rows are rows (lines with overlapping vertical extent) whose centre lies
///   in the top/bottom [`MARGIN_ZONE`] of the page and that are isolated from the nearest
///   body row by at least [`ISOLATION_PITCHES`] median line pitches (less for short rows or
///   a bare page number). At most two rows per side; rows with more than
///   [`MAX_MARGIN_WORDS`] words are always body.
/// * A page number is a margin token that parses with [`parse_page_number`] and is either
///   alone on its row or at the row's outer end (first word on the left, last on the right).
///   Its confidence multiplies OCR confidence, parse plausibility and position (penalized
///   when the parity disagrees with the side: verso/left pages are even).
/// * Body lines get [`OcrLine::layout_suspect`] from [`crate::layout_suspects`] before
///   grading, so [`crate::assess_line`] sees holes and mixed rows.
#[must_use]
pub fn interpret(mut ocr: PageOcr, metrics: &FrameMetrics) -> PageReading {
    let split = split_margins(&ocr);
    for (index, suspect) in split
        .body
        .iter()
        .zip(crate::assess::layout_suspects(&ocr, &split.body))
    {
        if let Some(line) = ocr.lines.get_mut(*index as usize) {
            line.layout_suspect = suspect;
        }
    }
    let header: Vec<Vec<&OcrWord>> = split
        .header
        .iter()
        .map(|row| row.words(&ocr.lines))
        .collect();
    let footer: Vec<Vec<&OcrWord>> = split
        .footer
        .iter()
        .map(|row| row.words(&ocr.lines))
        .collect();
    let margins = read_margins(&header, &footer, ocr.width);
    let quality = grade(&ocr, &split.body, margins.number.is_some(), metrics);
    log::debug!(
        "ocr.interpret lines={} body={} number={:?} header={:?} grade={:?}",
        ocr.lines.len(),
        split.body.len(),
        margins.number.as_ref().map(|number| number.label),
        margins.header_text,
        quality.grade
    );
    PageReading {
        body_lines: split.body,
        header_text: margins.header_text,
        footer_text: margins.footer_text,
        printed_number: margins.number,
        quality,
        ocr,
        occluded: Vec::new(),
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

    fn title_line() -> OcrLine {
        text_line(&["THE", "LIGHTHOUSE"], 700, HEADER_TOP, 93.0)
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

    #[test]
    fn empty_page() {
        let reading = interpret(page(Vec::new()), &metrics());
        assert_eq!(reading.body_lines, Vec::<u32>::new());
        assert_eq!(reading.printed_number, None);
        assert_eq!(reading.quality.grade, QualityGrade::Poor);
    }
}
