//! Hand-built `PageOcr` fixtures for unit tests (1800 x 2700 page, 300 ppi novel layout).

// Fixture sizes and counts are tiny; float conversions are exact.
#![allow(clippy::cast_precision_loss)]

use bocr_ocr_models::{BBox, OcrLine, OcrWord, PageOcr};

pub const WIDTH: u32 = 1800;
pub const HEIGHT: u32 = 2700;
pub const LEFT: i32 = 225;
pub const RIGHT: i32 = 1575;
pub const BODY_TOP: i32 = 270;
pub const PITCH: i32 = 60;
pub const LINE_HEIGHT: i32 = 40;

const PROSE: &str = "the morning came slowly over the water and the keeper stood at the narrow \
    window watching the grey light spread across the harbour he had slept badly as he always \
    did when the wind turned in the night and his hands were stiff with cold below him the \
    boats lay quiet against the stone wall";

pub fn word(text: &str, left: i32, top: i32, right: i32, confidence: f32) -> OcrWord {
    OcrWord {
        text: text.to_string(),
        confidence,
        bbox: BBox {
            left,
            top,
            right,
            bottom: top + LINE_HEIGHT,
        },
    }
}

pub fn line(words: Vec<OcrWord>) -> OcrLine {
    let bbox = words
        .iter()
        .skip(1)
        .fold(words[0].bbox, |acc, word| acc.union(&word.bbox));
    OcrLine {
        confidence: words.iter().map(|w| w.confidence).sum::<f32>() / words.len() as f32,
        words,
        bbox,
        paragraph: 0,
        block: 0,
        layout_suspect: false,
        cut_end: false,
        cut_start: false,
    }
}

/// A line of `count` words spread across the measure starting at `left`.
pub fn text_line(texts: &[&str], left: i32, top: i32, confidence: f32) -> OcrLine {
    let mut x = left;
    let words = texts
        .iter()
        .map(|text| {
            let width = 22 * i32::try_from(text.len()).unwrap();
            let w = word(text, x, top, x + width, confidence);
            x += width + 20;
            w
        })
        .collect();
    line(words)
}

/// `count` body lines of ~11 prose words each, from `top` at the standard pitch.
pub fn body(count: usize, top: i32, confidence: f32) -> Vec<OcrLine> {
    let words: Vec<&str> = PROSE.split_whitespace().collect();
    (0..count)
        .map(|index| {
            let start = (index * 11) % words.len();
            let texts: Vec<&str> = (0..11).map(|i| words[(start + i) % words.len()]).collect();
            text_line(
                &texts,
                LEFT,
                top + PITCH * i32::try_from(index).unwrap(),
                confidence,
            )
        })
        .collect()
}

pub fn page(lines: Vec<OcrLine>) -> PageOcr {
    let words: Vec<f32> = lines
        .iter()
        .flat_map(|line| line.words.iter().map(|w| w.confidence))
        .collect();
    PageOcr {
        width: WIDTH,
        height: HEIGHT,
        mean_confidence: if words.is_empty() {
            0.0
        } else {
            words.iter().sum::<f32>() / words.len() as f32
        },
        lines,
    }
}

/// What OCR reads under a hand: words mostly inside `hand` become low-confidence junk.
pub fn smudge(ocr: &mut PageOcr, hand: &bocr_ocr_models::BBox) {
    for line in &mut ocr.lines {
        for word in &mut line.words {
            let b = &word.bbox;
            let rows = hand.bottom.min(b.bottom) - hand.top.max(b.top);
            let cols = hand.right.min(b.right) - hand.left.max(b.left);
            if rows * 2 >= b.height() && cols * 2 >= b.width() {
                word.text = "~|".to_string();
                word.confidence = 15.0;
            }
        }
    }
}
