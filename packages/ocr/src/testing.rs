//! Synthetic book-page rendering for tests and fixtures (feature `testing`).
//!
//! Renders text with the embedded `DejaVu` Serif font (`tests/fixtures/DejaVuSerif.ttf`,
//! permissive Bitstream Vera license, see `tests/fixtures/DejaVuSerif-LICENSE.txt`) into a
//! [`GrayImage`]: black anti-aliased text on white paper.
//!
//! ```
//! use bocr_ocr::testing::{SyntheticPage, SAMPLE_PROSE};
//!
//! let page = SyntheticPage::novel(300)
//!     .with_header("THE LIGHTHOUSE")
//!     .with_corner_number("142")
//!     .with_body(SAMPLE_PROSE)
//!     .render();
//! assert_eq!((page.width, page.height), (1800, 2700));
//! ```

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use bocr_ocr_models::{HorizontalPosition, MarginPosition};
use bocr_vision_models::GrayImage;

static DEJAVU_SERIF: &[u8] = include_bytes!("../tests/fixtures/DejaVuSerif.ttf");

/// Original English prose (public domain, written for these tests), as paragraphs. About
/// 330 words: fills a typical novel page.
pub const SAMPLE_PROSE: &[&str] = &[
    "The morning came slowly over the water, and the keeper stood at the narrow window \
     watching the grey light spread across the harbour. He had slept badly, as he always did \
     when the wind turned in the night, and his hands were stiff with cold. Below him the \
     boats lay quiet against the stone wall, their ropes creaking softly with the tide.",
    "He thought of his sister, who had written again to ask when he would come home. It was \
     a question he had never learned to answer. The lamp needed him, or so he told himself, \
     and the town needed the lamp. Every evening he climbed the long stair and trimmed the \
     wick and polished the great lens until it shone like a second moon above the rocks.",
    "There had been a time, years before, when he believed that he would leave. He had \
     saved his wages in a tin box beneath the bed and studied the maps of distant countries \
     by candlelight. But the seasons turned, the box grew heavy, and the maps grew soft \
     along their folds. Now he rarely opened them at all.",
    "When the bell rang for breakfast he went down to the kitchen, where the old woman from \
     the village had left bread and a pot of strong tea. She did not stay to talk; she never \
     did. He ate in silence and listened to the gulls quarrelling on the roof, and when he \
     had finished he washed the cup and set it carefully on the shelf beside the others.",
    "Outside, the fishermen were already preparing their nets. One of them raised a hand in \
     greeting, and the keeper nodded in return. It was enough. In this place a nod could \
     carry the weight of a whole conversation, and nobody expected more.",
];

/// The embedded `DejaVu` Serif font.
///
/// # Panics
///
/// * never in practice: the embedded font is valid
#[must_use]
pub fn font() -> FontRef<'static> {
    FontRef::try_from_slice(DEJAVU_SERIF).expect("embedded DejaVu Serif is a valid font")
}

/// A white page that text can be drawn onto.
#[derive(Clone, Debug)]
pub struct Canvas {
    /// The rendered image (255 = paper, 0 = ink).
    pub image: GrayImage,
    font: FontRef<'static>,
}

impl Canvas {
    /// A blank white canvas.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            image: GrayImage::filled(width, height, 255),
            font: font(),
        }
    }

    /// Advance width of `text` at an em size of `px` pixels, including kerning.
    #[must_use]
    pub fn text_width(&self, text: &str, px: f32) -> f32 {
        let scaled = self.font.as_scaled(PxScale::from(px));
        let mut width = 0.0;
        let mut previous = None;
        for c in text.chars() {
            let id = scaled.glyph_id(c);
            if let Some(prev) = previous {
                width += scaled.kern(prev, id);
            }
            width += scaled.h_advance(id);
            previous = Some(id);
        }
        width
    }

    /// Draws `text` with its left edge at `x` and baseline at `baseline` (pixels), em size
    /// `px`. Ink darkens the existing pixels; parts outside the canvas are clipped.
    pub fn draw_text(&mut self, text: &str, x: f32, baseline: f32, px: f32) {
        let scaled = self.font.as_scaled(PxScale::from(px));
        let (width, height) = (self.image.width, self.image.height);
        let mut caret = x;
        let mut previous = None;
        for c in text.chars() {
            let id = scaled.glyph_id(c);
            if let Some(prev) = previous {
                caret += scaled.kern(prev, id);
            }
            let glyph = id.with_scale_and_position(px, point(caret, baseline));
            caret += scaled.h_advance(id);
            previous = Some(id);
            let Some(outline) = self.font.outline_glyph(glyph) else {
                continue;
            };
            let bounds = outline.px_bounds();
            let data = &mut self.image.data;
            outline.draw(|gx, gy, coverage| {
                #[allow(clippy::cast_possible_truncation)] // pixel bounds are small
                let (px_x, px_y) = (
                    i64::from(gx) + bounds.min.x as i64,
                    i64::from(gy) + bounds.min.y as i64,
                );
                if px_x < 0 || px_y < 0 || px_x >= i64::from(width) || px_y >= i64::from(height) {
                    return;
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let (index, ink) = (
                    px_y as usize * width as usize + px_x as usize,
                    (255.0 * (1.0 - coverage.clamp(0.0, 1.0))).round() as u8,
                );
                data[index] = data[index].min(ink);
            });
        }
    }
}

/// Where the page number is printed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumberPlacement {
    /// The printed text, e.g. `"142"` or `"xiv"`.
    pub text: String,
    /// Header or footer.
    pub position: MarginPosition,
    /// Left corner, centre or right corner.
    pub horizontal: HorizontalPosition,
}

/// A synthetic single-column novel page (trade paperback proportions, 6 x 9 in).
#[derive(Clone, Debug)]
pub struct SyntheticPage {
    /// Resolution in pixels per inch; all geometry scales with it.
    pub ppi: u32,
    /// Page width in inches.
    pub width_in: f32,
    /// Page height in inches.
    pub height_in: f32,
    /// Side margins in inches.
    pub side_margin_in: f32,
    /// Running header baseline from the top edge, in inches.
    pub header_baseline_in: f32,
    /// Footer baseline from the bottom edge, in inches.
    pub footer_baseline_in: f32,
    /// First body baseline from the top edge, in inches.
    pub body_top_in: f32,
    /// Lowest allowed body baseline from the bottom edge, in inches.
    pub body_bottom_in: f32,
    /// Body type size in points.
    pub body_pt: f32,
    /// Header/footer type size in points.
    pub margin_pt: f32,
    /// Line pitch as a multiple of the body type size.
    pub leading: f32,
    /// Maximum number of body lines (`None` = until the bottom margin).
    pub max_lines: Option<usize>,
    /// Running header text (centred), if any.
    pub header: Option<String>,
    /// Chapter heading drawn centred above the body (chapter openers), if any.
    pub chapter_heading: Option<String>,
    /// Page number, if any.
    pub number: Option<NumberPlacement>,
    /// Body paragraphs (wrapped, first lines indented).
    pub paragraphs: Vec<String>,
}

impl SyntheticPage {
    /// A blank 6 x 9 in page at `ppi` with 11 pt body text and 0.75 in side margins.
    #[must_use]
    pub const fn novel(ppi: u32) -> Self {
        Self {
            ppi,
            width_in: 6.0,
            height_in: 9.0,
            side_margin_in: 0.75,
            header_baseline_in: 0.55,
            footer_baseline_in: 0.5,
            body_top_in: 1.0,
            body_bottom_in: 0.85,
            body_pt: 11.0,
            margin_pt: 10.0,
            leading: 1.3,
            max_lines: None,
            header: None,
            chapter_heading: None,
            number: None,
            paragraphs: Vec::new(),
        }
    }

    /// Sets a centred running header.
    #[must_use]
    pub fn with_header(mut self, text: &str) -> Self {
        self.header = Some(text.to_string());
        self
    }

    /// Puts the page number in the header's outer corner: right for odd (recto) numbers,
    /// left otherwise (Roman numbers are judged by their value too).
    #[must_use]
    pub fn with_corner_number(mut self, text: &str) -> Self {
        let odd = crate::parse_page_number(text).is_some_and(|(label, _)| label.is_recto());
        self.number = Some(NumberPlacement {
            text: text.to_string(),
            position: MarginPosition::Header,
            horizontal: if odd {
                HorizontalPosition::Right
            } else {
                HorizontalPosition::Left
            },
        });
        self
    }

    /// Puts the page number centred in the footer.
    #[must_use]
    pub fn with_footer_number(mut self, text: &str) -> Self {
        self.number = Some(NumberPlacement {
            text: text.to_string(),
            position: MarginPosition::Footer,
            horizontal: HorizontalPosition::Center,
        });
        self
    }

    /// Sets the body paragraphs.
    #[must_use]
    pub fn with_body(mut self, paragraphs: &[&str]) -> Self {
        self.paragraphs = paragraphs.iter().map(ToString::to_string).collect();
        self
    }

    /// Makes this a chapter opener: a centred heading and the body starting a third of the
    /// way down, with no running header.
    #[must_use]
    pub fn with_chapter_heading(mut self, text: &str) -> Self {
        self.chapter_heading = Some(text.to_string());
        self.header = None;
        self.body_top_in = self.height_in / 3.0;
        self
    }

    /// Limits the number of body lines.
    #[must_use]
    pub const fn with_max_lines(mut self, lines: usize) -> Self {
        self.max_lines = Some(lines);
        self
    }

    #[allow(clippy::cast_precision_loss)] // ppi is small
    fn px(&self, inches: f32) -> f32 {
        inches * self.ppi as f32
    }

    /// Body lines after greedy word wrapping (first line of each paragraph indented).
    #[must_use]
    pub fn wrapped_lines(&self) -> Vec<(bool, String)> {
        let canvas = Canvas::new(1, 1);
        let body_px = self.px(self.body_pt / 72.0);
        let measure = self.px(self.side_margin_in.mul_add(-2.0, self.width_in));
        let indent = body_px * 1.5;
        let mut out = Vec::new();
        for paragraph in &self.paragraphs {
            let mut line = String::new();
            let mut first = true;
            for word in paragraph.split_whitespace() {
                let candidate = if line.is_empty() {
                    word.to_string()
                } else {
                    format!("{line} {word}")
                };
                let available = if first { measure - indent } else { measure };
                if !line.is_empty() && canvas.text_width(&candidate, body_px) > available {
                    out.push((first, std::mem::take(&mut line)));
                    first = false;
                    line = word.to_string();
                } else {
                    line = candidate;
                }
            }
            if !line.is_empty() {
                out.push((first, line));
            }
        }
        out
    }

    /// Renders the page.
    #[must_use]
    pub fn render(&self) -> GrayImage {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // page size
        let (width, height) = (
            self.px(self.width_in).round() as u32,
            self.px(self.height_in).round() as u32,
        );
        let mut canvas = Canvas::new(width, height);
        let (page_w, page_h) = (self.px(self.width_in), self.px(self.height_in));
        let body_px = self.px(self.body_pt / 72.0);
        let margin_px = self.px(self.margin_pt / 72.0);
        let left = self.px(self.side_margin_in);
        let right = page_w - left;
        let header_y = self.px(self.header_baseline_in);
        let footer_y = page_h - self.px(self.footer_baseline_in);

        if let Some(header) = &self.header {
            let w = canvas.text_width(header, margin_px);
            canvas.draw_text(header, (page_w - w) / 2.0, header_y, margin_px);
        }
        if let Some(number) = &self.number {
            let w = canvas.text_width(&number.text, margin_px);
            let x = match number.horizontal {
                HorizontalPosition::Left => left,
                HorizontalPosition::Center => (page_w - w) / 2.0,
                HorizontalPosition::Right => right - w,
            };
            let y = match number.position {
                MarginPosition::Header => header_y,
                MarginPosition::Footer => footer_y,
            };
            canvas.draw_text(&number.text, x, y, margin_px);
        }
        let mut baseline = self.px(self.body_top_in);
        if let Some(heading) = &self.chapter_heading {
            let heading_px = body_px * 1.6;
            let w = canvas.text_width(heading, heading_px);
            canvas.draw_text(heading, (page_w - w) / 2.0, baseline, heading_px);
            baseline = (body_px * self.leading).mul_add(3.0, baseline);
        }
        let pitch = body_px * self.leading;
        let bottom = page_h - self.px(self.body_bottom_in);
        for (index, (indented, line)) in self.wrapped_lines().into_iter().enumerate() {
            if baseline > bottom || self.max_lines.is_some_and(|max| index >= max) {
                break;
            }
            let x = if indented {
                body_px.mul_add(1.5, left)
            } else {
                left
            };
            canvas.draw_text(&line, x, baseline, body_px);
            baseline += pitch;
        }
        canvas.image
    }
}
