//! Searchable PDF export: page images with an invisible text layer.

use std::fmt::Write as _;
use std::io::Write;

use bocr_ocr_models::BBox;
use pdf_writer::types::TextRenderingMode;
use pdf_writer::{Content, Filter, Finish, Name, Pdf, Rect, Ref, Str, TextStr};

use crate::ExportError;

/// One page of a searchable PDF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdfPage {
    /// Page image as a JPEG (grayscale or RGB), embedded unchanged.
    pub jpeg: Vec<u8>,
    /// Image width in pixels (must match the JPEG).
    pub width_px: u32,
    /// Image height in pixels (must match the JPEG).
    pub height_px: u32,
    /// Image resolution; sets the physical page size.
    pub ppi: u32,
    /// Recognized words with their boxes in image pixels.
    pub words: Vec<(String, BBox)>,
}

/// Helvetica ascent and descent (font units / 1000).
const ASCENT: f32 = 0.718;
const DESCENT: f32 = 0.207;

const FONT_NAME: Name<'static> = Name(b"F1");
const IMAGE_NAME: Name<'static> = Name(b"Im1");

/// Writes a searchable PDF.
///
/// Each page is sized from the image and its `ppi` (72 points per inch) and
/// shows the JPEG (embedded as-is with `DCTDecode`, `DeviceGray` or
/// `DeviceRGB` from its component count). On top, every word is drawn with
/// text render mode 3 (invisible) in Helvetica with `WinAnsiEncoding`, sized
/// to its box height and stretched with horizontal scaling (`Tz`) to its box
/// width, so search and selection line up with the image. A `ToUnicode`
/// `CMap` makes extraction exact for every Windows-1252 character; other
/// characters (non-Latin scripts) are written as `?`.
///
/// # Errors
///
/// * [`ExportError::InvalidJpeg`] if a page's JPEG cannot be parsed, has an
///   unsupported component count, or its size differs from `width_px` x
///   `height_px`
/// * [`ExportError::InvalidPage`] if a page has a zero size or `ppi`
/// * [`ExportError::Io`] if writing fails
pub fn write_pdf<W: Write>(title: &str, pages: &[PdfPage], mut out: W) -> Result<(), ExportError> {
    let mut next_id = Ref::new(1);
    let mut alloc = || next_id.bump();
    let catalog_id = alloc();
    let pages_id = alloc();
    let font_id = alloc();
    let cmap_id = alloc();
    let info_id = alloc();
    let page_ids: Vec<(Ref, Ref, Ref)> =
        pages.iter().map(|_| (alloc(), alloc(), alloc())).collect();

    let mut pdf = Pdf::new();
    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id)
        .kids(page_ids.iter().map(|(page, _, _)| *page))
        .count(i32::try_from(pages.len()).unwrap_or(i32::MAX));
    pdf.type1_font(font_id)
        .base_font(Name(b"Helvetica"))
        .encoding_predefined(Name(b"WinAnsiEncoding"))
        .to_unicode(cmap_id);
    pdf.stream(cmap_id, to_unicode_cmap().as_bytes());
    pdf.document_info(info_id)
        .title(TextStr(title))
        .producer(TextStr("bocr"));

    for (index, (page, (page_id, content_id, image_id))) in pages.iter().zip(&page_ids).enumerate()
    {
        if page.width_px == 0 || page.height_px == 0 || page.ppi == 0 {
            return Err(ExportError::InvalidPage {
                page: index,
                reason: "zero width, height or ppi".to_owned(),
            });
        }
        let info = jpeg_info(&page.jpeg).map_err(|reason| ExportError::InvalidJpeg {
            page: index,
            reason,
        })?;
        if (info.width, info.height) != (page.width_px, page.height_px) {
            return Err(ExportError::InvalidJpeg {
                page: index,
                reason: format!(
                    "image is {}x{}, page says {}x{}",
                    info.width, info.height, page.width_px, page.height_px
                ),
            });
        }
        #[allow(clippy::cast_precision_loss)] // pixel sizes are far below 2^24
        let scale = 72.0 / page.ppi as f32;
        #[allow(clippy::cast_precision_loss)]
        let (width, height) = (page.width_px as f32 * scale, page.height_px as f32 * scale);

        let mut image = pdf.image_xobject(*image_id, &page.jpeg);
        image.filter(Filter::DctDecode);
        image.width(i32::try_from(page.width_px).unwrap_or(i32::MAX));
        image.height(i32::try_from(page.height_px).unwrap_or(i32::MAX));
        if info.components == 1 {
            image.color_space().device_gray();
        } else {
            image.color_space().device_rgb();
        }
        image.bits_per_component(8);
        image.finish();

        let mut content = Content::new();
        content.save_state();
        content.transform([width, 0.0, 0.0, height, 0.0, 0.0]);
        content.x_object(IMAGE_NAME);
        content.restore_state();
        text_layer(&mut content, &page.words, scale, height);
        pdf.stream(*content_id, &content.finish());

        let mut pdf_page = pdf.page(*page_id);
        pdf_page
            .media_box(Rect::new(0.0, 0.0, width, height))
            .parent(pages_id)
            .contents(*content_id);
        let mut resources = pdf_page.resources();
        resources.x_objects().pair(IMAGE_NAME, *image_id);
        resources.fonts().pair(FONT_NAME, font_id);
        resources.finish();
        pdf_page.finish();
    }

    out.write_all(&pdf.finish())?;
    log::debug!("export.pdf pages={}", pages.len());
    Ok(())
}

/// Draws the words invisibly over the image.
fn text_layer(content: &mut Content, words: &[(String, BBox)], scale: f32, page_height: f32) {
    let mut started = false;
    for (text, bbox) in words {
        let encoded = encode_win_ansi(text.trim());
        if encoded.is_empty() || bbox.width() <= 0 || bbox.height() <= 0 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)] // pixel coordinates are small
        let (left, bottom, box_width, box_height) = (
            bbox.left as f32 * scale,
            (bbox.bottom as f32).mul_add(-scale, page_height),
            bbox.width() as f32 * scale,
            bbox.height() as f32 * scale,
        );
        let size = box_height / (ASCENT + DESCENT);
        let natural = encoded
            .iter()
            .map(|&code| helvetica_width(code))
            .sum::<f32>()
            / 1000.0
            * size;
        if natural <= 0.0 {
            continue;
        }
        if !started {
            content.begin_text();
            content.set_text_rendering_mode(TextRenderingMode::Invisible);
            started = true;
        }
        content.set_font(FONT_NAME, size);
        content.set_horizontal_scaling(100.0 * box_width / natural);
        content.set_text_matrix([1.0, 0.0, 0.0, 1.0, left, DESCENT.mul_add(size, bottom)]);
        content.show(Str(&encoded));
    }
    if started {
        content.end_text();
    }
}

/// Size and component count from a JPEG's start-of-frame segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JpegInfo {
    pub width: u32,
    pub height: u32,
    pub components: u8,
}

/// Parses the JPEG headers up to the first start-of-frame marker.
pub fn jpeg_info(data: &[u8]) -> Result<JpegInfo, String> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        return Err("missing SOI marker".to_owned());
    }
    let mut position = 2;
    loop {
        // Skip fill bytes before the marker code.
        while data.get(position) == Some(&0xFF) && data.get(position + 1) == Some(&0xFF) {
            position += 1;
        }
        let (Some(0xFF), Some(&marker)) = (data.get(position), data.get(position + 1)) else {
            return Err("truncated before a frame header".to_owned());
        };
        position += 2;
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if marker == 0xDA || marker == 0xD9 {
            return Err("no frame header before scan data".to_owned());
        }
        let length = data
            .get(position..position + 2)
            .map(|bytes| usize::from(u16::from_be_bytes([bytes[0], bytes[1]])))
            .ok_or("truncated segment length")?;
        let is_frame = matches!(marker, 0xC0..=0xCF) && !matches!(marker, 0xC4 | 0xC8 | 0xCC);
        if is_frame {
            let header = data
                .get(position + 2..position + 8)
                .ok_or("truncated frame header")?;
            let height = u32::from(u16::from_be_bytes([header[1], header[2]]));
            let width = u32::from(u16::from_be_bytes([header[3], header[4]]));
            let components = header[5];
            if !matches!(components, 1 | 3) {
                return Err(format!("unsupported component count {components}"));
            }
            if width == 0 || height == 0 {
                return Err("zero image size".to_owned());
            }
            return Ok(JpegInfo {
                width,
                height,
                components,
            });
        }
        position += length;
    }
}

/// Encodes text in `WinAnsiEncoding`; unmappable characters become `?`.
fn encode_win_ansi(text: &str) -> Vec<u8> {
    text.chars()
        .map(|c| char_to_win_ansi(c).unwrap_or(b'?'))
        .collect()
}

/// Windows-1252 code points 0x80-0x9F.
const WIN_ANSI_HIGH: [(u8, char); 27] = [
    (0x80, '€'),
    (0x82, '‚'),
    (0x83, 'ƒ'),
    (0x84, '„'),
    (0x85, '…'),
    (0x86, '†'),
    (0x87, '‡'),
    (0x88, 'ˆ'),
    (0x89, '‰'),
    (0x8A, 'Š'),
    (0x8B, '‹'),
    (0x8C, 'Œ'),
    (0x8E, 'Ž'),
    (0x91, '‘'),
    (0x92, '’'),
    (0x93, '“'),
    (0x94, '”'),
    (0x95, '•'),
    (0x96, '–'),
    (0x97, '—'),
    (0x98, '˜'),
    (0x99, '™'),
    (0x9A, 'š'),
    (0x9B, '›'),
    (0x9C, 'œ'),
    (0x9E, 'ž'),
    (0x9F, 'Ÿ'),
];

fn char_to_win_ansi(c: char) -> Option<u8> {
    match c {
        '\u{20}'..='\u{7E}' | '\u{A0}'..='\u{FF}' => u8::try_from(u32::from(c)).ok(),
        _ => WIN_ANSI_HIGH
            .iter()
            .find(|(_, mapped)| *mapped == c)
            .map(|(code, _)| *code),
    }
}

fn win_ansi_to_char(code: u8) -> Option<char> {
    match code {
        0x20..=0x7E | 0xA0..=0xFF => Some(char::from(code)),
        _ => WIN_ANSI_HIGH
            .iter()
            .find(|(mapped, _)| *mapped == code)
            .map(|(_, c)| *c),
    }
}

/// A `ToUnicode` `CMap` for every Windows-1252 code.
fn to_unicode_cmap() -> String {
    let pairs: Vec<(u8, char)> = (0u8..=255)
        .filter_map(|code| Some((code, win_ansi_to_char(code)?)))
        .collect();
    let mut out = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<00> <FF>\nendcodespacerange\n",
    );
    for chunk in pairs.chunks(100) {
        let _ = writeln!(out, "{} beginbfchar", chunk.len());
        for (code, c) in chunk {
            let _ = writeln!(out, "<{code:02X}> <{:04X}>", u32::from(*c));
        }
        out.push_str("endbfchar\n");
    }
    out.push_str("endcmap\nCMapName currentdict /CMapResource defineresource pop\nend\nend\n");
    out
}

/// Helvetica advance widths (AFM) for printable ASCII 0x20-0x7E.
const HELVETICA_ASCII: [u16; 95] = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, // 0x20
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, // 0x30
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, // 0x40
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, // 0x50
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, // 0x60
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584, // 0x70
];

/// Base letters of 0xC0-0xFF (`.` where there is none).
const LATIN1_BASE: &str = "AAAAAA.CEEEEIIII.NOOOOO.OUUUUY..aaaaaa.ceeeeiiii.nooooo.ouuuuy.y";

/// Advance width of a Windows-1252 code in Helvetica (approximate outside ASCII).
fn helvetica_width(code: u8) -> f32 {
    let width = match code {
        0x20..=0x7E => HELVETICA_ASCII[usize::from(code - 0x20)],
        0x85 | 0x89 | 0x97 | 0x99 | 0x8C | 0xC6 => 1000,
        0x82 | 0x91 | 0x92 => 222,
        0x84 | 0x93 | 0x94 | 0x8B | 0x9B => 333,
        0x95 => 350,
        0x9C | 0xE6 => 944,
        // Accented i's are wider than the dotless base glyph.
        0xEC..=0xEF => 278,
        // Accented Latin-1 letters take their base letter's width.
        0xC0..=0xFF => LATIN1_BASE
            .as_bytes()
            .get(usize::from(code - 0xC0))
            .filter(|base| base.is_ascii_alphabetic())
            .map_or(556, |base| HELVETICA_ASCII[usize::from(base - 0x20)]),
        _ => match win_ansi_to_char(code) {
            Some(c) if c.is_uppercase() => 722,
            _ => 556,
        },
    };
    f32::from(width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win_ansi_round_trips_typographic_punctuation() {
        for c in ['a', 'é', '“', '”', '‘', '’', '—', '–', '…', '€'] {
            let code = char_to_win_ansi(c).unwrap();
            assert_eq!(win_ansi_to_char(code), Some(c));
        }
        assert_eq!(encode_win_ansi("Ж"), b"?");
    }

    #[test]
    fn jpeg_info_rejects_garbage() {
        assert!(jpeg_info(b"not a jpeg").is_err());
        assert!(jpeg_info(&[0xFF, 0xD8, 0xFF, 0xD9]).is_err());
    }
}
