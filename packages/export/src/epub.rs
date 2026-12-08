//! EPUB 3 export (with an EPUB 2 NCX table of contents).

use std::fmt::Write as _;
use std::io::{Seek, Write};

use bocr_text_models::{Block, BookText, Chapter};
use zip::CompressionMethod;
use zip::write::SimpleFileOptions;

use crate::ExportError;
use crate::text::gap_note;

/// Index used in [`ExportError::InvalidJpeg`] for the cover image.
const COVER_PAGE: usize = usize::MAX;

/// EPUB export options.
#[derive(Clone, Copy, Debug, Default)]
pub struct EpubOptions<'a> {
    /// Cover image (JPEG), shown as the first page and used as the cover.
    pub cover_jpeg: Option<&'a [u8]>,
    /// `dcterms:modified` in `CCYY-MM-DDThh:mm:ssZ` form. `None` uses the
    /// current UTC time; pass a fixed value for reproducible output.
    pub modified: Option<&'a str>,
}

/// Writes the book as an EPUB 3 file, stamped with the current time.
///
/// See [`write_epub_with`].
///
/// # Errors
///
/// * [`ExportError::InvalidJpeg`] if `cover_jpeg` is not a JPEG
/// * [`ExportError::Zip`] / [`ExportError::Io`] if writing fails
pub fn write_epub<W: Write + Seek>(
    book: &BookText,
    cover_jpeg: Option<&[u8]>,
    out: W,
) -> Result<(), ExportError> {
    write_epub_with(
        book,
        &EpubOptions {
            cover_jpeg,
            modified: None,
        },
        out,
    )
}

/// Writes the book as an EPUB 3 file.
///
/// Layout: `mimetype` (first, stored), `META-INF/container.xml`, and under
/// `OEBPS/`: `content.opf`, `nav.xhtml`, `toc.ncx`, `style.css`,
/// `title.xhtml`, one `chapter-NNN.xhtml` per chapter, and `cover.jpg` +
/// `cover.xhtml` when a cover is given. The identifier is a deterministic
/// `urn:uuid` derived from the title and author, so re-exports of the same
/// book update rather than duplicate it in reading apps. Language is `en`.
///
/// # Errors
///
/// * [`ExportError::InvalidJpeg`] if the cover is not a JPEG
/// * [`ExportError::InvalidTimestamp`] if `modified` is malformed
/// * [`ExportError::Zip`] / [`ExportError::Io`] if writing fails
pub fn write_epub_with<W: Write + Seek>(
    book: &BookText,
    options: &EpubOptions<'_>,
    out: W,
) -> Result<(), ExportError> {
    let modified = match options.modified {
        Some(modified) if is_timestamp(modified) => modified.to_owned(),
        Some(modified) => return Err(ExportError::InvalidTimestamp(modified.to_owned())),
        None => now_timestamp(),
    };
    if let Some(cover) = options.cover_jpeg {
        crate::pdf::jpeg_info(cover).map_err(|reason| ExportError::InvalidJpeg {
            page: COVER_PAGE,
            reason,
        })?;
    }
    let identifier = book_uuid(&book.title, book.author.as_deref());
    let entries = toc_entries(book);

    let mut zip = zip::ZipWriter::new(out);
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    zip.start_file("mimetype", stored)?;
    zip.write_all(b"application/epub+zip")?;
    zip.start_file("META-INF/container.xml", deflated)?;
    zip.write_all(CONTAINER_XML.as_bytes())?;

    let has_cover = options.cover_jpeg.is_some();
    zip.start_file("OEBPS/content.opf", deflated)?;
    zip.write_all(content_opf(book, &identifier, &modified, has_cover).as_bytes())?;
    zip.start_file("OEBPS/nav.xhtml", deflated)?;
    zip.write_all(nav_xhtml(&entries).as_bytes())?;
    zip.start_file("OEBPS/toc.ncx", deflated)?;
    zip.write_all(toc_ncx(book, &identifier, &entries).as_bytes())?;
    zip.start_file("OEBPS/style.css", deflated)?;
    zip.write_all(STYLE_CSS.as_bytes())?;
    if let Some(cover) = options.cover_jpeg {
        zip.start_file("OEBPS/cover.jpg", stored)?;
        zip.write_all(cover)?;
        zip.start_file("OEBPS/cover.xhtml", deflated)?;
        zip.write_all(
            xhtml(
                "Cover",
                "<div class=\"cover\"><img src=\"cover.jpg\" alt=\"Cover\"/></div>",
            )
            .as_bytes(),
        )?;
    }
    zip.start_file("OEBPS/title.xhtml", deflated)?;
    zip.write_all(title_xhtml(book).as_bytes())?;
    for (index, chapter) in book.chapters.iter().enumerate() {
        zip.start_file(format!("OEBPS/{}", chapter_file(index)), deflated)?;
        zip.write_all(chapter_xhtml(chapter, &chapter_label(book, index)).as_bytes())?;
    }
    zip.finish()?;
    log::debug!(
        "export.epub chapters={} cover={has_cover}",
        book.chapters.len()
    );
    Ok(())
}

const CONTAINER_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"#;

const STYLE_CSS: &str = "body { margin: 0 5%; line-height: 1.5; }
h1, h2 { text-align: center; margin: 2em 0 1em; }
p { margin: 0; text-indent: 1.5em; text-align: justify; }
h2 + p, hr + p, p.gap + p { text-indent: 0; }
p.author { text-align: center; text-indent: 0; font-style: italic; }
p.gap { text-indent: 0; text-align: center; margin: 1em 0; color: #666; }
hr.scene-break { border: none; margin: 1em 0; text-align: center; }
hr.scene-break::after { content: \"* * *\"; }
div.cover { text-align: center; }
div.cover img { max-width: 100%; max-height: 100%; }
";

/// Escapes text for XML content and attribute values, dropping characters
/// XML 1.0 forbids.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' | '\n' | '\r' => out.push(c),
            c if (c as u32) < 0x20 || matches!(c, '\u{FFFE}' | '\u{FFFF}') => {}
            c => out.push(c),
        }
    }
    out
}

fn xhtml(title: &str, body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en" xml:lang="en">
<head>
<meta charset="UTF-8"/>
<title>{}</title>
<link rel="stylesheet" type="text/css" href="style.css"/>
</head>
<body>
{body}
</body>
</html>
"#,
        escape(title)
    )
}

fn chapter_file(index: usize) -> String {
    format!("chapter-{:03}.xhtml", index + 1)
}

/// Navigation label of a chapter: its title, or a fallback for the untitled
/// front matter.
fn chapter_label(book: &BookText, index: usize) -> String {
    book.chapters[index].title.clone().unwrap_or_else(|| {
        if book.chapters.len() == 1 {
            book.title.clone()
        } else if index == 0 {
            "Front Matter".to_owned()
        } else {
            format!("Section {}", index + 1)
        }
    })
}

/// `(label, href)` for each table-of-contents entry.
fn toc_entries(book: &BookText) -> Vec<(String, String)> {
    if book.chapters.is_empty() {
        return vec![(book.title.clone(), "title.xhtml".to_owned())];
    }
    (0..book.chapters.len())
        .map(|index| (chapter_label(book, index), chapter_file(index)))
        .collect()
}

fn title_xhtml(book: &BookText) -> String {
    let mut body = format!(
        "<section epub:type=\"titlepage\">\n<h1>{}</h1>\n",
        escape(&book.title)
    );
    if let Some(author) = &book.author {
        let _ = writeln!(body, "<p class=\"author\">{}</p>", escape(author));
    }
    body.push_str("</section>");
    xhtml(&book.title, &body)
}

fn chapter_xhtml(chapter: &Chapter, label: &str) -> String {
    let mut body = String::from("<section epub:type=\"chapter\">\n");
    if let Some(title) = &chapter.title {
        let _ = writeln!(body, "<h2>{}</h2>", escape(title));
    }
    for block in &chapter.blocks {
        match block {
            Block::Paragraph(paragraph) => {
                let _ = writeln!(body, "<p>{}</p>", escape(&paragraph.text()));
            }
            Block::SceneBreak => body.push_str("<hr class=\"scene-break\"/>\n"),
            Block::Gap(gap) => {
                let _ = writeln!(
                    body,
                    "<p class=\"gap\"><em>[{}]</em></p>",
                    escape(&gap_note(gap))
                );
            }
        }
    }
    body.push_str("</section>");
    xhtml(label, &body)
}

fn nav_xhtml(entries: &[(String, String)]) -> String {
    let mut body = String::from("<nav epub:type=\"toc\" id=\"toc\">\n<h1>Contents</h1>\n<ol>\n");
    for (label, href) in entries {
        let _ = writeln!(
            body,
            "<li><a href=\"{}\">{}</a></li>",
            escape(href),
            escape(label)
        );
    }
    body.push_str("</ol>\n</nav>");
    xhtml("Contents", &body)
}

fn toc_ncx(book: &BookText, identifier: &str, entries: &[(String, String)]) -> String {
    let mut out = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1" xml:lang="en">
<head>
<meta name="dtb:uid" content="{}"/>
<meta name="dtb:depth" content="1"/>
<meta name="dtb:totalPageCount" content="0"/>
<meta name="dtb:maxPageNumber" content="0"/>
</head>
<docTitle><text>{}</text></docTitle>
"#,
        escape(identifier),
        escape(&book.title)
    );
    if let Some(author) = &book.author {
        let _ = writeln!(
            out,
            "<docAuthor><text>{}</text></docAuthor>",
            escape(author)
        );
    }
    out.push_str("<navMap>\n");
    for (index, (label, href)) in entries.iter().enumerate() {
        let _ = writeln!(
            out,
            "<navPoint id=\"np-{n}\" playOrder=\"{n}\"><navLabel><text>{}</text></navLabel><content src=\"{}\"/></navPoint>",
            escape(label),
            escape(href),
            n = index + 1
        );
    }
    out.push_str("</navMap>\n</ncx>\n");
    out
}

fn content_opf(book: &BookText, identifier: &str, modified: &str, has_cover: bool) -> String {
    let mut out = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" xml:lang="en">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="bookid">{}</dc:identifier>
<dc:title>{}</dc:title>
"#,
        escape(identifier),
        escape(&book.title)
    );
    if let Some(author) = &book.author {
        let _ = writeln!(out, "<dc:creator>{}</dc:creator>", escape(author));
    }
    out.push_str("<dc:language>en</dc:language>\n");
    let _ = writeln!(
        out,
        "<meta property=\"dcterms:modified\">{}</meta>",
        escape(modified)
    );
    if has_cover {
        out.push_str("<meta name=\"cover\" content=\"cover-image\"/>\n");
    }
    out.push_str("</metadata>\n<manifest>\n");
    out.push_str(
        "<item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n\
         <item id=\"ncx\" href=\"toc.ncx\" media-type=\"application/x-dtbncx+xml\"/>\n\
         <item id=\"css\" href=\"style.css\" media-type=\"text/css\"/>\n\
         <item id=\"title-page\" href=\"title.xhtml\" media-type=\"application/xhtml+xml\"/>\n",
    );
    if has_cover {
        out.push_str(
            "<item id=\"cover-image\" href=\"cover.jpg\" media-type=\"image/jpeg\" properties=\"cover-image\"/>\n\
             <item id=\"cover\" href=\"cover.xhtml\" media-type=\"application/xhtml+xml\"/>\n",
        );
    }
    for index in 0..book.chapters.len() {
        let _ = writeln!(
            out,
            "<item id=\"chapter-{:03}\" href=\"{}\" media-type=\"application/xhtml+xml\"/>",
            index + 1,
            chapter_file(index)
        );
    }
    out.push_str("</manifest>\n<spine toc=\"ncx\">\n");
    if has_cover {
        out.push_str("<itemref idref=\"cover\"/>\n");
    }
    out.push_str("<itemref idref=\"title-page\"/>\n");
    for index in 0..book.chapters.len() {
        let _ = writeln!(out, "<itemref idref=\"chapter-{:03}\"/>", index + 1);
    }
    out.push_str("</spine>\n</package>\n");
    out
}

/// A deterministic RFC 9562 version-8 UUID URN from the title and author.
fn book_uuid(title: &str, author: Option<&str>) -> String {
    let key = format!("{title}\u{0}{}", author.unwrap_or_default());
    let high = fnv1a(key.as_bytes(), 0xcbf2_9ce4_8422_2325);
    let low = fnv1a(key.as_bytes(), 0x6c62_272e_07bb_0142);
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&high.to_be_bytes());
    bytes[8..].copy_from_slice(&low.to_be_bytes());
    bytes[6] = (bytes[6] & 0x0f) | 0x80;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex = bytes.iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    });
    format!(
        "urn:uuid:{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}

fn fnv1a(bytes: &[u8], basis: u64) -> u64 {
    bytes.iter().fold(basis, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `CCYY-MM-DDThh:mm:ssZ`.
fn is_timestamp(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 20
        && bytes.iter().enumerate().all(|(index, byte)| match index {
            4 | 7 => *byte == b'-',
            10 => *byte == b'T',
            13 | 16 => *byte == b':',
            19 => *byte == b'Z',
            _ => byte.is_ascii_digit(),
        })
}

fn now_timestamp() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    let days = i64::try_from(seconds / 86_400).unwrap_or(0);
    let rest = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// Days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's
/// algorithm).
const fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_454), (2026, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert!(is_timestamp(&now_timestamp()));
    }

    #[test]
    fn uuid_is_deterministic_and_well_formed() {
        let a = book_uuid("Title", Some("Author"));
        assert_eq!(a, book_uuid("Title", Some("Author")));
        assert_ne!(a, book_uuid("Title", None));
        assert_eq!(a.len(), "urn:uuid:".len() + 36);
        assert_eq!(&a["urn:uuid:".len() + 14..][..1], "8");
    }

    #[test]
    fn escape_drops_control_characters() {
        assert_eq!(escape("a<b>&\"'\u{1}c"), "a&lt;b&gt;&amp;&quot;&apos;c");
    }
}
