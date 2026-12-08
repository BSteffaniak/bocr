#![allow(clippy::unwrap_used, clippy::missing_panics_doc)]

use std::io::{Cursor, Read};

use bocr_export::{
    EpubOptions, ExportError, PdfPage, TextFormat, to_text, write_epub_with, write_pdf,
};
use bocr_ocr_models::BBox;
use bocr_text_models::{
    Block, BookText, Chapter, Gap, PageMarker, Paragraph, Sentence, TextAnchor,
};

fn sentence(page: i64, offset: u32, text: &str) -> Sentence {
    Sentence {
        anchor: TextAnchor { page, offset },
        text: text.to_owned(),
        confidence: 90.0,
    }
}

fn paragraph(sentences: Vec<Sentence>) -> Block {
    let mut pages: Vec<i64> = sentences.iter().map(|s| s.anchor.page).collect();
    pages.dedup();
    Block::Paragraph(Paragraph { sentences, pages })
}

fn sample() -> BookText {
    BookText {
        title: "The <Lighthouse> & Co".to_owned(),
        author: Some("A. \"Quoted\" Writer".to_owned()),
        chapters: vec![
            Chapter {
                title: None,
                start_page: Some(1),
                blocks: vec![paragraph(vec![sentence(1, 0, "For my mother.")])],
            },
            Chapter {
                title: Some("Chapter 1: The *Keeper*".to_owned()),
                start_page: Some(2),
                blocks: vec![
                    paragraph(vec![
                        sentence(2, 21, "Mr. Abernathy kept the light."),
                        sentence(2, 52, "He was a well-known <figure> & more."),
                    ]),
                    paragraph(vec![sentence(2, 90, "“No.”")]),
                    Block::SceneBreak,
                    paragraph(vec![
                        sentence(2, 99, "The storm came in November."),
                        sentence(3, 5, "Waves broke over the rock."),
                    ]),
                    Block::Gap(Gap {
                        label: "4".to_owned(),
                        acknowledged: false,
                    }),
                ],
            },
            Chapter {
                title: Some("Chapter 2".to_owned()),
                start_page: Some(5),
                blocks: vec![
                    paragraph(vec![sentence(5, 10, "1914. It was calm.")]),
                    Block::Gap(Gap {
                        label: "6".to_owned(),
                        acknowledged: true,
                    }),
                ],
            },
        ],
        pages: vec![
            PageMarker {
                page: 1,
                label: Some("v".to_owned()),
            },
            PageMarker {
                page: 2,
                label: Some("1".to_owned()),
            },
            PageMarker {
                page: 3,
                label: Some("2".to_owned()),
            },
            PageMarker {
                page: 5,
                label: None,
            },
        ],
    }
}

#[test]
fn plain_text_snapshot() {
    insta::assert_snapshot!(to_text(&sample(), TextFormat::Plain, true));
}

#[test]
fn markdown_snapshot() {
    insta::assert_snapshot!(to_text(&sample(), TextFormat::Markdown, false));
}

#[test]
fn markdown_page_markers_snapshot() {
    insta::assert_snapshot!(to_text(&sample(), TextFormat::Markdown, true));
}

fn epub_bytes(book: &BookText, cover: Option<&[u8]>) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    write_epub_with(
        book,
        &EpubOptions {
            cover_jpeg: cover,
            modified: Some("2026-01-02T03:04:05Z"),
        },
        &mut out,
    )
    .unwrap();
    out.into_inner()
}

fn assert_well_formed(name: &str, xml: &str) {
    let mut reader = quick_xml::Reader::from_str(xml);
    reader.config_mut().check_end_names = true;
    let mut depth = 0i32;
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Start(_)) => depth += 1,
            Ok(quick_xml::events::Event::End(_)) => depth -= 1,
            Ok(quick_xml::events::Event::Text(text)) => {
                text.unescape()
                    .unwrap_or_else(|error| panic!("{name}: bad escape: {error}"));
            }
            Ok(quick_xml::events::Event::Eof) => break,
            Ok(_) => {}
            Err(error) => panic!("{name}: {error}\n{xml}"),
        }
    }
    assert_eq!(depth, 0, "{name}: unbalanced");
}

fn gray_jpeg(width: u16, height: u16) -> Vec<u8> {
    let pixels: Vec<u8> = (0..u32::from(width) * u32::from(height))
        .map(|index| u8::try_from(index % 251).unwrap())
        .collect();
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 80)
        .encode(&pixels, width, height, jpeg_encoder::ColorType::Luma)
        .unwrap();
    out
}

#[test]
fn epub_structure() {
    let cover = gray_jpeg(16, 24);
    let bytes = epub_bytes(&sample(), Some(&cover));
    // mimetype must be the first entry, stored, with no extra field, so its
    // content sits at byte 38.
    assert_eq!(&bytes[0..4], b"PK\x03\x04");
    assert_eq!(&bytes[8..10], &[0, 0], "mimetype is stored");
    assert_eq!(&bytes[26..28], &[8, 0]);
    assert_eq!(&bytes[28..30], &[0, 0], "no extra field");
    assert_eq!(&bytes[30..38], b"mimetype");
    assert_eq!(&bytes[38..58], b"application/epub+zip");

    let mut archive = zip::ZipArchive::new(Cursor::new(&bytes)).unwrap();
    let names: Vec<String> = archive.file_names().map(str::to_owned).collect();
    for expected in [
        "mimetype",
        "META-INF/container.xml",
        "OEBPS/content.opf",
        "OEBPS/nav.xhtml",
        "OEBPS/toc.ncx",
        "OEBPS/style.css",
        "OEBPS/cover.jpg",
        "OEBPS/cover.xhtml",
        "OEBPS/title.xhtml",
        "OEBPS/chapter-001.xhtml",
        "OEBPS/chapter-002.xhtml",
        "OEBPS/chapter-003.xhtml",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "{expected} in {names:?}"
        );
    }
    let mut read = |name: &str| {
        let mut text = String::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_string(&mut text)
            .unwrap();
        text
    };
    for name in names.iter().filter(|name| {
        std::path::Path::new(name).extension().is_some_and(|ext| {
            ["xhtml", "opf", "ncx", "xml"]
                .iter()
                .any(|e| ext.eq_ignore_ascii_case(e))
        })
    }) {
        assert_well_formed(name, &read(name));
    }
    let opf = read("OEBPS/content.opf");
    assert!(opf.contains("<dc:title>The &lt;Lighthouse&gt; &amp; Co</dc:title>"));
    assert!(opf.contains("<dc:creator>A. &quot;Quoted&quot; Writer</dc:creator>"));
    assert!(opf.contains("<dc:language>en</dc:language>"));
    assert!(opf.contains("<meta property=\"dcterms:modified\">2026-01-02T03:04:05Z</meta>"));
    assert!(opf.contains("properties=\"cover-image\""));
    assert!(opf.contains("urn:uuid:"));
    let chapter = read("OEBPS/chapter-002.xhtml");
    assert!(chapter.contains("<h2>Chapter 1: The *Keeper*</h2>"));
    assert!(chapter.contains("well-known &lt;figure&gt; &amp; more."));
    assert!(chapter.contains("<hr class=\"scene-break\"/>"));
    assert!(chapter.contains("<p class=\"gap\"><em>[page 4 missing]</em></p>"));
    let nav = read("OEBPS/nav.xhtml");
    assert!(nav.contains("<a href=\"chapter-001.xhtml\">Front Matter</a>"));
    assert!(nav.contains("<a href=\"chapter-003.xhtml\">Chapter 2</a>"));
    let mut jpeg = Vec::new();
    archive
        .by_name("OEBPS/cover.jpg")
        .unwrap()
        .read_to_end(&mut jpeg)
        .unwrap();
    assert_eq!(jpeg, cover);
}

#[test]
fn epub_is_deterministic_and_works_without_cover() {
    let a = epub_bytes(&sample(), None);
    assert_eq!(a, epub_bytes(&sample(), None));
    let archive = zip::ZipArchive::new(Cursor::new(&a)).unwrap();
    assert!(archive.file_names().all(|name| !name.contains("cover")));
    let empty = BookText {
        title: "Empty".to_owned(),
        ..BookText::default()
    };
    let bytes = epub_bytes(&empty, None);
    let mut archive = zip::ZipArchive::new(Cursor::new(&bytes)).unwrap();
    let mut nav = String::new();
    archive
        .by_name("OEBPS/nav.xhtml")
        .unwrap()
        .read_to_string(&mut nav)
        .unwrap();
    assert!(nav.contains("<a href=\"title.xhtml\">Empty</a>"));
}

#[test]
fn epub_rejects_bad_inputs() {
    let mut out = Cursor::new(Vec::new());
    let result = write_epub_with(
        &sample(),
        &EpubOptions {
            cover_jpeg: Some(b"nope"),
            modified: None,
        },
        &mut out,
    );
    assert!(matches!(result, Err(ExportError::InvalidJpeg { .. })));
    let result = write_epub_with(
        &sample(),
        &EpubOptions {
            cover_jpeg: None,
            modified: Some("yesterday"),
        },
        &mut out,
    );
    assert!(matches!(result, Err(ExportError::InvalidTimestamp(_))));
}

fn bbox(left: i32, top: i32, right: i32, bottom: i32) -> BBox {
    BBox {
        left,
        top,
        right,
        bottom,
    }
}

#[test]
fn searchable_pdf() {
    let pages = vec![
        PdfPage {
            jpeg: gray_jpeg(300, 400),
            width_px: 300,
            height_px: 400,
            ppi: 150,
            words: vec![
                ("“Hello,”".to_owned(), bbox(10, 20, 90, 40)),
                ("naïve—world".to_owned(), bbox(100, 20, 250, 40)),
                ("Жук".to_owned(), bbox(10, 60, 60, 80)),
            ],
        },
        PdfPage {
            jpeg: gray_jpeg(300, 400),
            width_px: 300,
            height_px: 400,
            ppi: 150,
            words: Vec::new(),
        },
    ];
    let mut out = Vec::new();
    write_pdf("A (title)", &pages, &mut out).unwrap();
    let pdf = String::from_utf8_lossy(&out);
    assert!(out.starts_with(b"%PDF-"));
    assert!(pdf.trim_end().ends_with("%%EOF"));
    // catalog, pages, font, cmap, info + (page, content, image) per page.
    assert_eq!(pdf.matches(" obj").count(), 5 + 3 * 2);
    assert_eq!(
        pdf.matches("/Type /Page\n").count()
            + pdf.matches("/Type /Page\r").count()
            + pdf.matches("/Type /Page/").count()
            + pdf.matches("/Type /Page ").count(),
        2,
        "{pdf}"
    );
    assert_eq!(pdf.matches("/DCTDecode").count(), 2);
    assert_eq!(pdf.matches("/DeviceGray").count(), 2);
    assert!(pdf.contains("/MediaBox [0 0 144 192]"));
    assert!(pdf.contains("/BaseFont /Helvetica"));
    assert!(pdf.contains("/WinAnsiEncoding"));
    assert!(pdf.contains("/ToUnicode"));
    assert!(pdf.contains("<93> <201C>"));
    // One text object, invisible, with three scaled words.
    assert_eq!(pdf.matches("\nBT\n").count(), 1, "{pdf}");
    assert!(pdf.contains("3 Tr"));
    assert_eq!(pdf.matches(" Tz").count(), 3);
    assert!(pdf.contains("<9348656C6C6F2C94> Tj"), "“Hello,”");
    assert!(pdf.contains("<6E61EF766597776F726C64> Tj"), "naïve—world");
    assert!(
        pdf.contains("(???) Tj") || pdf.contains("<3F3F3F> Tj"),
        "unmappable as ?"
    );
}

#[test]
fn pdf_rejects_mismatched_images() {
    let page = PdfPage {
        jpeg: gray_jpeg(30, 40),
        width_px: 31,
        height_px: 40,
        ppi: 150,
        words: Vec::new(),
    };
    let result = write_pdf("t", std::slice::from_ref(&page), Vec::new());
    assert!(matches!(
        result,
        Err(ExportError::InvalidJpeg { page: 0, .. })
    ));
    let result = write_pdf(
        "t",
        &[PdfPage {
            width_px: 30,
            ppi: 0,
            ..page
        }],
        Vec::new(),
    );
    assert!(matches!(
        result,
        Err(ExportError::InvalidPage { page: 0, .. })
    ));
}
