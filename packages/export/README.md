# bocr_export

Plain text, Markdown, EPUB and searchable PDF export for bocr.

```rust
pub fn to_text(book: &BookText, format: TextFormat, page_markers: bool) -> String;
pub fn write_epub<W: Write + Seek>(book: &BookText, cover_jpeg: Option<&[u8]>, out: W) -> Result<(), ExportError>;
pub fn write_epub_with<W: Write + Seek>(book: &BookText, options: &EpubOptions<'_>, out: W) -> Result<(), ExportError>;
pub fn write_pdf<W: Write>(title: &str, pages: &[PdfPage], out: W) -> Result<(), ExportError>;
```

* **Text**: Plain has title/author lines, chapter titles separated by two
  blank lines, `* * *` scene breaks and `[page 57 missing]` gaps. Markdown has
  `# Title`, `## Chapter`, escaped paragraphs, `---` scene breaks,
  `> [page 57 missing]` gaps (`omitted` when acknowledged) and, optionally,
  `<!-- p. 57 -->` where each labelled page's text begins.
* **EPUB 3** (validated with epubcheck 5.3: no errors or warnings): `mimetype`
  stored first, `container.xml`, `content.opf` (title, creator, `en`,
  deterministic `urn:uuid` from title + author, `dcterms:modified` from
  `EpubOptions::modified` or the current time), `nav.xhtml` plus an EPUB 2
  `toc.ncx`, a title page, one XHTML per chapter, CSS, and an optional cover.
  Gaps render as an italic note.
* **Searchable PDF** (`pdf-writer`): each page embeds its JPEG unchanged
  (`DCTDecode`, gray or RGB) at `ppi`, with every word drawn invisibly (render
  mode 3) in Helvetica/WinAnsi, sized to its box and stretched with `Tz`, plus
  a `ToUnicode` CMap. Characters outside Windows-1252 (non-Latin scripts) are
  written as `?`; supporting them needs an embedded CID font.
