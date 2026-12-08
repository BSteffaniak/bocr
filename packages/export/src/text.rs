//! Plain text and Markdown export.

use std::collections::{BTreeMap, BTreeSet};

use bocr_ordering_models::PageKey;
use bocr_text_models::{Block, BookText, Gap, Paragraph};

/// Text export flavour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextFormat {
    /// Plain text: title lines, chapter titles, one paragraph per line.
    Plain,
    /// Markdown: `# Title`, `## Chapter`, `---` scene breaks, quoted gaps.
    Markdown,
}

/// Renders the book as text.
///
/// * [`TextFormat::Plain`]: the title (and `by Author`), then each chapter
///   separated by two blank lines and headed by its title; paragraphs are
///   single lines separated by blank lines, scene breaks are `* * *` and
///   missing pages `[page 57 missing]` (`[page 57 omitted]` when
///   acknowledged). `page_markers` is ignored.
/// * [`TextFormat::Markdown`]: `# Title`, `_by Author_`, `## Chapter`,
///   escaped paragraphs, `---` scene breaks and `> [page 57 missing]` gaps.
///   With `page_markers`, `<!-- p. 57 -->` is inserted where each labelled
///   page's first sentence (or chapter heading) begins.
#[must_use]
pub fn to_text(book: &BookText, format: TextFormat, page_markers: bool) -> String {
    let markdown = format == TextFormat::Markdown;
    let mut markers = Markers {
        enabled: markdown && page_markers,
        labels: book
            .pages
            .iter()
            .filter_map(|page| Some((page.page, page.label.as_deref()?)))
            .collect(),
        emitted: BTreeSet::new(),
    };
    let mut blocks: Vec<String> = Vec::new();
    if markdown {
        blocks.push(format!("# {}", escape_markdown(&book.title)));
        if let Some(author) = &book.author {
            blocks.push(format!("_by {}_", escape_markdown(author)));
        }
    } else {
        let mut head = book.title.clone();
        if let Some(author) = &book.author {
            head.push_str("\nby ");
            head.push_str(author);
        }
        blocks.push(head);
    }
    for chapter in &book.chapters {
        let mut heading = String::new();
        if let Some(page) = chapter.start_page
            && let Some(marker) = markers.take(page)
        {
            heading.push_str(&marker);
            heading.push_str("\n\n");
        }
        match (&chapter.title, markdown) {
            (Some(title), true) => {
                heading.push_str("## ");
                heading.push_str(&escape_markdown(title));
            }
            (Some(title), false) => {
                heading.push('\n');
                heading.push_str(title);
            }
            (None, _) => {}
        }
        let heading = heading.trim_end_matches('\n');
        if !heading.is_empty() {
            blocks.push(heading.to_owned());
        }
        for block in &chapter.blocks {
            blocks.push(match block {
                Block::Paragraph(paragraph) => render_paragraph(paragraph, markdown, &mut markers),
                Block::SceneBreak => if markdown { "---" } else { "* * *" }.to_owned(),
                Block::Gap(gap) => {
                    let note = gap_note(gap);
                    if markdown {
                        format!("> [{note}]")
                    } else {
                        format!("[{note}]")
                    }
                }
            });
        }
    }
    let mut out = blocks.join("\n\n");
    out.push('\n');
    out
}

/// `page 57 missing` / `page 57 omitted`.
pub fn gap_note(gap: &Gap) -> String {
    if gap.acknowledged {
        format!("page {} omitted", gap.label)
    } else {
        format!("page {} missing", gap.label)
    }
}

struct Markers<'a> {
    enabled: bool,
    labels: BTreeMap<PageKey, &'a str>,
    emitted: BTreeSet<PageKey>,
}

impl Markers<'_> {
    /// The marker for `page` if it has not been emitted yet.
    fn take(&mut self, page: PageKey) -> Option<String> {
        if !self.enabled || !self.emitted.insert(page) {
            return None;
        }
        let label = self.labels.get(&page)?;
        Some(format!("<!-- p. {} -->", label.replace("--", "- -")))
    }
}

fn render_paragraph(paragraph: &Paragraph, markdown: bool, markers: &mut Markers<'_>) -> String {
    let mut out = String::new();
    for sentence in &paragraph.sentences {
        if let Some(marker) = markers.take(sentence.anchor.page) {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&marker);
        }
        if !out.is_empty() {
            out.push(' ');
        }
        if markdown {
            if out.is_empty() {
                out.push_str(&escape_markdown_start(&sentence.text));
            } else {
                out.push_str(&escape_markdown(&sentence.text));
            }
        } else {
            out.push_str(&sentence.text);
        }
    }
    out
}

/// Escapes inline Markdown syntax.
fn escape_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if matches!(
            c,
            '\\' | '`' | '*' | '_' | '[' | ']' | '<' | '>' | '#' | '|'
        ) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Escapes inline syntax plus block syntax that only matters at the start of
/// a paragraph (lists, quotes).
fn escape_markdown_start(text: &str) -> String {
    let escaped = escape_markdown(text);
    if escaped.starts_with(['-', '+', '=']) {
        return format!("\\{escaped}");
    }
    let digits = escaped.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && escaped[digits..].starts_with(['.', ')']) {
        return format!("{}\\{}", &escaped[..digits], &escaped[digits..]);
    }
    escaped
}
