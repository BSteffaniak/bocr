#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Reconstructed book text types for bocr.
//!
//! Positions in the book are anchored to the physical page a sentence starts
//! on plus a character offset into that page's cleaned text
//! ([`TextAnchor`]). Anchors survive re-OCR and reordering far better than
//! global indices, so they are used for reading positions and TTS progress.

use bocr_ordering_models::PageKey;
use serde::{Deserialize, Serialize};

/// A stable position in the book: a page plus a character offset into its
/// cleaned body text.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct TextAnchor {
    /// Page the position is on.
    pub page: PageKey,
    /// Offset in Unicode scalar values into the page's cleaned text.
    pub offset: u32,
}

/// A sentence: the unit of TTS playback and highlighting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sentence {
    /// Where the sentence starts.
    pub anchor: TextAnchor,
    /// Sentence text (dehyphenated, single-spaced).
    pub text: String,
    /// Mean OCR confidence of its words 0-100.
    pub confidence: f32,
}

/// A paragraph, possibly spanning a page break.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Paragraph {
    /// Sentences in order.
    pub sentences: Vec<Sentence>,
    /// Pages the paragraph touches, in order.
    pub pages: Vec<PageKey>,
}

impl Paragraph {
    /// Paragraph text: sentences joined by single spaces.
    #[must_use]
    pub fn text(&self) -> String {
        self.sentences
            .iter()
            .map(|sentence| sentence.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// A gap in the text where a page is missing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gap {
    /// Human label of the missing page, e.g. `"57"`.
    pub label: String,
    /// Whether the user acknowledged it (blank/illustration).
    pub acknowledged: bool,
}

/// A block of chapter content.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Block {
    /// A paragraph of text.
    Paragraph(Paragraph),
    /// A missing page.
    Gap(Gap),
    /// A scene break (`* * *`, extra vertical space).
    SceneBreak,
}

/// A chapter (or the untitled run of text before the first detected chapter).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chapter {
    /// Detected title, e.g. `"Chapter 3"` or `"III. The Storm"`.
    pub title: Option<String>,
    /// Page the chapter starts on.
    pub start_page: Option<PageKey>,
    /// Content in order.
    pub blocks: Vec<Block>,
}

/// Page boundary marker: where each page's text begins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageMarker {
    /// The page.
    pub page: PageKey,
    /// Printed label, if known.
    pub label: Option<String>,
}

/// The whole reconstructed book.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BookText {
    /// Book title.
    pub title: String,
    /// Author, if known.
    pub author: Option<String>,
    /// Chapters in order.
    pub chapters: Vec<Chapter>,
    /// Pages in reading order with their labels.
    pub pages: Vec<PageMarker>,
}

impl BookText {
    /// All sentences in reading order.
    pub fn sentences(&self) -> impl Iterator<Item = &Sentence> {
        self.chapters
            .iter()
            .flat_map(|chapter| &chapter.blocks)
            .filter_map(|block| match block {
                Block::Paragraph(paragraph) => Some(paragraph),
                _ => None,
            })
            .flat_map(|paragraph| &paragraph.sentences)
    }
}
