#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Plain text, Markdown, EPUB and searchable PDF export for bocr.
//!
//! * [`to_text`]: plain text or Markdown from a reconstructed [`BookText`].
//! * [`write_epub`] / [`write_epub_with`]: an EPUB 3 package (with an EPUB 2
//!   NCX for older readers), one XHTML document per chapter.
//! * [`write_pdf`]: a searchable PDF, one page per stored page image with an
//!   invisible text layer positioned from the OCR word boxes.

mod epub;
mod pdf;
mod text;

pub use epub::{EpubOptions, write_epub, write_epub_with};
pub use pdf::{PdfPage, write_pdf};
pub use text::{TextFormat, to_text};

#[cfg(doc)]
use bocr_text_models::BookText;

/// Export failures.
#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    /// Writing the output failed.
    #[error("export.io: {0}")]
    Io(#[from] std::io::Error),
    /// Building the EPUB zip container failed.
    #[error("export.zip: {0}")]
    Zip(#[from] zip::result::ZipError),
    /// A page image is not a baseline/progressive JPEG we can embed.
    #[error("export.jpeg page={page}: {reason}")]
    InvalidJpeg {
        /// Index of the page (0-based) or `usize::MAX` for the cover.
        page: usize,
        /// What is wrong.
        reason: String,
    },
    /// A PDF page's geometry is unusable.
    #[error("export.pdf page={page}: {reason}")]
    InvalidPage {
        /// Index of the page (0-based).
        page: usize,
        /// What is wrong.
        reason: String,
    },
    /// The EPUB `modified` timestamp is not `CCYY-MM-DDThh:mm:ssZ`.
    #[error("export.epub invalid modified timestamp {0:?}")]
    InvalidTimestamp(String),
}
