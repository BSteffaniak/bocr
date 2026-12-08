//! Core error type.

/// Errors from the app core.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// Storage failed.
    #[error(transparent)]
    Library(#[from] bocr_library::LibraryError),
    /// Image processing failed.
    #[error(transparent)]
    Vision(#[from] bocr_vision::VisionError),
    /// OCR failed.
    #[error(transparent)]
    Ocr(#[from] bocr_ocr::OcrError),
    /// Export failed.
    #[error(transparent)]
    Export(#[from] bocr_export::ExportError),
    /// Text-to-speech failed.
    #[error(transparent)]
    Tts(#[from] bocr_tts::TtsError),
    /// File I/O failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Something does not exist.
    #[error("not found: {0}")]
    NotFound(String),
    /// Invalid caller input.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// The scan session is finished or busy.
    #[error("scan session: {0}")]
    Session(String),
}

/// Result alias.
pub type Result<T> = std::result::Result<T, CoreError>;
