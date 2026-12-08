//! Writing books to files.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use bocr_export::{PdfPage, TextFormat};
use bocr_library_models::BookId;

use crate::app::{App, ExportFormat};
use crate::error::Result;
use crate::overview;

/// Paperback page height in inches, to size PDF pages from pixel height.
const PAGE_HEIGHT_INCHES: f32 = 6.9;

pub fn export(app: &App, book_id: BookId, format: ExportFormat, out: &Path) -> Result<()> {
    let tmp = out.with_extension("partial");
    let result = write(app, book_id, format, &tmp);
    match result {
        Ok(()) => {
            std::fs::rename(&tmp, out)?;
            Ok(())
        }
        Err(error) => {
            let _ = std::fs::remove_file(&tmp);
            Err(error)
        }
    }
}

fn write(app: &App, book_id: BookId, format: ExportFormat, out: &Path) -> Result<()> {
    match format {
        ExportFormat::PlainText | ExportFormat::Markdown => {
            let text = app.book_text(book_id)?;
            let format = if format == ExportFormat::Markdown {
                TextFormat::Markdown
            } else {
                TextFormat::Plain
            };
            let mut file = BufWriter::new(File::create(out)?);
            file.write_all(bocr_export::to_text(&text, format, false).as_bytes())?;
            file.flush()?;
            file.into_inner()
                .map_err(std::io::IntoInnerError::into_error)?
                .sync_all()?;
        }
        ExportFormat::Epub => {
            let text = app.book_text(book_id)?;
            let cover = cover_jpeg(app, book_id)?;
            let file = File::create(out)?;
            bocr_export::write_epub(&text, cover.as_deref(), &file)?;
            file.sync_all()?;
        }
        ExportFormat::Pdf => {
            let book = app.book(book_id)?;
            let pages = pdf_pages(app, book_id)?;
            let file = File::create(out)?;
            bocr_export::write_pdf(&book.title, &pages, BufWriter::new(&file))?;
            file.sync_all()?;
        }
    }
    Ok(())
}

fn cover_jpeg(app: &App, book_id: BookId) -> Result<Option<Vec<u8>>> {
    let book = app.book(book_id)?;
    let derived = app.derived(book_id)?;
    let path = book
        .cover
        .and_then(|id| derived.observations.get(&id))
        .and_then(|observation| observation.image_path.clone())
        .or_else(|| {
            derived
                .ordered
                .pages()
                .next()
                .and_then(|page| overview::page_image(&derived, page))
        });
    Ok(match path {
        Some(path) => Some(std::fs::read(path)?),
        None => None,
    })
}

fn pdf_pages(app: &App, book_id: BookId) -> Result<Vec<PdfPage>> {
    let derived = app.derived(book_id)?;
    let mut pages = Vec::new();
    for page in derived.ordered.pages() {
        // Words come from the shot whose image is embedded so boxes line up.
        let Some(observation) = overview::ranked_shots(&derived, page)
            .into_iter()
            .filter_map(|id| derived.observations.get(&id))
            .find(|observation| observation.image_path.is_some() && observation.reading.is_some())
        else {
            continue;
        };
        let (Some(path), Some(reading)) = (&observation.image_path, &observation.reading) else {
            continue;
        };
        let words = reading
            .body()
            .flat_map(|line| &line.words)
            .map(|word| (word.text.clone(), word.bbox))
            .collect();
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        // page heights are a few thousand pixels
        let ppi = ((reading.ocr.height as f32 / PAGE_HEIGHT_INCHES).round() as u32).max(72);
        pages.push(PdfPage {
            jpeg: std::fs::read(path)?,
            width_px: reading.ocr.width,
            height_px: reading.ocr.height,
            ppi,
            words,
        });
    }
    Ok(pages)
}
