#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Desktop CLI to run the bocr pipeline on images and inspect libraries.
//!
//! ```sh
//! bocr --library /tmp/lib ingest --book "My Book" photos/*.jpg
//! bocr --library /tmp/lib overview --book 1
//! bocr --library /tmp/lib export --book 1 --format epub --out book.epub
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use bocr_mobile_core::{App, AppConfig, CoreError, ExportFormat};
use bocr_ordering_models::Slot;
use bocr_text_models::Block;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "bocr",
    about = "Run the bocr book-scanning pipeline on the desktop"
)]
struct Cli {
    /// Library directory (database + page images).
    #[arg(long, global = true, default_value = "bocr-library")]
    library: PathBuf,
    /// Directory with traineddata files (default: embedded `eng`).
    #[arg(long, global = true)]
    tessdata: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Txt,
    Md,
    Epub,
    Pdf,
}

#[derive(Subcommand)]
enum Command {
    /// Lists books.
    Books,
    /// Captures photos (each a still of one page or an open spread) into a book.
    Ingest {
        /// Book title (created if no book has it).
        #[arg(long)]
        book: String,
        /// Image files, in any order.
        images: Vec<PathBuf>,
    },
    /// Prints page order, gaps and the fix list.
    Overview {
        /// Book id.
        #[arg(long)]
        book: i64,
    },
    /// Prints the reconstructed text.
    Text {
        /// Book id.
        #[arg(long)]
        book: i64,
    },
    /// Re-runs a recorded scan session (a `session-<id>` folder from the debug
    /// app's diagnostics) through the current pipeline, in a fresh library
    /// under `--out`, and prints how its pages compare with the recording.
    Replay {
        /// The recorded `session-<id>` directory.
        session: PathBuf,
        /// Where the replay's library and session record go (default:
        /// `<session>/../replay-<session>`).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Exports a book.
    Export {
        /// Book id.
        #[arg(long)]
        book: i64,
        /// Format.
        #[arg(long, value_enum)]
        format: Format,
        /// Output file.
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), CoreError> {
    if let Command::Replay { session, out } = &cli.command {
        return replay(session, out.clone(), cli.tessdata.clone());
    }
    let app = App::open(AppConfig {
        storage_dir: cli.library,
        tessdata_dir: cli.tessdata,
        fast_language: "eng".to_string(),
        best_language: "eng".to_string(),
        ocr_workers: None,
    })?;
    match cli.command {
        Command::Books => {
            for listing in app.list_books()? {
                println!(
                    "{:>4}  {}  ({} pages, {} missing, {} issues)",
                    listing.summary.book.id,
                    listing.summary.book.title,
                    listing.page_count,
                    listing.missing_count,
                    listing.issue_count
                );
            }
        }
        Command::Ingest { book, images } => ingest(&app, &book, &images)?,
        Command::Overview { book } => overview(&app, book)?,
        Command::Text { book } => {
            let text = app.book_text(book)?;
            for chapter in &text.chapters {
                if let Some(title) = &chapter.title {
                    println!("\n== {title} ==\n");
                }
                for block in &chapter.blocks {
                    match block {
                        Block::Paragraph(paragraph) => println!("{}\n", paragraph.text()),
                        Block::Gap(gap) => println!("[page {} missing]\n", gap.label),
                        Block::SceneBreak => println!("* * *\n"),
                    }
                }
            }
        }
        Command::Export { book, format, out } => {
            let format = match format {
                Format::Txt => ExportFormat::PlainText,
                Format::Md => ExportFormat::Markdown,
                Format::Epub => ExportFormat::Epub,
                Format::Pdf => ExportFormat::Pdf,
            };
            app.export(book, format, &out)?;
            println!("wrote {}", out.display());
        }
        Command::Replay { .. } => unreachable!("handled above"),
    }
    Ok(())
}

fn ingest(app: &App, title: &str, images: &[PathBuf]) -> Result<(), CoreError> {
    let book = match app
        .list_books()?
        .into_iter()
        .find(|listing| listing.summary.book.title == title)
    {
        Some(listing) => listing.summary.book,
        None => app.create_book(title, None)?,
    };
    let session = app.start_scan(book.id)?;
    for (index, path) in images.iter().enumerate() {
        let jpeg = std::fs::read(path)?;
        let trigger = u64::try_from(index).unwrap_or(0) + 1;
        // The pipeline is bounded; wait for room instead of dropping photos.
        let mut attempts = 0;
        loop {
            match session.submit_still_jpeg(trigger, &jpeg, 0) {
                Ok(()) => break,
                Err(CoreError::Session(_)) if attempts < 600 => {
                    attempts += 1;
                    report(&session.poll_events(Duration::from_millis(200)));
                }
                Err(error) => return Err(error),
            }
        }
        eprintln!("submitted {}", path.display());
        report(&session.poll_events(Duration::ZERO));
    }
    session.finish_and_wait();
    report(&session.poll_events(Duration::ZERO));
    println!("book {} — run `bocr overview --book {}`", book.id, book.id);
    Ok(())
}

fn report(events: &[bocr_mobile_core::ScanEvent]) {
    for event in events {
        if !matches!(event, bocr_mobile_core::ScanEvent::CoverageChanged(_)) {
            eprintln!("  {event:?}");
        }
    }
}

fn overview(app: &App, book_id: i64) -> Result<(), CoreError> {
    let derived = app.derived(book_id)?;
    for slot in &derived.ordered.slots {
        match slot {
            Slot::Page(page) => {
                let text = page.text();
                let preview: String = text
                    .split_whitespace()
                    .take(10)
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "{:>6}  key={:<5} shots={} {:?} {:?} conf={:.2}  {preview}",
                    page.label
                        .map_or_else(|| "?".to_string(), |label| label.to_string()),
                    page.key,
                    page.members.len(),
                    page.grade,
                    page.placement,
                    page.confidence
                );
            }
            Slot::Missing {
                label,
                kind,
                acknowledged,
            } => {
                println!(
                    "{label:>6}  MISSING {kind:?}{}",
                    if *acknowledged { " (ack)" } else { "" }
                );
            }
        }
    }
    println!("\nIssues:");
    for issue in &derived.ordered.issues {
        println!(
            "  - {}",
            bocr_mobile_core::overview::issue_message(issue, &derived.ordered)
        );
    }
    Ok(())
}

/// One page of a session record's `pages.json`: (label, grade, done, lines).
fn pages_of(dir: &std::path::Path) -> Vec<(String, String, bool, Vec<String>)> {
    let Ok(json) = std::fs::read(dir.join("pages.json")) else {
        return Vec::new();
    };
    let Ok(serde_json::Value::Array(pages)) = serde_json::from_slice(&json) else {
        return Vec::new();
    };
    pages
        .iter()
        .map(|page| {
            let lines = page["lines"]
                .as_array()
                .map(|lines| {
                    lines
                        .iter()
                        .filter_map(|line| line[0].as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            (
                page["label"].as_str().unwrap_or("?").to_string(),
                page["grade"].as_str().unwrap_or("?").to_string(),
                page["complete"].as_bool().unwrap_or(false),
                lines,
            )
        })
        .collect()
}

fn replay(
    session: &std::path::Path,
    out: Option<PathBuf>,
    tessdata: Option<PathBuf>,
) -> Result<(), CoreError> {
    let out = out.unwrap_or_else(|| {
        let name = session.file_name().map_or_else(
            || "session".into(),
            |name| name.to_string_lossy().into_owned(),
        );
        session.with_file_name(format!("replay-{name}"))
    });
    if out.exists() {
        std::fs::remove_dir_all(&out)?;
    }
    let result = bocr_mobile_core::replay::replay(
        session,
        &out,
        AppConfig {
            storage_dir: out.join("library"),
            tessdata_dir: tessdata,
            fast_language: "eng".to_string(),
            best_language: "eng".to_string(),
            ocr_workers: None,
        },
    )?;
    println!(
        "replayed {} stills -> {}",
        result.stills,
        result.session_dir.display()
    );
    let before = pages_of(session);
    let after = pages_of(&result.session_dir);
    println!(
        "{:<8} {:<26} {:<26} changed lines",
        "page", "recorded", "replayed"
    );
    for (label, grade, done, lines) in &after {
        let old = before.iter().find(|(old, ..)| old == label);
        let recorded = old.map_or_else(
            || "-".to_string(),
            |(_, grade, done, lines)| {
                format!(
                    "{grade}, {}, {} lines",
                    if *done { "done" } else { "not done" },
                    lines.len()
                )
            },
        );
        let changed = old.map_or(lines.len(), |(.., old_lines)| {
            lines
                .iter()
                .filter(|line| !old_lines.contains(line))
                .count()
        });
        println!(
            "{label:<8} {recorded:<26} {:<26} {changed}",
            format!(
                "{grade}, {}, {} lines",
                if *done { "done" } else { "not done" },
                lines.len()
            )
        );
    }
    Ok(())
}
