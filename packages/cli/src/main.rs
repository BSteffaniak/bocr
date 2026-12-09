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
    /// Traineddata name to read with, e.g. `eng_fast` as the app does (needs
    /// `--tessdata` with that file).
    #[arg(long, global = true, default_value = "eng")]
    language: String,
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
        /// Ground truth: a directory of `page-<label>.txt` files; each is scored
        /// against the replayed page with that label (word error rate).
        #[arg(long)]
        truth: Option<PathBuf>,
        /// Choose page regions with the current live analyzer instead of the
        /// recorded ones (what the app would capture now).
        #[arg(long)]
        redetect: bool,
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
    if let Command::Replay {
        session,
        out,
        truth,
        redetect,
    } = &cli.command
    {
        return replay(
            session,
            out.clone(),
            truth.as_deref(),
            cli.tessdata.clone(),
            &cli.language,
            *redetect,
        );
    }
    let app = App::open(AppConfig {
        storage_dir: cli.library,
        tessdata_dir: cli.tessdata,
        fast_language: cli.language.clone(),
        best_language: cli.language.clone(),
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
fn pages_of(dir: &std::path::Path) -> Vec<PageRow> {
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
    truth: Option<&std::path::Path>,
    tessdata: Option<PathBuf>,
    language: &str,
    redetect: bool,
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
    let result = bocr_mobile_core::replay::replay_with(
        session,
        &out,
        AppConfig {
            storage_dir: out.join("library"),
            tessdata_dir: tessdata,
            fast_language: language.to_string(),
            best_language: language.to_string(),
            ocr_workers: None,
        },
        redetect,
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
    if let Some(truth) = truth {
        score(&before, &after, truth)?;
    }
    Ok(())
}

/// Words of a text normalized for scoring (see `truth/README.txt` of the
/// recorded fixtures): lowercase, ASCII quotes and dashes, edge punctuation
/// stripped, single-digit tokens (footnote markers) dropped.
fn score_words(text: &str) -> Vec<String> {
    text.replace(['\u{2018}', '\u{2019}'], "'")
        .replace(['\u{201c}', '\u{201d}'], "\"")
        .replace(['\u{2014}', '\u{2013}'], " - ")
        .split_whitespace()
        .map(|word| {
            let word = word.trim_matches(|c: char| !c.is_alphanumeric());
            // "wealth,1": a footnote marker after punctuation.
            let word = word
                .rfind(|c: char| !c.is_alphanumeric())
                .filter(|&at| {
                    let (head, tail) = word.split_at(at);
                    head.chars().any(char::is_alphabetic)
                        && tail.chars().skip(1).all(|c| c.is_ascii_digit())
                })
                .map_or(word, |at| {
                    word[..at].trim_end_matches(|c: char| !c.is_alphanumeric())
                });
            word.to_lowercase()
        })
        .filter(|word| !word.is_empty())
        .filter(|word| !(word.len() == 1 && word.chars().all(|c| c.is_ascii_digit())))
        .collect()
}

/// Word error rate: word-level edit distance over the reference length.
#[allow(clippy::cast_precision_loss)] // word counts are small
fn word_error_rate(reference: &[String], hypothesis: &[String]) -> f64 {
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    for (i, word) in reference.iter().enumerate() {
        let mut current = vec![i + 1; hypothesis.len() + 1];
        for (j, other) in hypothesis.iter().enumerate() {
            let substitution = previous[j] + usize::from(word != other);
            current[j + 1] = substitution.min(previous[j + 1] + 1).min(current[j] + 1);
        }
        previous = current;
    }
    previous[hypothesis.len()] as f64 / reference.len().max(1) as f64
}

/// One page of a session record: (label, grade, done, lines).
type PageRow = (String, String, bool, Vec<String>);

/// Scores each `page-<label>.txt` in `truth` against the page with that label,
/// recorded and replayed.
fn score(before: &[PageRow], after: &[PageRow], truth: &std::path::Path) -> Result<(), CoreError> {
    println!(
        "\n{:<8} {:>14} {:>14}",
        "truth", "recorded WER", "replayed WER"
    );
    let mut files: Vec<PathBuf> = std::fs::read_dir(truth)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().is_some_and(|extension| extension == "txt")
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("page-"))
        })
        .collect();
    files.sort();
    for path in files {
        let Some(label) = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.strip_prefix("page-"))
        else {
            continue;
        };
        let reference = score_words(&std::fs::read_to_string(&path)?);
        // By label; when no page has it (wrong or missing labels), the best
        // matching page, named in brackets.
        let rate = |pages: &[PageRow]| {
            let wer =
                |lines: &[String]| word_error_rate(&reference, &score_words(&lines.join("\n")));
            if let Some((.., lines)) = pages.iter().find(|(page, ..)| page == label) {
                return format!("{:.1}%", 100.0 * wer(lines));
            }
            pages
                .iter()
                .map(|(page, .., lines)| (wer(lines), page))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or_else(
                    || "no pages".to_string(),
                    |(rate, page)| format!("{:.1}% [as {page}]", 100.0 * rate),
                )
        };
        println!("p. {label:<5} {:>18} {:>18}", rate(before), rate(after));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_error_rate_counts_edits_after_normalizing() {
        let reference = score_words("The \u{201c}fourth\u{201d} century—of wealth,1 the");
        assert_eq!(
            reference,
            ["the", "fourth", "century", "of", "wealth", "the"]
        );
        let hypothesis = score_words("the \"fourth\" centry - of wealth,");
        assert!((word_error_rate(&reference, &hypothesis) - 2.0 / 6.0).abs() < 1e-9);
    }
}
