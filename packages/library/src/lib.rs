#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Book library persistence (`switchy_database` on `SQLite`) and page image store for bocr.
//!
//! One [`Library`] owns one `SQLite` database (`<storage_dir>/library.db`) and the page image
//! tree (`<storage_dir>/books/<book_id>/pages/<observation_id>.jpg`). The schema is versioned
//! (see [`SCHEMA_VERSION`]); opening migrates older databases forward without dropping data and
//! refuses newer ones.
//!
//! Operations are serialized through one async mutex: the database runs on a single
//! connection, every write is one immediate transaction, and every multi-statement read
//! ([`Library::snapshot`]) is one transaction, so callers always see consistent state.
//!
//! Durability: an image file is written, fsynced and renamed into place (and its directory
//! fsynced) before the row referencing it is committed. If the row cannot be committed the
//! file is removed. Corrupt stored values are reported as [`LibraryError::Corrupt`], never
//! skipped.

mod images;
mod rows;
mod schema;

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bocr_library_models::{
    Book, BookId, BookSnapshot, BookSummary, NewObservation, ReadingPosition, ScanSession,
    SessionId, StoredObservation, TextEdit, VoiceRecord,
};
use bocr_ocr_models::PageReading;
use bocr_ordering_models::{ObservationId, OrderOverride, OverrideKind};
use bocr_vision_models::PageSide;
use switchy_database::query::{FilterableQuery as _, SortDirection, count_all, identifier};
use switchy_database::{Database, DatabaseTransaction, DatabaseValue, Row, TransactionMode};
use switchy_database_connection::{SqliteAccess, SqliteOpenOptions, open_sqlite_rusqlite};

use rows::RowReader;
use schema::{BOOKS, OBSERVATIONS, OVERRIDES, POSITIONS, SESSIONS, TEXT_EDITS, VOICES};

/// Schema version written by this build.
pub const SCHEMA_VERSION: i64 = schema::LATEST_VERSION;

/// Database file name inside the storage directory.
pub const DATABASE_FILE: &str = "library.db";

/// Failure of a library operation.
#[derive(Debug, thiserror::Error)]
pub enum LibraryError {
    /// The database rejected an operation.
    #[error("library database error: {0}")]
    Database(#[from] switchy_database::DatabaseError),
    /// The database file could not be opened.
    #[error("cannot open library database: {0}")]
    Open(#[from] switchy_database_connection::InitSqliteRusqliteError),
    /// A file or directory operation failed.
    #[error("library file error at {}: {source}", path.display())]
    Io {
        /// The path operated on.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// A value could not be encoded as JSON for storage.
    #[error("library JSON encoding failed: {0}")]
    Json(#[from] serde_json::Error),
    /// No record of this kind has this id (or it belongs to another book).
    #[error("{what} {id} does not exist")]
    NotFound {
        /// Record kind, e.g. `"book"`.
        what: &'static str,
        /// The id looked up.
        id: i64,
    },
    /// A stored row does not decode.
    #[error("corrupt library data in {table} row {id:?}, column {column}: {reason}")]
    Corrupt {
        /// Table of the row.
        table: &'static str,
        /// Key of the row, if readable.
        id: Option<i64>,
        /// Column that failed to decode.
        column: &'static str,
        /// What is wrong.
        reason: String,
    },
    /// The database was written by a newer or unknown schema; it is left untouched.
    #[error(
        "library schema version {found} is not supported (this build supports up to {supported})"
    )]
    UnsupportedSchema {
        /// Version found in the database.
        found: i64,
        /// Latest version this build understands.
        supported: i64,
    },
}

/// Handle to the book library. Cheap to clone; clones share the database.
#[derive(Clone)]
pub struct Library {
    inner: Arc<Inner>,
}

struct Inner {
    database: Box<dyn Database>,
    /// Serializes all operations: the connection pool has one connection and refuses (rather
    /// than waits) when it is leased, and `seq` assignment must be atomic.
    lock: tokio::sync::Mutex<()>,
    images_dir: PathBuf,
}

impl std::fmt::Debug for Library {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Library")
            .field("images_dir", &self.inner.images_dir)
            .finish_non_exhaustive()
    }
}

impl Library {
    /// Open (creating if needed) the library stored in `storage_dir`: the database at
    /// `<storage_dir>/library.db` and images under `<storage_dir>/books/`. Runs migrations.
    ///
    /// # Errors
    /// * [`LibraryError::Io`] when the directory cannot be created.
    /// * [`LibraryError::Open`] when `SQLite` cannot open the file.
    /// * [`LibraryError::UnsupportedSchema`] when the database is from a newer build.
    /// * [`LibraryError::Database`] when a migration fails.
    pub async fn open(storage_dir: &Path) -> Result<Self, LibraryError> {
        std::fs::create_dir_all(storage_dir).map_err(|source| LibraryError::Io {
            path: storage_dir.to_owned(),
            source,
        })?;
        let database = open_database(&storage_dir.join(DATABASE_FILE))?;
        Self::init(Box::new(database), storage_dir.to_owned()).await
    }

    /// Open a fresh in-memory library whose images live under `images_dir` (for tests).
    ///
    /// # Errors
    /// * [`LibraryError::Io`] when `images_dir` cannot be created.
    /// * [`LibraryError::Open`] / [`LibraryError::Database`] when `SQLite` fails.
    pub async fn open_in_memory(images_dir: &Path) -> Result<Self, LibraryError> {
        std::fs::create_dir_all(images_dir).map_err(|source| LibraryError::Io {
            path: images_dir.to_owned(),
            source,
        })?;
        let database = open_database(Path::new(":memory:"))?;
        Self::init(Box::new(database), images_dir.to_owned()).await
    }

    async fn init(database: Box<dyn Database>, images_dir: PathBuf) -> Result<Self, LibraryError> {
        schema::migrate(&*database).await?;
        log::debug!("library.open images_dir={}", images_dir.display());
        Ok(Self {
            inner: Arc::new(Inner {
                database,
                lock: tokio::sync::Mutex::new(()),
                images_dir,
            }),
        })
    }

    /// Root of the image tree (`books/<book_id>/pages/...` lives below it).
    #[must_use]
    pub fn images_dir(&self) -> &Path {
        &self.inner.images_dir
    }

    fn db(&self) -> &dyn Database {
        &*self.inner.database
    }

    async fn write_tx(&self) -> Result<Box<dyn DatabaseTransaction>, LibraryError> {
        Ok(self
            .db()
            .begin_transaction_with_mode(TransactionMode::Immediate)
            .await?)
    }

    /// Create a book.
    ///
    /// # Errors
    /// * [`LibraryError::Database`] when the insert fails.
    pub async fn create_book(
        &self,
        title: &str,
        author: Option<&str>,
        now_ms: i64,
    ) -> Result<Book, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let row = self
            .db()
            .insert(BOOKS)
            .value("title", title)
            .value("author", author)
            .value("created_at_ms", now_ms)
            .value("updated_at_ms", now_ms)
            .value("cover_observation_id", DatabaseValue::Null)
            .execute(self.db())
            .await?;
        let id = RowReader::new(BOOKS, "id", &row)?.id();
        log::debug!("library.create_book id={id}");
        Ok(Book {
            id,
            title: title.to_owned(),
            author: author.map(ToOwned::to_owned),
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
            cover: None,
        })
    }

    /// Change a book's title and author.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn update_book(
        &self,
        id: BookId,
        title: &str,
        author: Option<&str>,
        now_ms: i64,
    ) -> Result<Book, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        let book = load_book(&*tx, id).await?;
        let updated_at_ms = book.updated_at_ms.max(now_ms);
        tx.update(BOOKS)
            .where_eq("id", id)
            .value("title", title)
            .value("author", author)
            .value("updated_at_ms", updated_at_ms)
            .execute(&*tx)
            .await?;
        tx.commit().await?;
        Ok(Book {
            title: title.to_owned(),
            author: author.map(ToOwned::to_owned),
            updated_at_ms,
            ..book
        })
    }

    /// Choose (or clear) the observation whose image is the book's cover.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book, or an observation of another book.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn set_cover(
        &self,
        id: BookId,
        cover: Option<ObservationId>,
    ) -> Result<(), LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        load_book(&*tx, id).await?;
        if let Some(observation) = cover {
            require_observation_of_book(&*tx, id, observation).await?;
        }
        tx.update(BOOKS)
            .where_eq("id", id)
            .value("cover_observation_id", cover)
            .execute(&*tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Delete a book with all its sessions, observations, overrides, edits and reading
    /// position, then its image directory.
    ///
    /// The rows are removed in one transaction first; if removing the directory then fails the
    /// error is returned and the (now unreferenced) files remain.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book.
    /// * [`LibraryError::Database`] when the deletion fails (nothing is removed).
    /// * [`LibraryError::Io`] when the image directory cannot be removed.
    pub async fn delete_book(&self, id: BookId) -> Result<(), LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        load_book(&*tx, id).await?;
        for table in [TEXT_EDITS, OVERRIDES, POSITIONS, OBSERVATIONS, SESSIONS] {
            tx.delete(table)
                .where_eq("book_id", id)
                .execute(&*tx)
                .await?;
        }
        tx.delete(BOOKS).where_eq("id", id).execute(&*tx).await?;
        tx.commit().await?;
        log::debug!("library.delete_book id={id}");
        images::remove_dir_if_exists(&self.inner.images_dir.join(images::book_dir(id)))
    }

    /// Read one book.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn book(&self, id: BookId) -> Result<Book, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        load_book(self.db(), id).await
    }

    /// All books with observation counts and cover paths, most recently updated first.
    ///
    /// # Errors
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn list_books(&self) -> Result<Vec<BookSummary>, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self
            .db()
            .begin_transaction_with_mode(TransactionMode::Deferred)
            .await?;
        let books = tx
            .select(BOOKS)
            .sort("updated_at_ms", SortDirection::Desc)
            .sort("id", SortDirection::Desc)
            .execute(&*tx)
            .await?
            .iter()
            .map(book_from_row)
            .collect::<Result<Vec<_>, _>>()?;
        let mut counts = BTreeMap::new();
        for row in tx
            .select(OBSERVATIONS)
            .project(identifier("book_id"))
            .project_as(count_all(), "observation_count")
            .group_by(identifier("book_id"))
            .execute(&*tx)
            .await?
        {
            let reader = RowReader::new(OBSERVATIONS, "book_id", &row)?;
            counts.insert(reader.id(), reader.unsigned::<u64>("observation_count")?);
        }
        let cover_ids: Vec<i64> = books.iter().filter_map(|book| book.cover).collect();
        let mut cover_paths = BTreeMap::new();
        if !cover_ids.is_empty() {
            for row in tx
                .select(OBSERVATIONS)
                .columns(&["id", "image_path"])
                .where_in("id", cover_ids)
                .execute(&*tx)
                .await?
            {
                let reader = RowReader::new(OBSERVATIONS, "id", &row)?;
                if let Some(path) = reader.opt_text("image_path")? {
                    cover_paths.insert(reader.id(), self.absolute(&path));
                }
            }
        }
        tx.commit().await?;
        Ok(books
            .into_iter()
            .map(|book| BookSummary {
                observation_count: counts.get(&book.id).copied().unwrap_or(0),
                cover_image_path: book.cover.and_then(|cover| cover_paths.remove(&cover)),
                book,
            })
            .collect())
    }

    /// Start a scan session.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn start_session(
        &self,
        book_id: BookId,
        now_ms: i64,
    ) -> Result<ScanSession, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        load_book(&*tx, book_id).await?;
        let row = tx
            .insert(SESSIONS)
            .value("book_id", book_id)
            .value("started_at_ms", now_ms)
            .value("ended_at_ms", DatabaseValue::Null)
            .execute(&*tx)
            .await?;
        let id = RowReader::new(SESSIONS, "id", &row)?.id();
        tx.commit().await?;
        Ok(ScanSession {
            id,
            book_id,
            started_at_ms: now_ms,
            ended_at_ms: None,
        })
    }

    /// End a scan session.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown session.
    /// * [`LibraryError::Database`] on storage failures.
    pub async fn end_session(&self, id: SessionId, now_ms: i64) -> Result<(), LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let updated = self
            .db()
            .update(SESSIONS)
            .where_eq("id", id)
            .value("ended_at_ms", now_ms)
            .execute(self.db())
            .await?;
        if updated.is_empty() {
            return Err(LibraryError::NotFound {
                what: "session",
                id,
            });
        }
        Ok(())
    }

    /// Store a new observation: assigns `seq` = previous maximum in the book + 1 (the first is
    /// 1), writes the JPEG durably, and bumps the book's `updated_at` to the capture time.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book, or a session of another book.
    /// * [`LibraryError::Io`] when the image cannot be written (no row is stored).
    /// * [`LibraryError::Json`] when a value cannot be encoded.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures (no image
    ///   file is left behind).
    pub async fn insert_observation(
        &self,
        new: NewObservation,
    ) -> Result<StoredObservation, LibraryError> {
        let quad_json = serde_json::to_string(&new.quad)?;
        let metrics_json = serde_json::to_string(&new.metrics)?;
        let quick_json = new.quick.as_ref().map(serde_json::to_string).transpose()?;

        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        let book = load_book(&*tx, new.book_id).await?;
        require_session_of_book(&*tx, new.book_id, new.session_id).await?;
        let (seq, seq_value) = next_seq(&*tx, new.book_id).await?;
        let row = tx
            .insert(OBSERVATIONS)
            .value("book_id", new.book_id)
            .value("session_id", new.session_id)
            .value("seq", seq_value)
            .value("still_id", new.still_id)
            .value("captured_at_ms", new.captured_at_ms)
            .value("side", side_name(new.side))
            .value("quad_json", quad_json)
            .value("metrics_json", metrics_json)
            .value("image_path", DatabaseValue::Null)
            .value("quick_json", quick_json)
            .value("reading_json", DatabaseValue::Null)
            .execute(&*tx)
            .await?;
        let id = RowReader::new(OBSERVATIONS, "id", &row)?.id();

        // The file is durable before the row referencing it commits.
        let image = match &new.image_jpeg {
            Some(bytes) => {
                let relative = images::relative_image_path(new.book_id, id);
                let absolute = self.inner.images_dir.join(&relative);
                images::write_durable(&absolute, bytes)?;
                Some((relative, absolute))
            }
            None => None,
        };
        let finished = async {
            if let Some((relative, _)) = &image {
                tx.update(OBSERVATIONS)
                    .where_eq("id", id)
                    .value("image_path", relative.as_str())
                    .execute(&*tx)
                    .await?;
            }
            touch_book(&*tx, &book, new.captured_at_ms).await?;
            tx.commit().await?;
            Ok::<_, LibraryError>(())
        }
        .await;
        if let Err(error) = finished {
            if let Some((_, absolute)) = &image
                && let Err(cleanup) = images::remove_if_exists(absolute)
            {
                log::warn!("library.insert_observation cleanup_failed error={cleanup}");
            }
            return Err(error);
        }
        log::debug!(
            "library.insert_observation id={id} book={} seq={seq}",
            new.book_id
        );
        Ok(StoredObservation {
            id,
            book_id: new.book_id,
            session_id: new.session_id,
            seq,
            still_id: new.still_id,
            captured_at_ms: new.captured_at_ms,
            side: new.side,
            quad: new.quad,
            metrics: new.metrics,
            image_path: image.map(|(_, absolute)| absolute.to_string_lossy().into_owned()),
            quick: new.quick,
            reading: None,
        })
    }

    /// Store (or replace) the full OCR result of an observation.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown observation.
    /// * [`LibraryError::Json`] when the reading cannot be encoded.
    /// * [`LibraryError::Database`] on storage failures.
    pub async fn set_reading(
        &self,
        id: ObservationId,
        reading: &PageReading,
    ) -> Result<(), LibraryError> {
        let reading_json = serde_json::to_string(reading)?;
        let _guard = self.inner.lock.lock().await;
        let updated = self
            .db()
            .update(OBSERVATIONS)
            .where_eq("id", id)
            .value("reading_json", reading_json)
            .execute(self.db())
            .await?;
        if updated.is_empty() {
            return Err(LibraryError::NotFound {
                what: "observation",
                id,
            });
        }
        Ok(())
    }

    /// Read one observation.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown observation.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn observation(&self, id: ObservationId) -> Result<StoredObservation, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let row = self
            .db()
            .select(OBSERVATIONS)
            .where_eq("id", id)
            .execute_first(self.db())
            .await?
            .ok_or(LibraryError::NotFound {
                what: "observation",
                id,
            })?;
        self.observation_from_row(&row)
    }

    /// Delete the stored image of a superseded shot and clear its `image_path`. The row stays.
    /// Discarding an observation without an image does nothing.
    ///
    /// The row is updated first, so a failure to remove the file leaves an unreferenced file,
    /// never a row pointing at a missing one.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown observation.
    /// * [`LibraryError::Io`] when the file cannot be removed.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn discard_image(&self, id: ObservationId) -> Result<(), LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        let row = tx
            .select(OBSERVATIONS)
            .columns(&["id", "image_path"])
            .where_eq("id", id)
            .execute_first(&*tx)
            .await?
            .ok_or(LibraryError::NotFound {
                what: "observation",
                id,
            })?;
        let Some(relative) = RowReader::new(OBSERVATIONS, "id", &row)?.opt_text("image_path")?
        else {
            return Ok(());
        };
        tx.update(OBSERVATIONS)
            .where_eq("id", id)
            .value("image_path", DatabaseValue::Null)
            .execute(&*tx)
            .await?;
        tx.commit().await?;
        log::debug!("library.discard_image id={id}");
        images::remove_if_exists(&self.inner.images_dir.join(relative))
    }

    /// Record a user ordering correction.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book.
    /// * [`LibraryError::Json`] when the override cannot be encoded.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn add_override(
        &self,
        book_id: BookId,
        kind: OverrideKind,
        now_ms: i64,
    ) -> Result<OrderOverride, LibraryError> {
        let kind_json = serde_json::to_string(&kind)?;
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        let book = load_book(&*tx, book_id).await?;
        let row = tx
            .insert(OVERRIDES)
            .value("book_id", book_id)
            .value("kind_json", kind_json)
            .value("created_at_ms", now_ms)
            .execute(&*tx)
            .await?;
        let id = RowReader::new(OVERRIDES, "id", &row)?.id();
        touch_book(&*tx, &book, now_ms).await?;
        tx.commit().await?;
        Ok(OrderOverride { id, kind })
    }

    /// Remove a user ordering correction.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] when the book has no override with this id.
    /// * [`LibraryError::Database`] on storage failures.
    pub async fn remove_override(
        &self,
        book_id: BookId,
        override_id: i64,
    ) -> Result<(), LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let deleted = self
            .db()
            .delete(OVERRIDES)
            .where_eq("id", override_id)
            .where_eq("book_id", book_id)
            .execute(self.db())
            .await?;
        if deleted.is_empty() {
            return Err(LibraryError::NotFound {
                what: "override",
                id: override_id,
            });
        }
        Ok(())
    }

    /// Record a user edit of a page's text.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book, or a target of another book.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn add_text_edit(
        &self,
        book_id: BookId,
        target: ObservationId,
        base_text: &str,
        text: &str,
        now_ms: i64,
    ) -> Result<TextEdit, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        let book = load_book(&*tx, book_id).await?;
        require_observation_of_book(&*tx, book_id, target).await?;
        let row = tx
            .insert(TEXT_EDITS)
            .value("book_id", book_id)
            .value("target_observation_id", target)
            .value("base_text", base_text)
            .value("text", text)
            .value("created_at_ms", now_ms)
            .execute(&*tx)
            .await?;
        let id = RowReader::new(TEXT_EDITS, "id", &row)?.id();
        touch_book(&*tx, &book, now_ms).await?;
        tx.commit().await?;
        Ok(TextEdit {
            id,
            book_id,
            target,
            base_text: base_text.to_owned(),
            text: text.to_owned(),
            created_at_ms: now_ms,
        })
    }

    /// Everything needed to solve and reconstruct a book, read in one transaction.
    /// Observations, overrides and edits are each ascending by id.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn snapshot(&self, book_id: BookId) -> Result<BookSnapshot, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self
            .db()
            .begin_transaction_with_mode(TransactionMode::Deferred)
            .await?;
        let book = load_book(&*tx, book_id).await?;
        let observations = tx
            .select(OBSERVATIONS)
            .where_eq("book_id", book_id)
            .sort("id", SortDirection::Asc)
            .execute(&*tx)
            .await?
            .iter()
            .map(|row| self.observation_from_row(row))
            .collect::<Result<Vec<_>, _>>()?;
        let overrides = tx
            .select(OVERRIDES)
            .where_eq("book_id", book_id)
            .sort("id", SortDirection::Asc)
            .execute(&*tx)
            .await?
            .iter()
            .map(override_from_row)
            .collect::<Result<Vec<_>, _>>()?;
        let edits = tx
            .select(TEXT_EDITS)
            .where_eq("book_id", book_id)
            .sort("id", SortDirection::Asc)
            .execute(&*tx)
            .await?
            .iter()
            .map(edit_from_row)
            .collect::<Result<Vec<_>, _>>()?;
        tx.commit().await?;
        Ok(BookSnapshot {
            book,
            observations,
            overrides,
            edits,
        })
    }

    /// The saved reading/listening position of a book, if any.
    ///
    /// # Errors
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn reading_position(
        &self,
        book_id: BookId,
    ) -> Result<Option<ReadingPosition>, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        self.db()
            .select(POSITIONS)
            .where_eq("book_id", book_id)
            .execute_first(self.db())
            .await?
            .map(|row| {
                let reader = RowReader::new(POSITIONS, "book_id", &row)?;
                Ok(ReadingPosition {
                    book_id: reader.id(),
                    page: reader.int("page")?,
                    offset: reader.unsigned("char_offset")?,
                    updated_at_ms: reader.int("updated_at_ms")?,
                })
            })
            .transpose()
    }

    /// Save a book's reading/listening position, replacing the previous one.
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown book.
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn set_reading_position(
        &self,
        position: ReadingPosition,
    ) -> Result<(), LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let tx = self.write_tx().await?;
        load_book(&*tx, position.book_id).await?;
        tx.delete(POSITIONS)
            .where_eq("book_id", position.book_id)
            .execute(&*tx)
            .await?;
        tx.insert(POSITIONS)
            .value("book_id", position.book_id)
            .value("page", position.page)
            .value("char_offset", i64::from(position.offset))
            .value("updated_at_ms", position.updated_at_ms)
            .execute(&*tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Installed voices, ascending by id.
    ///
    /// # Errors
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn voices(&self) -> Result<Vec<VoiceRecord>, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        self.db()
            .select(VOICES)
            .sort("id", SortDirection::Asc)
            .execute(self.db())
            .await?
            .iter()
            .map(voice_from_row)
            .collect()
    }

    /// Register an installed voice.
    ///
    /// # Errors
    /// * [`LibraryError::Database`] / [`LibraryError::Corrupt`] on storage failures.
    pub async fn add_voice(
        &self,
        name: &str,
        engine: &str,
        path: &str,
        settings_json: &str,
    ) -> Result<VoiceRecord, LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let row = self
            .db()
            .insert(VOICES)
            .value("name", name)
            .value("engine", engine)
            .value("path", path)
            .value("settings_json", settings_json)
            .execute(self.db())
            .await?;
        Ok(VoiceRecord {
            id: RowReader::new(VOICES, "id", &row)?.id(),
            name: name.to_owned(),
            engine: engine.to_owned(),
            path: path.to_owned(),
            settings_json: settings_json.to_owned(),
        })
    }

    /// Unregister a voice (its files are the caller's to delete).
    ///
    /// # Errors
    /// * [`LibraryError::NotFound`] for an unknown voice.
    /// * [`LibraryError::Database`] on storage failures.
    pub async fn remove_voice(&self, id: i64) -> Result<(), LibraryError> {
        let _guard = self.inner.lock.lock().await;
        let deleted = self
            .db()
            .delete(VOICES)
            .where_eq("id", id)
            .execute(self.db())
            .await?;
        if deleted.is_empty() {
            return Err(LibraryError::NotFound { what: "voice", id });
        }
        Ok(())
    }

    fn absolute(&self, relative: &str) -> String {
        self.inner
            .images_dir
            .join(relative)
            .to_string_lossy()
            .into_owned()
    }

    fn observation_from_row(&self, row: &Row) -> Result<StoredObservation, LibraryError> {
        let reader = RowReader::new(OBSERVATIONS, "id", row)?;
        Ok(StoredObservation {
            id: reader.id(),
            book_id: reader.int("book_id")?,
            session_id: reader.int("session_id")?,
            seq: reader.unsigned("seq")?,
            still_id: reader.int("still_id")?,
            captured_at_ms: reader.int("captured_at_ms")?,
            side: reader.parsed("side", parse_side)?,
            quad: reader.json("quad_json")?,
            metrics: reader.json("metrics_json")?,
            image_path: reader
                .opt_text("image_path")?
                .map(|relative| self.absolute(&relative)),
            quick: reader.opt_json("quick_json")?,
            reading: reader.opt_json("reading_json")?,
        })
    }
}

fn open_database(
    path: &Path,
) -> Result<switchy_database::rusqlite::RusqliteDatabase, LibraryError> {
    let options = SqliteOpenOptions {
        access: SqliteAccess::ReadWriteCreate,
        allow_uri: false,
        busy_timeout: Duration::from_secs(5),
        foreign_keys: true,
        connections: NonZeroUsize::MIN,
    };
    Ok(open_sqlite_rusqlite(path, &options)?)
}

async fn load_book(db: &dyn Database, id: BookId) -> Result<Book, LibraryError> {
    let row = db
        .select(BOOKS)
        .where_eq("id", id)
        .execute_first(db)
        .await?
        .ok_or(LibraryError::NotFound { what: "book", id })?;
    book_from_row(&row)
}

/// Move the book's `updated_at` forward to `now_ms` (never backwards).
async fn touch_book(db: &dyn Database, book: &Book, now_ms: i64) -> Result<(), LibraryError> {
    if now_ms > book.updated_at_ms {
        db.update(BOOKS)
            .where_eq("id", book.id)
            .value("updated_at_ms", now_ms)
            .execute(db)
            .await?;
    }
    Ok(())
}

async fn require_session_of_book(
    db: &dyn Database,
    book_id: BookId,
    id: SessionId,
) -> Result<(), LibraryError> {
    let row = db
        .select(SESSIONS)
        .columns(&["id"])
        .where_eq("id", id)
        .where_eq("book_id", book_id)
        .execute_first(db)
        .await?;
    if row.is_none() {
        return Err(LibraryError::NotFound {
            what: "session",
            id,
        });
    }
    Ok(())
}

/// The next capture sequence number of a book (previous maximum + 1; the first is 1), as the
/// model value and the stored value. Callers hold the write transaction, so it is unique.
async fn next_seq(db: &dyn Database, book_id: BookId) -> Result<(u64, i64), LibraryError> {
    let previous = db
        .select(OBSERVATIONS)
        .columns(&["id", "seq"])
        .where_eq("book_id", book_id)
        .sort("seq", SortDirection::Desc)
        .limit(1)
        .execute_first(db)
        .await?;
    let seq = match previous {
        Some(row) => RowReader::new(OBSERVATIONS, "id", &row)?.unsigned::<u64>("seq")? + 1,
        None => 1,
    };
    let value = i64::try_from(seq).map_err(|_| LibraryError::Corrupt {
        table: OBSERVATIONS,
        id: None,
        column: "seq",
        reason: format!("next seq {seq} out of range in book {book_id}"),
    })?;
    Ok((seq, value))
}

async fn require_observation_of_book(
    db: &dyn Database,
    book_id: BookId,
    id: ObservationId,
) -> Result<(), LibraryError> {
    let row = db
        .select(OBSERVATIONS)
        .columns(&["id"])
        .where_eq("id", id)
        .where_eq("book_id", book_id)
        .execute_first(db)
        .await?;
    if row.is_none() {
        return Err(LibraryError::NotFound {
            what: "observation",
            id,
        });
    }
    Ok(())
}

fn book_from_row(row: &Row) -> Result<Book, LibraryError> {
    let reader = RowReader::new(BOOKS, "id", row)?;
    Ok(Book {
        id: reader.id(),
        title: reader.text("title")?,
        author: reader.opt_text("author")?,
        created_at_ms: reader.int("created_at_ms")?,
        updated_at_ms: reader.int("updated_at_ms")?,
        cover: reader.opt_int("cover_observation_id")?,
    })
}

fn override_from_row(row: &Row) -> Result<OrderOverride, LibraryError> {
    let reader = RowReader::new(OVERRIDES, "id", row)?;
    Ok(OrderOverride {
        id: reader.id(),
        kind: reader.json("kind_json")?,
    })
}

fn edit_from_row(row: &Row) -> Result<TextEdit, LibraryError> {
    let reader = RowReader::new(TEXT_EDITS, "id", row)?;
    Ok(TextEdit {
        id: reader.id(),
        book_id: reader.int("book_id")?,
        target: reader.int("target_observation_id")?,
        base_text: reader.text("base_text")?,
        text: reader.text("text")?,
        created_at_ms: reader.int("created_at_ms")?,
    })
}

fn voice_from_row(row: &Row) -> Result<VoiceRecord, LibraryError> {
    let reader = RowReader::new(VOICES, "id", row)?;
    Ok(VoiceRecord {
        id: reader.id(),
        name: reader.text("name")?,
        engine: reader.text("engine")?,
        path: reader.text("path")?,
        settings_json: reader.text("settings_json")?,
    })
}

const fn side_name(side: PageSide) -> &'static str {
    match side {
        PageSide::Single => "single",
        PageSide::Left => "left",
        PageSide::Right => "right",
    }
}

fn parse_side(name: &str) -> Option<PageSide> {
    match name {
        "single" => Some(PageSide::Single),
        "left" => Some(PageSide::Left),
        "right" => Some(PageSide::Right),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
