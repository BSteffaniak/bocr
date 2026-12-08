//! Versioned schema migrations.
//!
//! The `schema_version` table holds a single row (`id = 1`) with the version the database was
//! migrated to. Opening runs every migration above that version, in order, inside one
//! immediate transaction, and records the new version in the same transaction. Migrations only
//! ever add (tables, columns, indexes) or transform data in place; none drops user data.
//! A database with a version newer than [`LATEST_VERSION`] is refused and left untouched.

use switchy_database::query::FilterableQuery as _;
use switchy_database::schema::{Column, DataType, create_index, create_table};
use switchy_database::{Database, TransactionMode};

use crate::LibraryError;

/// Schema version this build writes and understands.
pub const LATEST_VERSION: i64 = 1;

pub const SCHEMA_VERSION: &str = "schema_version";
pub const BOOKS: &str = "books";
pub const SESSIONS: &str = "scan_sessions";
pub const OBSERVATIONS: &str = "observations";
pub const OVERRIDES: &str = "order_overrides";
pub const TEXT_EDITS: &str = "text_edits";
pub const POSITIONS: &str = "reading_positions";
pub const VOICES: &str = "voices";

/// Bring the database to [`LATEST_VERSION`].
pub async fn migrate(database: &dyn Database) -> Result<(), LibraryError> {
    let tx = database
        .begin_transaction_with_mode(TransactionMode::Immediate)
        .await?;
    if !tx.table_exists(SCHEMA_VERSION).await? {
        create_table(SCHEMA_VERSION)
            .columns(vec![
                column("id", DataType::BigInt, false),
                column("version", DataType::BigInt, false),
            ])
            .primary_key("id")
            .check_integer_equals("id", 1)
            .execute(&*tx)
            .await?;
        tx.insert(SCHEMA_VERSION)
            .value("id", 1_i64)
            .value("version", 0_i64)
            .execute(&*tx)
            .await?;
    }
    let row = tx
        .select(SCHEMA_VERSION)
        .where_eq("id", 1_i64)
        .execute_first(&*tx)
        .await?
        .ok_or_else(|| LibraryError::Corrupt {
            table: SCHEMA_VERSION,
            id: Some(1),
            column: "version",
            reason: "missing version row".into(),
        })?;
    let current = row
        .get("version")
        .and_then(|value| value.as_i64())
        .ok_or_else(|| LibraryError::Corrupt {
            table: SCHEMA_VERSION,
            id: Some(1),
            column: "version",
            reason: "not an integer".into(),
        })?;
    if !(0..=LATEST_VERSION).contains(&current) {
        tx.rollback().await?;
        return Err(LibraryError::UnsupportedSchema {
            found: current,
            supported: LATEST_VERSION,
        });
    }
    for version in (current + 1)..=LATEST_VERSION {
        log::info!("library.migrate version={version}");
        apply(&*tx, version).await?;
        tx.update(SCHEMA_VERSION)
            .where_eq("id", 1_i64)
            .value("version", version)
            .execute(&*tx)
            .await?;
    }
    tx.commit().await?;
    Ok(())
}

async fn apply(db: &dyn Database, version: i64) -> Result<(), LibraryError> {
    match version {
        1 => v1(db).await,
        other => Err(LibraryError::UnsupportedSchema {
            found: other,
            supported: LATEST_VERSION,
        }),
    }
}

/// Initial schema.
async fn v1(db: &dyn Database) -> Result<(), LibraryError> {
    v1_capture_tables(db).await?;
    v1_user_tables(db).await?;
    v1_indexes(db).await
}

/// Books, sessions and observations.
async fn v1_capture_tables(db: &dyn Database) -> Result<(), LibraryError> {
    create_table(BOOKS)
        .columns(vec![
            id_column(),
            column("title", DataType::Text, false),
            column("author", DataType::Text, true),
            column("created_at_ms", DataType::BigInt, false),
            column("updated_at_ms", DataType::BigInt, false),
            // No foreign key: observations reference books, and the cover is advisory.
            column("cover_observation_id", DataType::BigInt, true),
        ])
        .primary_key("id")
        .execute(db)
        .await?;
    create_table(SESSIONS)
        .columns(vec![
            id_column(),
            column("book_id", DataType::BigInt, false),
            column("started_at_ms", DataType::BigInt, false),
            column("ended_at_ms", DataType::BigInt, true),
        ])
        .primary_key("id")
        .foreign_key_column("book_id", BOOKS, "id")
        .execute(db)
        .await?;
    create_table(OBSERVATIONS)
        .columns(vec![
            id_column(),
            column("book_id", DataType::BigInt, false),
            column("session_id", DataType::BigInt, false),
            column("seq", DataType::BigInt, false),
            column("still_id", DataType::BigInt, false),
            column("captured_at_ms", DataType::BigInt, false),
            column("side", DataType::Text, false),
            column("quad_json", DataType::Text, false),
            column("metrics_json", DataType::Text, false),
            // Relative to the images directory; NULL when not kept or discarded.
            column("image_path", DataType::Text, true),
            column("quick_json", DataType::Text, true),
            column("reading_json", DataType::Text, true),
        ])
        .primary_key("id")
        .foreign_key_column("book_id", BOOKS, "id")
        .foreign_key_column("session_id", SESSIONS, "id")
        .execute(db)
        .await?;
    Ok(())
}

/// Corrections, edits, positions and voices.
async fn v1_user_tables(db: &dyn Database) -> Result<(), LibraryError> {
    create_table(OVERRIDES)
        .columns(vec![
            id_column(),
            column("book_id", DataType::BigInt, false),
            column("kind_json", DataType::Text, false),
            column("created_at_ms", DataType::BigInt, false),
        ])
        .primary_key("id")
        .foreign_key_column("book_id", BOOKS, "id")
        .execute(db)
        .await?;
    create_table(TEXT_EDITS)
        .columns(vec![
            id_column(),
            column("book_id", DataType::BigInt, false),
            column("target_observation_id", DataType::BigInt, false),
            column("base_text", DataType::Text, false),
            column("text", DataType::Text, false),
            column("created_at_ms", DataType::BigInt, false),
        ])
        .primary_key("id")
        .foreign_key_column("book_id", BOOKS, "id")
        .foreign_key_column("target_observation_id", OBSERVATIONS, "id")
        .execute(db)
        .await?;
    create_table(POSITIONS)
        .columns(vec![
            column("book_id", DataType::BigInt, false),
            column("page", DataType::BigInt, false),
            column("char_offset", DataType::BigInt, false),
            column("updated_at_ms", DataType::BigInt, false),
        ])
        .primary_key("book_id")
        .foreign_key_column("book_id", BOOKS, "id")
        .execute(db)
        .await?;
    create_table(VOICES)
        .columns(vec![
            id_column(),
            column("name", DataType::Text, false),
            column("engine", DataType::Text, false),
            column("path", DataType::Text, false),
            column("settings_json", DataType::Text, false),
        ])
        .primary_key("id")
        .execute(db)
        .await?;
    Ok(())
}

async fn v1_indexes(db: &dyn Database) -> Result<(), LibraryError> {
    for (name, table, columns, unique) in [
        (
            "observations_book_seq",
            OBSERVATIONS,
            vec!["book_id", "seq"],
            true,
        ),
        ("scan_sessions_book", SESSIONS, vec!["book_id", "id"], false),
        (
            "order_overrides_book",
            OVERRIDES,
            vec!["book_id", "id"],
            false,
        ),
        ("text_edits_book", TEXT_EDITS, vec!["book_id", "id"], false),
        ("books_updated", BOOKS, vec!["updated_at_ms", "id"], false),
    ] {
        create_index(name)
            .table(table)
            .columns(columns)
            .unique(unique)
            .execute(db)
            .await?;
    }
    Ok(())
}

fn id_column() -> Column {
    Column {
        auto_increment: true,
        ..column("id", DataType::BigInt, false)
    }
}

fn column(name: &str, data_type: DataType, nullable: bool) -> Column {
    Column {
        name: name.into(),
        nullable,
        auto_increment: false,
        data_type,
        default: None,
    }
}
