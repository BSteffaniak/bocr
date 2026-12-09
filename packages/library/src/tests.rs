use std::path::Path;

use bocr_library_models::{NewObservation, ReadingPosition};
use bocr_ocr_models::{PageOcr, PageQuality, PageReading, QualityGrade, QuickReading};
use bocr_ordering_models::OverrideKind;
use bocr_vision_models::{FrameMetrics, PageSide, Quad};

use crate::schema::{OBSERVATIONS, OVERRIDES, SCHEMA_VERSION};
use crate::*;

fn new_observation(book_id: i64, session_id: i64, image: Option<&[u8]>) -> NewObservation {
    NewObservation {
        book_id,
        session_id,
        still_id: 7,
        captured_at_ms: 1_000,
        side: PageSide::Left,
        quad: Quad::FULL,
        metrics: FrameMetrics {
            sharpness: 123.25,
            motion: 0.5,
            clipped: true,
            ..FrameMetrics::default()
        },
        image_jpeg: image.map(<[u8]>::to_vec),
        quick: Some(QuickReading {
            printed_number: None,
            header_text: Some("CHAPTER ONE".into()),
            confidence: 81.5,
        }),
    }
}

fn reading() -> PageReading {
    PageReading {
        ocr: PageOcr {
            width: 800,
            height: 1200,
            lines: Vec::new(),
            mean_confidence: 90.0,
        },
        body_lines: vec![],
        header_text: Some("Header".into()),
        footer_text: None,
        printed_number: None,
        quality: PageQuality {
            score: 0.75,
            grade: QualityGrade::Good,
            mean_confidence: 90.0,
            dictionary_ratio: 0.9,
            word_count: 300,
            issues: vec![],
        },
        occluded: Vec::new(),
        pipeline_version: 0,
    }
}

/// Exercise every method against `library`.
async fn round_trip(library: &Library) {
    let book = library
        .create_book("Moby Dick", Some("Melville"), 10)
        .await
        .unwrap();
    assert_eq!(library.book(book.id).await.unwrap(), book);
    let updated = library
        .update_book(book.id, "Moby-Dick", None, 20)
        .await
        .unwrap();
    assert_eq!(updated.title, "Moby-Dick");
    assert_eq!(updated.author, None);
    assert_eq!(updated.updated_at_ms, 20);
    assert_eq!(library.book(book.id).await.unwrap(), updated);

    let session = library.start_session(book.id, 30).await.unwrap();
    assert_eq!(session.ended_at_ms, None);
    library.end_session(session.id, 40).await.unwrap();

    let first = library
        .insert_observation(new_observation(book.id, session.id, Some(b"jpeg-1")))
        .await
        .unwrap();
    let second = library
        .insert_observation(new_observation(book.id, session.id, None))
        .await
        .unwrap();
    assert_eq!((first.seq, second.seq), (1, 2));
    assert_eq!(second.image_path, None);
    let image = first.image_path.clone().unwrap();
    assert_eq!(std::fs::read(&image).unwrap(), b"jpeg-1");
    assert_eq!(
        Path::new(&image),
        library
            .images_dir()
            .join(format!("books/{}/pages/{}.jpg", book.id, first.id))
    );
    assert_eq!(library.observation(first.id).await.unwrap(), first);
    assert_eq!(library.book(book.id).await.unwrap().updated_at_ms, 1_000);

    library.set_reading(first.id, &reading()).await.unwrap();
    let with_reading = library.observation(first.id).await.unwrap();
    assert_eq!(with_reading.reading, Some(reading()));

    library.set_cover(book.id, Some(first.id)).await.unwrap();
    let kind = OverrideKind::Exclude { target: second.id };
    let added = library
        .add_override(book.id, kind.clone(), 2_000)
        .await
        .unwrap();
    assert_eq!(added.kind, kind);
    let other = library
        .add_override(
            book.id,
            OverrideKind::PlaceAfter {
                target: first.id,
                anchor: None,
            },
            2_001,
        )
        .await
        .unwrap();
    let edit = library
        .add_text_edit(book.id, first.id, "teh", "the", 3_000)
        .await
        .unwrap();

    let snapshot = library.snapshot(book.id).await.unwrap();
    assert_eq!(snapshot.book.cover, Some(first.id));
    assert_eq!(snapshot.book.updated_at_ms, 3_000);
    assert_eq!(snapshot.observations, vec![with_reading, second.clone()]);
    assert_eq!(snapshot.overrides, vec![added.clone(), other.clone()]);
    assert_eq!(snapshot.edits, vec![edit]);

    library.remove_override(book.id, added.id).await.unwrap();
    assert!(matches!(
        library.remove_override(book.id, added.id).await,
        Err(LibraryError::NotFound {
            what: "override",
            ..
        })
    ));
    assert_eq!(
        library.snapshot(book.id).await.unwrap().overrides,
        vec![other]
    );

    positions_listing_and_voices(library, book.id, first.id, &image).await;

    library.discard_image(first.id).await.unwrap();
    assert!(!Path::new(&image).exists());
    assert_eq!(
        library.observation(first.id).await.unwrap().image_path,
        None
    );
    // Idempotent; the row stays.
    library.discard_image(first.id).await.unwrap();
    assert_eq!(
        library.snapshot(book.id).await.unwrap().observations.len(),
        2
    );
}

async fn positions_listing_and_voices(library: &Library, book_id: i64, page: i64, image: &str) {
    assert_eq!(library.reading_position(book_id).await.unwrap(), None);
    let position = ReadingPosition {
        book_id,
        page,
        offset: 42,
        updated_at_ms: 4_000,
    };
    library.set_reading_position(position).await.unwrap();
    let moved = ReadingPosition {
        offset: 99,
        ..position
    };
    library.set_reading_position(moved).await.unwrap();
    assert_eq!(
        library.reading_position(book_id).await.unwrap(),
        Some(moved)
    );

    let older = library.create_book("Older", None, 5).await.unwrap();
    let summaries = library.list_books().await.unwrap();
    assert_eq!(summaries.len(), 2);
    assert_eq!(summaries[0].book.id, book_id);
    assert_eq!(summaries[0].observation_count, 2);
    assert_eq!(summaries[0].cover_image_path.as_deref(), Some(image));
    assert_eq!(summaries[1].book, older);
    assert_eq!(summaries[1].observation_count, 0);
    assert_eq!(summaries[1].cover_image_path, None);

    let voice = library
        .add_voice("Amy", "vits", "/voices/amy", "{\"speed\":1.0}")
        .await
        .unwrap();
    assert_eq!(library.voices().await.unwrap(), vec![voice.clone()]);
    library.remove_voice(voice.id).await.unwrap();
    assert_eq!(library.voices().await.unwrap(), []);
    assert!(matches!(
        library.remove_voice(voice.id).await,
        Err(LibraryError::NotFound { what: "voice", .. })
    ));
}

#[tokio::test]
async fn round_trip_in_memory() {
    let dir = tempfile::tempdir().unwrap();
    let library = Library::open_in_memory(dir.path()).await.unwrap();
    round_trip(&library).await;
}

#[tokio::test]
async fn round_trip_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let library = Library::open(dir.path()).await.unwrap();
    assert!(dir.path().join(DATABASE_FILE).is_file());
    round_trip(&library).await;
}

#[tokio::test]
async fn reopen_preserves_data_and_does_not_rerun_migrations() {
    let dir = tempfile::tempdir().unwrap();
    let (book, observation, snapshot) = {
        let library = Library::open(dir.path()).await.unwrap();
        let book = library.create_book("Kept", None, 1).await.unwrap();
        let session = library.start_session(book.id, 2).await.unwrap();
        let observation = library
            .insert_observation(new_observation(book.id, session.id, Some(b"x")))
            .await
            .unwrap();
        library
            .add_override(book.id, OverrideKind::Exclude { target: 1 }, 3)
            .await
            .unwrap();
        let snapshot = library.snapshot(book.id).await.unwrap();
        (book, observation, snapshot)
    };
    let mut expected = snapshot;
    for _ in 0..2 {
        let library = Library::open(dir.path()).await.unwrap();
        assert_eq!(library.snapshot(book.id).await.unwrap(), expected);
        let next = library
            .insert_observation(new_observation(book.id, observation.session_id, None))
            .await
            .unwrap();
        assert!(next.seq > observation.seq);
        expected.observations.push(next);
        let version = library
            .db()
            .select(SCHEMA_VERSION)
            .where_eq("id", 1_i64)
            .execute_first(library.db())
            .await
            .unwrap()
            .unwrap()
            .get("version")
            .and_then(|value| value.as_i64());
        assert_eq!(version, Some(crate::SCHEMA_VERSION));
    }
}

#[tokio::test]
async fn unknown_schema_version_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    {
        let library = Library::open(dir.path()).await.unwrap();
        library
            .db()
            .update(SCHEMA_VERSION)
            .where_eq("id", 1_i64)
            .value("version", 99_i64)
            .execute(library.db())
            .await
            .unwrap();
    }
    assert!(matches!(
        Library::open(dir.path()).await,
        Err(LibraryError::UnsupportedSchema {
            found: 99,
            supported: crate::SCHEMA_VERSION
        })
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn seq_is_monotonic_under_concurrent_inserts() {
    let dir = tempfile::tempdir().unwrap();
    let library = Library::open(dir.path()).await.unwrap();
    let book = library.create_book("Busy", None, 0).await.unwrap();
    let other = library.create_book("Other", None, 0).await.unwrap();
    let session = library.start_session(book.id, 0).await.unwrap();
    let other_session = library.start_session(other.id, 0).await.unwrap();
    let mut tasks = Vec::new();
    for index in 0..40_u8 {
        let library = library.clone();
        let (book_id, session_id) = if index % 4 == 0 {
            (other.id, other_session.id)
        } else {
            (book.id, session.id)
        };
        tasks.push(tokio::spawn(async move {
            library
                .insert_observation(new_observation(book_id, session_id, Some(&[index])))
                .await
                .unwrap()
        }));
    }
    for task in tasks {
        task.await.unwrap();
    }
    for (id, expected) in [(book.id, 30), (other.id, 10)] {
        let snapshot = library.snapshot(id).await.unwrap();
        let mut seqs: Vec<u64> = snapshot.observations.iter().map(|o| o.seq).collect();
        assert_eq!(seqs.len(), expected);
        // Ascending ids carry ascending seqs, and seqs are exactly 1..=n.
        assert!(seqs.windows(2).all(|pair| pair[0] < pair[1]));
        seqs.sort_unstable();
        assert_eq!(seqs, (1..=expected as u64).collect::<Vec<_>>());
    }
}

#[tokio::test]
async fn corrupt_json_is_reported_with_ids() {
    let dir = tempfile::tempdir().unwrap();
    let library = Library::open_in_memory(dir.path()).await.unwrap();
    let book = library.create_book("Bad", None, 0).await.unwrap();
    let session = library.start_session(book.id, 0).await.unwrap();
    let observation = library
        .insert_observation(new_observation(book.id, session.id, None))
        .await
        .unwrap();
    library
        .db()
        .update(OBSERVATIONS)
        .where_eq("id", observation.id)
        .value("quad_json", "{not json")
        .execute(library.db())
        .await
        .unwrap();
    let expect_corrupt =
        |result: Result<_, LibraryError>, table: &str, id: i64, column: &str| match result {
            Err(LibraryError::Corrupt {
                table: t,
                id: Some(i),
                column: c,
                ..
            }) => assert_eq!((t, i, c), (table, id, column)),
            other => panic!("expected corrupt, got {other:?}"),
        };
    expect_corrupt(
        library.observation(observation.id).await.map(|_| ()),
        OBSERVATIONS,
        observation.id,
        "quad_json",
    );
    expect_corrupt(
        library.snapshot(book.id).await.map(|_| ()),
        OBSERVATIONS,
        observation.id,
        "quad_json",
    );

    let added = library
        .add_override(book.id, OverrideKind::Exclude { target: 1 }, 0)
        .await
        .unwrap();
    library
        .db()
        .update(OBSERVATIONS)
        .where_eq("id", observation.id)
        .value("quad_json", serde_json::to_string(&Quad::FULL).unwrap())
        .value("side", "upside-down")
        .execute(library.db())
        .await
        .unwrap();
    expect_corrupt(
        library.observation(observation.id).await.map(|_| ()),
        OBSERVATIONS,
        observation.id,
        "side",
    );
    library
        .db()
        .update(OBSERVATIONS)
        .where_eq("id", observation.id)
        .value("side", "left")
        .execute(library.db())
        .await
        .unwrap();
    library
        .db()
        .update(OVERRIDES)
        .where_eq("id", added.id)
        .value("kind_json", "{\"Explode\":{}}")
        .execute(library.db())
        .await
        .unwrap();
    expect_corrupt(
        library.snapshot(book.id).await.map(|_| ()),
        OVERRIDES,
        added.id,
        "kind_json",
    );
}

#[tokio::test]
async fn delete_book_cascades_rows_and_files() {
    let dir = tempfile::tempdir().unwrap();
    let library = Library::open(dir.path()).await.unwrap();
    let doomed = library.create_book("Doomed", None, 0).await.unwrap();
    let kept = library.create_book("Kept", None, 0).await.unwrap();
    let mut kept_image = None;
    for book in [&doomed, &kept] {
        let session = library.start_session(book.id, 0).await.unwrap();
        let observation = library
            .insert_observation(new_observation(book.id, session.id, Some(b"img")))
            .await
            .unwrap();
        library
            .add_override(
                book.id,
                OverrideKind::Exclude {
                    target: observation.id,
                },
                1,
            )
            .await
            .unwrap();
        library
            .add_text_edit(book.id, observation.id, "a", "b", 2)
            .await
            .unwrap();
        library
            .set_reading_position(ReadingPosition {
                book_id: book.id,
                page: observation.id,
                offset: 1,
                updated_at_ms: 3,
            })
            .await
            .unwrap();
        library
            .set_cover(book.id, Some(observation.id))
            .await
            .unwrap();
        kept_image = observation.image_path;
    }
    let book_dir = dir.path().join(format!("books/{}", doomed.id));
    assert!(book_dir.is_dir());

    library.delete_book(doomed.id).await.unwrap();

    assert!(!book_dir.exists());
    assert!(matches!(
        library.book(doomed.id).await,
        Err(LibraryError::NotFound { what: "book", .. })
    ));
    assert!(matches!(
        library.snapshot(doomed.id).await,
        Err(LibraryError::NotFound { what: "book", .. })
    ));
    assert_eq!(library.reading_position(doomed.id).await.unwrap(), None);
    for table in [
        crate::schema::SESSIONS,
        OBSERVATIONS,
        OVERRIDES,
        crate::schema::TEXT_EDITS,
        crate::schema::POSITIONS,
    ] {
        let rows = library
            .db()
            .select(table)
            .where_eq("book_id", doomed.id)
            .execute(library.db())
            .await
            .unwrap();
        assert!(rows.is_empty(), "{table} still has rows");
    }
    // The other book is untouched.
    let snapshot = library.snapshot(kept.id).await.unwrap();
    assert_eq!(snapshot.observations.len(), 1);
    assert_eq!(snapshot.overrides.len(), 1);
    assert_eq!(snapshot.edits.len(), 1);
    assert!(Path::new(&kept_image.unwrap()).is_file());
    assert_eq!(library.list_books().await.unwrap().len(), 1);
    assert!(matches!(
        library.delete_book(doomed.id).await,
        Err(LibraryError::NotFound { what: "book", .. })
    ));
}

#[tokio::test]
async fn not_found_and_cross_book_references_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let library = Library::open_in_memory(dir.path()).await.unwrap();
    let a = library.create_book("A", None, 0).await.unwrap();
    let b = library.create_book("B", None, 0).await.unwrap();
    let session_a = library.start_session(a.id, 0).await.unwrap();
    let observation = library
        .insert_observation(new_observation(a.id, session_a.id, Some(b"a")))
        .await
        .unwrap();
    assert!(matches!(
        library
            .insert_observation(new_observation(b.id, session_a.id, Some(b"b")))
            .await,
        Err(LibraryError::NotFound {
            what: "session",
            ..
        })
    ));
    // The rejected insert left no file behind.
    assert!(!dir.path().join(format!("books/{}", b.id)).exists());
    assert!(matches!(
        library.set_cover(b.id, Some(observation.id)).await,
        Err(LibraryError::NotFound {
            what: "observation",
            ..
        })
    ));
    assert!(matches!(
        library.add_text_edit(b.id, observation.id, "", "", 0).await,
        Err(LibraryError::NotFound {
            what: "observation",
            ..
        })
    ));
    assert!(matches!(
        library.start_session(999, 0).await,
        Err(LibraryError::NotFound { what: "book", .. })
    ));
    assert!(matches!(
        library.end_session(999, 0).await,
        Err(LibraryError::NotFound {
            what: "session",
            ..
        })
    ));
    assert!(matches!(
        library.set_reading(999, &reading()).await,
        Err(LibraryError::NotFound {
            what: "observation",
            ..
        })
    ));
    assert!(matches!(
        library.discard_image(999).await,
        Err(LibraryError::NotFound {
            what: "observation",
            ..
        })
    ));
    assert!(matches!(
        library.observation(999).await,
        Err(LibraryError::NotFound {
            what: "observation",
            ..
        })
    ));
}

#[test]
fn library_is_send_and_sync() {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Library>();
}
