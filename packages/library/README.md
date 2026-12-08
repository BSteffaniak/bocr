# bocr_library

Book library persistence (switchy_database on SQLite via rusqlite, bundled) and the page image
store for bocr.

## Layout

```
<storage_dir>/library.db                                  SQLite database
<storage_dir>/books/<book_id>/pages/<observation_id>.jpg  page images
```

`Library::open(storage_dir)` opens (creating) both; `Library::open_in_memory(images_dir)` uses an
in-memory database for tests. Image paths are stored relative to the images directory and
returned absolute.

## Schema (version 1)

| table               | columns                                                                                                                      |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`    | `id` (= 1), `version`                                                                                                        |
| `books`             | `id`, `title`, `author?`, `created_at_ms`, `updated_at_ms`, `cover_observation_id?`                                          |
| `scan_sessions`     | `id`, `book_id`, `started_at_ms`, `ended_at_ms?`                                                                             |
| `observations`      | `id`, `book_id`, `session_id`, `seq`, `still_id`, `captured_at_ms`, `side`, `quad_json`, `metrics_json`, `image_path?`, `quick_json?`, `reading_json?` |
| `order_overrides`   | `id`, `book_id`, `kind_json`, `created_at_ms`                                                                                |
| `text_edits`        | `id`, `book_id`, `target_observation_id`, `base_text`, `text`, `created_at_ms`                                               |
| `reading_positions` | `book_id` (primary key), `page`, `char_offset`, `updated_at_ms`                                                              |
| `voices`            | `id`, `name`, `engine`, `path`, `settings_json`                                                                              |

Foreign keys are enforced. Unique index `observations(book_id, seq)`; indexes on
`(book_id, id)` of sessions, overrides and edits, and on `books(updated_at_ms, id)`.

## Rules

* **Migrations.** Opening runs every migration above the stored version in one immediate
  transaction and records the new version in it. Migrations only add or transform; a database
  from a newer build is refused (`UnsupportedSchema`) and left untouched.
* **No raw SQL.** Everything goes through switchy_database's typed query and schema builders.
* **Serialization.** All operations take one async mutex over a single connection, so writes
  are serial, `seq` (previous maximum in the book + 1, starting at 1) is unique and gap-free,
  and `snapshot` / `list_books` read in one transaction.
* **Durability.** An image is written to a temporary file, fsynced, renamed into place and its
  directory fsynced before the row referencing it commits; if the row cannot be committed the
  file is removed. `discard_image` clears the row first, then deletes the file.
* **Strict decoding.** Any undecodable stored value (bad JSON, unknown side, NULL in a required
  column) is `LibraryError::Corrupt { table, id, column, reason }`; rows are never skipped.
* **Deletion.** `delete_book` removes the book's sessions, observations, overrides, edits and
  reading position in one transaction, then its image directory.
