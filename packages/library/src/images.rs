//! Page image files: `<images_dir>/books/<book_id>/pages/<observation_id>.jpg`.

use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use bocr_library_models::BookId;
use bocr_ordering_models::ObservationId;

use crate::LibraryError;

/// Directory holding everything stored for a book, relative to the images directory.
pub fn book_dir(book_id: BookId) -> PathBuf {
    Path::new("books").join(book_id.to_string())
}

/// Image path of an observation, relative to the images directory, with `/` separators so the
/// stored value is platform independent.
pub fn relative_image_path(book_id: BookId, observation_id: ObservationId) -> String {
    format!("books/{book_id}/pages/{observation_id}.jpg")
}

/// Write `bytes` to `path` durably: write a temporary sibling, fsync it, rename it over `path`
/// and fsync the directory. On failure nothing is left at `path` or the temporary path.
pub fn write_durable(path: &Path, bytes: &[u8]) -> Result<(), LibraryError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| io(parent, source))?;
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    let written = (|| {
        let mut file = File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    if let Err(source) = written {
        remove_if_exists(&temporary).ok();
        return Err(io(path, source));
    }
    sync_dir(parent)
}

/// Remove a file; a missing file is not an error.
pub fn remove_if_exists(path: &Path) -> Result<(), LibraryError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io(path, source)),
    }
}

/// Remove a directory tree; a missing directory is not an error.
pub fn remove_dir_if_exists(path: &Path) -> Result<(), LibraryError> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io(path, source)),
    }
}

/// Persist directory entries (renames, creations) on platforms that support it.
fn sync_dir(dir: &Path) -> Result<(), LibraryError> {
    #[cfg(unix)]
    {
        File::open(dir)
            .and_then(|handle| handle.sync_all())
            .map_err(|source| io(dir, source))?;
    }
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

fn io(path: &Path, source: std::io::Error) -> LibraryError {
    LibraryError::Io {
        path: path.to_owned(),
        source,
    }
}
