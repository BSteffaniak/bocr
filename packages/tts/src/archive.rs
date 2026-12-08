//! Importing voice archives (`.zip`, `.tar.bz2`, `.tar.gz`) into app storage.

use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::TtsError;
use crate::voice::{VoiceManifest, inspect_voice_dir};

/// Upper bound on the extracted size (the largest sherpa-onnx voices, Kokoro
/// multi-lingual packs, are a few hundred MB).
const MAX_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Upper bound on archive entries.
const MAX_ENTRIES: usize = 100_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Zip,
    TarBz2,
    TarGz,
}

/// Extracts a voice archive into `dest_root/<name>/` and inspects it.
///
/// The format is detected from the file contents (zip, bzip2- or
/// gzip-compressed tar), so a file copied from a content URI without its
/// extension still imports. `<name>` is the archive's single top-level
/// directory if it has one (sherpa-onnx archives do), otherwise the archive
/// file name without extension.
///
/// Extraction is all-or-nothing: entries go to a staging directory under
/// `dest_root`, which is removed on failure. Absolute paths, `..` components,
/// symlinks, hard links and special files are rejected, as are archives
/// expanding beyond 2 GiB or 100 000 entries.
///
/// # Errors
///
/// * [`TtsError::Io`] if the archive cannot be opened or `dest_root` cannot be
///   written
/// * [`TtsError::InvalidVoice`] if the archive is not a supported format, is
///   corrupt or unsafe, or does not contain a recognizable voice
/// * [`TtsError::AlreadyExists`] if `dest_root/<name>` already exists
pub fn import_voice_archive(archive: &Path, dest_root: &Path) -> Result<VoiceManifest, TtsError> {
    let mut file = File::open(archive)?;
    let format = sniff(&mut file)?;
    fs::create_dir_all(dest_root)?;
    let staging = dest_root.join(format!(".import-{}-{}", std::process::id(), nanos()));
    fs::create_dir(&staging)?;
    let result = import_into_staging(file, format, archive, dest_root, &staging);
    if staging.exists() {
        let _ = fs::remove_dir_all(&staging);
    }
    let manifest = result?;
    log::info!(
        "tts.import name={} kind={} format={format:?}",
        manifest.name,
        manifest.kind
    );
    Ok(manifest)
}

fn import_into_staging(
    file: File,
    format: Format,
    archive: &Path,
    dest_root: &Path,
    staging: &Path,
) -> Result<VoiceManifest, TtsError> {
    let mut budget = Budget::default();
    match format {
        Format::Zip => extract_zip(file, staging, &mut budget)?,
        Format::TarBz2 => extract_tar(
            bzip2::read::BzDecoder::new(BufReader::new(file)),
            staging,
            &mut budget,
        )?,
        Format::TarGz => extract_tar(
            flate2::read::GzDecoder::new(BufReader::new(file)),
            staging,
            &mut budget,
        )?,
    }

    let (root, name) = single_top_dir(staging)?.map_or_else(
        || (staging.to_path_buf(), archive_stem(archive)),
        |top| (staging.join(&top), top),
    );
    let name = sanitize_name(&name)?;
    // Validate before installing so a bad archive leaves nothing behind.
    inspect_voice_dir(&root)?;
    let target = dest_root.join(&name);
    if target.exists() {
        return Err(TtsError::AlreadyExists { path: target });
    }
    fs::rename(&root, &target)?;
    inspect_voice_dir(&target)
}

fn nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

fn sniff(file: &mut File) -> Result<Format, TtsError> {
    let mut magic = [0_u8; 4];
    let mut len = 0;
    while len < magic.len() {
        let n = file.read(&mut magic[len..])?;
        if n == 0 {
            break;
        }
        len += n;
    }
    file.seek(SeekFrom::Start(0))?;
    match &magic[..len] {
        [b'P', b'K', 3, 4] | [b'P', b'K', 5, 6] => Ok(Format::Zip),
        [b'B', b'Z', b'h', ..] => Ok(Format::TarBz2),
        [0x1f, 0x8b, ..] => Ok(Format::TarGz),
        _ => Err(TtsError::invalid(
            "unsupported archive format (expected .zip, .tar.bz2 or .tar.gz)",
        )),
    }
}

#[derive(Default)]
struct Budget {
    bytes: u64,
    entries: usize,
}

impl Budget {
    fn entry(&mut self) -> Result<(), TtsError> {
        self.entries += 1;
        if self.entries > MAX_ENTRIES {
            return Err(TtsError::invalid(format!(
                "archive has more than {MAX_ENTRIES} entries"
            )));
        }
        Ok(())
    }

    /// Copies `reader` to a new file at `path`, charging the bytes.
    fn copy(&mut self, reader: &mut impl Read, path: &Path) -> Result<(), TtsError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let remaining = MAX_TOTAL_BYTES - self.bytes;
        let mut out = File::create(path)?;
        let written = io::copy(&mut reader.take(remaining + 1), &mut out)
            .map_err(|e| TtsError::invalid(format!("failed to extract archive entry: {e}")))?;
        if written > remaining {
            return Err(TtsError::invalid(format!(
                "archive expands beyond {MAX_TOTAL_BYTES} bytes"
            )));
        }
        self.bytes += written;
        Ok(())
    }
}

/// Converts an archive entry name to a relative path confined to the
/// extraction directory. `Ok(None)` for names that denote the root itself.
fn safe_relative(raw: &Path) -> Result<Option<PathBuf>, TtsError> {
    let unsafe_path = || TtsError::invalid(format!("unsafe path in archive: {}", raw.display()));
    if raw.to_string_lossy().contains('\\') {
        return Err(unsafe_path());
    }
    let mut out = PathBuf::new();
    for component in raw.components() {
        match component {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(unsafe_path());
            }
        }
    }
    Ok((!out.as_os_str().is_empty()).then_some(out))
}

fn extract_tar(reader: impl Read, dest: &Path, budget: &mut Budget) -> Result<(), TtsError> {
    let corrupt = |e: io::Error| TtsError::invalid(format!("corrupt tar archive: {e}"));
    let mut archive = tar::Archive::new(reader);
    for entry in archive.entries().map_err(corrupt)? {
        let mut entry = entry.map_err(corrupt)?;
        budget.entry()?;
        let raw = entry.path().map_err(corrupt)?.into_owned();
        let entry_type = entry.header().entry_type();
        if entry_type.is_pax_global_extensions() || entry_type.is_pax_local_extensions() {
            continue;
        }
        let Some(relative) = safe_relative(&raw)? else {
            continue;
        };
        let path = dest.join(relative);
        if entry_type.is_dir() {
            fs::create_dir_all(&path)?;
        } else if entry_type.is_file() || entry_type == tar::EntryType::Continuous {
            budget.copy(&mut entry, &path)?;
        } else {
            return Err(TtsError::invalid(format!(
                "unsupported entry type {entry_type:?} (links and special files are not allowed): {}",
                raw.display()
            )));
        }
    }
    Ok(())
}

fn extract_zip(file: File, dest: &Path, budget: &mut Budget) -> Result<(), TtsError> {
    let corrupt = |e: zip::result::ZipError| TtsError::invalid(format!("corrupt zip archive: {e}"));
    let mut archive = zip::ZipArchive::new(BufReader::new(file)).map_err(corrupt)?;
    for index in 0..archive.len() {
        budget.entry()?;
        let mut entry = archive.by_index(index).map_err(corrupt)?;
        let raw = PathBuf::from(entry.name());
        if entry.is_symlink() {
            return Err(TtsError::invalid(format!(
                "symlinks are not allowed in voice archives: {}",
                raw.display()
            )));
        }
        let Some(relative) = safe_relative(&raw)? else {
            continue;
        };
        // Defense in depth: the zip crate's own confinement check.
        if entry.enclosed_name().is_none() {
            return Err(TtsError::invalid(format!(
                "unsafe path in archive: {}",
                raw.display()
            )));
        }
        let path = dest.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&path)?;
        } else {
            budget.copy(&mut entry, &path)?;
        }
    }
    Ok(())
}

/// The name of the only top-level entry if it is a directory.
fn single_top_dir(dir: &Path) -> Result<Option<String>, TtsError> {
    let mut entries = fs::read_dir(dir)?
        .filter_map(Result::ok)
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .collect::<Vec<_>>();
    if entries.len() != 1 {
        return Ok(None);
    }
    let entry = entries.remove(0);
    if !entry.file_type()?.is_dir() {
        return Ok(None);
    }
    Ok(Some(entry.file_name().to_string_lossy().into_owned()))
}

fn archive_stem(archive: &Path) -> String {
    let name = archive
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let lower = name.to_ascii_lowercase();
    for ext in [".tar.bz2", ".tar.gz", ".tbz2", ".tbz", ".tgz", ".zip"] {
        if lower.ends_with(ext) {
            return name[..name.len() - ext.len()].to_owned();
        }
    }
    name
}

fn sanitize_name(name: &str) -> Result<String, TtsError> {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim_start_matches('.').to_owned();
    if cleaned.is_empty() {
        return Err(TtsError::invalid(
            "cannot derive a voice name from the archive",
        ));
    }
    Ok(cleaned)
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use super::*;
    use crate::VoiceKind;

    const PIPER_FILES: &[(&str, &[u8])] = &[
        ("vits-piper-en_US-amy-low/en_US-amy-low.onnx", b"onnx"),
        ("vits-piper-en_US-amy-low/tokens.txt", b"_ 0\n"),
        ("vits-piper-en_US-amy-low/espeak-ng-data/phontab", b"x"),
    ];

    fn zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, data) in entries {
            writer.start_file(*name, options).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    /// Writes a tar header with a raw name (bypassing the `tar` crate's
    /// path validation so unsafe names can be tested).
    fn tar_append_raw(
        builder: &mut tar::Builder<impl io::Write>,
        name: &str,
        kind: tar::EntryType,
        data: &[u8],
        link: Option<&str>,
    ) {
        let mut header = tar::Header::new_gnu();
        let raw = &mut header.as_gnu_mut().unwrap().name;
        raw[..name.len()].copy_from_slice(name.as_bytes());
        header.set_entry_type(kind);
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        if let Some(link) = link {
            let raw = &mut header.as_gnu_mut().unwrap().linkname;
            raw[..link.len()].copy_from_slice(link.as_bytes());
        }
        header.set_cksum();
        builder.append(&header, data).unwrap();
    }

    /// Name, type, contents, link target.
    type TarEntry = (
        &'static str,
        tar::EntryType,
        &'static [u8],
        Option<&'static str>,
    );

    fn tar_bz2_bytes(entries: &[TarEntry]) -> Vec<u8> {
        let encoder = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::fast());
        let mut builder = tar::Builder::new(encoder);
        for (name, kind, data, link) in entries {
            tar_append_raw(&mut builder, name, *kind, data, *link);
        }
        builder.into_inner().unwrap().finish().unwrap()
    }

    fn tar_gz_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut builder = tar::Builder::new(encoder);
        for (name, data) in entries {
            tar_append_raw(&mut builder, name, tar::EntryType::Regular, data, None);
        }
        builder.into_inner().unwrap().finish().unwrap()
    }

    fn piper_tar_entries() -> Vec<TarEntry> {
        let mut entries = vec![
            (
                "vits-piper-en_US-amy-low/",
                tar::EntryType::Directory,
                &b""[..],
                None,
            ),
            (
                "vits-piper-en_US-amy-low/espeak-ng-data/",
                tar::EntryType::Directory,
                &b""[..],
                None,
            ),
        ];
        entries.extend(
            PIPER_FILES
                .iter()
                .map(|(n, d)| (*n, tar::EntryType::Regular, *d, None)),
        );
        entries
    }

    fn write_archive(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    fn assert_only_entries(dest: &Path, expected: &[&str]) {
        let mut names: Vec<String> = fs::read_dir(dest)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, expected);
    }

    #[test]
    fn imports_tar_bz2_with_wrapper_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = write_archive(
            tmp.path(),
            "download.tar.bz2",
            &tar_bz2_bytes(&piper_tar_entries()),
        );
        let dest = tmp.path().join("voices");
        let m = import_voice_archive(&archive, &dest).unwrap();
        assert_eq!(m.name, "vits-piper-en_US-amy-low");
        assert_eq!(m.kind, VoiceKind::Vits);
        assert_eq!(m.dir, dest.join("vits-piper-en_US-amy-low"));
        assert_eq!(fs::read(&m.model).unwrap(), b"onnx");
        assert!(m.data_dir.unwrap().join("phontab").is_file());
        assert_only_entries(&dest, &["vits-piper-en_US-amy-low"]);

        // A second import of the same voice is refused and leaves no staging.
        let err = import_voice_archive(&archive, &dest).unwrap_err();
        assert!(matches!(err, TtsError::AlreadyExists { .. }), "{err}");
        assert_only_entries(&dest, &["vits-piper-en_US-amy-low"]);
    }

    #[test]
    fn imports_flat_zip_named_after_archive() {
        let tmp = tempfile::tempdir().unwrap();
        let flat: Vec<(&str, &[u8])> = vec![
            ("model.onnx", b"m"),
            ("voices.bin", b""),
            ("tokens.txt", b"t"),
            ("espeak-ng-data/phontab", b"x"),
        ];
        let archive = write_archive(tmp.path(), "kokoro-en-v0_19.zip", &zip_bytes(&flat));
        let dest = tmp.path().join("voices");
        let m = import_voice_archive(&archive, &dest).unwrap();
        assert_eq!(m.name, "kokoro-en-v0_19");
        assert_eq!(m.kind, VoiceKind::Kokoro);
        assert_eq!(m.model, dest.join("kokoro-en-v0_19/model.onnx"));
    }

    #[test]
    fn imports_tar_gz_without_extension() {
        let tmp = tempfile::tempdir().unwrap();
        let files: Vec<(&str, &[u8])> = PIPER_FILES.to_vec();
        let archive = write_archive(tmp.path(), "content-uri-copy", &tar_gz_bytes(&files));
        let m = import_voice_archive(&archive, &tmp.path().join("voices")).unwrap();
        assert_eq!(m.name, "vits-piper-en_US-amy-low");
    }

    #[test]
    fn rejects_zip_path_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        let entries: Vec<(&str, &[u8])> = vec![
            ("voice/tokens.txt", b"t"),
            ("voice/model.onnx", b"m"),
            ("../evil.txt", b"pwned"),
        ];
        let archive = write_archive(tmp.path(), "evil.zip", &zip_bytes(&entries));
        let dest = tmp.path().join("voices");
        let err = import_voice_archive(&archive, &dest).unwrap_err();
        assert!(matches!(err, TtsError::InvalidVoice { .. }), "{err}");
        assert!(!tmp.path().join("evil.txt").exists());
        assert_only_entries(&dest, &[]);
    }

    #[test]
    fn rejects_tar_traversal_absolute_and_links() {
        let cases: Vec<Vec<TarEntry>> = vec![
            vec![("voice/../../evil.txt", tar::EntryType::Regular, b"x", None)],
            vec![("/tmp/bocr-evil.txt", tar::EntryType::Regular, b"x", None)],
            vec![(
                "voice/link",
                tar::EntryType::Symlink,
                b"",
                Some("/etc/passwd"),
            )],
            vec![("voice/hard", tar::EntryType::Link, b"", Some("../x"))],
        ];
        for entries in cases {
            let tmp = tempfile::tempdir().unwrap();
            let mut all = piper_tar_entries();
            all.extend(entries.iter().copied());
            let archive = write_archive(tmp.path(), "evil.tar.bz2", &tar_bz2_bytes(&all));
            let dest = tmp.path().join("voices");
            let err = import_voice_archive(&archive, &dest).unwrap_err();
            assert!(
                matches!(err, TtsError::InvalidVoice { .. }),
                "{entries:?}: {err}"
            );
            assert!(!tmp.path().join("evil.txt").exists());
            assert_only_entries(&dest, &[]);
        }
        assert!(!Path::new("/tmp/bocr-evil.txt").exists());
    }

    #[test]
    fn rejects_zip_symlink() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        writer.start_file("voice/tokens.txt", options).unwrap();
        writer
            .add_symlink("voice/model.onnx", "/etc/passwd", options)
            .unwrap();
        let bytes = writer.finish().unwrap().into_inner();
        let archive = write_archive(tmp.path(), "link.zip", &bytes);
        let err = import_voice_archive(&archive, &tmp.path().join("voices")).unwrap_err();
        assert!(matches!(err, TtsError::InvalidVoice { .. }), "{err}");
    }

    #[test]
    fn rejects_non_voice_and_unknown_formats() {
        let tmp = tempfile::tempdir().unwrap();
        let entries: Vec<(&str, &[u8])> = vec![("readme.txt", b"hi")];
        let archive = write_archive(tmp.path(), "notes.zip", &zip_bytes(&entries));
        let dest = tmp.path().join("voices");
        let err = import_voice_archive(&archive, &dest).unwrap_err();
        assert!(matches!(err, TtsError::InvalidVoice { .. }), "{err}");
        assert_only_entries(&dest, &[]);

        let junk = write_archive(tmp.path(), "voice.onnx", b"not an archive");
        let err = import_voice_archive(&junk, &dest).unwrap_err();
        assert!(matches!(err, TtsError::InvalidVoice { .. }), "{err}");
    }

    #[test]
    fn names_are_sanitized() {
        assert_eq!(archive_stem(Path::new("/x/Voice.TAR.BZ2")), "Voice");
        assert_eq!(sanitize_name("my voice/1").unwrap(), "my_voice_1");
        assert_eq!(sanitize_name("..hidden").unwrap(), "hidden");
        assert!(sanitize_name("..").is_err());
    }
}
