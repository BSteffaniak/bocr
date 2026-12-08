package io.bocr.android.data

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import uniffi.bocr_mobile_ffi.ExportFormatFfi
import java.io.File

/** An export format as the UI offers it. */
enum class ExportKind(val format: ExportFormatFfi, val label: String, val extension: String, val mime: String) {
    Text(ExportFormatFfi.PLAIN_TEXT, "Plain text", "txt", "text/plain"),
    Markdown(ExportFormatFfi.MARKDOWN, "Markdown", "md", "text/markdown"),
    Epub(ExportFormatFfi.EPUB, "EPUB", "epub", "application/epub+zip"),
    Pdf(ExportFormatFfi.PDF, "Searchable PDF", "pdf", "application/pdf"),
}

/**
 * Exports go through a cache file: Rust writes to a path, then the bytes are copied to
 * the user's chosen document (SAF) or shared through the FileProvider.
 */
object Exporter {
    /** A file name from a book title: no path separators or control characters. */
    fun fileName(title: String, kind: ExportKind): String {
        val base = title.trim()
            .replace(Regex("[\\\\/:*?\"<>|\\p{Cntrl}]"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
            .take(80)
            .ifEmpty { "book" }
        return "$base.${kind.extension}"
    }

    suspend fun exportToCache(
        context: Context,
        repository: BocrRepository,
        bookId: Long,
        title: String,
        kind: ExportKind,
    ): Result<File> {
        val dir = File(context.cacheDir, "exports").apply { mkdirs() }
        val file = File(dir, fileName(title, kind))
        file.delete()
        return repository.exportBook(bookId, kind.format, file.absolutePath).map { file }
    }

    suspend fun copyToUri(context: Context, file: File, uri: Uri): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            val output = context.contentResolver.openOutputStream(uri, "wt")
                ?: error("could not open the destination")
            output.use { out -> file.inputStream().use { it.copyTo(out) } }
            Unit
        }
    }

    fun shareIntent(context: Context, file: File, kind: ExportKind): Intent {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", file)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = kind.mime
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Share ${file.name}")
    }
}
