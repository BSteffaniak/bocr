package io.bocr.android.data

import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import io.bocr.android.BuildConfig
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Scan diagnostics: while enabled, every scan session records what the camera saw (frame
 * metrics, every still, every OCR result) under the app's external files dir
 * (`Android/data/<package>/files/diagnostics`). The user can share them as one zip from
 * Settings to help tune capture; nothing is ever sent automatically.
 */
class Diagnostics(private val context: Context) {
    private val prefs = context.getSharedPreferences("diagnostics", Context.MODE_PRIVATE)

    /** Recording is on by default in debug builds. */
    var enabled: Boolean
        get() = prefs.getBoolean(KEY_ENABLED, BuildConfig.DEBUG)
        set(value) {
            prefs.edit().putBoolean(KEY_ENABLED, value).apply()
        }

    /** Where sessions are recorded; null when external storage is unavailable. */
    fun dir(): File? = context.getExternalFilesDir("diagnostics")?.apply { mkdirs() }

    /** The directory the core should record into, or null when disabled. */
    fun activeDir(): String? = if (enabled) dir()?.absolutePath else null

    /** Recorded sessions and their total size in bytes. */
    fun summary(): Pair<Int, Long> {
        val root = dir() ?: return 0 to 0L
        val sessions = root.listFiles { file -> file.isDirectory && file.name.startsWith("session-") }.orEmpty()
        return sessions.size to root.walkTopDown().filter { it.isFile }.sumOf { it.length() }
    }

    /**
     * Zips all recorded sessions plus the library database (OCR text of every shot) into
     * the share cache. Blocking.
     */
    fun zip(): File {
        val out = File(context.cacheDir, "exports").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val zip = File(out, "bocr-diagnostics-$stamp.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { stream ->
            dir()?.let { root -> addTree(stream, root, "diagnostics") }
            val storage = File(context.noBackupFilesDir, "bocr")
            storage.listFiles { file -> file.isFile && file.name.contains(".db") }.orEmpty().forEach { db ->
                stream.putNextEntry(ZipEntry("library/${db.name}"))
                db.inputStream().use { it.copyTo(stream) }
                stream.closeEntry()
            }
        }
        return zip
    }

    /** A share-sheet intent for [zip]. */
    fun shareIntent(zip: File): Intent {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", zip)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "bocr scan diagnostics")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Share scan diagnostics")
    }

    /** Deletes all recorded sessions. Blocking. */
    fun clear() {
        dir()?.listFiles().orEmpty().forEach { it.deleteRecursively() }
    }

    private fun addTree(stream: ZipOutputStream, root: File, prefix: String) {
        root.walkTopDown().filter { it.isFile }.forEach { file ->
            stream.putNextEntry(ZipEntry("$prefix/${file.relativeTo(root).path}"))
            file.inputStream().use { it.copyTo(stream) }
            stream.closeEntry()
        }
    }

    private companion object {
        const val KEY_ENABLED = "enabled"
    }
}
