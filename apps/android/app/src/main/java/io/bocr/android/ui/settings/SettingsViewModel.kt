package io.bocr.android.ui.settings

import android.app.Application
import android.content.ContentResolver
import android.content.Intent
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.bocr.android.BocrApplication
import io.bocr.android.data.userMessage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.bocr_mobile_ffi.VoiceFfi
import java.io.File

data class SettingsState(
    val neuralAvailable: Boolean = false,
    val voices: List<VoiceFfi> = emptyList(),
    val importing: Boolean = false,
    val tessdata: String = "…",
    val diagnosticsEnabled: Boolean = false,
    /** Recorded scan sessions and their size, e.g. "3 sessions, 42 MB". */
    val diagnosticsSummary: String = "",
    val diagnosticsBusy: Boolean = false,
)

class SettingsViewModel(app: Application) : AndroidViewModel(app) {
    private val repository = (app as BocrApplication).repository
    private val diagnostics = (app as BocrApplication).diagnostics
    val feedback = (app as BocrApplication).feedback
    private val _shares = Channel<Intent>(Channel.BUFFERED)

    /** Share-sheet intents to launch (diagnostics zips). */
    val shares = _shares.receiveAsFlow()
    private val _state = MutableStateFlow(SettingsState())
    val state: StateFlow<SettingsState> = _state.asStateFlow()
    private val _messages = Channel<String>(Channel.BUFFERED)
    val messages = _messages.receiveAsFlow()

    init {
        refresh()
    }

    fun refresh() {
        viewModelScope.launch {
            val available = repository.neuralTtsAvailable()
            val voices = repository.voices().getOrDefault(emptyList())
            val tessdata = withContext(Dispatchers.IO) {
                val dir = File(getApplication<Application>().filesDir, "tessdata")
                val files = dir.listFiles { f -> f.name.endsWith(".traineddata") }.orEmpty()
                if (files.isEmpty()) "not installed" else files.sortedBy { it.name }.joinToString { "${it.nameWithoutExtension} (${it.length() / 1_000_000} MB)" }
            }
            _state.update { it.copy(neuralAvailable = available, voices = voices, tessdata = tessdata) }
            refreshDiagnostics()
        }
    }

    private suspend fun refreshDiagnostics() {
        val (sessions, bytes) = withContext(Dispatchers.IO) { diagnostics.summary() }
        val summary = if (sessions == 0) "Nothing recorded" else "$sessions sessions, ${bytes / 1_000_000} MB"
        _state.update { it.copy(diagnosticsEnabled = diagnostics.enabled, diagnosticsSummary = summary) }
    }

    fun setDiagnostics(enabled: Boolean) {
        diagnostics.enabled = enabled
        viewModelScope.launch {
            repository.setDiagnosticsDir(diagnostics.activeDir())
            refreshDiagnostics()
        }
    }

    fun sendFeedbackNow() {
        feedback.kick()
    }

    fun sendNote(text: String) {
        viewModelScope.launch {
            feedback.note(text, screen = "settings")
            refreshDiagnostics()
            if (!feedback.configured) message("Saved. Share diagnostics to send it.")
        }
    }

    fun shareDiagnostics() {
        _state.update { it.copy(diagnosticsBusy = true) }
        viewModelScope.launch {
            val zip = withContext(Dispatchers.IO) { runCatching { diagnostics.zip() } }
            _state.update { it.copy(diagnosticsBusy = false) }
            zip.fold(
                { _shares.send(diagnostics.shareIntent(it)) },
                { message("Couldn't pack diagnostics: ${it.message}") },
            )
        }
    }

    fun clearDiagnostics() {
        viewModelScope.launch {
            withContext(Dispatchers.IO) { diagnostics.clear() }
            refreshDiagnostics()
            message("Scan diagnostics deleted")
        }
    }

    fun message(text: String) {
        viewModelScope.launch { _messages.send(text) }
    }

    /** Copies an archive picked through SAF to the cache, then imports it. */
    fun importArchive(uri: Uri) = import {
        val resolver = getApplication<Application>().contentResolver
        val name = displayName(resolver, uri) ?: "voice.zip"
        val target = File(importDir(), safeName(name))
        resolver.openInputStream(uri)?.use { input -> target.outputStream().use { input.copyTo(it) } }
            ?: error("could not read $name")
        target
    }

    /** Copies a directory picked through SAF (recursively) to the cache, then imports it. */
    fun importFolder(treeUri: Uri) = import {
        val resolver = getApplication<Application>().contentResolver
        val rootId = DocumentsContract.getTreeDocumentId(treeUri)
        val rootName = displayName(resolver, DocumentsContract.buildDocumentUriUsingTree(treeUri, rootId)) ?: "voice"
        val target = File(importDir(), safeName(rootName)).apply { mkdirs() }
        copyTree(resolver, treeUri, rootId, target)
        target
    }

    fun remove(voiceId: Long) {
        viewModelScope.launch {
            repository.removeVoice(voiceId).onFailure { _messages.send("Couldn't remove the voice. ${it.userMessage}") }
            refresh()
        }
    }

    private fun import(copy: suspend () -> File) {
        viewModelScope.launch {
            _state.update { it.copy(importing = true) }
            val copied = withContext(Dispatchers.IO) { runCatching { copy() } }
            copied.fold(
                { file ->
                    repository.importVoice(file.absolutePath).fold(
                        { _messages.send("Imported ${it.name}") },
                        { _messages.send("Couldn't import the voice. ${it.userMessage}") },
                    )
                    withContext(Dispatchers.IO) { file.deleteRecursively() }
                },
                { _messages.send("Couldn't read the voice files. ${it.message}") },
            )
            _state.update { it.copy(importing = false) }
            refresh()
        }
    }

    private fun importDir(): File =
        File(getApplication<Application>().cacheDir, "voice-import").apply {
            deleteRecursively()
            mkdirs()
        }

    private fun copyTree(resolver: ContentResolver, treeUri: Uri, documentId: String, into: File) {
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, documentId)
        val columns = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
        )
        resolver.query(children, columns, null, null, null)?.use { cursor ->
            while (cursor.moveToNext()) {
                val id = cursor.getString(0)
                val name = safeName(cursor.getString(1) ?: id)
                val mime = cursor.getString(2)
                if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                    copyTree(resolver, treeUri, id, File(into, name).apply { mkdirs() })
                } else {
                    val uri = DocumentsContract.buildDocumentUriUsingTree(treeUri, id)
                    resolver.openInputStream(uri)?.use { input -> File(into, name).outputStream().use { input.copyTo(it) } }
                }
            }
        }
    }

    private fun displayName(resolver: ContentResolver, uri: Uri): String? =
        runCatching {
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) cursor.getString(0) else null
            }
        }.getOrNull()

    /** A file name without path separators (names come from other apps). */
    private fun safeName(name: String): String =
        name.replace('/', '_').replace('\\', '_').trim().ifEmpty { "file" }.let { if (it == "." || it == "..") "_" else it }
}
