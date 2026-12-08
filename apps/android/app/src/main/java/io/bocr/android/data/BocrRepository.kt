package io.bocr.android.data

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import uniffi.bocr_mobile_ffi.AnchorFfi
import uniffi.bocr_mobile_ffi.BocrApiInterface
import uniffi.bocr_mobile_ffi.BookFfi
import uniffi.bocr_mobile_ffi.BookOverviewFfi
import uniffi.bocr_mobile_ffi.BookSummaryFfi
import uniffi.bocr_mobile_ffi.BookTextFfi
import uniffi.bocr_mobile_ffi.ExportFormatFfi
import uniffi.bocr_mobile_ffi.NeuralVoiceInterface
import uniffi.bocr_mobile_ffi.OverrideFfi
import uniffi.bocr_mobile_ffi.PageDetailFfi
import uniffi.bocr_mobile_ffi.ScanSessionInterface
import uniffi.bocr_mobile_ffi.VoiceFfi

/**
 * The app's only door to the Rust core. Every call is blocking in Rust, so each runs on
 * [io] and comes back as a [Result] whose failure is a [BocrError]: screens never see a
 * raw FFI exception.
 *
 * [apiFactory] opens the library lazily, on the first call (it is slow: database open and
 * migrations); a failure there fails every call with the same error.
 */
class BocrRepository(
    apiFactory: () -> BocrApiInterface,
    private val io: CoroutineDispatcher = Dispatchers.IO,
) {
    private val api: Result<BocrApiInterface> by lazy {
        try {
            Result.success(apiFactory())
        } catch (error: Throwable) {
            Result.failure(BocrError.from(error))
        }
    }

    private val _revision = MutableStateFlow(0L)

    /** Bumped after every change to books or pages, so open screens reload. */
    val revision: StateFlow<Long> = _revision.asStateFlow()

    /** Runs [block] against the core on [io], mapping every failure to a [BocrError]. */
    suspend fun <T> call(block: (BocrApiInterface) -> T): Result<T> = withContext(io) {
        val core = api.getOrElse { return@withContext Result.failure(it) }
        try {
            Result.success(block(core))
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            Result.failure(BocrError.from(error))
        }
    }

    /** Like [call], and bumps [revision] when it succeeds. */
    private suspend fun <T> mutate(block: (BocrApiInterface) -> T): Result<T> =
        call(block).onSuccess { _revision.update { it + 1 } }

    /** Marks data as changed (e.g. a scan session stored pages). */
    fun invalidate() = _revision.update { it + 1 }

    suspend fun listBooks(): Result<List<BookSummaryFfi>> = call { it.listBooks() }

    suspend fun createBook(title: String, author: String?): Result<BookFfi> =
        mutate { it.createBook(title.trim(), author?.trim()?.ifEmpty { null }) }

    suspend fun updateBook(bookId: Long, title: String, author: String?): Result<BookFfi> =
        mutate { it.updateBook(bookId, title.trim(), author?.trim()?.ifEmpty { null }) }

    suspend fun deleteBook(bookId: Long): Result<Unit> = mutate { it.deleteBook(bookId) }

    /** Turns scan diagnostics on (recording into [dir]) or off for sessions started next. */
    suspend fun setDiagnosticsDir(dir: String?): Result<Unit> = call { it.setDiagnosticsDir(dir) }

    suspend fun startScan(bookId: Long): Result<ScanSessionInterface> = call { it.startScan(bookId) }

    suspend fun bookOverview(bookId: Long): Result<BookOverviewFfi> = call { it.bookOverview(bookId) }

    suspend fun pageDetail(bookId: Long, pageKey: Long): Result<PageDetailFfi> =
        call { it.pageDetail(bookId, pageKey) }

    suspend fun movePage(bookId: Long, pageKey: Long, afterPageKey: Long?): Result<Unit> =
        mutate { it.movePage(bookId, pageKey, afterPageKey) }

    suspend fun setPageLabel(bookId: Long, pageKey: Long, label: String): Result<Unit> =
        mutate { it.setPageLabel(bookId, pageKey, label.trim()) }

    suspend fun excludePage(bookId: Long, pageKey: Long): Result<Unit> =
        mutate { it.excludePage(bookId, pageKey) }

    suspend fun detachShot(bookId: Long, observationId: Long): Result<Unit> =
        mutate { it.detachShot(bookId, observationId) }

    suspend fun mergePages(bookId: Long, pageKey: Long, otherPageKey: Long): Result<Unit> =
        mutate { it.mergePages(bookId, pageKey, otherPageKey) }

    suspend fun preferShot(bookId: Long, observationId: Long): Result<Unit> =
        mutate { it.preferShot(bookId, observationId) }

    suspend fun acknowledgeMissing(bookId: Long, label: String): Result<Unit> =
        mutate { it.acknowledgeMissing(bookId, label) }

    suspend fun overrides(bookId: Long): Result<List<OverrideFfi>> = call { it.overrides(bookId) }

    suspend fun removeOverride(bookId: Long, overrideId: Long): Result<Unit> =
        mutate { it.removeOverride(bookId, overrideId) }

    suspend fun editPageText(bookId: Long, pageKey: Long, text: String): Result<Unit> =
        mutate { it.editPageText(bookId, pageKey, text) }

    suspend fun bookText(bookId: Long): Result<BookTextFfi> = call { it.bookText(bookId) }

    suspend fun readingPosition(bookId: Long): Result<AnchorFfi?> = call { it.readingPosition(bookId) }

    suspend fun setReadingPosition(bookId: Long, anchor: AnchorFfi): Result<Unit> =
        call { it.setReadingPosition(bookId, anchor) }

    suspend fun exportBook(bookId: Long, format: ExportFormatFfi, outPath: String): Result<Unit> =
        call { it.exportBook(bookId, format, outPath) }

    suspend fun neuralTtsAvailable(): Boolean = call { it.neuralTtsAvailable() }.getOrDefault(false)

    suspend fun voices(): Result<List<VoiceFfi>> = call { it.voices() }

    suspend fun importVoice(path: String): Result<VoiceFfi> = call { it.importVoice(path) }

    suspend fun removeVoice(voiceId: Long): Result<Unit> = call { it.removeVoice(voiceId) }

    suspend fun loadVoice(voiceId: Long): Result<NeuralVoiceInterface> = call { it.loadVoice(voiceId) }
}
