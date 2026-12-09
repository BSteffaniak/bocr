package io.bocr.android.ui.page

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.bocr.android.BocrApplication
import io.bocr.android.data.userMessage
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import uniffi.bocr_mobile_ffi.PageDetailFfi
import uniffi.bocr_mobile_ffi.PageSlotFfi
import uniffi.bocr_mobile_ffi.SlotFfi

data class PageDetailState(
    val loading: Boolean = true,
    val detail: PageDetailFfi? = null,
    val error: String? = null,
    /** Other pages of the book (for "Merge with…"). */
    val otherPages: List<PageSlotFfi> = emptyList(),
)

sealed interface PageEvent {
    data class Message(val text: String) : PageEvent
    data object Gone : PageEvent
}

class PageDetailViewModel(app: Application, private val bookId: Long, private var pageKey: Long) : AndroidViewModel(app) {
    private val repository = (app as BocrApplication).repository
    private val _state = MutableStateFlow(PageDetailState())
    val state: StateFlow<PageDetailState> = _state.asStateFlow()
    private val _events = Channel<PageEvent>(Channel.BUFFERED)
    val events = _events.receiveAsFlow()

    init {
        viewModelScope.launch { repository.revision.collect { refresh() } }
    }

    /** Sends a problem report about this page (its text and shots go with it). */
    fun reportProblem(text: String) {
        val detail = _state.value.detail ?: return
        val app = getApplication<BocrApplication>()
        viewModelScope.launch {
            app.feedback.note(
                text = text + detail.qualityNotes.joinToString(prefix = "\n\nQuality notes: ").takeIf { detail.qualityNotes.isNotEmpty() }.orEmpty(),
                screen = "page",
                bookId = bookId,
                pageKey = pageKey,
                label = detail.page.label,
                pageText = detail.text,
                images = detail.shots.mapNotNull { it.imagePath },
            )
            _events.send(
                PageEvent.Message(if (app.feedback.configured) "Report sent to the dev machine" else "Report saved; share it from Settings"),
            )
        }
    }

    fun refresh() {
        viewModelScope.launch {
            repository.pageDetail(bookId, pageKey).fold(
                { detail -> _state.update { it.copy(loading = false, detail = detail, error = null) } },
                { error -> _state.update { it.copy(loading = false, error = error.userMessage) } },
            )
            repository.bookOverview(bookId).onSuccess { overview ->
                val others = overview.slots.mapNotNull { (it as? SlotFfi.Page)?.page }
                    .filter { it.key != _state.value.detail?.page?.key && it.key != pageKey }
                _state.update { it.copy(otherPages = others) }
            }
        }
    }

    fun saveText(text: String) = act("Text saved", "Couldn't save the text") {
        repository.editPageText(bookId, pageKey, text)
    }

    fun setLabel(label: String) = act("Page number set", "Couldn't set the page number") {
        repository.setPageLabel(bookId, pageKey, label)
    }

    fun preferShot(observationId: Long) = act("Using this shot", "Couldn't switch shots") {
        repository.preferShot(bookId, observationId)
    }

    fun detachShot(observationId: Long) = act("Shot split off into its own page", "Couldn't split the shot") {
        repository.detachShot(bookId, observationId)
    }

    fun merge(otherKey: Long) = act("Pages merged", "Couldn't merge") {
        repository.mergePages(bookId, pageKey, otherKey)
    }

    fun exclude() {
        viewModelScope.launch {
            repository.excludePage(bookId, pageKey).fold(
                { _events.send(PageEvent.Gone) },
                { _events.send(PageEvent.Message("Couldn't exclude the page. ${it.userMessage}")) },
            )
        }
    }

    private fun act(success: String, failure: String, block: suspend () -> Result<Unit>) {
        viewModelScope.launch {
            block().fold(
                { _events.send(PageEvent.Message(success)) },
                { _events.send(PageEvent.Message("$failure. ${it.userMessage}")) },
            )
        }
    }
}
