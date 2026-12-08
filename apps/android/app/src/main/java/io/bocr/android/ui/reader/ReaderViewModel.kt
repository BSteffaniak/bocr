package io.bocr.android.ui.reader

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.bocr.android.BocrApplication
import io.bocr.android.data.userMessage
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import uniffi.bocr_mobile_ffi.SlotFfi

data class ReaderState(
    val loading: Boolean = true,
    val title: String = "",
    val author: String? = null,
    val model: ReaderModel? = null,
    val error: String? = null,
    /** Sentence to open at (saved position), once loaded. */
    val startSentence: Int = 0,
)

class ReaderViewModel(app: Application, val bookId: Long) : AndroidViewModel(app) {
    private val bocr = app as BocrApplication
    private val repository = bocr.repository
    val listen = bocr.listen
    val prefs = bocr.readerPrefs
    private val _state = MutableStateFlow(ReaderState())
    val state: StateFlow<ReaderState> = _state.asStateFlow()

    init {
        load()
    }

    fun load() {
        viewModelScope.launch {
            _state.update { it.copy(loading = true) }
            val text = repository.bookText(bookId)
            val labels = repository.bookOverview(bookId).getOrNull()?.slots.orEmpty()
                .mapNotNull { (it as? SlotFfi.Page)?.page }
                .mapNotNull { page -> page.label?.let { page.key to it } }
                .toMap()
            text.fold(
                { book ->
                    val model = ReaderModel.build(book, labels)
                    val position = repository.readingPosition(bookId).getOrNull()
                    val listenState = listen.state.value
                    val start = if (listenState.bookId == bookId) listenState.current else model.sentenceFor(position)
                    _state.update {
                        it.copy(
                            loading = false,
                            title = book.title,
                            author = book.author,
                            model = model,
                            error = null,
                            startSentence = start,
                        )
                    }
                },
                { error -> _state.update { it.copy(loading = false, error = error.userMessage) } },
            )
        }
    }

    /** Saves the position of the first visible item (scrolling, not listening). */
    fun saveScrollPosition(itemIndex: Int) {
        val model = _state.value.model ?: return
        if (listen.state.value.playing && listen.state.value.bookId == bookId) return
        val sentence = model.sentenceAtItem(itemIndex) ?: return
        val anchor = model.segments.getOrNull(sentence)?.anchor ?: return
        viewModelScope.launch { repository.setReadingPosition(bookId, anchor) }
        if (listen.state.value.bookId == bookId) listen.seekTo(sentence, startPlaying = false)
    }

    /** Starts listening at [sentence] (or the saved/visible position). */
    fun play(sentence: Int?) {
        val state = _state.value
        val model = state.model ?: return
        if (model.segments.isEmpty()) return
        listen.load(bookId, state.title, state.author, model.segments, sentence ?: state.startSentence)
        listen.play(sentence)
    }
}
