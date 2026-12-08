package io.bocr.android.ui.library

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
import uniffi.bocr_mobile_ffi.BookSummaryFfi

data class LibraryState(
    val loading: Boolean = true,
    val books: List<BookSummaryFfi> = emptyList(),
    val error: String? = null,
)

sealed interface LibraryEvent {
    data class Message(val text: String) : LibraryEvent
    data class OpenScan(val bookId: Long) : LibraryEvent
}

class LibraryViewModel(app: Application) : AndroidViewModel(app) {
    private val repository = (app as BocrApplication).repository
    private val _state = MutableStateFlow(LibraryState())
    val state: StateFlow<LibraryState> = _state.asStateFlow()
    private val _events = Channel<LibraryEvent>(Channel.BUFFERED)
    val events = _events.receiveAsFlow()

    init {
        viewModelScope.launch { repository.revision.collect { refresh() } }
    }

    fun refresh() {
        viewModelScope.launch {
            repository.listBooks().fold(
                { books -> _state.update { it.copy(loading = false, books = books, error = null) } },
                { error -> _state.update { it.copy(loading = false, error = error.userMessage) } },
            )
        }
    }

    fun create(title: String, author: String?) {
        viewModelScope.launch {
            repository.createBook(title, author).fold(
                { _events.send(LibraryEvent.OpenScan(it.id)) },
                { _events.send(LibraryEvent.Message("Couldn't create the book. ${it.userMessage}")) },
            )
        }
    }

    fun rename(bookId: Long, title: String, author: String?) {
        viewModelScope.launch {
            repository.updateBook(bookId, title, author).onFailure {
                _events.send(LibraryEvent.Message("Couldn't rename. ${it.userMessage}"))
            }
        }
    }

    fun delete(bookId: Long) {
        viewModelScope.launch {
            repository.deleteBook(bookId).fold(
                { _events.send(LibraryEvent.Message("Book deleted")) },
                { _events.send(LibraryEvent.Message("Couldn't delete. ${it.userMessage}")) },
            )
        }
    }

    fun message(text: String) {
        viewModelScope.launch { _events.send(LibraryEvent.Message(text)) }
    }
}
