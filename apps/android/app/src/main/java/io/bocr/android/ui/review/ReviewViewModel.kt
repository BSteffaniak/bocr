package io.bocr.android.ui.review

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
import uniffi.bocr_mobile_ffi.BookOverviewFfi
import uniffi.bocr_mobile_ffi.OverrideFfi

data class ReviewState(
    val loading: Boolean = true,
    val overview: BookOverviewFfi? = null,
    val error: String? = null,
    val overrides: List<OverrideFfi>? = null,
)

class ReviewViewModel(app: Application, private val bookId: Long) : AndroidViewModel(app) {
    private val repository = (app as BocrApplication).repository
    private val _state = MutableStateFlow(ReviewState())
    val state: StateFlow<ReviewState> = _state.asStateFlow()
    private val _messages = Channel<String>(Channel.BUFFERED)
    val messages = _messages.receiveAsFlow()

    init {
        viewModelScope.launch { repository.revision.collect { refresh() } }
    }

    fun refresh() {
        viewModelScope.launch {
            repository.bookOverview(bookId).fold(
                { overview -> _state.update { it.copy(loading = false, overview = overview, error = null) } },
                { error -> _state.update { it.copy(loading = false, error = error.userMessage) } },
            )
            if (_state.value.overrides != null) loadOverrides()
        }
    }

    fun move(pageKey: Long, afterKey: Long?) = act("Couldn't move the page") {
        repository.movePage(bookId, pageKey, afterKey)
    }

    fun markBlank(label: String) = act("Couldn't mark p. $label") {
        repository.acknowledgeMissing(bookId, label)
    }

    fun loadOverrides() {
        viewModelScope.launch {
            repository.overrides(bookId).fold(
                { list -> _state.update { it.copy(overrides = list) } },
                { error ->
                    _state.update { it.copy(overrides = emptyList()) }
                    _messages.send("Couldn't load corrections. ${error.userMessage}")
                },
            )
        }
    }

    fun closeOverrides() = _state.update { it.copy(overrides = null) }

    fun undo(overrideId: Long) = act("Couldn't undo") { repository.removeOverride(bookId, overrideId) }

    private fun act(failure: String, block: suspend () -> Result<Unit>) {
        viewModelScope.launch {
            block().onFailure { _messages.send("$failure. ${it.userMessage}") }
        }
    }
}
