package io.bocr.android.tts

import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.SystemClock
import android.util.Log
import io.bocr.android.data.BocrRepository
import io.bocr.android.data.ReaderPrefs
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import uniffi.bocr_mobile_ffi.AnchorFfi

/** A TTS unit: one sentence with its position in the book. */
data class Segment(val anchor: AnchorFfi, val text: String)

data class ListenState(
    val bookId: Long? = null,
    val title: String = "",
    val author: String? = null,
    val segmentCount: Int = 0,
    /** Index of the sentence playing (or to resume from). */
    val current: Int = 0,
    /** Word being spoken in the current sentence, when the engine reports it. */
    val word: IntRange? = null,
    val playing: Boolean = false,
    val finished: Boolean = false,
    val rate: Float = 1f,
    val voiceId: String? = null,
    /** Elapsed-realtime when the sleep timer stops playback. */
    val sleepAt: Long? = null,
    val error: String? = null,
)

/**
 * One listening session for the whole app: the Reader shows its position, the media
 * session (lock screen, notification) drives it. Rust owns the text and positions;
 * this owns playback.
 */
class ListenController(
    private val context: Context,
    private val repository: BocrRepository,
    private val prefs: ReaderPrefs,
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val _state = MutableStateFlow(
        ListenState(rate = prefs.settings.value.speechRate, voiceId = prefs.settings.value.voice),
    )
    val state: StateFlow<ListenState> = _state.asStateFlow()
    private var segments: List<Segment> = emptyList()
    private var engine: TtsEngine? = null
    private var engineEvents: Job? = null
    private var sleepJob: Job? = null
    private var lastSaved = 0L
    private val audioManager = context.getSystemService(AudioManager::class.java)
    private val focusRequest = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
        )
        .setOnAudioFocusChangeListener { change ->
            if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
                scope.launch { pause() }
            }
        }
        .build()

    val currentSegment: Segment? get() = segments.getOrNull(_state.value.current)

    /** Loads a book's sentences; keeps playing if it is already the loaded book. */
    fun load(bookId: Long, title: String, author: String?, segments: List<Segment>, startAt: Int) {
        if (_state.value.bookId == bookId && this.segments == segments) return
        val wasThisBook = _state.value.bookId == bookId
        if (!wasThisBook) pause()
        this.segments = segments
        _state.update {
            it.copy(
                bookId = bookId,
                title = title,
                author = author,
                segmentCount = segments.size,
                current = if (wasThisBook) it.current.coerceAtMost((segments.size - 1).coerceAtLeast(0)) else startAt,
                word = null,
                finished = false,
                error = null,
            )
        }
        if (wasThisBook && _state.value.playing) engine?.speak(segments.map { it.text }, _state.value.current)
    }

    fun play(from: Int? = null) {
        if (segments.isEmpty()) return
        val start = (from ?: _state.value.current.takeUnless { _state.value.finished } ?: 0)
            .coerceIn(0, segments.size - 1)
        audioManager?.requestAudioFocus(focusRequest)
        scope.launch {
            val active = engineFor(_state.value.voiceId)
            active.setRate(_state.value.rate)
            active.setVoice(_state.value.voiceId)
            _state.update { it.copy(playing = true, finished = false, current = start, word = null, error = null) }
            active.speak(segments.map { it.text }, start)
            startService()
        }
    }

    fun pause() {
        engine?.stop()
        audioManager?.abandonAudioFocusRequest(focusRequest)
        if (_state.value.playing) {
            _state.update { it.copy(playing = false, word = null) }
            savePosition(force = true)
        }
    }

    fun toggle() = if (_state.value.playing) pause() else play()

    /** Skips [delta] sentences. */
    fun skip(delta: Int) {
        val target = (_state.value.current + delta).coerceIn(0, (segments.size - 1).coerceAtLeast(0))
        if (_state.value.playing) play(target) else _state.update { it.copy(current = target, word = null) }
    }

    /** Jumps to sentence [index] (tap in the reader). */
    fun seekTo(index: Int, startPlaying: Boolean) {
        if (startPlaying || _state.value.playing) play(index) else _state.update { it.copy(current = index, word = null) }
    }

    fun setRate(rate: Float) {
        val clamped = rate.coerceIn(0.5f, 2f)
        prefs.update { it.copy(speechRate = clamped) }
        _state.update { it.copy(rate = clamped) }
        engine?.setRate(clamped)
        if (_state.value.playing) play(_state.value.current)
    }

    fun setVoice(voiceId: String?) {
        prefs.update { it.copy(voice = voiceId) }
        _state.update { it.copy(voiceId = voiceId) }
        if (_state.value.playing) play(_state.value.current)
    }

    /** Stops playback after [minutes]; null cancels the timer. */
    fun setSleepTimer(minutes: Int?) {
        sleepJob?.cancel()
        if (minutes == null) {
            _state.update { it.copy(sleepAt = null) }
            return
        }
        val at = SystemClock.elapsedRealtime() + minutes * 60_000L
        _state.update { it.copy(sleepAt = at) }
        sleepJob = scope.launch {
            delay(minutes * 60_000L)
            pause()
            _state.update { it.copy(sleepAt = null) }
        }
    }

    /** System voices plus installed neural voices (when this build has neural TTS). */
    suspend fun voices(): List<TtsVoice> {
        val system = (engine as? SystemTtsEngine ?: systemEngine()).voices()
        val neural = if (repository.neuralTtsAvailable()) neuralEngine().voices() else emptyList()
        return system + neural
    }

    private var system: SystemTtsEngine? = null
    private var neural: NeuralTtsEngine? = null

    private fun systemEngine(): SystemTtsEngine = system ?: SystemTtsEngine(context).also { system = it }

    private fun neuralEngine(): NeuralTtsEngine = neural ?: NeuralTtsEngine(repository).also { neural = it }

    private fun engineFor(voiceId: String?): TtsEngine {
        val wanted = if (voiceId?.startsWith("neural:") == true) neuralEngine() else systemEngine()
        if (engine !== wanted) {
            engine?.stop()
            engine = wanted
            engineEvents?.cancel()
            engineEvents = scope.launch { wanted.events.collect(::onEvent) }
        }
        return wanted
    }

    private fun onEvent(event: TtsEvent) {
        when (event) {
            is TtsEvent.Started -> {
                _state.update { it.copy(current = event.index, word = null) }
                savePosition(force = false)
            }
            is TtsEvent.Word -> if (event.index == _state.value.current) {
                _state.update { it.copy(word = event.start until event.end) }
            }
            TtsEvent.Finished -> {
                _state.update { it.copy(playing = false, finished = true, word = null) }
                audioManager?.abandonAudioFocusRequest(focusRequest)
                savePosition(force = true)
            }
            is TtsEvent.Error -> {
                Log.w(TAG, "listen.error ${event.message}")
                _state.update { it.copy(playing = false, error = event.message, word = null) }
            }
        }
    }

    /** Saves the shared reading/listening position (throttled while playing). */
    private fun savePosition(force: Boolean) {
        val bookId = _state.value.bookId ?: return
        val segment = segments.getOrNull(_state.value.current) ?: return
        val now = SystemClock.elapsedRealtime()
        if (!force && now - lastSaved < SAVE_INTERVAL_MS) return
        lastSaved = now
        scope.launch { repository.setReadingPosition(bookId, segment.anchor) }
    }

    private fun startService() {
        try {
            context.startService(Intent(context, PlaybackService::class.java))
        } catch (error: Exception) {
            Log.w(TAG, "listen.service_start_failed", error)
        }
    }

    companion object {
        private const val TAG = "BocrListen"
        private const val SAVE_INTERVAL_MS = 4_000L
    }
}
