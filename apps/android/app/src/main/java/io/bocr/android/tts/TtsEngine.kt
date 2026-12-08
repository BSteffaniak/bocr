package io.bocr.android.tts

import kotlinx.coroutines.flow.SharedFlow

/** A voice offered in the picker. [id] is what [io.bocr.android.data.ReaderSettings.voice] stores. */
data class TtsVoice(val id: String, val name: String, val engine: EngineKind, val detail: String = "")

enum class EngineKind { System, Neural }

sealed interface TtsEvent {
    /** Segment [index] started playing. */
    data class Started(val index: Int) : TtsEvent

    /** The word at [start, end) of segment [index] is being spoken (system engine only). */
    data class Word(val index: Int, val start: Int, val end: Int) : TtsEvent

    /** The last segment finished. */
    data object Finished : TtsEvent

    data class Error(val message: String) : TtsEvent
}

/**
 * Speaks a list of sentences from an index. The controller owns *what* (segments,
 * position); engines own *how* (audio).
 */
interface TtsEngine {
    val kind: EngineKind
    val events: SharedFlow<TtsEvent>

    suspend fun voices(): List<TtsVoice>

    /** Selects a voice by [TtsVoice.id]; null is the engine default. */
    fun setVoice(voiceId: String?)

    /** 0.5-2.0; applies from the next segment. */
    fun setRate(rate: Float)

    /** Stops anything playing, then speaks [segments] starting at [from]. */
    fun speak(segments: List<String>, from: Int)

    fun stop()

    fun release()
}

/**
 * Which segments to hand an engine with a queue (system TTS): a few ahead of the one
 * playing, so stopping is cheap and a long book is never queued at once.
 */
class SpeechWindow(private val total: Int, private val ahead: Int = 3) {
    /** Next index not yet enqueued. */
    var nextToEnqueue: Int = 0
        private set

    /** Starts at [from]; returns the indices to enqueue now. */
    fun start(from: Int): IntRange {
        val first = from.coerceIn(0, total)
        nextToEnqueue = first
        return take(first + ahead)
    }

    /** Segment [index] started; returns the indices to enqueue to stay [ahead] ahead. */
    fun onStarted(index: Int): IntRange = take(index + 1 + ahead)

    fun isLast(index: Int): Boolean = index == total - 1

    private fun take(untilExclusive: Int): IntRange {
        val end = minOf(untilExclusive, total)
        if (end <= nextToEnqueue) return IntRange.EMPTY
        val range = nextToEnqueue until end
        nextToEnqueue = end
        return range
    }
}

/** Utterance ids carry a generation so callbacks from a stopped queue are ignored. */
object UtteranceId {
    fun of(generation: Int, index: Int) = "$generation:$index"

    /** (generation, index), or null if [id] is not ours. */
    fun parse(id: String?): Pair<Int, Int>? {
        val parts = id?.split(':') ?: return null
        if (parts.size != 2) return null
        val generation = parts[0].toIntOrNull() ?: return null
        val index = parts[1].toIntOrNull() ?: return null
        return generation to index
    }
}
