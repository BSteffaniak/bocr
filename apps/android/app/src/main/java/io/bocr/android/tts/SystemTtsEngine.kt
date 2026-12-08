package io.bocr.android.tts

import android.content.Context
import android.media.AudioAttributes
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.launch
import java.util.Locale

/** android.speech.tts.TextToSpeech; utterance id = generation:segment index. */
class SystemTtsEngine(context: Context) : TtsEngine {
    override val kind = EngineKind.System
    private val _events = MutableSharedFlow<TtsEvent>(extraBufferCapacity = 64)
    override val events: SharedFlow<TtsEvent> = _events
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val ready = CompletableDeferred<Boolean>()
    private val tts: TextToSpeech = TextToSpeech(context.applicationContext) { status ->
        ready.complete(status == TextToSpeech.SUCCESS)
    }

    // Main thread only.
    private var generation = 0
    private var segments: List<String> = emptyList()
    private var window = SpeechWindow(0)
    private var rate = 1f
    private var voiceName: String? = null

    init {
        tts.setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
        )
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) = post(utteranceId) { index ->
                _events.tryEmit(TtsEvent.Started(index))
                enqueue(window.onStarted(index))
            }

            override fun onDone(utteranceId: String?) = post(utteranceId) { index ->
                if (window.isLast(index)) _events.tryEmit(TtsEvent.Finished)
            }

            override fun onRangeStart(utteranceId: String?, start: Int, end: Int, frame: Int) = post(utteranceId) { index ->
                _events.tryEmit(TtsEvent.Word(index, start, end))
            }

            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) = post(utteranceId) {
                _events.tryEmit(TtsEvent.Error("The speech engine failed"))
            }

            override fun onError(utteranceId: String?, errorCode: Int) = post(utteranceId) {
                _events.tryEmit(TtsEvent.Error("The speech engine failed ($errorCode)"))
            }
        })
    }

    /** Runs [block] on the main thread for callbacks of the current generation. */
    private fun post(utteranceId: String?, block: (Int) -> Unit) {
        val (gen, index) = UtteranceId.parse(utteranceId) ?: return
        scope.launch { if (gen == generation) block(index) }
    }

    override suspend fun voices(): List<TtsVoice> {
        if (!ready.await()) return emptyList()
        val language = Locale.getDefault().language
        return runCatching { tts.voices.orEmpty() }.getOrDefault(emptySet())
            .filter { !it.isNetworkConnectionRequired && "notInstalled" !in it.features.orEmpty() }
            .filter { it.locale.language == language || it.locale.language == "en" }
            .sortedWith(compareBy({ it.locale.toLanguageTag() }, { it.name }))
            .map { TtsVoice("system:${it.name}", it.name, EngineKind.System, it.locale.displayName) }
    }

    override fun setVoice(voiceId: String?) {
        voiceName = voiceId?.removePrefix("system:")
    }

    override fun setRate(rate: Float) {
        this.rate = rate
        tts.setSpeechRate(rate)
    }

    override fun speak(segments: List<String>, from: Int) {
        stop()
        this.segments = segments
        window = SpeechWindow(segments.size)
        val gen = generation
        scope.launch {
            if (!ready.await()) {
                _events.tryEmit(TtsEvent.Error("No text-to-speech engine is installed"))
                return@launch
            }
            if (gen != generation) return@launch
            val wanted = voiceName
            val voice = wanted?.let { name -> runCatching { tts.voices?.firstOrNull { it.name == name } }.getOrNull() }
            if (voice != null) tts.voice = voice
            tts.setSpeechRate(rate)
            if (from >= segments.size) {
                _events.tryEmit(TtsEvent.Finished)
                return@launch
            }
            enqueue(window.start(from))
        }
    }

    private fun enqueue(range: IntRange) {
        for (index in range) {
            val text = segments[index]
            val result = tts.speak(text, TextToSpeech.QUEUE_ADD, Bundle(), UtteranceId.of(generation, index))
            if (result != TextToSpeech.SUCCESS) Log.w(TAG, "tts.enqueue_failed index=$index")
        }
    }

    override fun stop() {
        generation++
        runCatching { tts.stop() }
    }

    override fun release() {
        stop()
        tts.shutdown()
    }

    companion object {
        private const val TAG = "BocrTts"
    }
}
