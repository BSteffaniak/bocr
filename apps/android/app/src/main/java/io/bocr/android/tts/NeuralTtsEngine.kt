package io.bocr.android.tts

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import io.bocr.android.data.BocrRepository
import io.bocr.android.data.userMessage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import uniffi.bocr_mobile_ffi.NeuralVoiceInterface

/**
 * On-device neural voices (Rust `NeuralVoice`): synthesizes one or two sentences ahead on
 * a background thread and plays PCM16 mono through an AudioTrack.
 */
class NeuralTtsEngine(private val repository: BocrRepository) : TtsEngine {
    override val kind = EngineKind.Neural
    private val _events = MutableSharedFlow<TtsEvent>(extraBufferCapacity = 64)
    override val events: SharedFlow<TtsEvent> = _events
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val loadLock = Mutex()
    private var job: Job? = null

    @Volatile
    private var rate = 1f
    private var voiceId: Long? = null
    private var speaker: UInt = 0u
    private var loaded: Pair<Long, NeuralVoiceInterface>? = null

    override suspend fun voices(): List<TtsVoice> {
        if (!repository.neuralTtsAvailable()) return emptyList()
        return repository.voices().getOrDefault(emptyList()).flatMap { voice ->
            if (voice.speakers <= 1u) {
                listOf(TtsVoice("neural:${voice.id}", voice.name, EngineKind.Neural, voice.kind))
            } else {
                (0u until minOf(voice.speakers, 16u)).map { s ->
                    TtsVoice("neural:${voice.id}:$s", "${voice.name} #$s", EngineKind.Neural, voice.kind)
                }
            }
        }
    }

    override fun setVoice(voiceId: String?) {
        val parts = voiceId?.removePrefix("neural:")?.split(':')
        this.voiceId = parts?.getOrNull(0)?.toLongOrNull()
        speaker = parts?.getOrNull(1)?.toUIntOrNull() ?: 0u
    }

    override fun setRate(rate: Float) {
        this.rate = rate.coerceIn(0.5f, 2f)
    }

    private suspend fun voice(): NeuralVoiceInterface? = loadLock.withLock {
        val id = voiceId ?: repository.voices().getOrNull()?.firstOrNull()?.id ?: run {
            _events.tryEmit(TtsEvent.Error("No neural voice is installed"))
            return null
        }
        loaded?.let { (loadedId, voice) -> if (loadedId == id) return voice }
        loaded?.second?.let { (it as? AutoCloseable)?.close() }
        loaded = null
        repository.loadVoice(id).fold(
            { voice ->
                loaded = id to voice
                voice
            },
            { error ->
                _events.tryEmit(TtsEvent.Error(error.userMessage))
                null
            },
        )
    }

    override fun speak(segments: List<String>, from: Int) {
        val previous = job
        job = scope.launch {
            previous?.cancelAndJoin()
            val voice = voice() ?: return@launch
            val sampleRate = runCatching { voice.sampleRate().toInt() }.getOrDefault(22_050)
            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(sampleRate)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build(),
                )
                .setBufferSizeInBytes(
                    AudioTrack.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT) * 2,
                )
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
            // Capacity 1 plus the one being synthesized: at most two sentences ahead.
            val ready = Channel<Pair<Int, ShortArray>>(capacity = 1)
            val producer = launch(Dispatchers.IO) {
                for (index in from until segments.size) {
                    val pcm = try {
                        voice.synthesize(segments[index], rate, speaker).toShortArray()
                    } catch (error: Exception) {
                        _events.tryEmit(TtsEvent.Error(error.userMessage))
                        break
                    }
                    ready.send(index to pcm)
                }
                ready.close()
            }
            var written = 0L
            try {
                track.play()
                for ((index, pcm) in ready) {
                    _events.tryEmit(TtsEvent.Started(index))
                    withContext(Dispatchers.IO) {
                        var offset = 0
                        while (offset < pcm.size && isActive) {
                            val n = track.write(pcm, offset, pcm.size - offset)
                            if (n <= 0) break
                            offset += n
                        }
                    }
                    written += pcm.size
                }
                // Let the buffered tail play out.
                while (isActive && (track.playbackHeadPosition.toLong() and 0xffffffffL) < written) delay(50)
                if (isActive && from < segments.size) _events.tryEmit(TtsEvent.Finished)
            } finally {
                producer.cancel()
                runCatching {
                    track.pause()
                    track.flush()
                    track.release()
                }
            }
        }
    }

    override fun stop() {
        job?.cancel()
        job = null
    }

    override fun release() {
        stop()
        scope.launch {
            loadLock.withLock {
                loaded?.second?.let { (it as? AutoCloseable)?.close() }
                loaded = null
            }
        }
    }
}
