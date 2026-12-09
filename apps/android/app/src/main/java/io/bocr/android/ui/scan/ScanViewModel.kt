package io.bocr.android.ui.scan

import android.app.Application
import android.os.VibrationEffect
import android.os.Vibrator
import android.util.Log
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.bocr.android.BocrApplication
import io.bocr.android.data.userMessage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.bocr_mobile_ffi.CoverageFfi
import uniffi.bocr_mobile_ffi.FrameFeedbackFfi
import uniffi.bocr_mobile_ffi.RegionFeedbackFfi
import uniffi.bocr_mobile_ffi.ScanEventFfi
import uniffi.bocr_mobile_ffi.ScanSessionInterface
import java.util.concurrent.atomic.AtomicLong

/** What the overlay draws for the latest analysis frame. */
data class OverlayState(
    /** Upright analysis frame size (px). */
    val frameWidth: Int = 0,
    val frameHeight: Int = 0,
    val regions: List<RegionFeedbackFfi> = emptyList(),
    val isSpread: Boolean = false,
    val steady: Boolean = false,
    /** Automatic capture paused while earlier photos are read. */
    val backlogged: Boolean = false,
)

enum class ChipTone { Good, Info, Warning, Error }

data class ScanChip(val id: Long, val text: String, val tone: ChipTone)

data class ScanState(
    val starting: Boolean = true,
    val error: String? = null,
    val pendingOcr: Int = 0,
    val stillInFlight: Boolean = false,
    val stillFormat: StillFormat? = null,
    val coverage: CoverageFfi? = null,
    /** Targeted rescan: labels to look for, and which one is current. */
    val targets: List<String> = emptyList(),
    val targetIndex: Int = 0,
    val banner: String? = null,
    val chips: List<ScanChip> = emptyList(),
    val torch: Boolean = false,
    val captured: Int = 0,
    /** Counts photos taken; each change flashes the preview. */
    val shots: Int = 0,
) {
    val currentTarget: String? get() = targets.getOrNull(targetIndex)
}

class ScanViewModel(
    app: Application,
    private val bookId: Long,
    targets: List<String>,
) : AndroidViewModel(app), FrameSink {
    private val app = app as BocrApplication
    private val repository = this.app.repository
    private val _state = MutableStateFlow(ScanState(targets = targets))
    val state: StateFlow<ScanState> = _state.asStateFlow()
    private val _overlay = MutableStateFlow(OverlayState())
    val overlay: StateFlow<OverlayState> = _overlay.asStateFlow()

    /** Trigger ids the UI must take a still for ("Grab now"). */
    private val _stillRequests = Channel<ULong>(Channel.CONFLATED)
    val stillRequests = _stillRequests.receiveAsFlow()

    @Volatile
    private var session: ScanSessionInterface? = null

    @Volatile
    private var finished = false
    private val screenActive = MutableStateFlow(false)
    private val chipIds = AtomicLong()
    private val vibrator: Vibrator? = ContextCompat.getSystemService(app, Vibrator::class.java)

    init {
        viewModelScope.launch {
            repository.startScan(bookId).fold(
                { started ->
                    session = started
                    _state.update { it.copy(starting = false) }
                    val coverage = withContext(Dispatchers.IO) { runCatching { started.coverage() }.getOrNull() }
                    _state.update { it.copy(coverage = coverage) }
                    state.value.currentTarget?.let { applyTarget(it) }
                    runEventLoop(started)
                },
                { error -> _state.update { it.copy(starting = false, error = error.userMessage) } },
            )
        }
    }

    /** The screen is visible (events are polled only then). */
    fun setActive(active: Boolean) {
        screenActive.value = active
    }

    private suspend fun runEventLoop(session: ScanSessionInterface) {
        screenActive.collectLatest { active ->
            if (!active) return@collectLatest
            while (currentCoroutineContext().isActive && !finished) {
                val events = withContext(Dispatchers.IO) {
                    try {
                        session.pollEvents(POLL_TIMEOUT_MS)
                    } catch (error: Exception) {
                        Log.w(TAG, "scan.poll_failed", error)
                        delay(POLL_TIMEOUT_MS.toLong())
                        emptyList()
                    }
                }
                events.forEach(::handle)
            }
        }
    }

    private fun handle(event: ScanEventFfi) {
        when (event) {
            is ScanEventFfi.QuickRead -> event.label?.let { chip("p. $it", ChipTone.Info) }
            is ScanEventFfi.PageAccepted -> {
                val page = event.label?.let { "p. $it" } ?: "Page"
                if (event.complete) {
                    haptic(VibrationEffect.EFFECT_TICK)
                    // Lines every photo saw clearly but none could read: done, but worth a look.
                    val note = when (event.unclearLines) {
                        0u -> ""
                        1u -> " — 1 line may be wrong"
                        else -> " — ${event.unclearLines} lines may be wrong"
                    }
                    when {
                        event.duplicate && event.improved -> chip("$page improved ✓$note", ChipTone.Good)
                        event.duplicate -> chip("$page ✓ (already had it)$note", ChipTone.Good)
                        else -> chip("$page ✓$note", ChipTone.Good)
                    }
                } else if (event.unclearLines > 0u && (event.completenessPercent?.toInt() ?: 100) >= 90) {
                    // All there, but some lines didn't read: another, steadier shot fixes them.
                    val lines = if (event.unclearLines == 1u) "1 line" else "${event.unclearLines} lines"
                    chip("$page: $lines unclear — hold steady for another shot", ChipTone.Warning)
                } else {
                    val share = event.completenessPercent?.let { "about $it% captured" } ?: "partly captured"
                    chip("$page: $share — show the rest", ChipTone.Warning)
                }
                _state.update { it.copy(captured = it.captured + 1) }
                repository.invalidate()
            }
            is ScanEventFfi.PageNeedsAttention -> {
                haptic(VibrationEffect.EFFECT_DOUBLE_CLICK)
                val page = event.label?.let { "p. $it" } ?: "A page"
                val reasons = event.reasons.joinToString(", ").ifBlank { "low quality" }
                chip("$page needs a rescan: $reasons", ChipTone.Warning)
                repository.invalidate()
            }
            is ScanEventFfi.CaptureFailed -> chip("Capture failed: ${event.message}", ChipTone.Error)
            is ScanEventFfi.CoverageChanged -> _state.update { it.copy(coverage = event.coverage) }
            is ScanEventFfi.TargetFound -> onTargetFound(event.label)
            // A blurred or dark photo was dropped; the same view is taken again at once.
            is ScanEventFfi.StillRetaken -> chip("Retaking — hold still", ChipTone.Info)
        }
    }

    private fun onTargetFound(label: String) {
        haptic(VibrationEffect.EFFECT_HEAVY_CLICK)
        val current = state.value
        val next = current.targetIndex + 1
        if (current.targets.isNotEmpty() && next < current.targets.size) {
            _state.update { it.copy(targetIndex = next) }
            banner("Found p. $label — now looking for p. ${current.targets[next]}")
            viewModelScope.launch { applyTarget(current.targets[next]) }
        } else {
            _state.update { it.copy(targetIndex = current.targets.size) }
            banner(if (current.targets.size > 1) "Found p. $label — all done" else "Found p. $label")
            viewModelScope.launch { applyTarget(null) }
        }
    }

    /** Moves on to the next target without finding the current one. */
    fun skipTarget() {
        val current = state.value
        val next = current.targetIndex + 1
        _state.update { it.copy(targetIndex = next.coerceAtMost(current.targets.size)) }
        viewModelScope.launch { applyTarget(current.targets.getOrNull(next)) }
    }

    fun clearTargets() {
        _state.update { it.copy(targets = emptyList(), targetIndex = 0) }
        viewModelScope.launch { applyTarget(null) }
    }

    private suspend fun applyTarget(label: String?) {
        val active = session ?: return
        withContext(Dispatchers.IO) {
            try {
                active.setTarget(label)
            } catch (error: Exception) {
                chip("Couldn't look for p. $label: ${error.userMessage}", ChipTone.Error)
            }
        }
    }

    /**
     * "Grab now": flags the core, whose next `analyzeFrame` result carries the
     * `captureRequest` the analyzer takes the still for. (A non-zero id from an older core
     * is taken directly.)
     */
    fun grabNow() {
        val active = session ?: return
        viewModelScope.launch {
            val trigger = withContext(Dispatchers.IO) { runCatching { active.requestCapture() } }
            trigger.fold(
                { id ->
                    if (id != 0uL) _stillRequests.trySend(id)
                    chip("Capturing…", ChipTone.Info)
                },
                { chip("Couldn't capture: ${it.userMessage}", ChipTone.Error) },
            )
        }
    }

    fun setTorch(on: Boolean) = _state.update { it.copy(torch = on) }

    fun setStillFormat(format: StillFormat) = _state.update { it.copy(stillFormat = format) }

    fun cameraError(message: String) = _state.update { it.copy(error = message) }

    /** Ends the session (pending OCR completes in the background). */
    fun finish() {
        if (finished) return
        finished = true
        val active = session ?: return
        viewModelScope.launch(NonCancellable + Dispatchers.IO) {
            runCatching { active.finish() }
            repository.invalidate()
        }
        // Sends the session's diagnostics once its OCR is done.
        app.feedback.kick(watchMs = FEEDBACK_WATCH_MS)
    }

    override fun onCleared() {
        val active = session
        session = null
        if (active != null) {
            val wasFinished = finished
            finished = true
            // viewModelScope is gone; the app process outlives the screen.
            Thread {
                if (!wasFinished) runCatching { active.finish() }
                app.feedback.kick(watchMs = FEEDBACK_WATCH_MS)
                runCatching { (active as? AutoCloseable)?.close() }
                repository.invalidate()
            }.start()
        }
    }

    // --- FrameSink (camera threads) ---

    override fun analyze(
        luma: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int,
        rotation: Int,
        timestampMs: Long,
    ): FrameFeedbackFfi? {
        val active = session ?: return null
        if (finished) return null
        val feedback = try {
            active.analyzeFrame(luma, width.toUInt(), height.toUInt(), rowStride.toUInt(), rotation, timestampMs.toULong())
        } catch (error: Exception) {
            // Destroyed between the check and the call, or a core failure: skip this frame.
            return null
        }
        val (uprightWidth, uprightHeight) = OverlayMapping.uprightSize(width, height, rotation)
        _overlay.value = OverlayState(uprightWidth, uprightHeight, feedback.regions, feedback.isSpread, feedback.steady, feedback.backlogged)
        val pending = feedback.pendingOcr.toInt()
        if (pending != state.value.pendingOcr) _state.update { it.copy(pendingOcr = pending) }
        return feedback
    }

    override fun submitStillLuma(triggerId: ULong, luma: ByteArray, width: Int, height: Int, rowStride: Int, rotation: Int) {
        val active = session ?: return
        try {
            active.submitStill(triggerId, luma, width.toUInt(), height.toUInt(), rowStride.toUInt(), rotation)
        } catch (error: Exception) {
            submitFailed(triggerId, error)
        }
    }

    override fun submitStillJpeg(triggerId: ULong, jpeg: ByteArray, rotation: Int) {
        val active = session ?: return
        try {
            active.submitStillJpeg(triggerId, jpeg, rotation)
        } catch (error: Exception) {
            submitFailed(triggerId, error)
        }
    }

    /** Backpressure ("slow down": the OCR pipeline is busy) is a hint, not an error. */
    private fun submitFailed(triggerId: ULong, error: Exception) {
        val bocrError = io.bocr.android.data.BocrError.from(error)
        if (isBusy(bocrError.detail)) {
            chip("Still processing — slow down", ChipTone.Warning)
        } else {
            stillFailed(triggerId, bocrError.userMessage)
        }
    }

    override fun stillFailed(triggerId: ULong, message: String) {
        Log.w(TAG, "scan.still_failed trigger=$triggerId message=$message")
        chip("Capture failed: $message", ChipTone.Error)
    }

    override fun stillTaken() {
        haptic(VibrationEffect.EFFECT_CLICK)
        _state.update { it.copy(shots = it.shots + 1) }
        chip("Got it ✓", ChipTone.Good)
    }

    override fun stillInFlightChanged(inFlight: Boolean) {
        _state.update { it.copy(stillInFlight = inFlight) }
    }

    // --- feedback ---

    private fun chip(text: String, tone: ChipTone) {
        val chip = ScanChip(chipIds.incrementAndGet(), text, tone)
        _state.update { it.copy(chips = (it.chips + chip).takeLast(MAX_CHIPS)) }
        viewModelScope.launch {
            delay(if (tone == ChipTone.Info) 1500 else 3000)
            _state.update { state -> state.copy(chips = state.chips.filterNot { it.id == chip.id }) }
        }
    }

    private fun banner(text: String) {
        _state.update { it.copy(banner = text) }
        viewModelScope.launch {
            delay(3500)
            _state.update { if (it.banner == text) it.copy(banner = null) else it }
        }
    }

    private fun haptic(effect: Int) {
        val target = vibrator ?: return
        if (!target.hasVibrator()) return
        runCatching { target.vibrate(VibrationEffect.createPredefined(effect)) }
    }

    companion object {
        /** Whether a submit failure is the core's backpressure signal. */
        fun isBusy(detail: String): Boolean = detail.contains("slow down", ignoreCase = true)

        private const val TAG = "BocrScan"
        private const val FEEDBACK_WATCH_MS = 30 * 60_000L
        private const val POLL_TIMEOUT_MS = 250u
        private const val MAX_CHIPS = 4
    }
}
