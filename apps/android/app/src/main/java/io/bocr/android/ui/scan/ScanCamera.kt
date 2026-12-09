package io.bocr.android.ui.scan

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.util.Log
import android.util.Size
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import uniffi.bocr_mobile_ffi.FrameFeedbackFfi
import java.util.concurrent.TimeUnit
import java.util.concurrent.ScheduledExecutorService
import androidx.camera.core.SurfaceOrientedMeteringPointFactory
import androidx.camera.core.MeteringPoint
import androidx.camera.core.FocusMeteringAction

/** Where camera frames and stills go (the scan view model). */
interface FrameSink {
    /** On the analyzer thread; bounded. Returns the core's feedback, null when there is no session. */
    fun analyze(luma: ByteArray, width: Int, height: Int, rowStride: Int, rotation: Int, timestampMs: Long): FrameFeedbackFfi?

    fun submitStillLuma(triggerId: ULong, luma: ByteArray, width: Int, height: Int, rowStride: Int, rotation: Int)

    fun submitStillJpeg(triggerId: ULong, jpeg: ByteArray, rotation: Int)

    fun stillFailed(triggerId: ULong, message: String)

    fun stillInFlightChanged(inFlight: Boolean)

    /** The camera has taken a photo (before it is read): tell the user at once. */
    fun stillTaken()
}

enum class StillFormat { Luma, Jpeg }

/**
 * CameraX for scanning: Preview, ImageAnalysis (~1280x720, keep-only-latest, Y plane to the
 * core) and a silent full-resolution ImageCapture triggered by the core. All three share
 * a 16:9 aspect ratio so quads found in analysis frames apply to the preview and stills.
 */
class ScanCamera(private val context: Context, private val sink: FrameSink) {
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor { Thread(it, "bocr-analysis") }
    private val stillExecutor: ScheduledExecutorService =
        Executors.newSingleThreadScheduledExecutor { Thread(it, "bocr-still") }
    private var provider: ProcessCameraProvider? = null
    private var camera: Camera? = null
    private var imageCapture: ImageCapture? = null
    private val stillInFlight = AtomicBoolean(false)

    /** Reused copy buffers (analyzer thread / still thread only). */
    private var analysisLuma = ByteArray(0)
    private var stillLuma = ByteArray(0)

    var stillFormat: StillFormat = StillFormat.Jpeg
        private set

    val hasTorch: Boolean get() = camera?.cameraInfo?.hasFlashUnit() == true

    fun bind(owner: LifecycleOwner, previewView: PreviewView, onReady: (StillFormat) -> Unit, onError: (String) -> Unit) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val cameraProvider = try {
                future.get()
            } catch (error: Exception) {
                onError("Camera unavailable: ${error.message}")
                return@addListener
            }
            provider = cameraProvider
            val bound = bindUseCases(cameraProvider, owner, previewView, StillFormat.Luma)
                ?: bindUseCases(cameraProvider, owner, previewView, StillFormat.Jpeg)
            if (bound == null) {
                onError("Couldn't start the camera")
            } else {
                stillFormat = bound
                Log.i(TAG, "camera.bound still_format=$bound")
                onReady(bound)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    @SuppressLint("RestrictedApi")
    private fun bindUseCases(
        cameraProvider: ProcessCameraProvider,
        owner: LifecycleOwner,
        previewView: PreviewView,
        format: StillFormat,
    ): StillFormat? {
        val ratio = AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY
        val preview = Preview.Builder()
            .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio).build())
            .build()
            .also { it.surfaceProvider = previewView.surfaceProvider }
        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setAspectRatioStrategy(ratio)
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(1280, 720),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                        ),
                    )
                    .build(),
            )
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
            .build()
            .also { it.setAnalyzer(analysisExecutor, ::analyze) }
        val captureBuilder = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setAspectRatioStrategy(ratio)
                    .setResolutionStrategy(ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY)
                    .build(),
            )
        if (format == StillFormat.Luma) {
            // Only the luma plane is OCR'd: skipping JPEG encode/decode saves time and quality.
            captureBuilder.setBufferFormat(ImageFormat.YUV_420_888)
        }
        val capture = captureBuilder.build()
        return try {
            cameraProvider.unbindAll()
            camera = cameraProvider.bindToLifecycle(
                owner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                analysis,
                capture,
            )
            imageCapture = capture
            format
        } catch (error: Exception) {
            Log.w(TAG, "camera.bind_failed still_format=$format", error)
            cameraProvider.unbindAll()
            null
        }
    }

    private fun analyze(image: ImageProxy) {
        try {
            val plane = image.planes[0]
            val rowStride = plane.rowStride
            val needed = rowStride * image.height
            if (analysisLuma.size != needed) analysisLuma = ByteArray(needed)
            val buffer = plane.buffer
            buffer.rewind()
            // The last row may be shorter than rowStride; the rest stays zero.
            buffer.get(analysisLuma, 0, minOf(buffer.remaining(), needed))
            val feedback = sink.analyze(
                luma = analysisLuma,
                width = image.width,
                height = image.height,
                rowStride = rowStride,
                rotation = image.imageInfo.rotationDegrees,
                timestampMs = image.imageInfo.timestamp / 1_000_000,
            )
            feedback?.captureRequest?.let { takeStill(it) }
        } catch (error: Exception) {
            Log.w(TAG, "camera.analyze_failed", error)
        } finally {
            image.close()
        }
    }

    /** A request that arrived while another still was in flight (the latest wins). */
    private val queued = java.util.concurrent.atomic.AtomicReference<ULong?>(null)

    /**
     * Takes a still for [triggerId]. One still is in flight at a time: a request arriving
     * meanwhile is queued (the latest replaces an older queued one) and taken right after.
     */
    fun takeStill(triggerId: ULong): Boolean {
        val capture = imageCapture ?: return false
        if (!stillInFlight.compareAndSet(false, true)) {
            queued.getAndSet(triggerId)?.let { dropped ->
                Log.i(TAG, "camera.still_superseded trigger=$dropped by=$triggerId")
            }
            return true
        }
        sink.stillInFlightChanged(true)
        focusThen { shoot(capture, triggerId) }
        return true
    }

    /** After a still finishes: frees the camera and takes a queued request, if any. */
    private fun stillFinished() {
        stillInFlight.set(false)
        val next = queued.getAndSet(null)
        if (next != null) {
            takeStill(next)
        } else {
            sink.stillInFlightChanged(false)
        }
    }

    /**
     * Runs one autofocus pass on the middle of the view, then [action] on the still thread:
     * when focus settles, fails (no autofocus) or after [FOCUS_TIMEOUT_MS], whichever is first.
     */
    private fun focusThen(action: () -> Unit) {
        val started = AtomicBoolean(false)
        val runOnce = Runnable { if (started.compareAndSet(false, true)) action() }
        val control = camera?.cameraControl
        if (control == null) {
            stillExecutor.execute(runOnce)
            return
        }
        val point = SurfaceOrientedMeteringPointFactory(1f, 1f).createPoint(0.5f, 0.5f)
        val focus = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF)
            .setAutoCancelDuration(2, TimeUnit.SECONDS)
            .build()
        try {
            control.startFocusAndMetering(focus).addListener(runOnce, stillExecutor)
        } catch (error: Exception) {
            Log.d(TAG, "camera.focus_unavailable", error)
        }
        stillExecutor.schedule(runOnce, FOCUS_TIMEOUT_MS, TimeUnit.MILLISECONDS)
    }

    /** Tap to focus: one autofocus pass at a preview point. */
    fun focusAt(point: MeteringPoint) {
        val control = camera?.cameraControl ?: return
        val focus = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
            .setAutoCancelDuration(3, TimeUnit.SECONDS)
            .build()
        runCatching { control.startFocusAndMetering(focus) }
    }

    private fun shoot(capture: ImageCapture, triggerId: ULong) {
        // CameraX plays no shutter sound for in-memory captures; we never add one.
        capture.takePicture(stillExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                sink.stillTaken()
                try {
                    submit(triggerId, image)
                } catch (error: Exception) {
                    sink.stillFailed(triggerId, error.message ?: "still could not be read")
                } finally {
                    image.close()
                    stillFinished()
                }
            }

            override fun onError(exception: ImageCaptureException) {
                sink.stillFailed(triggerId, exception.message ?: "capture failed")
                stillFinished()
            }
        })
    }

    private fun submit(triggerId: ULong, image: ImageProxy) {
        val rotation = image.imageInfo.rotationDegrees
        when (image.format) {
            ImageFormat.YUV_420_888 -> {
                val plane = image.planes[0]
                val needed = plane.rowStride * image.height
                if (stillLuma.size != needed) stillLuma = ByteArray(needed)
                val buffer = plane.buffer
                buffer.rewind()
                buffer.get(stillLuma, 0, minOf(buffer.remaining(), needed))
                sink.submitStillLuma(triggerId, stillLuma, image.width, image.height, plane.rowStride, rotation)
            }
            else -> {
                val buffer = image.planes[0].buffer
                buffer.rewind()
                val jpeg = ByteArray(buffer.remaining())
                buffer.get(jpeg)
                sink.submitStillJpeg(triggerId, jpeg, rotation)
            }
        }
    }

    fun setTorch(on: Boolean) {
        camera?.cameraControl?.enableTorch(on)
    }

    fun unbind() {
        provider?.unbindAll()
        camera = null
        imageCapture = null
    }

    fun shutdown() {
        unbind()
        analysisExecutor.shutdown()
        stillExecutor.shutdown()
    }

    companion object {
        private const val TAG = "BocrCamera"

        /** Longest wait for autofocus before a still is taken anyway. */
        private const val FOCUS_TIMEOUT_MS = 900L
    }
}
