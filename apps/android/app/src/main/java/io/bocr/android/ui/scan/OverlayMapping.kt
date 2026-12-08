package io.bocr.android.ui.scan

import kotlin.math.max
import kotlin.math.min

/**
 * Maps the core's normalized quads (0-1 in the *upright* analysis frame) onto the preview
 * view. The analysis and preview streams share an aspect ratio, so the upright analysis
 * frame stands for what the preview shows before the view crops it.
 */
object OverlayMapping {
    /** Size of a [width]x[height] sensor buffer once rotated upright by [rotationDegrees]. */
    fun uprightSize(width: Int, height: Int, rotationDegrees: Int): Pair<Int, Int> =
        if (((rotationDegrees % 360) + 360) % 360 % 180 == 90) height to width else width to height

    /** Frame-to-view placement: view = frame * scale + offset. */
    data class Transform(
        val frameWidth: Float,
        val frameHeight: Float,
        val scale: Float,
        val offsetX: Float,
        val offsetY: Float,
    ) {
        fun x(normalizedX: Float): Float = normalizedX * frameWidth * scale + offsetX
        fun y(normalizedY: Float): Float = normalizedY * frameHeight * scale + offsetY

        /** `[x0, y0, ..., x3, y3]` in view pixels, or null if [points] is not 8 numbers. */
        fun mapQuad(points: List<Float>): FloatArray? {
            if (points.size != 8) return null
            return FloatArray(8) { i -> if (i % 2 == 0) x(points[i]) else y(points[i]) }
        }
    }

    /** PreviewView's FILL_CENTER: scale to cover the view, crop the overflow evenly. */
    fun fillCenter(frameWidth: Int, frameHeight: Int, viewWidth: Float, viewHeight: Float): Transform =
        centered(frameWidth, frameHeight, viewWidth, viewHeight, cover = true)

    /** FIT_CENTER: scale to fit inside the view, letterboxed. */
    fun fitCenter(frameWidth: Int, frameHeight: Int, viewWidth: Float, viewHeight: Float): Transform =
        centered(frameWidth, frameHeight, viewWidth, viewHeight, cover = false)

    private fun centered(
        frameWidth: Int,
        frameHeight: Int,
        viewWidth: Float,
        viewHeight: Float,
        cover: Boolean,
    ): Transform {
        val fw = frameWidth.coerceAtLeast(1).toFloat()
        val fh = frameHeight.coerceAtLeast(1).toFloat()
        val scale = if (cover) max(viewWidth / fw, viewHeight / fh) else min(viewWidth / fw, viewHeight / fh)
        return Transform(
            frameWidth = fw,
            frameHeight = fh,
            scale = scale,
            offsetX = (viewWidth - fw * scale) / 2f,
            offsetY = (viewHeight - fh * scale) / 2f,
        )
    }

    /** Where to anchor a quad's badge: the middle of its top edge, kept inside the view. */
    fun badgeAnchor(quad: FloatArray, viewWidth: Float, viewHeight: Float): Pair<Float, Float> {
        val x = (quad[0] + quad[2]) / 2f
        val y = min(quad[1], quad[3])
        return x.coerceIn(0f, viewWidth) to y.coerceIn(0f, viewHeight)
    }
}
