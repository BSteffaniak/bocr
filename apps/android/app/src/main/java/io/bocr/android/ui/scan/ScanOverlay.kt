package io.bocr.android.ui.scan

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.sp
import io.bocr.android.ui.theme.StatusColors
import uniffi.bocr_mobile_ffi.CaptureHintFfi
import uniffi.bocr_mobile_ffi.RegionStateFfi

/** The user-facing text for a capture hint. */
fun hintText(hint: CaptureHintFfi): String = when (hint) {
    CaptureHintFfi.HOLD_STILL -> "Hold still"
    CaptureHintFfi.REDUCE_GLARE -> "Glare — tilt the phone"
    CaptureHintFfi.MOVE_BACK -> "Page cut off — move back"
    CaptureHintFfi.MOVE_CLOSER -> "Move closer"
    CaptureHintFfi.OCCLUDED -> "Something is covering the text"
    CaptureHintFfi.TOO_DARK -> "Too dark"
}

fun regionColor(state: RegionStateFfi): Color = when (state) {
    RegionStateFfi.SETTLING -> StatusColors.Neutral
    RegionStateFfi.READY, RegionStateFfi.PROCESSING -> StatusColors.Amber
    RegionStateFfi.ACCEPTED -> StatusColors.Good
    RegionStateFfi.PARTIAL -> StatusColors.Info
    RegionStateFfi.REJECTED -> StatusColors.Bad
}

/**
 * One line telling the user what to do now, from the latest frame; null when no page is
 * in view (the screen shows its own prompt then).
 */
fun guidance(overlay: OverlayState): ScanChip? {
    val regions = overlay.regions
    if (regions.isEmpty()) return null
    val labels = regions.mapNotNull { it.label }.joinToString(" & ") { "p. $it" }
    val tip = regions.firstNotNullOfOrNull { it.tip }
    fun line(text: String, tone: ChipTone) = ScanChip(0, text, tone)
    return when {
        overlay.backlogged && regions.none { it.state == RegionStateFfi.ACCEPTED || it.state == RegionStateFfi.PARTIAL } ->
            line("Reading the last photos — hold on a moment", ChipTone.Info)
        regions.any { it.state == RegionStateFfi.PROCESSING } ->
            line("Got the photo — reading it. You can turn the page.", ChipTone.Good)
        regions.all { it.state == RegionStateFfi.ACCEPTED } ->
            line("✓ ${labels.ifEmpty { "Page" }} done — turn the page", ChipTone.Good)
        regions.any { it.state == RegionStateFfi.PARTIAL } -> {
            val page = labels.ifEmpty { "this page" }
            val where = regions.firstNotNullOfOrNull { it.whereMissing }
            line(
                when {
                    // The unread part is known: point at it (usually where the hand was).
                    where != null -> "Got most of $page — move your hand off the $where and hold still"
                    tip != null -> "Got part of $page — show the rest: ${hintText(tip).lowercase()}"
                    else -> "Got part of $page — show the rest (move your hand, or another angle)"
                },
                ChipTone.Info,
            )
        }
        regions.any { it.state == RegionStateFfi.REJECTED } ->
            line(regions.firstNotNullOfOrNull { it.hint }?.let(::hintText) ?: "Hold still", ChipTone.Warning)
        regions.any { it.state == RegionStateFfi.READY } -> line("Hold still…", ChipTone.Info)
        else -> line(tip?.let { "Tip: ${hintText(it).lowercase()}" } ?: "Hold steady over the page", ChipTone.Info)
    }
}

/** The badge text drawn on a region, if any. */
fun regionBadge(state: RegionStateFfi, label: String?, hint: CaptureHintFfi?): String? = when (state) {
    RegionStateFfi.ACCEPTED -> label?.let { "p. $it ✓" } ?: "✓"
    RegionStateFfi.PARTIAL -> label?.let { "p. $it · more?" } ?: "more?"
    RegionStateFfi.REJECTED -> hint?.let(::hintText)
    RegionStateFfi.PROCESSING -> label?.let { "p. $it…" }
    else -> null
}

/** Page outlines over the camera preview (which uses FILL_CENTER). */
@Composable
fun ScanOverlay(overlay: OverlayState, modifier: Modifier = Modifier, badgeTopInset: Float = 0f, badgeBottomInset: Float = 0f) {
    val measurer = rememberTextMeasurer()
    val pulse by rememberInfiniteTransition(label = "pulse").animateFloat(
        initialValue = 0.35f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(550), RepeatMode.Reverse),
        label = "pulse-alpha",
    )
    Canvas(modifier) {
        if (overlay.frameWidth <= 0 || overlay.frameHeight <= 0) return@Canvas
        val transform = OverlayMapping.fillCenter(overlay.frameWidth, overlay.frameHeight, size.width, size.height)
        for (region in overlay.regions) {
            val quad = transform.mapQuad(region.quad.points) ?: continue
            val color = regionColor(region.state)
            val alpha = if (region.state == RegionStateFfi.PROCESSING) pulse else 1f
            val path = Path().apply {
                moveTo(quad[0], quad[1])
                lineTo(quad[2], quad[3])
                lineTo(quad[4], quad[5])
                lineTo(quad[6], quad[7])
                close()
            }
            if (region.state == RegionStateFfi.ACCEPTED || region.state == RegionStateFfi.PARTIAL) {
                drawPath(path, color.copy(alpha = 0.18f))
            }
            // Parts of the page no shot has read yet (often under a hand): shaded, so the
            // user sees where to move it.
            for (missing in region.missing) {
                val area = transform.mapQuad(missing.points) ?: continue
                val shade = Path().apply {
                    moveTo(area[0], area[1])
                    lineTo(area[2], area[3])
                    lineTo(area[4], area[5])
                    lineTo(area[6], area[7])
                    close()
                }
                drawPath(shade, StatusColors.Amber.copy(alpha = 0.35f))
                drawPath(
                    shade,
                    StatusColors.Amber,
                    style = Stroke(
                        width = 2 * density,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(8 * density, 6 * density)),
                    ),
                )
            }
            drawPath(
                path,
                color.copy(alpha = alpha),
                style = Stroke(
                    width = 4 * density,
                    join = StrokeJoin.Round,
                    pathEffect = if (region.state == RegionStateFfi.SETTLING) {
                        PathEffect.dashPathEffect(floatArrayOf(14 * density, 10 * density))
                    } else {
                        null
                    },
                ),
            )
            regionBadge(region.state, region.label, region.hint)?.let { text ->
                val (x, top) = OverlayMapping.badgeAnchor(quad, size.width, size.height)
                // Hints sit in the middle of the page; labels under its top edge. Both stay
                // clear of the controls drawn over the preview.
                val y = if (region.state == RegionStateFfi.REJECTED) {
                    (quad[1] + quad[3] + quad[5] + quad[7]) / 4f
                } else {
                    top
                }
                badge(measurer, text, color, x, y.coerceIn(badgeTopInset, (size.height - badgeBottomInset).coerceAtLeast(badgeTopInset)))
            }
        }
    }
}

private fun DrawScope.badge(measurer: TextMeasurer, text: String, color: Color, centerX: Float, topY: Float) {
    val layout = measurer.measure(
        text,
        TextStyle(color = Color.White, fontSize = 15.sp, fontWeight = FontWeight.SemiBold),
    )
    val padX = 10 * density
    val padY = 5 * density
    val width = layout.size.width + padX * 2
    val height = layout.size.height + padY * 2
    val left = (centerX - width / 2).coerceIn(0f, (size.width - width).coerceAtLeast(0f))
    val top = (topY + 8 * density).coerceIn(0f, (size.height - height).coerceAtLeast(0f))
    drawRoundRect(color, Offset(left, top), Size(width, height), CornerRadius(height / 2))
    drawText(layout, topLeft = Offset(left + padX, top + padY))
}
