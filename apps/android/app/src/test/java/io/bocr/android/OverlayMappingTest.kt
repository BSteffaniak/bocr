package io.bocr.android

import io.bocr.android.ui.scan.OverlayMapping
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class OverlayMappingTest {
    private val eps = 0.01f

    @Test
    fun uprightSizeSwapsForPortraitRotations() {
        assertEquals(720 to 1280, OverlayMapping.uprightSize(1280, 720, 90))
        assertEquals(720 to 1280, OverlayMapping.uprightSize(1280, 720, 270))
        assertEquals(1280 to 720, OverlayMapping.uprightSize(1280, 720, 0))
        assertEquals(1280 to 720, OverlayMapping.uprightSize(1280, 720, 180))
        assertEquals(720 to 1280, OverlayMapping.uprightSize(1280, 720, -90))
    }

    @Test
    fun fillCenterCropsTheWiderSide() {
        // 720x1280 upright frame (9:16) in a 1080x2000 view (taller than 9:16):
        // scale by height (2000/1280 = 1.5625), width 1125 overflows by 45 → -22.5 each side.
        val t = OverlayMapping.fillCenter(720, 1280, 1080f, 2000f)
        assertEquals(1.5625f, t.scale, 1e-4f)
        assertEquals(-22.5f, t.offsetX, eps)
        assertEquals(0f, t.offsetY, eps)
        assertEquals(-22.5f, t.x(0f), eps)
        assertEquals(1102.5f, t.x(1f), eps)
        assertEquals(1000f, t.y(0.5f), eps)
        assertEquals(540f, t.x(0.5f), eps)
    }

    @Test
    fun fillCenterCropsTopAndBottomInWideViews() {
        val t = OverlayMapping.fillCenter(720, 1280, 1080f, 1600f)
        // Scale by width: 1.5; height 1920 overflows by 320 → -160.
        assertEquals(1.5f, t.scale, 1e-4f)
        assertEquals(0f, t.offsetX, eps)
        assertEquals(-160f, t.offsetY, eps)
    }

    @Test
    fun fitCenterLetterboxes() {
        val t = OverlayMapping.fitCenter(720, 1280, 1080f, 1600f)
        assertEquals(1.25f, t.scale, 1e-4f)
        assertEquals(90f, t.offsetX, eps)
        assertEquals(0f, t.offsetY, eps)
    }

    @Test
    fun mapsQuadsAndRejectsMalformedOnes() {
        val t = OverlayMapping.fillCenter(100, 200, 100f, 200f)
        val quad = t.mapQuad(listOf(0.1f, 0.1f, 0.9f, 0.1f, 0.9f, 0.9f, 0.1f, 0.9f))!!
        assertArrayEquals(floatArrayOf(10f, 20f, 90f, 20f, 90f, 180f, 10f, 180f), quad, eps)
        assertNull(t.mapQuad(listOf(0f, 0f, 1f)))
    }

    @Test
    fun badgeAnchorStaysInsideTheView() {
        val quad = floatArrayOf(-50f, -10f, 30f, 20f, 30f, 100f, -50f, 100f)
        assertEquals(0f to 0f, OverlayMapping.badgeAnchor(quad, 200f, 200f))
        val inside = floatArrayOf(20f, 40f, 80f, 30f, 80f, 100f, 20f, 100f)
        assertEquals(50f to 30f, OverlayMapping.badgeAnchor(inside, 200f, 200f))
    }
}
