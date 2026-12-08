package io.bocr.android.ui.scan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.bocr_mobile_ffi.CaptureHintFfi
import uniffi.bocr_mobile_ffi.PageSideFfi
import uniffi.bocr_mobile_ffi.QuadFfi
import uniffi.bocr_mobile_ffi.RegionFeedbackFfi
import uniffi.bocr_mobile_ffi.RegionStateFfi

class ScanGuidanceTest {
    private fun region(
        state: RegionStateFfi,
        label: String? = null,
        hint: CaptureHintFfi? = null,
        tip: CaptureHintFfi? = null,
        side: PageSideFfi = PageSideFfi.SINGLE,
    ) = RegionFeedbackFfi(side, QuadFfi(List(8) { 0f }), state, hint, tip, label)

    private fun overlay(vararg regions: RegionFeedbackFfi) = OverlayState(1280, 720, regions.toList())

    @Test
    fun noPageInViewHasNoGuidance() {
        assertNull(guidance(overlay()))
    }

    @Test
    fun completePagesSayMoveOn() {
        val line = guidance(
            overlay(
                region(RegionStateFfi.ACCEPTED, "56", side = PageSideFfi.LEFT),
                region(RegionStateFfi.ACCEPTED, "57", side = PageSideFfi.RIGHT),
            ),
        )!!
        assertEquals("✓ p. 56 & p. 57 done — turn the page", line.text)
        assertEquals(ChipTone.Good, line.tone)
    }

    @Test
    fun partialPageAsksForTheRestWithTheTip() {
        val line = guidance(overlay(region(RegionStateFfi.PARTIAL, "57", tip = CaptureHintFfi.MOVE_BACK)))!!
        assertTrue(line.text, line.text.startsWith("Got part of p. 57 — show the rest"))
    }

    @Test
    fun processingSaysThePhotoIsTaken() {
        val line = guidance(overlay(region(RegionStateFfi.PROCESSING)))!!
        assertTrue(line.text, line.text.startsWith("Got the photo"))
    }

    @Test
    fun blockingProblemIsShown() {
        val line = guidance(overlay(region(RegionStateFfi.REJECTED, hint = CaptureHintFfi.TOO_DARK)))!!
        assertEquals(hintText(CaptureHintFfi.TOO_DARK), line.text)
        assertEquals(ChipTone.Warning, line.tone)
    }
}
