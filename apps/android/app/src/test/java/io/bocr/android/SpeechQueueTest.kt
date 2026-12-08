package io.bocr.android

import io.bocr.android.tts.SpeechWindow
import io.bocr.android.tts.UtteranceId
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechQueueTest {
    @Test
    fun startEnqueuesAWindowAhead() {
        val window = SpeechWindow(total = 10, ahead = 3)
        assertEquals(0..2, window.start(0))
        assertEquals(3, window.nextToEnqueue)
    }

    @Test
    fun eachStartedSegmentTopsUpTheWindow() {
        val window = SpeechWindow(total = 10, ahead = 3)
        window.start(0)
        assertEquals(3..3, window.onStarted(0))
        assertEquals(4..4, window.onStarted(1))
        // A repeated callback enqueues nothing new.
        assertTrue(window.onStarted(1).isEmpty())
    }

    @Test
    fun windowStopsAtTheEnd() {
        val window = SpeechWindow(total = 5, ahead = 3)
        assertEquals(3..4, window.start(3))
        assertTrue(window.onStarted(3).isEmpty())
        assertTrue(window.onStarted(4).isEmpty())
        assertTrue(window.isLast(4))
        assertFalse(window.isLast(3))
    }

    @Test
    fun startPastTheEndEnqueuesNothing() {
        val window = SpeechWindow(total = 2)
        assertTrue(window.start(5).isEmpty())
        assertTrue(SpeechWindow(total = 0).start(0).isEmpty())
    }

    @Test
    fun restartingResetsTheWindow() {
        val window = SpeechWindow(total = 20, ahead = 2)
        window.start(0)
        window.onStarted(0)
        assertEquals(10..11, window.start(10))
    }

    @Test
    fun utteranceIdsRoundTripAndRejectForeignIds() {
        assertEquals(3 to 42, UtteranceId.parse(UtteranceId.of(3, 42)))
        assertNull(UtteranceId.parse(null))
        assertNull(UtteranceId.parse("42"))
        assertNull(UtteranceId.parse("a:b"))
    }
}
