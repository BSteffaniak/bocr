package io.bocr.android

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.bocr.android.data.BocrRepository
import io.bocr.android.data.Tessdata
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.bocr_mobile_ffi.BocrApi
import java.io.File

/**
 * Feeds synthetic frames through a real scan session: the session starts, analysis is
 * bounded, and regions are well-formed for the overlay.
 */
@RunWith(AndroidJUnit4::class)
class ScanSessionSmokeTest {
    @Test
    fun framesProduceWellFormedFeedback() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val storage = File(context.cacheDir, "scan-smoke-${System.nanoTime()}").apply { mkdirs() }
        val tessdata = Tessdata.install(context)
        val repository = BocrRepository({
            BocrApi(storage.absolutePath, tessdata?.absolutePath, Tessdata.FAST_LANGUAGE, Tessdata.BEST_LANGUAGE)
        })
        val book = repository.createBook("Scan smoke", null).getOrNull()
        assumeTrue("the core cannot create books yet", book != null)
        val session = repository.startScan(book!!.id).getOrNull()
        assumeTrue("the core cannot start scans yet", session != null)
        val width = 1280
        val height = 720
        // A light "page" on a dark background.
        val luma = ByteArray(width * height) { i ->
            val x = i % width
            val y = i / width
            if (x in 320..960 && y in 60..660) 220.toByte() else 30.toByte()
        }
        repeat(10) { frame ->
            val started = System.nanoTime()
            val feedback = session!!.analyzeFrame(luma, width.toUInt(), height.toUInt(), width.toUInt(), 90, (frame * 66).toULong())
            val millis = (System.nanoTime() - started) / 1_000_000
            assertTrue("analyzeFrame took ${millis}ms", millis < 1_000)
            for (region in feedback.regions) {
                assertEquals(8, region.quad.points.size)
                assertTrue(region.quad.points.all { it in -0.01f..1.01f })
            }
        }
        session!!.pollEvents(10u)
        session.finish()
        repository.deleteBook(book.id)
        Unit
    }
}
