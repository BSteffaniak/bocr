package io.bocr.android

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.bocr.android.data.BocrError
import io.bocr.android.data.BocrRepository
import io.bocr.android.data.Tessdata
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.bocr_mobile_ffi.BocrApi
import java.io.File

/** The real Rust core through UniFFI on the device (stub or wired: both must hold). */
@RunWith(AndroidJUnit4::class)
class FfiSmokeTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    private fun repository(): BocrRepository {
        val storage = File(context.cacheDir, "ffi-smoke-${System.nanoTime()}").apply { mkdirs() }
        val tessdata = Tessdata.install(context)
        return BocrRepository({
            BocrApi(storage.absolutePath, tessdata?.absolutePath, Tessdata.FAST_LANGUAGE, Tessdata.BEST_LANGUAGE)
        })
    }

    @Test
    fun libraryOpensAndListsBooks() = runBlocking {
        val books = repository().listBooks()
        assertTrue("listBooks failed: ${books.exceptionOrNull()}", books.isSuccess)
    }

    @Test
    fun unknownPagesFailAsBocrErrors() = runBlocking {
        val result = repository().pageDetail(bookId = 987_654, pageKey = 1)
        val error = result.exceptionOrNull()
        assertTrue("expected a failure, got $result", error is BocrError)
        assertTrue((error as BocrError).userMessage.isNotBlank())
    }

    @Test
    fun createBookEitherWorksOrFailsCleanly() = runBlocking {
        val repository = repository()
        val created = repository.createBook("Smoke test", null)
        created.fold(
            { book ->
                assertEquals("Smoke test", book.title)
                assertTrue(repository.deleteBook(book.id).isSuccess)
            },
            { error -> assertTrue("unexpected error type $error", error is BocrError) },
        )
    }

    @Test
    fun neuralAvailabilityIsAnswered() = runBlocking {
        // Must not throw whether or not the build has neural TTS.
        val available = repository().neuralTtsAvailable()
        if (!available) assertTrue(repository().voices().getOrDefault(emptyList()).isEmpty())
    }

    @Test
    fun tessdataIsInstalledFromAssets() {
        val dir = Tessdata.install(context)
        assertNotNull("the APK ships no traineddata", dir)
        for (name in listOf("eng_fast.traineddata")) {
            val file = File(dir, name)
            val assetLength = context.assets.openFd("tessdata/$name").use { it.length }
            assertEquals(name, assetLength, file.length())
        }
        // A second install copies nothing and keeps the files.
        val before = File(dir, "eng_fast.traineddata").lastModified()
        Tessdata.install(context)
        assertEquals(before, File(dir, "eng_fast.traineddata").lastModified())
        // The full-page model earlier versions shipped is removed, not kept around.
        assertFalse(File(dir, "eng.traineddata").exists())
    }
}
