package io.bocr.android

import io.bocr.android.data.ExportKind
import io.bocr.android.data.Exporter
import io.bocr.android.data.PageImages
import org.junit.Assert.assertEquals
import org.junit.Test

class ExporterTest {
    @Test
    fun fileNamesAreSafe() {
        assertEquals("Walden.epub", Exporter.fileName("Walden", ExportKind.Epub))
        assertEquals("A B C.txt", Exporter.fileName("A/B:C", ExportKind.Text))
        assertEquals("book.pdf", Exporter.fileName("  ", ExportKind.Pdf))
    }

    @Test
    fun sampleSizeKeepsAtLeastTheRequestedWidth() {
        assertEquals(1, PageImages.sampleSizeFor(400, 600, 400))
        assertEquals(4, PageImages.sampleSizeFor(3000, 4000, 600))
        assertEquals(8, PageImages.sampleSizeFor(4000, 6000, 300))
        assertEquals(1, PageImages.sampleSizeFor(0, 0, 100))
    }
}

class ScanBackpressureTest {
    @Test
    fun slowDownIsRecognizedAsBusy() {
        assertEquals(true, io.bocr.android.ui.scan.ScanViewModel.isBusy("pipeline busy, slow down"))
        assertEquals(false, io.bocr.android.ui.scan.ScanViewModel.isBusy("could not decode jpeg"))
    }
}
