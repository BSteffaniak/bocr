package io.bocr.android

import io.bocr.android.ui.reader.ReaderItem
import io.bocr.android.ui.reader.ReaderModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.bocr_mobile_ffi.AnchorFfi
import uniffi.bocr_mobile_ffi.BlockFfi
import uniffi.bocr_mobile_ffi.BookTextFfi
import uniffi.bocr_mobile_ffi.ChapterFfi
import uniffi.bocr_mobile_ffi.SentenceFfi

class ReaderModelTest {
    private fun s(page: Long, offset: Int, text: String) = SentenceFfi(AnchorFfi(page, offset.toUInt()), text, 95f)

    private val book = BookTextFfi(
        title = "Test",
        author = null,
        chapters = listOf(
            ChapterFfi(
                "Chapter One",
                listOf(
                    BlockFfi.Paragraph(listOf(s(1, 0, "First."), s(1, 7, "Second."))),
                    BlockFfi.Paragraph(listOf(s(1, 20, "Third."), s(2, 0, "Fourth."))),
                    BlockFfi.Gap("3", false),
                    BlockFfi.SceneBreak,
                ),
            ),
            ChapterFfi(null, listOf(BlockFfi.Paragraph(listOf(s(4, 0, "Fifth."))))),
        ),
    )

    @Test
    fun flattensChaptersBlocksAndSentences() {
        val model = ReaderModel.build(book, mapOf(2L to "2", 4L to "4"))
        assertEquals(6, model.items.size)
        assertTrue(model.items[0] is ReaderItem.ChapterTitle)
        assertEquals(listOf("First.", "Second.", "Third.", "Fourth.", "Fifth."), model.segments.map { it.text })
        assertEquals(listOf("Chapter One", "Chapter 2"), model.chapters.map { it.title })
        assertEquals(listOf(0, 5), model.chapters.map { it.itemIndex })
        assertEquals(listOf(1, 1, 2, 2, 5), model.sentenceItem.toList())
    }

    @Test
    fun marksParagraphsWhereANewPageStarts() {
        val model = ReaderModel.build(book, mapOf(2L to "2", 4L to "4"))
        val paragraphs = model.items.filterIsInstance<ReaderItem.Paragraph>()
        assertNull(paragraphs[0].pageMarker)
        assertEquals("p. 2", paragraphs[1].pageMarker)
        assertEquals("p. 4", paragraphs[2].pageMarker)
    }

    @Test
    fun resumesAtTheSentenceAtOrBeforeTheAnchor() {
        val model = ReaderModel.build(book, emptyMap())
        assertEquals(0, model.sentenceFor(null))
        assertEquals(1, model.sentenceFor(AnchorFfi(1, 10u)))
        assertEquals(2, model.sentenceFor(AnchorFfi(1, 20u)))
        assertEquals(3, model.sentenceFor(AnchorFfi(2, 0u)))
        // Unknown page: start of the book.
        assertEquals(0, model.sentenceFor(AnchorFfi(99, 0u)))
    }

    @Test
    fun firstSentenceAtOrAfterAnItem() {
        val model = ReaderModel.build(book, emptyMap())
        assertEquals(0, model.sentenceAtItem(0))
        assertEquals(2, model.sentenceAtItem(2))
        assertEquals(4, model.sentenceAtItem(3))
        assertNull(model.sentenceAtItem(6))
    }
}
