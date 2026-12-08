package io.bocr.android.ui.reader

import io.bocr.android.tts.Segment
import uniffi.bocr_mobile_ffi.AnchorFfi
import uniffi.bocr_mobile_ffi.BlockFfi
import uniffi.bocr_mobile_ffi.BookTextFfi
import uniffi.bocr_mobile_ffi.SentenceFfi

sealed interface ReaderItem {
    val key: String

    data class ChapterTitle(val chapter: Int, val title: String) : ReaderItem {
        override val key get() = "c$chapter"
    }

    /** Sentences [firstSentence] until firstSentence + sentences.size (global indices). */
    data class Paragraph(
        val id: Int,
        val firstSentence: Int,
        val sentences: List<SentenceFfi>,
        /** "p. 57" when a new printed page starts in this paragraph. */
        val pageMarker: String?,
    ) : ReaderItem {
        override val key get() = "p$id"
    }

    data class Gap(val id: Int, val label: String, val acknowledged: Boolean) : ReaderItem {
        override val key get() = "g$id"
    }

    data class SceneBreak(val id: Int) : ReaderItem {
        override val key get() = "s$id"
    }
}

data class ChapterEntry(val title: String, val itemIndex: Int)

/** The book flattened for a LazyColumn, plus the sentence list TTS speaks. */
data class ReaderModel(
    val items: List<ReaderItem>,
    val segments: List<Segment>,
    val chapters: List<ChapterEntry>,
    /** For each sentence, the index of the item showing it. */
    val sentenceItem: IntArray,
) {
    val isEmpty: Boolean get() = items.isEmpty()

    /** The sentence at or just before [anchor] (same page), else the page's first; 0 if unknown. */
    fun sentenceFor(anchor: AnchorFfi?): Int {
        if (anchor == null || segments.isEmpty()) return 0
        var best = -1
        var firstOnPage = -1
        for ((index, segment) in segments.withIndex()) {
            if (segment.anchor.page != anchor.page) continue
            if (firstOnPage < 0) firstOnPage = index
            if (segment.anchor.offset <= anchor.offset) best = index
        }
        return when {
            best >= 0 -> best
            firstOnPage >= 0 -> firstOnPage
            else -> 0
        }
    }

    fun itemForSentence(sentence: Int): Int = sentenceItem.getOrElse(sentence) { 0 }

    /** The first sentence shown at or after item [itemIndex]; null if there is none. */
    fun sentenceAtItem(itemIndex: Int): Int? =
        items.drop(itemIndex).firstNotNullOfOrNull { (it as? ReaderItem.Paragraph)?.firstSentence }

    companion object {
        fun build(text: BookTextFfi, pageLabels: Map<Long, String>): ReaderModel {
            val items = mutableListOf<ReaderItem>()
            val segments = mutableListOf<Segment>()
            val chapters = mutableListOf<ChapterEntry>()
            val sentenceItem = mutableListOf<Int>()
            var lastPage: Long? = null
            var counter = 0
            for ((chapterIndex, chapter) in text.chapters.withIndex()) {
                val title = chapter.title?.takeIf { it.isNotBlank() }
                chapters += ChapterEntry(title ?: "Chapter ${chapterIndex + 1}", items.size)
                if (title != null) items += ReaderItem.ChapterTitle(chapterIndex, title)
                for (block in chapter.blocks) {
                    when (block) {
                        is BlockFfi.Paragraph -> {
                            if (block.sentences.isEmpty()) continue
                            var marker: String? = null
                            for (sentence in block.sentences) {
                                if (sentence.anchor.page != lastPage) {
                                    if (marker == null && lastPage != null) {
                                        marker = pageLabels[sentence.anchor.page]?.let { "p. $it" }
                                    }
                                    lastPage = sentence.anchor.page
                                }
                            }
                            val first = segments.size
                            block.sentences.forEach {
                                segments += Segment(it.anchor, it.text)
                                sentenceItem += items.size
                            }
                            items += ReaderItem.Paragraph(counter++, first, block.sentences, marker)
                        }
                        is BlockFfi.Gap -> items += ReaderItem.Gap(counter++, block.label, block.acknowledged)
                        BlockFfi.SceneBreak -> items += ReaderItem.SceneBreak(counter++)
                    }
                }
            }
            return ReaderModel(items, segments, chapters, sentenceItem.toIntArray())
        }
    }
}
