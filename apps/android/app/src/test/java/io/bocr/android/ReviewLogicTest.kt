package io.bocr.android

import io.bocr.android.ui.review.DropMove
import io.bocr.android.ui.review.ReviewLogic
import org.junit.Assert.assertEquals
import org.junit.Test
import uniffi.bocr_mobile_ffi.IssueFfi
import uniffi.bocr_mobile_ffi.IssueKindFfi

class ReviewLogicTest {
    private val keys = listOf<Long?>(10, 20, null, 30, 40)

    @Test
    fun droppingForwardPlacesAfterTheTarget() {
        assertEquals(DropMove.After(10, 30), ReviewLogic.dropMove(keys, from = 0, to = 3))
        assertEquals(DropMove.After(10, 40), ReviewLogic.dropMove(keys, from = 0, to = 4))
    }

    @Test
    fun droppingOnAMissingSlotUsesThePageBeforeIt() {
        assertEquals(DropMove.After(10, 20), ReviewLogic.dropMove(keys, from = 0, to = 2))
    }

    @Test
    fun droppingBackPlacesBeforeTheTarget() {
        assertEquals(DropMove.After(40, 20), ReviewLogic.dropMove(keys, from = 4, to = 3))
        assertEquals(DropMove.After(30, null), ReviewLogic.dropMove(keys, from = 3, to = 0))
    }

    @Test
    fun noOpDrops() {
        assertEquals(DropMove.None, ReviewLogic.dropMove(keys, from = 1, to = 1))
        // 30 already follows 20 (the gap is not a page).
        assertEquals(DropMove.None, ReviewLogic.dropMove(keys, from = 3, to = 2))
        // A missing slot cannot be dragged; out-of-range targets are ignored.
        assertEquals(DropMove.None, ReviewLogic.dropMove(keys, from = 2, to = 0))
        assertEquals(DropMove.None, ReviewLogic.dropMove(keys, from = 0, to = 9))
    }

    @Test
    fun fixAllTargetsKeepsOrderAndSkipsUnlabeled() {
        val issues = listOf(
            IssueFfi(IssueKindFfi.MISSING, null, "57", "p. 57 is missing"),
            IssueFfi(IssueKindFfi.UNCERTAIN_ORDER, 3, "12", "order"),
            IssueFfi(IssueKindFfi.LOW_QUALITY, 4, "9", "poor"),
            IssueFfi(IssueKindFfi.LOW_QUALITY, 5, null, "poor, unnumbered"),
            IssueFfi(IssueKindFfi.MISSING, null, "57", "duplicate"),
        )
        assertEquals(listOf("57", "9"), ReviewLogic.fixAllTargets(issues))
    }
}
