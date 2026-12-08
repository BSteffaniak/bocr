package io.bocr.android.ui.review

import uniffi.bocr_mobile_ffi.IssueFfi
import uniffi.bocr_mobile_ffi.IssueKindFfi
import uniffi.bocr_mobile_ffi.SlotFfi

/** Result of dropping a dragged page onto another slot. */
sealed interface DropMove {
    /** Nothing to do (dropped onto itself). */
    data object None : DropMove

    /** `movePage(key, afterKey)`; `afterKey == null` puts the page first. */
    data class After(val pageKey: Long, val afterKey: Long?) : DropMove
}

object ReviewLogic {
    /** The page key of a slot, null for a missing page. */
    fun keyOf(slot: SlotFfi): Long? = (slot as? SlotFfi.Page)?.page?.key

    /**
     * Where the page at [from] goes when dropped on slot [to]: after the target when moving
     * forward, before it (after the page preceding it) when moving back. Missing slots are
     * skipped when looking for the page to go after.
     */
    fun dropMove(slotKeys: List<Long?>, from: Int, to: Int): DropMove {
        val moving = slotKeys.getOrNull(from) ?: return DropMove.None
        if (to == from || to !in slotKeys.indices) return DropMove.None
        val anchorIndex = if (to > from) to else to - 1
        val after = (anchorIndex downTo 0)
            .asSequence()
            .mapNotNull { slotKeys[it] }
            .firstOrNull { it != moving }
        if (to > from && after == null) return DropMove.None
        // Moving back onto the slot right after the previous page is a no-op.
        if (to < from) {
            val currentAfter = (from - 1 downTo 0).asSequence().mapNotNull { slotKeys[it] }.firstOrNull()
            if (currentAfter == after) return DropMove.None
        }
        return DropMove.After(moving, after)
    }

    /** "Fix all": labels to rescan, in fix-list order (missing and low-quality pages). */
    fun fixAllTargets(issues: List<IssueFfi>): List<String> =
        issues
            .filter { it.kind == IssueKindFfi.MISSING || it.kind == IssueKindFfi.LOW_QUALITY }
            .mapNotNull { it.label?.takeIf(String::isNotBlank) }
            .distinct()
}
