package io.bocr.android.ui.common

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.bocr.android.ui.theme.StatusColors
import uniffi.bocr_mobile_ffi.CoverageFfi
import uniffi.bocr_mobile_ffi.CoverageStateFfi

fun coverageColor(state: CoverageStateFfi): Color = when (state) {
    CoverageStateFfi.GOOD -> StatusColors.Good
    CoverageStateFfi.ACCEPTABLE -> Color(0xFF9CCB5A)
    CoverageStateFfi.POOR -> StatusColors.Amber
    CoverageStateFfi.MISSING -> Color.Transparent
    CoverageStateFfi.ACKNOWLEDGED -> StatusColors.Neutral.copy(alpha = 0.45f)
}

/**
 * The thin strip of page cells: captured pages filled, gaps hollow, poor pages amber.
 * Scrolls for long books; [onClick] opens Review.
 */
@Composable
fun CoverageBar(
    coverage: CoverageFfi?,
    modifier: Modifier = Modifier,
    textColor: Color = Color.White,
    onClick: () -> Unit = {},
) {
    val listState = rememberLazyListState()
    Column(modifier.clickable(onClick = onClick).padding(horizontal = 12.dp, vertical = 8.dp)) {
        val cells = coverage?.cells.orEmpty()
        if (cells.isEmpty()) {
            Box(
                Modifier.fillMaxWidth().height(14.dp).border(1.dp, textColor.copy(alpha = 0.4f), RoundedCornerShape(3.dp)),
            )
        } else {
            LazyRow(
                state = listState,
                horizontalArrangement = Arrangement.spacedBy(2.dp),
                modifier = Modifier.fillMaxWidth().height(14.dp),
            ) {
                itemsIndexed(cells) { _, cell ->
                    val color = coverageColor(cell.state)
                    val shape = RoundedCornerShape(2.dp)
                    Box(
                        Modifier
                            .width(7.dp)
                            .height(14.dp)
                            .background(color, shape)
                            .then(
                                if (cell.state == CoverageStateFfi.MISSING) {
                                    Modifier.border(1.dp, StatusColors.Bad, shape)
                                } else {
                                    Modifier
                                },
                            ),
                    )
                }
            }
        }
        Row(Modifier.fillMaxWidth().padding(top = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            val style = TextStyle(color = textColor, fontSize = 12.sp)
            Text("${coverage?.captured ?: 0u} captured", style = style)
            Text("  ·  ${coverage?.missing ?: 0u} missing", style = style.copy(color = if ((coverage?.missing ?: 0u) > 0u) StatusColors.Bad else textColor))
            Text("  ·  ${coverage?.issues ?: 0u} to fix", style = style)
            Box(Modifier.weight(1f))
            val first = cells.firstOrNull { it.label != "?" }?.label
            val last = cells.lastOrNull { it.label != "?" }?.label
            if (first != null && last != null) {
                Text("p. $first–$last", style = style.copy(color = textColor.copy(alpha = 0.7f)))
            }
        }
    }
}
