package io.bocr.android.ui.review

import android.app.Application
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectDragGesturesAfterLongPress
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyGridState
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.itemsIndexed
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.automirrored.outlined.MenuBook
import androidx.compose.material.icons.outlined.DocumentScanner
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material.icons.automirrored.outlined.HelpOutline
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.LowPriority
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material.icons.outlined.ReportProblem
import androidx.compose.material.icons.outlined.SwapVert
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.zIndex
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import io.bocr.android.ui.common.CoverageBar
import io.bocr.android.ui.common.MessageState
import io.bocr.android.ui.common.PageImage
import io.bocr.android.ui.theme.StatusColors
import uniffi.bocr_mobile_ffi.GradeFfi
import uniffi.bocr_mobile_ffi.IssueFfi
import uniffi.bocr_mobile_ffi.IssueKindFfi
import uniffi.bocr_mobile_ffi.MissingKindFfi
import uniffi.bocr_mobile_ffi.PageSlotFfi
import uniffi.bocr_mobile_ffi.SlotFfi

fun gradeColor(grade: GradeFfi): Color = when (grade) {
    GradeFfi.GOOD -> StatusColors.Good
    GradeFfi.ACCEPTABLE -> Color(0xFF8DB600)
    GradeFfi.POOR -> StatusColors.Poor
}

fun gradeText(grade: GradeFfi): String = when (grade) {
    GradeFfi.GOOD -> "Good"
    GradeFfi.ACCEPTABLE -> "OK"
    GradeFfi.POOR -> "Poor"
}

fun pageTitle(page: PageSlotFfi): String =
    page.label?.let { if (page.labelInferred) "p. $it?" else "p. $it" } ?: "Unnumbered"

/** Order confidence below this shows the "order uncertain" chip. */
private const val UNCERTAIN_ORDER = 0.5f

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ReviewScreen(
    bookId: Long,
    onBack: () -> Unit,
    onPage: (Long) -> Unit,
    onScan: (List<String>) -> Unit,
    onRead: () -> Unit,
) {
    val app = LocalContext.current.applicationContext as Application
    val viewModel: ReviewViewModel = viewModel(
        key = "review-$bookId",
        factory = viewModelFactory { initializer { ReviewViewModel(app, bookId) } },
    )
    val state by viewModel.state.collectAsStateWithLifecycle()
    val snackbar = remember { SnackbarHostState() }
    var menu by remember { mutableStateOf(false) }
    var moving by remember { mutableStateOf<PageSlotFfi?>(null) }
    LaunchedEffect(Unit) { viewModel.messages.collect { snackbar.showSnackbar(it) } }

    val overview = state.overview
    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Review", maxLines = 1)
                        overview?.book?.title?.let {
                            Text(it, style = MaterialTheme.typography.bodySmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, contentDescription = "Back") }
                },
                actions = {
                    IconButton(onClick = { onScan(emptyList()) }) {
                        Icon(Icons.Outlined.DocumentScanner, contentDescription = "Scan more")
                    }
                    IconButton(onClick = onRead) { Icon(Icons.AutoMirrored.Outlined.MenuBook, contentDescription = "Read") }
                    Box {
                        IconButton(onClick = { menu = true }) { Icon(Icons.Outlined.MoreVert, contentDescription = "More") }
                        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                            DropdownMenuItem(
                                text = { Text("Corrections") },
                                leadingIcon = { Icon(Icons.Outlined.History, contentDescription = null) },
                                onClick = {
                                    menu = false
                                    viewModel.loadOverrides()
                                },
                            )
                        }
                    }
                },
            )
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Box(Modifier.padding(padding).fillMaxSize()) {
            when {
                state.loading -> Unit
                overview == null -> MessageState(
                    title = "Couldn't load the pages",
                    body = state.error,
                    action = "Retry",
                    onAction = viewModel::refresh,
                )
                overview.slots.isEmpty() -> MessageState(
                    title = "No pages yet",
                    body = "Scan the book and its pages show up here in reading order.",
                    action = "Scan",
                    onAction = { onScan(emptyList()) },
                )
                else -> ReviewGrid(
                    slots = overview.slots,
                    issues = overview.issues,
                    coverage = { CoverageBar(overview.coverage, textColor = MaterialTheme.colorScheme.onSurface) },
                    onIssue = { issue ->
                        when {
                            issue.kind == IssueKindFfi.MISSING && issue.label != null -> onScan(listOf(issue.label!!))
                            issue.pageKey != null -> onPage(issue.pageKey!!)
                            issue.kind == IssueKindFfi.OVERRIDE_CONFLICT -> viewModel.loadOverrides()
                        }
                    },
                    onFixAll = { onScan(ReviewLogic.fixAllTargets(overview.issues)) },
                    onPage = onPage,
                    onScanLabel = { onScan(listOf(it)) },
                    onMarkBlank = viewModel::markBlank,
                    onMove = viewModel::move,
                    onMoveAfter = { moving = it },
                )
            }
        }
    }

    moving?.let { page ->
        MoveAfterDialog(
            page = page,
            pages = overview?.slots.orEmpty().mapNotNull { (it as? SlotFfi.Page)?.page }.filter { it.key != page.key },
            onMove = { after -> viewModel.move(page.key, after) },
            onDismiss = { moving = null },
        )
    }
    state.overrides?.let { overrides ->
        AlertDialog(
            onDismissRequest = viewModel::closeOverrides,
            title = { Text("Corrections") },
            text = {
                if (overrides.isEmpty()) {
                    Text("No corrections yet. Moves, page numbers, merges and exclusions you make show up here.")
                } else {
                    LazyColumn(Modifier.heightIn(max = 400.dp)) {
                        items(overrides, key = { it.id }) { item ->
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(item.description, modifier = Modifier.weight(1f))
                                TextButton(onClick = { viewModel.undo(item.id) }) { Text("Undo") }
                            }
                            HorizontalDivider()
                        }
                    }
                }
            },
            confirmButton = { TextButton(onClick = viewModel::closeOverrides) { Text("Close") } },
        )
    }
}

@Composable
private fun ReviewGrid(
    slots: List<SlotFfi>,
    issues: List<IssueFfi>,
    coverage: @Composable () -> Unit,
    onIssue: (IssueFfi) -> Unit,
    onFixAll: () -> Unit,
    onPage: (Long) -> Unit,
    onScanLabel: (String) -> Unit,
    onMarkBlank: (String) -> Unit,
    onMove: (Long, Long?) -> Unit,
    onMoveAfter: (PageSlotFfi) -> Unit,
) {
    val gridState = rememberLazyGridState()
    // Items before the first slot (header rows), to map grid indices to slots.
    val headerCount = 2
    var dragFrom by remember { mutableStateOf<Int?>(null) }
    var dragOver by remember { mutableStateOf<Int?>(null) }
    var dragDelta by remember { mutableStateOf(Offset.Zero) }
    val slotKeys = remember(slots) { slots.map(ReviewLogic::keyOf) }

    LazyVerticalGrid(
        state = gridState,
        columns = GridCells.Adaptive(minSize = 104.dp),
        contentPadding = PaddingValues(12.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
        modifier = Modifier.fillMaxSize().pointerInput(slotKeys) {
            detectDragGesturesAfterLongPress(
                onDragStart = { offset ->
                    val index = slotIndexAt(gridState, offset, headerCount)
                    if (index != null && slotKeys.getOrNull(index) != null) {
                        dragFrom = index
                        dragOver = index
                        dragDelta = Offset.Zero
                    }
                },
                onDrag = { change, amount ->
                    if (dragFrom != null) {
                        change.consume()
                        dragDelta += amount
                        val start = itemCenter(gridState, dragFrom!! + headerCount)
                        if (start != null) dragOver = slotIndexAt(gridState, start + dragDelta, headerCount) ?: dragOver
                    }
                },
                onDragEnd = {
                    val from = dragFrom
                    val to = dragOver
                    if (from != null && to != null) {
                        val move = ReviewLogic.dropMove(slotKeys, from, to)
                        if (move is DropMove.After) onMove(move.pageKey, move.afterKey)
                    }
                    dragFrom = null
                    dragOver = null
                    dragDelta = Offset.Zero
                },
                onDragCancel = {
                    dragFrom = null
                    dragOver = null
                    dragDelta = Offset.Zero
                },
            )
        },
    ) {
        item(span = { GridItemSpan(maxLineSpan) }, key = "coverage") { coverage() }
        item(span = { GridItemSpan(maxLineSpan) }, key = "fixlist") {
            FixList(issues, onIssue, onFixAll)
        }
        itemsIndexed(
            slots,
            key = { _, slot ->
                when (slot) {
                    is SlotFfi.Page -> "p${slot.page.key}"
                    is SlotFfi.Missing -> "m${slot.label}"
                }
            },
        ) { index, slot ->
            val dragged = dragFrom == index
            val modifier = Modifier
                .zIndex(if (dragged) 1f else 0f)
                .graphicsLayer {
                    if (dragged) {
                        translationX = dragDelta.x
                        translationY = dragDelta.y
                        scaleX = 1.06f
                        scaleY = 1.06f
                        shadowElevation = 12f
                    }
                }
                .then(
                    if (dragOver == index && !dragged) {
                        Modifier.border(2.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(10.dp))
                    } else {
                        Modifier
                    },
                )
            when (slot) {
                is SlotFfi.Page -> PageTile(slot.page, modifier, onOpen = { onPage(slot.page.key) }, onMoveAfter = { onMoveAfter(slot.page) })
                is SlotFfi.Missing -> MissingTile(slot, modifier, onScan = { onScanLabel(slot.label) }, onMarkBlank = { onMarkBlank(slot.label) })
            }
        }
    }
}

private fun itemCenter(state: LazyGridState, gridIndex: Int): Offset? =
    state.layoutInfo.visibleItemsInfo.firstOrNull { it.index == gridIndex }?.let {
        Offset(it.offset.x + it.size.width / 2f, it.offset.y + it.size.height / 2f)
    }

private fun slotIndexAt(state: LazyGridState, point: Offset, headerCount: Int): Int? =
    state.layoutInfo.visibleItemsInfo.firstOrNull { item ->
        point.x >= item.offset.x && point.x < item.offset.x + item.size.width &&
            point.y >= item.offset.y && point.y < item.offset.y + item.size.height
    }?.index?.minus(headerCount)?.takeIf { it >= 0 }

@Composable
private fun FixList(issues: List<IssueFfi>, onIssue: (IssueFfi) -> Unit, onFixAll: () -> Unit) {
    if (issues.isEmpty()) {
        Surface(
            color = StatusColors.Good.copy(alpha = 0.12f),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Text("Nothing to fix — every page in range is captured.", modifier = Modifier.padding(16.dp))
        }
        return
    }
    OutlinedCard(Modifier.fillMaxWidth()) {
        Row(Modifier.padding(start = 16.dp, end = 8.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("To fix (${issues.size})", style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
            if (ReviewLogic.fixAllTargets(issues).isNotEmpty()) {
                Button(onClick = onFixAll) { Text("Fix all") }
            }
        }
        Column(Modifier.padding(bottom = 8.dp)) {
            for (issue in issues.take(8)) {
                Row(
                    Modifier.fillMaxWidth().clickable { onIssue(issue) }.padding(horizontal = 16.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    val (icon, tint) = issueIcon(issue.kind)
                    Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(20.dp))
                    Spacer(Modifier.width(12.dp))
                    Text(issue.message, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                }
            }
            if (issues.size > 8) {
                Text(
                    "and ${issues.size - 8} more",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 16.dp),
                )
            }
        }
    }
}

private fun issueIcon(kind: IssueKindFfi): Pair<ImageVector, Color> = when (kind) {
    IssueKindFfi.MISSING -> Icons.Outlined.ErrorOutline to StatusColors.Bad
    IssueKindFfi.LOW_QUALITY -> Icons.Outlined.ReportProblem to StatusColors.Poor
    IssueKindFfi.UNCERTAIN_ORDER -> Icons.AutoMirrored.Outlined.HelpOutline to StatusColors.Info
    IssueKindFfi.DUPLICATE_LABEL -> Icons.Outlined.LowPriority to StatusColors.Poor
    IssueKindFfi.OVERRIDE_CONFLICT -> Icons.Outlined.SwapVert to StatusColors.Bad
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun PageTile(page: PageSlotFfi, modifier: Modifier, onOpen: () -> Unit, onMoveAfter: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    Card(modifier.clip(RoundedCornerShape(10.dp)).combinedClickable(onClick = onOpen)) {
        Box {
            PageImage(
                path = page.imagePath,
                contentDescription = pageTitle(page),
                modifier = Modifier.fillMaxWidth().aspectRatio(0.7f),
                displayWidth = 120.dp,
            )
            Row(Modifier.align(Alignment.TopStart).padding(4.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Chip(gradeText(page.grade), gradeColor(page.grade))
                if (page.confidence < UNCERTAIN_ORDER) Chip("order?", StatusColors.Info)
            }
            Box(Modifier.align(Alignment.TopEnd)) {
                IconButton(onClick = { menu = true }, modifier = Modifier.size(32.dp)) {
                    Icon(Icons.Outlined.MoreVert, contentDescription = "Page actions", tint = Color.White,
                        modifier = Modifier.background(Color.Black.copy(alpha = 0.35f), RoundedCornerShape(50)).padding(2.dp))
                }
                DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                    DropdownMenuItem(text = { Text("Open") }, onClick = { menu = false; onOpen() })
                    DropdownMenuItem(text = { Text("Move after…") }, onClick = { menu = false; onMoveAfter() })
                }
            }
        }
        Row(Modifier.padding(horizontal = 8.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(pageTitle(page), style = MaterialTheme.typography.labelLarge, modifier = Modifier.weight(1f))
            if (page.shotCount > 1u) {
                Text("×${page.shotCount}", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun MissingTile(slot: SlotFfi.Missing, modifier: Modifier, onScan: () -> Unit, onMarkBlank: () -> Unit) {
    val acknowledged = slot.acknowledged
    Surface(
        shape = RoundedCornerShape(10.dp),
        border = BorderStroke(1.5.dp, if (acknowledged) StatusColors.Neutral else StatusColors.Bad),
        color = MaterialTheme.colorScheme.surface,
        modifier = modifier,
    ) {
        Column(
            Modifier.fillMaxWidth().aspectRatio(0.62f).padding(8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            Text("p. ${slot.label}", style = MaterialTheme.typography.titleSmall)
            Text(
                when {
                    acknowledged -> "blank / skipped"
                    slot.kind == MissingKindFfi.LIKELY_BLANK -> "missing · likely blank"
                    else -> "missing"
                },
                style = MaterialTheme.typography.labelSmall,
                color = if (acknowledged) MaterialTheme.colorScheme.onSurfaceVariant else StatusColors.Bad,
            )
            if (!acknowledged) {
                TextButton(onClick = onScan) { Text("Scan") }
                TextButton(onClick = onMarkBlank) { Text("Mark blank") }
            }
        }
    }
}

@Composable
private fun Chip(text: String, color: Color) {
    Surface(color = color, contentColor = Color.White, shape = RoundedCornerShape(50)) {
        Text(text, style = MaterialTheme.typography.labelSmall, modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp))
    }
}

@Composable
private fun MoveAfterDialog(
    page: PageSlotFfi,
    pages: List<PageSlotFfi>,
    onMove: (Long?) -> Unit,
    onDismiss: () -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Move ${pageTitle(page)} after…") },
        text = {
            LazyColumn(Modifier.heightIn(max = 420.dp)) {
                item {
                    Text(
                        "At the beginning",
                        modifier = Modifier.fillMaxWidth().clickable { onDismiss(); onMove(null) }.padding(vertical = 12.dp),
                    )
                    HorizontalDivider()
                }
                items(pages, key = { it.key }) { other ->
                    Column(Modifier.fillMaxWidth().clickable { onDismiss(); onMove(other.key) }.padding(vertical = 10.dp)) {
                        Text(pageTitle(other), style = MaterialTheme.typography.bodyLarge)
                        Text(
                            other.preview,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    HorizontalDivider()
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}
