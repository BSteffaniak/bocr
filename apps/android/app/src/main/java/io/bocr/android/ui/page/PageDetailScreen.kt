package io.bocr.android.ui.page

import android.app.Application
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.DocumentScanner
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Text
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import io.bocr.android.ui.common.ConfirmDialog
import io.bocr.android.ui.common.MessageState
import io.bocr.android.ui.common.PageImage
import io.bocr.android.ui.common.TextInputDialog
import io.bocr.android.ui.review.gradeColor
import io.bocr.android.ui.review.gradeText
import io.bocr.android.ui.review.pageTitle
import io.bocr.android.ui.theme.StatusColors
import uniffi.bocr_mobile_ffi.DetailWordFfi
import uniffi.bocr_mobile_ffi.PageDetailFfi
import uniffi.bocr_mobile_ffi.ShotFfi

/** Words below this OCR confidence are highlighted. */
const val LOW_CONFIDENCE = 60f

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PageDetailScreen(
    bookId: Long,
    pageKey: Long,
    onBack: () -> Unit,
    onRescan: (String?) -> Unit,
) {
    val app = LocalContext.current.applicationContext as Application
    val viewModel: PageDetailViewModel = viewModel(
        key = "page-$bookId-$pageKey",
        factory = viewModelFactory { initializer { PageDetailViewModel(app, bookId, pageKey) } },
    )
    val state by viewModel.state.collectAsStateWithLifecycle()
    val snackbar = remember { SnackbarHostState() }
    var tab by rememberSaveable { mutableIntStateOf(0) }
    var menu by remember { mutableStateOf(false) }
    var settingLabel by remember { mutableStateOf(false) }
    var merging by remember { mutableStateOf(false) }
    var excluding by remember { mutableStateOf(false) }
    var reporting by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        viewModel.events.collect { event ->
            when (event) {
                is PageEvent.Message -> snackbar.showSnackbar(event.text)
                PageEvent.Gone -> onBack()
            }
        }
    }

    val detail = state.detail
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(detail?.page?.let(::pageTitle) ?: "Page") },
                navigationIcon = {
                    IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, contentDescription = "Back") }
                },
                actions = {
                    IconButton(onClick = { onRescan(detail?.page?.label) }) {
                        Icon(Icons.Outlined.DocumentScanner, contentDescription = "Rescan")
                    }
                    Box {
                        IconButton(onClick = { menu = true }) { Icon(Icons.Outlined.MoreVert, contentDescription = "More") }
                        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                            DropdownMenuItem(text = { Text("Set page number") }, onClick = { menu = false; settingLabel = true })
                            DropdownMenuItem(text = { Text("Merge with…") }, onClick = { menu = false; merging = true })
                            DropdownMenuItem(text = { Text("Exclude page") }, onClick = { menu = false; excluding = true })
                            DropdownMenuItem(text = { Text("Report a problem") }, onClick = { menu = false; reporting = true })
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
                detail == null -> MessageState("Couldn't load the page", state.error, action = "Retry", onAction = viewModel::refresh)
                else -> Column(Modifier.fillMaxSize()) {
                    PrimaryTabRow(selectedTabIndex = tab) {
                        Tab(selected = tab == 0, onClick = { tab = 0 }, text = { Text("Image") })
                        Tab(selected = tab == 1, onClick = { tab = 1 }, text = { Text(if (detail.edited) "Text (edited)" else "Text") })
                    }
                    when (tab) {
                        0 -> ImageTab(detail, onPrefer = viewModel::preferShot, onDetach = viewModel::detachShot)
                        else -> TextTab(detail, onSave = viewModel::saveText)
                    }
                }
            }
        }
    }

    if (reporting) {
        TextInputDialog(
            title = "Report a problem",
            label = "What's wrong (e.g. garbled line 3, page cut off)?",
            confirm = "Send",
            capitalization = KeyboardCapitalization.Sentences,
            onConfirm = viewModel::reportProblem,
            onDismiss = { reporting = false },
        )
    }
    if (settingLabel) {
        TextInputDialog(
            title = "Set page number",
            label = "Page number (57 or xiv)",
            initial = detail?.page?.label.orEmpty(),
            onConfirm = viewModel::setLabel,
            onDismiss = { settingLabel = false },
        )
    }
    if (excluding) {
        ConfirmDialog(
            title = "Exclude this page?",
            text = "It is left out of the book (use it for junk captures). You can undo this from Corrections.",
            confirm = "Exclude",
            onConfirm = viewModel::exclude,
            onDismiss = { excluding = false },
        )
    }
    if (merging) {
        AlertDialog(
            onDismissRequest = { merging = false },
            title = { Text("Same page as…") },
            text = {
                if (state.otherPages.isEmpty()) {
                    Text("There are no other pages.")
                } else {
                    LazyColumn(Modifier.heightIn(max = 420.dp)) {
                        items(state.otherPages, key = { it.key }) { other ->
                            Column(Modifier.fillMaxWidth().clickable { merging = false; viewModel.merge(other.key) }.padding(vertical = 10.dp)) {
                                Text(pageTitle(other))
                                Text(other.preview, maxLines = 1, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                            HorizontalDivider()
                        }
                    }
                }
            },
            confirmButton = { TextButton(onClick = { merging = false }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun ImageTab(detail: PageDetailFfi, onPrefer: (Long) -> Unit, onDetach: (Long) -> Unit) {
    var showBoxes by rememberSaveable { mutableStateOf(true) }
    var tapped by remember { mutableStateOf<DetailWordFfi?>(null) }
    Column(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f).fillMaxWidth()) {
            ZoomableWords(detail, showBoxes, onWord = { tapped = it })
            Row(Modifier.align(Alignment.TopEnd).padding(8.dp)) {
                FilterChip(selected = showBoxes, onClick = { showBoxes = !showBoxes }, label = { Text("Words") })
            }
            tapped?.let { word ->
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    tonalElevation = 6.dp,
                    shadowElevation = 6.dp,
                    modifier = Modifier.align(Alignment.BottomCenter).padding(12.dp).clickable { tapped = null },
                ) {
                    Text("“${word.text}” · ${word.confidence.toInt()}% confident", modifier = Modifier.padding(12.dp))
                }
            }
        }
        if (detail.qualityNotes.isNotEmpty()) {
            Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)) {
                Text("Quality", style = MaterialTheme.typography.labelLarge)
                for (note in detail.qualityNotes) {
                    Text("• $note", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
        if (detail.shots.isNotEmpty()) {
            ShotsStrip(detail.shots, onPrefer, onDetach)
        }
    }
}

@Composable
private fun ZoomableWords(detail: PageDetailFfi, showBoxes: Boolean, onWord: (DetailWordFfi) -> Unit) {
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    val words = remember(detail) { detail.lines.flatMap { it.words } }
    val boxColor = MaterialTheme.colorScheme.primary
    BoxWithConstraints(
        Modifier.fillMaxSize()
            .pointerInput(Unit) {
                detectTransformGestures { _, pan, zoom, _ ->
                    scale = (scale * zoom).coerceIn(1f, 6f)
                    offset = if (scale == 1f) Offset.Zero else offset + pan
                }
            },
    ) {
        val decodeWidth = maxWidth * 2
        val containerWidth = constraints.maxWidth.toFloat()
        val containerHeight = constraints.maxHeight.toFloat()
        val imageWidth = detail.imageWidth.toFloat().coerceAtLeast(1f)
        val imageHeight = detail.imageHeight.toFloat().coerceAtLeast(1f)
        val fit = minOf(containerWidth / imageWidth, containerHeight / imageHeight)
        val left = (containerWidth - imageWidth * fit) / 2
        val top = (containerHeight - imageHeight * fit) / 2
        Box(
            Modifier.fillMaxSize().graphicsLayer {
                scaleX = scale
                scaleY = scale
                translationX = offset.x
                translationY = offset.y
            }.pointerInput(words, fit) {
                detectTapGestures(
                    onDoubleTap = {
                        scale = if (scale > 1f) 1f else 2.5f
                        offset = Offset.Zero
                    },
                    onTap = { point ->
                        val x = (point.x - left) / fit
                        val y = (point.y - top) / fit
                        words.firstOrNull { x >= it.left && x <= it.right && y >= it.top && y <= it.bottom }?.let(onWord)
                    },
                )
            },
        ) {
            PageImage(
                path = detail.imagePath,
                contentDescription = "Page image",
                modifier = Modifier.fillMaxSize(),
                displayWidth = decodeWidth,
                contentScale = ContentScale.Fit,
            )
            if (showBoxes && detail.imageWidth > 0u) {
                Canvas(Modifier.fillMaxSize()) {
                    for (word in words) {
                        val topLeft = Offset(left + word.left * fit, top + word.top * fit)
                        val size = Size((word.right - word.left) * fit, (word.bottom - word.top) * fit)
                        if (word.confidence < LOW_CONFIDENCE) {
                            drawRect(StatusColors.Amber.copy(alpha = 0.35f), topLeft, size)
                            drawRect(StatusColors.Poor, topLeft, size, style = Stroke(1.5f))
                        } else {
                            drawRect(boxColor.copy(alpha = 0.35f), topLeft, size, style = Stroke(1f))
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ShotsStrip(shots: List<ShotFfi>, onPrefer: (Long) -> Unit, onDetach: (Long) -> Unit) {
    Column(Modifier.fillMaxWidth().padding(bottom = 8.dp)) {
        Text(
            "Shots (${shots.size})",
            style = MaterialTheme.typography.labelLarge,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
        )
        LazyRow(contentPadding = PaddingValues(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            items(shots, key = { it.observationId }) { shot ->
                var menu by remember { mutableStateOf(false) }
                Box {
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        border = if (shot.isBest) BorderStroke(2.dp, MaterialTheme.colorScheme.primary) else null,
                        modifier = Modifier.clickable { menu = true },
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            PageImage(shot.imagePath, "Shot", Modifier.size(64.dp, 88.dp), displayWidth = 64.dp)
                            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(2.dp)) {
                                Box(Modifier.size(8.dp).padding(0.dp)) {
                                    Canvas(Modifier.fillMaxSize()) { drawCircle(gradeColor(shot.grade)) }
                                }
                                Spacer(Modifier.width(4.dp))
                                Text(if (shot.isBest) "Best" else gradeText(shot.grade), style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }
                    DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                        DropdownMenuItem(
                            text = { Text("Use this shot") },
                            enabled = !shot.isBest && shot.imagePath != null,
                            onClick = { menu = false; onPrefer(shot.observationId) },
                        )
                        DropdownMenuItem(
                            text = { Text("Different page — split off") },
                            enabled = shots.size > 1,
                            onClick = { menu = false; onDetach(shot.observationId) },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun TextTab(detail: PageDetailFfi, onSave: (String) -> Unit) {
    var text by rememberSaveable(detail.text) { mutableStateOf(detail.text) }
    Column(Modifier.fillMaxSize().imePadding().padding(12.dp)) {
        OutlinedTextField(
            value = text,
            onValueChange = { text = it },
            modifier = Modifier.weight(1f).fillMaxWidth(),
            textStyle = MaterialTheme.typography.bodyLarge,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Text),
        )
        Row(Modifier.fillMaxWidth().padding(top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(
                if (detail.edited) "Your edit (kept if the page is re-recognized)" else "Recognized text",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f),
            )
            TextButton(enabled = text != detail.text, onClick = { text = detail.text }) { Text("Revert") }
            Button(enabled = text != detail.text, onClick = { onSave(text) }) { Text("Save") }
        }
    }
}
