package io.bocr.android.ui.reader

import android.app.Application
import android.os.SystemClock
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.automirrored.outlined.List
import androidx.compose.material.icons.outlined.Bedtime
import androidx.compose.material.icons.outlined.FormatSize
import androidx.compose.material.icons.outlined.Headphones
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.RecordVoiceOver
import androidx.compose.material.icons.outlined.SkipNext
import androidx.compose.material.icons.outlined.SkipPrevious
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.NavigationDrawerItem
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import io.bocr.android.data.ReaderSettings
import io.bocr.android.data.ReaderTheme
import io.bocr.android.tts.ListenState
import io.bocr.android.tts.TtsVoice
import io.bocr.android.ui.common.ExportDialog
import io.bocr.android.ui.common.MessageState
import kotlinx.coroutines.FlowPreview
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.launch

/** Reader page colors per theme. */
data class ReaderColors(val background: Color, val text: Color, val muted: Color, val highlight: Color)

fun readerColors(theme: ReaderTheme, systemDark: Boolean): ReaderColors = when (theme) {
    ReaderTheme.Light -> ReaderColors(Color(0xFFFFFDF8), Color(0xFF1F1B16), Color(0xFF8A8174), Color(0x40F2B84B))
    ReaderTheme.Sepia -> ReaderColors(Color(0xFFF4ECD8), Color(0xFF5B4636), Color(0xFF9C8A73), Color(0x50D9A441))
    ReaderTheme.Dark -> ReaderColors(Color(0xFF121212), Color(0xFFE2DED6), Color(0xFF8C877E), Color(0x50B48A2C))
    ReaderTheme.System -> readerColors(if (systemDark) ReaderTheme.Dark else ReaderTheme.Light, systemDark)
}

@OptIn(ExperimentalMaterial3Api::class, FlowPreview::class)
@Composable
fun ReaderScreen(
    bookId: Long,
    onBack: () -> Unit,
    onScanPage: (String) -> Unit,
    onReview: () -> Unit,
) {
    val app = LocalContext.current.applicationContext as Application
    val viewModel: ReaderViewModel = viewModel(
        key = "reader-$bookId",
        factory = viewModelFactory { initializer { ReaderViewModel(app, bookId) } },
    )
    val state by viewModel.state.collectAsStateWithLifecycle()
    val settings by viewModel.prefs.settings.collectAsStateWithLifecycle()
    val listenAll by viewModel.listen.state.collectAsStateWithLifecycle()
    val listen = listenAll.takeIf { it.bookId == bookId }
    val colors = readerColors(settings.theme, isSystemInDarkTheme())
    val drawer = rememberDrawerState(androidx.compose.material3.DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    val listState = rememberLazyListState()
    val snackbar = remember { SnackbarHostState() }
    var showSettings by remember { mutableStateOf(false) }
    var showListen by rememberSaveable { mutableStateOf(false) }
    var menu by remember { mutableStateOf(false) }
    var exporting by remember { mutableStateOf(false) }
    val model = state.model

    // Resume at the saved position once, then save as the reader scrolls.
    var restored by rememberSaveable { mutableStateOf(false) }
    LaunchedEffect(model) {
        if (model == null || model.isEmpty) return@LaunchedEffect
        if (!restored) {
            listState.scrollToItem(model.itemForSentence(state.startSentence))
            restored = true
        }
        snapshotFlow { listState.firstVisibleItemIndex }
            .drop(1)
            .debounce(1_000)
            .collect(viewModel::saveScrollPosition)
    }
    // Follow playback.
    LaunchedEffect(listen?.current, listen?.playing, model) {
        val current = listen?.current ?: return@LaunchedEffect
        if (listen.playing != true || model == null) return@LaunchedEffect
        val item = model.itemForSentence(current)
        val visible = listState.layoutInfo.visibleItemsInfo
        val fullyVisible = visible.size > 2 && item in visible.drop(1).dropLast(1).map { it.index }
        if (!fullyVisible) listState.animateScrollToItem(item)
    }
    LaunchedEffect(listen?.error) { listen?.error?.let { snackbar.showSnackbar(it) } }
    LaunchedEffect(listen?.playing) { if (listen?.playing == true) showListen = true }

    ModalNavigationDrawer(
        drawerState = drawer,
        drawerContent = {
            ModalDrawerSheet {
                Text("Contents", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(24.dp, 20.dp))
                LazyColumn {
                    itemsIndexed(model?.chapters.orEmpty()) { _, chapter ->
                        NavigationDrawerItem(
                            label = { Text(chapter.title, maxLines = 2, overflow = TextOverflow.Ellipsis) },
                            selected = false,
                            onClick = {
                                scope.launch {
                                    drawer.close()
                                    listState.scrollToItem(chapter.itemIndex)
                                }
                            },
                            modifier = Modifier.padding(horizontal = 12.dp),
                        )
                    }
                }
            }
        },
    ) {
        Column(Modifier.fillMaxSize().background(colors.background)) {
            TopAppBar(
                title = { Text(state.title.ifEmpty { "Reader" }, maxLines = 1, overflow = TextOverflow.Ellipsis) },
                navigationIcon = {
                    IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, contentDescription = "Back") }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = colors.background,
                    titleContentColor = colors.text,
                    navigationIconContentColor = colors.text,
                    actionIconContentColor = colors.text,
                ),
                actions = {
                    IconButton(onClick = { scope.launch { drawer.open() } }, enabled = model?.chapters?.isNotEmpty() == true) {
                        Icon(Icons.AutoMirrored.Outlined.List, contentDescription = "Chapters")
                    }
                    IconButton(onClick = { showSettings = true }) { Icon(Icons.Outlined.FormatSize, contentDescription = "Text settings") }
                    IconButton(onClick = { showListen = !showListen }, enabled = model?.segments?.isNotEmpty() == true) {
                        Icon(Icons.Outlined.Headphones, contentDescription = "Listen")
                    }
                    Box {
                        IconButton(onClick = { menu = true }) { Icon(Icons.Outlined.MoreVert, contentDescription = "More") }
                        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                            DropdownMenuItem(text = { Text("Review pages") }, onClick = { menu = false; onReview() })
                            DropdownMenuItem(text = { Text("Export…") }, onClick = { menu = false; exporting = true })
                        }
                    }
                },
            )
            Box(Modifier.weight(1f).fillMaxWidth()) {
                when {
                    state.loading -> Unit
                    model == null -> MessageState(
                        title = "Nothing to read yet",
                        body = state.error?.let { "Couldn't build the book's text. $it" },
                        action = "Retry",
                        onAction = viewModel::load,
                    )
                    model.isEmpty -> MessageState(
                        title = "Nothing to read yet",
                        body = "Scan some pages and their text appears here, joined into chapters.",
                    )
                    else -> LazyColumn(
                        state = listState,
                        contentPadding = PaddingValues(horizontal = settings.marginDp.dp, vertical = 16.dp),
                        modifier = Modifier.fillMaxSize(),
                    ) {
                        itemsIndexed(model.items, key = { _, item -> item.key }) { _, item ->
                            ReaderItemView(
                                item = item,
                                settings = settings,
                                colors = colors,
                                listen = listen,
                                onSentence = { sentence ->
                                    if (showListen) viewModel.play(sentence)
                                },
                                onScan = onScanPage,
                            )
                        }
                    }
                }
                SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter))
            }
            if (showListen && model != null && model.segments.isNotEmpty()) {
                ListenBar(
                    listen = listen,
                    onPlayPause = {
                        if (listen?.playing == true) viewModel.listen.pause()
                        else viewModel.play(listen?.current ?: model.sentenceAtItem(listState.firstVisibleItemIndex))
                    },
                    onSkip = { delta -> if (listen != null) viewModel.listen.skip(delta) },
                    onRate = viewModel.listen::setRate,
                    rate = listenAll.rate,
                    voiceId = listenAll.voiceId,
                    loadVoices = viewModel.listen::voices,
                    onVoice = viewModel.listen::setVoice,
                    onSleep = viewModel.listen::setSleepTimer,
                    colors = colors,
                )
            } else {
                Spacer(Modifier.windowInsetsPadding(WindowInsets.navigationBars))
            }
        }
    }

    if (showSettings) {
        ModalBottomSheet(onDismissRequest = { showSettings = false }) {
            ReaderSettingsSheet(settings, onChange = { transform -> viewModel.prefs.update(transform) })
        }
    }
    if (exporting) {
        ExportDialog(
            bookId = bookId,
            title = state.title.ifEmpty { "book" },
            onMessage = { scope.launch { snackbar.showSnackbar(it) } },
            onDismiss = { exporting = false },
        )
    }
}

@Composable
private fun ReaderItemView(
    item: ReaderItem,
    settings: ReaderSettings,
    colors: ReaderColors,
    listen: ListenState?,
    onSentence: (Int) -> Unit,
    onScan: (String) -> Unit,
) {
    val body = TextStyle(
        color = colors.text,
        fontSize = settings.fontSizeSp.sp,
        lineHeight = (settings.lineSpacing).em,
        fontFamily = FontFamily.Serif,
    )
    when (item) {
        is ReaderItem.ChapterTitle -> Text(
            item.title,
            style = body.copy(fontSize = (settings.fontSizeSp * 1.35f).sp, fontWeight = FontWeight.SemiBold, lineHeight = 1.3.em),
            textAlign = TextAlign.Center,
            modifier = Modifier.fillMaxWidth().padding(top = 32.dp, bottom = 20.dp),
        )
        is ReaderItem.Paragraph -> {
            val current = listen?.current
            val range = item.firstSentence until item.firstSentence + item.sentences.size
            val highlighted = current?.takeIf { it in range }
            val (text, starts) = remember(item, highlighted, listen?.word, colors) {
                paragraphText(item, highlighted, listen?.word, colors)
            }
            var layout by remember { mutableStateOf<TextLayoutResult?>(null) }
            Box(Modifier.fillMaxWidth().padding(bottom = (settings.fontSizeSp * 0.6f).dp)) {
                Text(
                    text,
                    style = body.copy(textIndent = androidx.compose.ui.text.style.TextIndent(firstLine = 1.5.em)),
                    onTextLayout = { layout = it },
                    modifier = Modifier.pointerInput(item) {
                        detectTapGestures { point ->
                            val offset = layout?.getOffsetForPosition(point) ?: return@detectTapGestures
                            val local = starts.indexOfLast { it <= offset }.coerceAtLeast(0)
                            onSentence(item.firstSentence + local)
                        }
                    },
                )
                item.pageMarker?.let {
                    Text(
                        it,
                        style = TextStyle(color = colors.muted, fontSize = 10.sp),
                        modifier = Modifier.align(Alignment.TopEnd).padding(top = 0.dp).background(colors.background.copy(alpha = 0.8f)),
                    )
                }
            }
        }
        is ReaderItem.Gap -> OutlinedCard(
            Modifier.fillMaxWidth().padding(vertical = 12.dp)
                .then(if (!item.acknowledged) Modifier.clickable { onScan(item.label) } else Modifier),
        ) {
            Text(
                if (item.acknowledged) "[p. ${item.label} — blank or skipped]" else "[p. ${item.label} missing — tap to scan]",
                style = body.copy(fontStyle = FontStyle.Italic, color = if (item.acknowledged) colors.muted else MaterialTheme.colorScheme.error, fontSize = (settings.fontSizeSp * 0.85f).sp),
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth().padding(14.dp),
            )
        }
        is ReaderItem.SceneBreak -> Text(
            "⁂",
            style = body.copy(color = colors.muted),
            textAlign = TextAlign.Center,
            modifier = Modifier.fillMaxWidth().padding(vertical = 12.dp),
        )
    }
}

/** The paragraph's text with the playing sentence (and word) highlighted; plus sentence start offsets. */
private fun paragraphText(
    item: ReaderItem.Paragraph,
    highlighted: Int?,
    word: IntRange?,
    colors: ReaderColors,
): Pair<AnnotatedString, List<Int>> {
    val starts = mutableListOf<Int>()
    val text = buildAnnotatedString {
        item.sentences.forEachIndexed { index, sentence ->
            if (index > 0) append(' ')
            starts += length
            val start = length
            append(sentence.text)
            if (highlighted == item.firstSentence + index) {
                addStyle(SpanStyle(background = colors.highlight), start, length)
                if (word != null && word.first >= 0 && word.last < sentence.text.length) {
                    addStyle(
                        SpanStyle(textDecoration = TextDecoration.Underline, fontWeight = FontWeight.SemiBold),
                        start + word.first,
                        start + word.last + 1,
                    )
                }
            }
        }
    }
    return text to starts
}

private val SPEEDS = listOf(0.75f, 1f, 1.25f, 1.5f, 1.75f, 2f)
private val SLEEP_MINUTES = listOf(10, 20, 30, 45, 60)

@Composable
private fun ListenBar(
    listen: ListenState?,
    onPlayPause: () -> Unit,
    onSkip: (Int) -> Unit,
    onRate: (Float) -> Unit,
    rate: Float,
    voiceId: String?,
    loadVoices: suspend () -> List<TtsVoice>,
    onVoice: (String?) -> Unit,
    onSleep: (Int?) -> Unit,
    colors: ReaderColors,
) {
    var speedMenu by remember { mutableStateOf(false) }
    var sleepMenu by remember { mutableStateOf(false) }
    var voiceDialog by remember { mutableStateOf(false) }
    Surface(tonalElevation = 3.dp, shadowElevation = 6.dp) {
        Row(
            Modifier.fillMaxWidth().windowInsetsPadding(WindowInsets.navigationBars).padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            IconButton(onClick = { onSkip(-1) }) { Icon(Icons.Outlined.SkipPrevious, contentDescription = "Previous sentence") }
            FilledIconButton(onClick = onPlayPause) {
                Icon(
                    if (listen?.playing == true) Icons.Outlined.Pause else Icons.Outlined.PlayArrow,
                    contentDescription = if (listen?.playing == true) "Pause" else "Play",
                )
            }
            IconButton(onClick = { onSkip(1) }) { Icon(Icons.Outlined.SkipNext, contentDescription = "Next sentence") }
            Spacer(Modifier.weight(1f))
            Box {
                TextButton(onClick = { speedMenu = true }) { Text("${"%.2f".format(rate).trimEnd('0').trimEnd('.')}×") }
                DropdownMenu(expanded = speedMenu, onDismissRequest = { speedMenu = false }) {
                    for (speed in SPEEDS) {
                        DropdownMenuItem(text = { Text("$speed×") }, onClick = { speedMenu = false; onRate(speed) })
                    }
                }
            }
            IconButton(onClick = { voiceDialog = true }) { Icon(Icons.Outlined.RecordVoiceOver, contentDescription = "Voice") }
            Box {
                val sleepAt = listen?.sleepAt
                IconButton(onClick = { sleepMenu = true }) {
                    Icon(Icons.Outlined.Bedtime, contentDescription = "Sleep timer", tint = if (sleepAt != null) MaterialTheme.colorScheme.primary else colors.muted)
                }
                DropdownMenu(expanded = sleepMenu, onDismissRequest = { sleepMenu = false }) {
                    if (sleepAt != null) {
                        val minutesLeft = ((sleepAt - SystemClock.elapsedRealtime()) / 60_000).coerceAtLeast(0)
                        DropdownMenuItem(text = { Text("Off (${minutesLeft + 1} min left)") }, onClick = { sleepMenu = false; onSleep(null) })
                    }
                    for (minutes in SLEEP_MINUTES) {
                        DropdownMenuItem(text = { Text("$minutes minutes") }, onClick = { sleepMenu = false; onSleep(minutes) })
                    }
                }
            }
        }
    }
    if (voiceDialog) {
        val voices by produceState<List<TtsVoice>?>(null) { value = loadVoices() }
        AlertDialog(
            onDismissRequest = { voiceDialog = false },
            title = { Text("Voice") },
            text = {
                val list = voices
                if (list == null) {
                    Text("Loading voices…")
                } else {
                    LazyColumn(Modifier.heightIn(max = 420.dp)) {
                        item {
                            VoiceRow("Default system voice", "", voiceId == null) { voiceDialog = false; onVoice(null) }
                        }
                        itemsIndexed(list) { _, voice ->
                            VoiceRow(voice.name, voice.detail + if (voice.engine == io.bocr.android.tts.EngineKind.Neural) " · neural" else "", voiceId == voice.id) {
                                voiceDialog = false
                                onVoice(voice.id)
                            }
                        }
                    }
                }
            },
            confirmButton = { TextButton(onClick = { voiceDialog = false }) { Text("Close") } },
        )
    }
    LaunchedEffect(listen?.sleepAt) {
        // Recompose the menu label once a minute while a timer runs.
        while (listen?.sleepAt != null) delay(60_000)
    }
}

@Composable
private fun VoiceRow(name: String, detail: String, selected: Boolean, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().clickable(onClick = onClick).padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        RadioButton(selected = selected, onClick = onClick)
        Column(Modifier.weight(1f)) {
            Text(name, maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (detail.isNotBlank()) Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
    HorizontalDivider()
}

@Composable
private fun ReaderSettingsSheet(settings: ReaderSettings, onChange: ((ReaderSettings) -> ReaderSettings) -> Unit) {
    Column(Modifier.fillMaxWidth().windowInsetsPadding(WindowInsets.navigationBars).padding(horizontal = 24.dp).padding(bottom = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Text size · ${settings.fontSizeSp.toInt()}", style = MaterialTheme.typography.labelLarge)
        Slider(value = settings.fontSizeSp, onValueChange = { v -> onChange { it.copy(fontSizeSp = v) } }, valueRange = 12f..32f, steps = 19)
        Text("Line spacing · ${"%.1f".format(settings.lineSpacing)}", style = MaterialTheme.typography.labelLarge)
        Slider(value = settings.lineSpacing, onValueChange = { v -> onChange { it.copy(lineSpacing = v) } }, valueRange = 1.1f..2.2f)
        Text("Margins · ${settings.marginDp} dp", style = MaterialTheme.typography.labelLarge)
        Slider(value = settings.marginDp.toFloat(), onValueChange = { v -> onChange { it.copy(marginDp = v.toInt()) } }, valueRange = 8f..56f)
        Text("Theme", style = MaterialTheme.typography.labelLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (theme in ReaderTheme.entries) {
                FilterChip(
                    selected = settings.theme == theme,
                    onClick = { onChange { it.copy(theme = theme) } },
                    label = { Text(theme.name) },
                )
            }
        }
        val preview = readerColors(settings.theme, isSystemInDarkTheme())
        Surface(color = preview.background, shape = RoundedCornerShape(8.dp), modifier = Modifier.fillMaxWidth()) {
            Text(
                "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
                style = TextStyle(color = preview.text, fontSize = settings.fontSizeSp.sp, lineHeight = settings.lineSpacing.em, fontFamily = FontFamily.Serif),
                modifier = Modifier.padding(horizontal = settings.marginDp.dp.coerceAtMost(32.dp), vertical = 12.dp),
            )
        }
        Spacer(Modifier.width(1.dp))
    }
}
