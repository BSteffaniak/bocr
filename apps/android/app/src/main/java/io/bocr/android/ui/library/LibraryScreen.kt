package io.bocr.android.ui.library

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.MenuBook
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.DocumentScanner
import androidx.compose.material.icons.outlined.GridView
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Badge
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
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
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import io.bocr.android.ui.common.ConfirmDialog
import io.bocr.android.ui.common.ExportDialog
import io.bocr.android.ui.common.MessageState
import io.bocr.android.ui.common.PageImage
import io.bocr.android.ui.theme.StatusColors
import uniffi.bocr_mobile_ffi.BookSummaryFfi

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LibraryScreen(
    onScan: (Long) -> Unit,
    onReview: (Long) -> Unit,
    onRead: (Long) -> Unit,
    onSettings: () -> Unit,
    viewModel: LibraryViewModel = viewModel(),
) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val snackbar = remember { SnackbarHostState() }
    var creating by remember { mutableStateOf(false) }
    var renaming by remember { mutableStateOf<BookSummaryFfi?>(null) }
    var deleting by remember { mutableStateOf<BookSummaryFfi?>(null) }
    var exporting by remember { mutableStateOf<BookSummaryFfi?>(null) }

    LaunchedEffect(Unit) {
        viewModel.events.collect { event ->
            when (event) {
                is LibraryEvent.Message -> snackbar.showSnackbar(event.text)
                is LibraryEvent.OpenScan -> onScan(event.bookId)
            }
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Library") },
                actions = {
                    IconButton(onClick = onSettings) { Icon(Icons.Outlined.Settings, contentDescription = "Settings") }
                },
            )
        },
        floatingActionButton = {
            ExtendedFloatingActionButton(
                onClick = { creating = true },
                icon = { Icon(Icons.Outlined.Add, contentDescription = null) },
                text = { Text("New book") },
            )
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Box(Modifier.padding(padding).fillMaxSize()) {
            when {
                state.loading -> Unit
                state.error != null && state.books.isEmpty() -> MessageState(
                    title = "Couldn't open the library",
                    body = state.error,
                    action = "Retry",
                    onAction = viewModel::refresh,
                )
                state.books.isEmpty() -> MessageState(
                    title = "No books yet",
                    body = "Tap New book, then sweep your phone over the pages. " +
                        "bocr captures each page by itself — no shutter button.",
                )
                else -> LazyVerticalGrid(
                    columns = GridCells.Adaptive(minSize = 160.dp),
                    contentPadding = PaddingValues(12.dp, 12.dp, 12.dp, 96.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier.testTag("library-grid"),
                ) {
                    items(state.books, key = { it.book.id }) { summary ->
                        BookCard(
                            summary = summary,
                            onOpen = {
                                if (summary.pageCount == 0u) onScan(summary.book.id) else onRead(summary.book.id)
                            },
                            onScan = { onScan(summary.book.id) },
                            onReview = { onReview(summary.book.id) },
                            onRead = { onRead(summary.book.id) },
                            onRename = { renaming = summary },
                            onExport = { exporting = summary },
                            onDelete = { deleting = summary },
                        )
                    }
                }
            }
        }
    }

    if (creating) {
        BookDialog(
            title = "New book",
            confirm = "Start scanning",
            onConfirm = { title, author -> viewModel.create(title, author) },
            onDismiss = { creating = false },
        )
    }
    renaming?.let { summary ->
        BookDialog(
            title = "Edit book",
            confirm = "Save",
            initialTitle = summary.book.title,
            initialAuthor = summary.book.author.orEmpty(),
            onConfirm = { title, author -> viewModel.rename(summary.book.id, title, author) },
            onDismiss = { renaming = null },
        )
    }
    deleting?.let { summary ->
        ConfirmDialog(
            title = "Delete “${summary.book.title}”?",
            text = "All ${summary.pageCount} captured pages and their images are removed. This can't be undone.",
            confirm = "Delete",
            onConfirm = { viewModel.delete(summary.book.id) },
            onDismiss = { deleting = null },
        )
    }
    exporting?.let { summary ->
        ExportDialog(
            bookId = summary.book.id,
            title = summary.book.title,
            onMessage = viewModel::message,
            onDismiss = { exporting = null },
        )
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun BookCard(
    summary: BookSummaryFfi,
    onOpen: () -> Unit,
    onScan: () -> Unit,
    onReview: () -> Unit,
    onRead: () -> Unit,
    onRename: () -> Unit,
    onExport: () -> Unit,
    onDelete: () -> Unit,
) {
    var menu by remember { mutableStateOf(false) }
    Card(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .combinedClickable(onClick = onOpen, onLongClick = { menu = true }),
    ) {
        Box {
            PageImage(
                path = summary.coverImagePath,
                contentDescription = "Cover of ${summary.book.title}",
                modifier = Modifier.fillMaxWidth().aspectRatio(0.72f),
                displayWidth = 200.dp,
            )
            val problems = summary.missingCount + summary.issueCount
            if (problems > 0u) {
                Badge(
                    containerColor = StatusColors.Amber,
                    modifier = Modifier.align(Alignment.TopEnd).padding(8.dp),
                ) { Text("$problems to fix", modifier = Modifier.padding(horizontal = 4.dp)) }
            }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                DropdownMenuItem(text = { Text("Rename") }, onClick = { menu = false; onRename() })
                DropdownMenuItem(text = { Text("Export…") }, onClick = { menu = false; onExport() })
                DropdownMenuItem(text = { Text("Delete") }, onClick = { menu = false; onDelete() })
            }
        }
        Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
            Text(
                summary.book.title,
                style = MaterialTheme.typography.titleSmall,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
            summary.book.author?.let {
                Text(
                    it,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Spacer(Modifier.height(6.dp))
            Text(
                buildString {
                    append(if (summary.pageCount == 1u) "1 page" else "${summary.pageCount} pages")
                    if (summary.missingCount > 0u) append(" · ${summary.missingCount} missing")
                },
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (summary.progress > 0f) {
                LinearProgressIndicator(
                    progress = { summary.progress.coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth().padding(top = 6.dp),
                )
            }
        }
        Row(Modifier.fillMaxWidth().padding(bottom = 4.dp), horizontalArrangement = Arrangement.SpaceEvenly) {
            IconButton(onClick = onScan) { Icon(Icons.Outlined.DocumentScanner, contentDescription = "Scan") }
            IconButton(onClick = onReview) { Icon(Icons.Outlined.GridView, contentDescription = "Review pages") }
            IconButton(onClick = onRead) { Icon(Icons.AutoMirrored.Outlined.MenuBook, contentDescription = "Read") }
        }
    }
}

@Composable
private fun BookDialog(
    title: String,
    confirm: String,
    initialTitle: String = "",
    initialAuthor: String = "",
    onConfirm: (String, String?) -> Unit,
    onDismiss: () -> Unit,
) {
    var bookTitle by remember { mutableStateOf(initialTitle) }
    var author by remember { mutableStateOf(initialAuthor) }
    val focus = remember { FocusRequester() }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = bookTitle,
                    onValueChange = { bookTitle = it },
                    label = { Text("Title") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Words),
                    modifier = Modifier.fillMaxWidth().focusRequester(focus).testTag("book-title"),
                )
                OutlinedTextField(
                    value = author,
                    onValueChange = { author = it },
                    label = { Text("Author (optional)") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Words),
                    modifier = Modifier.fillMaxWidth().testTag("book-author"),
                )
            }
        },
        confirmButton = {
            TextButton(enabled = bookTitle.isNotBlank(), onClick = {
                onDismiss()
                onConfirm(bookTitle, author.ifBlank { null })
            }) { Text(confirm) }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
    LaunchedEffect(Unit) { runCatching { focus.requestFocus() } }
}

