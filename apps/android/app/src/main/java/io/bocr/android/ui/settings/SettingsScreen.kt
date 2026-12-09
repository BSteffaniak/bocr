package io.bocr.android.ui.settings

import android.app.Application
import android.content.ActivityNotFoundException
import android.content.Intent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Inventory2
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.ui.text.input.KeyboardCapitalization
import io.bocr.android.ui.common.TextInputDialog
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import io.bocr.android.BuildConfig
import io.bocr.android.ui.common.ConfirmDialog
import uniffi.bocr_mobile_ffi.VoiceFfi

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(onBack: () -> Unit, viewModel: SettingsViewModel = viewModel()) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val snackbar = remember { SnackbarHostState() }
    var removing by remember { mutableStateOf<VoiceFfi?>(null) }
    var writingNote by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { viewModel.messages.collect { snackbar.showSnackbar(it) } }
    LaunchedEffect(Unit) {
        viewModel.shares.collect { intent ->
            try {
                context.startActivity(intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            } catch (_: ActivityNotFoundException) {
                viewModel.message("No app can receive the file")
            }
        }
    }

    val pickArchive = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let(viewModel::importArchive)
    }
    val pickFolder = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        uri?.let(viewModel::importFolder)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Settings") },
                navigationIcon = {
                    IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, contentDescription = "Back") }
                },
            )
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Column(Modifier.padding(padding).fillMaxSize().verticalScroll(rememberScrollState())) {
            SectionTitle("Neural voices")
            Text(
                if (state.neuralAvailable) {
                    "Import a Piper/VITS or Kokoro voice pack (.zip, .tar.bz2, .tar.gz, or an unpacked folder). " +
                        "Voices run on this phone; nothing is downloaded."
                } else {
                    "This build has no neural speech engine. Listening uses the system voices."
                },
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = 16.dp),
            )
            Row(
                Modifier.fillMaxWidth().padding(16.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedButton(
                    enabled = state.neuralAvailable && !state.importing,
                    onClick = { pickArchive.launch(arrayOf("application/zip", "application/x-bzip2", "application/gzip", "application/x-tar", "application/octet-stream")) },
                ) {
                    Icon(Icons.Outlined.Inventory2, contentDescription = null, modifier = Modifier.size(18.dp))
                    Text("  Archive")
                }
                OutlinedButton(enabled = state.neuralAvailable && !state.importing, onClick = { pickFolder.launch(null) }) {
                    Icon(Icons.Outlined.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                    Text("  Folder")
                }
                if (state.importing) CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 2.dp)
            }
            for (voice in state.voices) {
                ListItem(
                    headlineContent = { Text(voice.name) },
                    supportingContent = {
                        Text(voice.kind + if (voice.speakers > 1u) " · ${voice.speakers} speakers" else "")
                    },
                    trailingContent = {
                        IconButton(onClick = { removing = voice }) { Icon(Icons.Outlined.Delete, contentDescription = "Remove ${voice.name}") }
                    },
                )
            }
            if (state.neuralAvailable && state.voices.isEmpty()) {
                Text(
                    "No voices installed.",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(horizontal = 16.dp),
                )
            }
            HorizontalDivider(Modifier.padding(vertical = 12.dp))
            SectionTitle("System voices")
            ListItem(
                headlineContent = { Text("Text-to-speech settings") },
                supportingContent = { Text("Install voices or change the default engine") },
                modifier = Modifier.padding(0.dp),
                trailingContent = {
                    OutlinedButton(onClick = {
                        try {
                            context.startActivity(Intent("com.android.settings.TTS_SETTINGS").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                        } catch (_: ActivityNotFoundException) {
                            viewModel.message("No text-to-speech settings on this device")
                        }
                    }) { Text("Open") }
                },
            )
            HorizontalDivider(Modifier.padding(vertical = 12.dp))
            SectionTitle("Scan diagnostics")
            ListItem(
                headlineContent = { Text("Record scan diagnostics") },
                supportingContent = {
                    Text("Keeps every photo, camera measurement and OCR result of each scan, to help tune capture. ${state.diagnosticsSummary}")
                },
                trailingContent = {
                    Switch(checked = state.diagnosticsEnabled, onCheckedChange = viewModel::setDiagnostics)
                },
            )
            if (viewModel.feedback.configured) {
                val feedback by viewModel.feedback.status.collectAsStateWithLifecycle()
                ListItem(
                    headlineContent = { Text("Sent automatically to ${viewModel.feedback.endpoint.removePrefix("https://")}") },
                    supportingContent = {
                        Text(
                            buildString {
                                append("Each scan goes to the dev machine once its pages are read. ")
                                when {
                                    feedback.sending -> append("Sending…")
                                    feedback.lastError != null -> append("Not sent: ${feedback.lastError}")
                                    feedback.waiting > 0 -> append("${feedback.waiting} waiting")
                                    feedback.lastSentAt != null -> append("All sent")
                                    else -> append("Nothing waiting")
                                }
                            },
                        )
                    },
                )
            }
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (viewModel.feedback.configured) {
                    OutlinedButton(enabled = !state.diagnosticsBusy, onClick = viewModel::sendFeedbackNow) { Text("Send now") }
                }
                OutlinedButton(enabled = !state.diagnosticsBusy, onClick = { writingNote = true }) { Text("Note") }
            }
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedButton(enabled = !state.diagnosticsBusy, onClick = viewModel::shareDiagnostics) { Text("Share") }
                OutlinedButton(enabled = !state.diagnosticsBusy, onClick = viewModel::clearDiagnostics) { Text("Delete") }
                if (state.diagnosticsBusy) CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 2.dp)
            }
            HorizontalDivider(Modifier.padding(vertical = 12.dp))
            SectionTitle("About")
            ListItem(
                headlineContent = { Text("bocr ${BuildConfig.VERSION_NAME}") },
                supportingContent = {
                    Text(
                        (
                            if (viewModel.feedback.configured) {
                                "Debug build: sends scan diagnostics to the paired dev machine on your Wi-Fi. " +
                                    "Release builds work fully offline.\n"
                            } else {
                                "Works fully offline: pages, text and voices never leave this phone.\n"
                            }
                            ) +
                            "OCR data: ${state.tessdata}",
                    )
                },
            )
        }
    }

    if (writingNote) {
        TextInputDialog(
            title = "Note for the developer",
            label = "What happened?",
            confirm = "Send",
            capitalization = KeyboardCapitalization.Sentences,
            onConfirm = { text -> if (text.isNotBlank()) viewModel.sendNote(text) },
            onDismiss = { writingNote = false },
        )
    }

    removing?.let { voice ->
        ConfirmDialog(
            title = "Remove ${voice.name}?",
            text = "Its files are deleted. You can import it again later.",
            confirm = "Remove",
            onConfirm = { viewModel.remove(voice.id) },
            onDismiss = { removing = null },
        )
    }
}

@Composable
private fun SectionTitle(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.titleSmall,
        color = MaterialTheme.colorScheme.primary,
        modifier = Modifier.padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 8.dp),
    )
}

