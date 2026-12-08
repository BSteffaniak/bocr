package io.bocr.android.ui.common

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.SaveAlt
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import io.bocr.android.BocrApplication
import io.bocr.android.data.ExportKind
import io.bocr.android.data.Exporter
import io.bocr.android.data.userMessage
import kotlinx.coroutines.launch

/** ACTION_CREATE_DOCUMENT with the MIME type chosen at launch time: input (file name, mime). */
class CreateTypedDocument : ActivityResultContract<Pair<String, String>, Uri?>() {
    override fun createIntent(context: Context, input: Pair<String, String>): Intent =
        Intent(Intent.ACTION_CREATE_DOCUMENT)
            .addCategory(Intent.CATEGORY_OPENABLE)
            .setType(input.second)
            .putExtra(Intent.EXTRA_TITLE, input.first)

    override fun parseResult(resultCode: Int, intent: Intent?): Uri? = intent?.data
}

/**
 * Picks a format, then saves it through the system "Save as" dialog or shares it.
 * [onMessage] reports the outcome.
 */
@Composable
fun ExportDialog(
    bookId: Long,
    title: String,
    onMessage: (String) -> Unit,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val repository = remember { BocrApplication.instance.repository }
    var busy by remember { mutableStateOf<ExportKind?>(null) }
    var pending by remember { mutableStateOf<ExportKind?>(null) }

    val saveAs = rememberLauncherForActivityResult(CreateTypedDocument()) { uri ->
        val kind = pending ?: return@rememberLauncherForActivityResult
        pending = null
        if (uri == null) return@rememberLauncherForActivityResult
        busy = kind
        scope.launch {
            val result = Exporter.exportToCache(context, repository, bookId, title, kind)
                .mapCatching { file -> Exporter.copyToUri(context, file, uri).getOrThrow() }
            busy = null
            onMessage(result.fold({ "Exported ${kind.label}" }, { it.userMessage }))
            if (result.isSuccess) onDismiss()
        }
    }

    AlertDialog(
        onDismissRequest = { if (busy == null) onDismiss() },
        title = { Text("Export “$title”") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                for (kind in ExportKind.entries) {
                    Row(
                        Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(Modifier.weight(1f)) {
                            Text(kind.label, style = MaterialTheme.typography.bodyLarge)
                            Text(
                                ".${kind.extension}",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        if (busy == kind) {
                            CircularProgressIndicator(Modifier.padding(12.dp).size(24.dp), strokeWidth = 2.dp)
                        } else {
                            IconButton(enabled = busy == null, onClick = {
                                pending = kind
                                saveAs.launch(Exporter.fileName(title, kind) to kind.mime)
                            }) { Icon(Icons.Outlined.SaveAlt, contentDescription = "Save ${kind.label}") }
                            IconButton(enabled = busy == null, onClick = {
                                busy = kind
                                scope.launch {
                                    val result = Exporter.exportToCache(context, repository, bookId, title, kind)
                                    busy = null
                                    result.fold(
                                        { context.startActivity(Exporter.shareIntent(context, it, kind)) },
                                        { onMessage(it.userMessage) },
                                    )
                                }
                            }) { Icon(Icons.Outlined.Share, contentDescription = "Share ${kind.label}") }
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(enabled = busy == null, onClick = onDismiss) { Text("Close") } },
    )
}
