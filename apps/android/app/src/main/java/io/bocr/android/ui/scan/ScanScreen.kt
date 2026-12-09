package io.bocr.android.ui.scan

import android.Manifest
import android.app.Application
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import android.view.MotionEvent
import android.view.ViewGroup
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.core.Animatable
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.FlashlightOff
import androidx.compose.material.icons.outlined.FlashlightOn
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import io.bocr.android.ui.common.CoverageBar
import io.bocr.android.ui.theme.StatusColors

private val Scrim = Color.Black.copy(alpha = 0.55f)

@Composable
fun ScanScreen(
    bookId: Long,
    targets: List<String>,
    onDone: () -> Unit,
    onReview: () -> Unit,
) {
    val context = LocalContext.current
    val app = context.applicationContext as Application
    val viewModel: ScanViewModel = viewModel(
        key = "scan-$bookId-${targets.joinToString(",")}",
        factory = viewModelFactory { initializer { ScanViewModel(app, bookId, targets) } },
    )
    val state by viewModel.state.collectAsStateWithLifecycle()
    val overlay by viewModel.overlay.collectAsStateWithLifecycle()
    val lifecycleOwner = LocalLifecycleOwner.current
    val view = LocalView.current

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED,
        )
    }
    var askedOnce by remember { mutableStateOf(false) }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        hasPermission = it
        askedOnce = true
    }
    LaunchedEffect(Unit) {
        if (!hasPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    // Keep the screen on and poll core events only while the screen is visible.
    DisposableEffect(lifecycleOwner) {
        view.keepScreenOn = true
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_START -> viewModel.setActive(true)
                Lifecycle.Event.ON_STOP -> viewModel.setActive(false)
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) viewModel.setActive(true)
        onDispose {
            view.keepScreenOn = false
            viewModel.setActive(false)
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }

    val finishAndLeave = {
        viewModel.finish()
        onDone()
    }
    BackHandler(onBack = finishAndLeave)

    val camera = remember { ScanCamera(context, viewModel) }
    DisposableEffect(camera) { onDispose { camera.shutdown() } }
    LaunchedEffect(camera) { viewModel.stillRequests.collect { camera.takeStill(it) } }
    LaunchedEffect(state.torch) { camera.setTorch(state.torch) }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        if (hasPermission) {
            AndroidView(
                factory = { ctx ->
                    PreviewView(ctx).apply {
                        layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                        implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                        setOnTouchListener { view, event ->
                            if (event.action == MotionEvent.ACTION_UP) {
                                camera.focusAt(meteringPointFactory.createPoint(event.x, event.y))
                                view.performClick()
                            }
                            true
                        }
                        camera.bind(
                            owner = lifecycleOwner,
                            previewView = this,
                            onReady = viewModel::setStillFormat,
                            onError = viewModel::cameraError,
                        )
                    }
                },
                modifier = Modifier.fillMaxSize(),
            )
            val density = LocalDensity.current
            val statusBar = WindowInsets.statusBars.getTop(density)
            val navBar = WindowInsets.navigationBars.getBottom(density)
            ScanOverlay(
                overlay,
                Modifier.fillMaxSize(),
                badgeTopInset = statusBar + with(density) { 96.dp.toPx() },
                badgeBottomInset = navBar + with(density) { 110.dp.toPx() },
            )
            // A short white flash for every photo taken, like a shutter.
            val flash = remember { Animatable(0f) }
            LaunchedEffect(state.shots) {
                if (state.shots > 0) {
                    flash.snapTo(0.55f)
                    flash.animateTo(0f, tween(durationMillis = 350))
                }
            }
            if (flash.value > 0f) {
                Box(Modifier.fillMaxSize().background(Color.White.copy(alpha = flash.value)))
            }
        } else {
            PermissionRationale(
                permanentlyDenied = askedOnce,
                onGrant = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                onSettings = {
                    context.startActivity(
                        Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null)),
                    )
                },
                modifier = Modifier.align(Alignment.Center),
            )
        }

        Column(Modifier.fillMaxWidth().windowInsetsPadding(WindowInsets.statusBars)) {
            TopControls(
                state = state,
                onFinish = finishAndLeave,
                onGrab = viewModel::grabNow,
                onTorch = { viewModel.setTorch(!state.torch) },
            )
            state.currentTarget?.let { target ->
                TargetBanner(
                    label = target,
                    position = state.targetIndex + 1,
                    total = state.targets.size,
                    onSkip = viewModel::skipTarget,
                    onClear = viewModel::clearTargets,
                )
            }
            AnimatedVisibility(visible = state.banner != null) {
                Surface(
                    color = StatusColors.Good,
                    contentColor = Color.White,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp).fillMaxWidth(),
                ) {
                    Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Outlined.Check, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text(state.banner.orEmpty(), fontWeight = FontWeight.SemiBold)
                    }
                }
            }
            Column(
                Modifier.fillMaxWidth().padding(top = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                for (chip in state.chips) {
                    val color = when (chip.tone) {
                        ChipTone.Good -> StatusColors.Good
                        ChipTone.Info -> Scrim
                        ChipTone.Warning -> StatusColors.Poor
                        ChipTone.Error -> StatusColors.Bad
                    }
                    Surface(color = color, contentColor = Color.White, shape = RoundedCornerShape(50)) {
                        Text(chip.text, modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp))
                    }
                }
            }
        }

        Column(
            Modifier.align(Alignment.BottomCenter).fillMaxWidth().background(Scrim)
                .windowInsetsPadding(WindowInsets.navigationBars),
        ) {
            val error = state.error
            when {
                state.starting -> StatusLine("Opening the book…")
                error != null -> StatusLine(error, StatusColors.Bad)
                overlay.regions.isEmpty() && hasPermission -> StatusLine(
                    if (state.currentTarget != null) "Show p. ${state.currentTarget} to the camera" else "Point at an open book — pages are captured automatically",
                )
                else -> guidance(overlay)?.let { line ->
                    StatusLine(
                        line.text,
                        when (line.tone) {
                            ChipTone.Good -> StatusColors.GoodOnDark
                            ChipTone.Warning -> StatusColors.Amber
                            ChipTone.Error -> StatusColors.Bad
                            ChipTone.Info -> Color.White
                        },
                        emphasized = line.tone == ChipTone.Good,
                    )
                }
            }
            CoverageBar(coverage = state.coverage, onClick = {
                viewModel.finish()
                onReview()
            })
        }
    }
}

@Composable
private fun TopControls(
    state: ScanState,
    onFinish: () -> Unit,
    onGrab: () -> Unit,
    onTorch: () -> Unit,
) {
    val iconColors = IconButtonDefaults.iconButtonColors(containerColor = Scrim, contentColor = Color.White)
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        FilledTonalButton(onClick = onFinish) {
            Icon(Icons.Outlined.Check, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Text("Finish")
        }
        Spacer(Modifier.weight(1f))
        if (state.pendingOcr > 0 || state.stillInFlight) {
            Surface(color = Scrim, contentColor = Color.White, shape = RoundedCornerShape(50)) {
                Row(Modifier.padding(horizontal = 10.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(Modifier.size(14.dp), color = StatusColors.Amber, strokeWidth = 2.dp)
                    Spacer(Modifier.width(6.dp))
                    Text(if (state.pendingOcr > 0) "${state.pendingOcr} processing" else "Capturing")
                }
            }
            Spacer(Modifier.width(8.dp))
        }
        IconButton(onClick = onTorch, colors = iconColors) {
            Icon(
                if (state.torch) Icons.Outlined.FlashlightOn else Icons.Outlined.FlashlightOff,
                contentDescription = if (state.torch) "Turn torch off" else "Turn torch on",
            )
        }
        Spacer(Modifier.width(4.dp))
        Button(onClick = onGrab, enabled = !state.starting && state.error == null && !state.stillInFlight) {
            Icon(Icons.Outlined.CameraAlt, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Text("Grab now")
        }
    }
}

@Composable
private fun TargetBanner(label: String, position: Int, total: Int, onSkip: () -> Unit, onClear: () -> Unit) {
    Surface(
        color = StatusColors.Info,
        contentColor = Color.White,
        shape = RoundedCornerShape(12.dp),
        modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp).fillMaxWidth(),
    ) {
        Row(Modifier.padding(start = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Outlined.Search, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text(
                if (total > 1) "Looking for p. $label ($position/$total)" else "Looking for p. $label",
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier.weight(1f),
            )
            if (position < total) TextButton(onClick = onSkip) { Text("Skip", color = Color.White) }
            TextButton(onClick = onClear) { Text("Stop", color = Color.White) }
        }
    }
}

@Composable
private fun StatusLine(text: String, color: Color = Color.White, emphasized: Boolean = false) {
    Text(
        text,
        color = color,
        style = if (emphasized) MaterialTheme.typography.titleMedium else MaterialTheme.typography.bodyMedium,
        fontWeight = if (emphasized) FontWeight.SemiBold else null,
        textAlign = TextAlign.Center,
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
    )
}

@Composable
private fun PermissionRationale(
    permanentlyDenied: Boolean,
    onGrant: () -> Unit,
    onSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier.padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Icon(Icons.Outlined.CameraAlt, contentDescription = null, tint = Color.White, modifier = Modifier.size(48.dp))
        Text(
            "bocr needs the camera to scan pages. Images stay on this phone.",
            color = Color.White,
            textAlign = TextAlign.Center,
        )
        Button(onClick = onGrant) { Text("Allow camera") }
        if (permanentlyDenied) {
            OutlinedButton(onClick = onSettings) { Text("Open app settings", color = Color.White) }
        }
    }
}
