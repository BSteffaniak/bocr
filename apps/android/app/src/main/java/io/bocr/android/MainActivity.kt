package io.bocr.android

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.mutableStateOf
import io.bocr.android.ui.BocrNavHost
import io.bocr.android.ui.theme.BocrTheme

class MainActivity : ComponentActivity() {
    /** A route to open (debug builds: `am start --es route reader/1`), consumed by the nav host. */
    private val pendingRoute = mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null) takeRoute(intent)
        setContent {
            BocrTheme {
                BocrNavHost(
                    pendingRoute = pendingRoute.value,
                    onRouteTaken = { pendingRoute.value = null },
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        takeRoute(intent)
    }

    private fun takeRoute(intent: Intent?) {
        val route = intent?.getStringExtra(EXTRA_ROUTE) ?: return
        if (BuildConfig.DEBUG || route == ROUTE_LISTEN) pendingRoute.value = route
    }

    companion object {
        const val EXTRA_ROUTE = "route"

        /** The playback notification opens the book being listened to. */
        const val ROUTE_LISTEN = "listen"
    }
}
