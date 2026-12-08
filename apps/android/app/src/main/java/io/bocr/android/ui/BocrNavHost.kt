package io.bocr.android.ui

import android.net.Uri
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.navigation.NavHostController
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import io.bocr.android.BocrApplication
import io.bocr.android.MainActivity
import io.bocr.android.ui.library.LibraryScreen
import io.bocr.android.ui.page.PageDetailScreen
import io.bocr.android.ui.reader.ReaderScreen
import io.bocr.android.ui.review.ReviewScreen
import io.bocr.android.ui.scan.ScanScreen
import io.bocr.android.ui.settings.SettingsScreen

/** Routes and their builders. */
object Routes {
    const val LIBRARY = "library"
    const val SETTINGS = "settings"

    /** Scan [bookId]; [targets] are page labels to look for in order (targeted rescan). */
    fun scan(bookId: Long, targets: List<String> = emptyList()): String =
        if (targets.isEmpty()) "scan/$bookId" else "scan/$bookId?targets=${Uri.encode(targets.joinToString(","))}"

    fun review(bookId: Long) = "review/$bookId"
    fun page(bookId: Long, pageKey: Long) = "page/$bookId/$pageKey"
    fun reader(bookId: Long) = "reader/$bookId"
}

@Composable
fun BocrNavHost(
    pendingRoute: String?,
    onRouteTaken: () -> Unit,
    nav: NavHostController = rememberNavController(),
) {
    LaunchedEffect(pendingRoute) {
        val route = pendingRoute ?: return@LaunchedEffect
        onRouteTaken()
        if (route == MainActivity.ROUTE_LISTEN) {
            val book = BocrApplication.instance.listen.state.value.bookId ?: return@LaunchedEffect
            nav.navigate(Routes.reader(book)) { launchSingleTop = true }
        } else {
            runCatching { nav.navigate(route) }
        }
    }

    NavHost(navController = nav, startDestination = Routes.LIBRARY) {
        composable(Routes.LIBRARY) {
            LibraryScreen(
                onScan = { nav.navigate(Routes.scan(it)) },
                onReview = { nav.navigate(Routes.review(it)) },
                onRead = { nav.navigate(Routes.reader(it)) },
                onSettings = { nav.navigate(Routes.SETTINGS) },
            )
        }
        composable(
            "scan/{bookId}?targets={targets}",
            arguments = listOf(
                navArgument("bookId") { type = NavType.LongType },
                navArgument("targets") {
                    type = NavType.StringType
                    nullable = true
                    defaultValue = null
                },
            ),
        ) { entry ->
            val bookId = entry.arguments!!.getLong("bookId")
            val targets = entry.arguments?.getString("targets")
                ?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }
                ?: emptyList()
            ScanScreen(
                bookId = bookId,
                targets = targets,
                onDone = { nav.popBackStack() },
                onReview = {
                    nav.navigate(Routes.review(bookId)) {
                        popUpTo("scan/{bookId}?targets={targets}") { inclusive = true }
                    }
                },
            )
        }
        composable(
            "review/{bookId}",
            arguments = listOf(navArgument("bookId") { type = NavType.LongType }),
        ) { entry ->
            val bookId = entry.arguments!!.getLong("bookId")
            ReviewScreen(
                bookId = bookId,
                onBack = { nav.popBackStack() },
                onPage = { nav.navigate(Routes.page(bookId, it)) },
                onScan = { targets -> nav.navigate(Routes.scan(bookId, targets)) },
                onRead = { nav.navigate(Routes.reader(bookId)) },
            )
        }
        composable(
            "page/{bookId}/{pageKey}",
            arguments = listOf(
                navArgument("bookId") { type = NavType.LongType },
                navArgument("pageKey") { type = NavType.LongType },
            ),
        ) { entry ->
            val bookId = entry.arguments!!.getLong("bookId")
            PageDetailScreen(
                bookId = bookId,
                pageKey = entry.arguments!!.getLong("pageKey"),
                onBack = { nav.popBackStack() },
                onRescan = { label -> nav.navigate(Routes.scan(bookId, listOfNotNull(label))) },
            )
        }
        composable(
            "reader/{bookId}",
            arguments = listOf(navArgument("bookId") { type = NavType.LongType }),
        ) { entry ->
            val bookId = entry.arguments!!.getLong("bookId")
            ReaderScreen(
                bookId = bookId,
                onBack = { nav.popBackStack() },
                onScanPage = { label -> nav.navigate(Routes.scan(bookId, listOf(label))) },
                onReview = { nav.navigate(Routes.review(bookId)) },
            )
        }
        composable(Routes.SETTINGS) {
            SettingsScreen(onBack = { nav.popBackStack() })
        }
    }
}
