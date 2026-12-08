package io.bocr.android.ui.theme

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext

private val LightColors = lightColorScheme(
    primary = Color(0xFF2F5D45),
    onPrimary = Color.White,
    primaryContainer = Color(0xFFB4EFC8),
    onPrimaryContainer = Color(0xFF002112),
    secondary = Color(0xFF7A5900),
    secondaryContainer = Color(0xFFFFDEA6),
    tertiary = Color(0xFF3B6470),
    background = Color(0xFFFBF8F2),
    surface = Color(0xFFFBF8F2),
)

private val DarkColors = darkColorScheme(
    primary = Color(0xFF98D4AD),
    onPrimary = Color(0xFF003822),
    primaryContainer = Color(0xFF15452F),
    onPrimaryContainer = Color(0xFFB4EFC8),
    secondary = Color(0xFFF2C062),
    secondaryContainer = Color(0xFF5C4200),
    tertiary = Color(0xFFA3CDDA),
    background = Color(0xFF15130F),
    surface = Color(0xFF15130F),
)

/** Scan overlay and status colors shared by Scan, Review and the coverage bar. */
object StatusColors {
    val Good = Color(0xFF2E9E5B)

    /** [Good] as text on the dark camera scrim. */
    val GoodOnDark = Color(0xFF6EE7A0)
    val Amber = Color(0xFFF2A900)
    val Poor = Color(0xFFE07A00)
    val Bad = Color(0xFFD93A3A)
    val Info = Color(0xFF3D8BFD)
    val Neutral = Color(0xFF9E9E9E)
}

@Composable
fun BocrTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val colors = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S ->
            if (darkTheme) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        darkTheme -> DarkColors
        else -> LightColors
    }
    MaterialTheme(colorScheme = colors, content = content)
}
