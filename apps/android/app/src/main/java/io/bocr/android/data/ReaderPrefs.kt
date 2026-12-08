package io.bocr.android.data

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class ReaderTheme { System, Light, Sepia, Dark }

/** Reader and listening preferences, kept in SharedPreferences. */
data class ReaderSettings(
    val fontSizeSp: Float = 19f,
    val lineSpacing: Float = 1.5f,
    val theme: ReaderTheme = ReaderTheme.System,
    val marginDp: Int = 20,
    val speechRate: Float = 1.0f,
    /** `system:<voice name>`, `neural:<voice id>[:<speaker>]`, or null for the default voice. */
    val voice: String? = null,
)

class ReaderPrefs(context: Context) {
    private val prefs = context.getSharedPreferences("reader", Context.MODE_PRIVATE)
    private val _settings = MutableStateFlow(read())
    val settings: StateFlow<ReaderSettings> = _settings.asStateFlow()

    private fun read(): ReaderSettings = ReaderSettings(
        fontSizeSp = prefs.getFloat("fontSizeSp", 19f),
        lineSpacing = prefs.getFloat("lineSpacing", 1.5f),
        theme = runCatching { ReaderTheme.valueOf(prefs.getString("theme", null) ?: "") }
            .getOrDefault(ReaderTheme.System),
        marginDp = prefs.getInt("marginDp", 20),
        speechRate = prefs.getFloat("speechRate", 1.0f),
        voice = prefs.getString("voice", null),
    )

    fun update(transform: (ReaderSettings) -> ReaderSettings) {
        val next = transform(_settings.value)
        prefs.edit()
            .putFloat("fontSizeSp", next.fontSizeSp)
            .putFloat("lineSpacing", next.lineSpacing)
            .putString("theme", next.theme.name)
            .putInt("marginDp", next.marginDp)
            .putFloat("speechRate", next.speechRate)
            .putString("voice", next.voice)
            .apply()
        _settings.value = next
    }
}
