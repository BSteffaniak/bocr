package io.bocr.android.data

import android.content.Context
import android.util.Log
import java.io.File
import java.io.IOException

/**
 * The traineddata the app ships as assets (`fetchTessdata`), copied to `filesDir/tessdata`
 * because Tesseract reads files, not assets.
 */
object Tessdata {
    const val FAST_LANGUAGE = "eng_fast"
    const val BEST_LANGUAGE = "eng"
    private val FILES = listOf("$BEST_LANGUAGE.traineddata", "$FAST_LANGUAGE.traineddata")
    private const val TAG = "BocrTessdata"

    /**
     * Copies each traineddata that is missing or whose size differs from the asset.
     * Returns the directory, or null when the APK ships no traineddata.
     */
    fun install(context: Context): File? {
        val dir = File(context.filesDir, "tessdata")
        dir.mkdirs()
        var installed = 0
        for (name in FILES) {
            val asset = "tessdata/$name"
            val target = File(dir, name)
            val assetLength = try {
                // Stored uncompressed (noCompress), so the length is known.
                context.assets.openFd(asset).use { it.length }
            } catch (_: IOException) {
                // Compressed or missing: fall back to "copy when absent".
                if (!assetExists(context, asset)) {
                    Log.w(TAG, "tessdata.missing_asset name=$name")
                    continue
                }
                -1L
            }
            if (target.exists() && (assetLength < 0 || target.length() == assetLength)) {
                installed++
                continue
            }
            val partial = File(dir, "$name.part")
            context.assets.open(asset).use { input ->
                partial.outputStream().use { output -> input.copyTo(output, 1 shl 16) }
            }
            if (!partial.renameTo(target)) {
                partial.copyTo(target, overwrite = true)
                partial.delete()
            }
            Log.i(TAG, "tessdata.installed name=$name bytes=${target.length()}")
            installed++
        }
        return if (installed > 0) dir else null
    }

    private fun assetExists(context: Context, asset: String): Boolean =
        try {
            context.assets.open(asset).close()
            true
        } catch (_: IOException) {
            false
        }
}
