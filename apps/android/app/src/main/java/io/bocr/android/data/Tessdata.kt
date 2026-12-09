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

    /**
     * Full pages are read with the fast (int8) model too: on real phone photos it was 2.2x
     * faster than `eng` (tessdata_best) with the same word error rate on the truth pages, and
     * reading speed is what keeps scanning feedback live.
     */
    const val BEST_LANGUAGE = "eng_fast"
    private val FILES = setOf("$BEST_LANGUAGE.traineddata", "$FAST_LANGUAGE.traineddata")
    private const val TAG = "BocrTessdata"

    /**
     * Copies each traineddata that is missing or whose size differs from the asset.
     * Returns the directory, or null when the APK ships no traineddata.
     */
    fun install(context: Context): File? {
        val dir = File(context.filesDir, "tessdata")
        dir.mkdirs()
        // Models earlier versions shipped (eng.traineddata, 15 MB) are no longer used.
        dir.listFiles { file -> file.name.endsWith(".traineddata") && file.name !in FILES }
            ?.forEach { stale ->
                if (stale.delete()) Log.i(TAG, "tessdata.removed name=${stale.name}")
            }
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
