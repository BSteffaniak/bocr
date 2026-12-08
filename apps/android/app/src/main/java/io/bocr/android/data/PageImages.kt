package io.bocr.android.data

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.LruCache
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Decodes stored page JPEGs at the size they are shown (BitmapFactory with inSampleSize)
 * and keeps recent ones in memory. No image library: everything is a local file.
 */
object PageImages {
    private val cache = object : LruCache<String, Bitmap>(
        // A sixth of the heap, in KiB.
        (Runtime.getRuntime().maxMemory() / 1024 / 6).toInt(),
    ) {
        override fun sizeOf(key: String, value: Bitmap): Int = value.byteCount / 1024
    }

    private fun key(file: File, sampleSize: Int) = "${file.path}@${file.lastModified()}#$sampleSize"

    /** The largest power-of-two subsampling that keeps the image at least [reqWidth] wide. */
    fun sampleSizeFor(width: Int, height: Int, reqWidth: Int, reqHeight: Int = 0): Int {
        if (width <= 0 || height <= 0) return 1
        var sample = 1
        while (width / (sample * 2) >= reqWidth && (reqHeight <= 0 || height / (sample * 2) >= reqHeight)) {
            sample *= 2
        }
        return sample
    }

    /** Decodes [path] for display about [reqWidth] px wide; null if it is unreadable. */
    suspend fun load(path: String, reqWidth: Int): Bitmap? = withContext(Dispatchers.IO) {
        val file = File(path)
        if (!file.isFile) return@withContext null
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        val sample = sampleSizeFor(bounds.outWidth, bounds.outHeight, reqWidth.coerceAtLeast(1))
        val key = key(file, sample)
        cache.get(key)?.let { return@withContext it }
        val bitmap = BitmapFactory.decodeFile(
            path,
            BitmapFactory.Options().apply { inSampleSize = sample },
        ) ?: return@withContext null
        cache.put(key, bitmap)
        bitmap
    }
}
