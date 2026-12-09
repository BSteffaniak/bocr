package io.bocr.android

import android.app.Application
import android.util.Log
import io.bocr.android.data.BocrRepository
import io.bocr.android.data.Diagnostics
import io.bocr.android.data.FeedbackUploader
import io.bocr.android.data.ReaderPrefs
import io.bocr.android.data.Tessdata
import io.bocr.android.tts.ListenController
import uniffi.bocr_mobile_ffi.BocrApi
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob

class BocrApplication : Application() {
    lateinit var repository: BocrRepository
        private set
    lateinit var readerPrefs: ReaderPrefs
        private set
    lateinit var listen: ListenController
        private set
    lateinit var diagnostics: Diagnostics
        private set
    lateinit var feedback: FeedbackUploader
        private set

    /** Work that outlives any screen (uploads). */
    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    override fun onCreate() {
        super.onCreate()
        instance = this
        readerPrefs = ReaderPrefs(this)
        diagnostics = Diagnostics(this)
        feedback = FeedbackUploader(this, diagnostics, appScope)
        repository = BocrRepository(apiFactory = {
            // Runs on the IO dispatcher at the first core call.
            val tessdata = try {
                Tessdata.install(this)
            } catch (error: Exception) {
                Log.e(TAG, "tessdata.install_failed", error)
                null
            }
            val storage = File(noBackupFilesDir, "bocr").apply { mkdirs() }
            BocrApi(
                storageDir = storage.absolutePath,
                tessdataDir = tessdata?.absolutePath,
                fastLanguage = Tessdata.FAST_LANGUAGE,
                bestLanguage = Tessdata.BEST_LANGUAGE,
            ).also { it.setDiagnosticsDir(diagnostics.activeDir()) }
        })
        listen = ListenController(this, repository, readerPrefs)
        // Anything recorded while the dev machine was unreachable goes now.
        feedback.kick()
    }

    companion object {
        private const val TAG = "Bocr"
        lateinit var instance: BocrApplication
            private set
    }
}
