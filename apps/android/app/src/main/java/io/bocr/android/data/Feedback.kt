package io.bocr.android.data

import android.content.Context
import android.os.Build
import android.util.Log
import android.widget.Toast
import io.bocr.android.BuildConfig
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.net.URL
import java.net.URLEncoder
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocketFactory
import javax.net.ssl.X509TrustManager

/** Where the uploader stands, for Settings. */
data class FeedbackStatus(
    val sending: Boolean = false,
    /** Sessions and notes sent since the app started. */
    val sent: Int = 0,
    /** Sessions and notes waiting to be sent. */
    val waiting: Int = 0,
    val lastSentAt: Long? = null,
    val lastError: String? = null,
)

/**
 * Sends scan diagnostics and problem reports to the developer's machine (debug builds
 * paired by `scripts/android.sh share`, which bakes [BuildConfig.FEEDBACK_URL], the token
 * and the receiver certificate's SHA-256 into the APK). Release builds have no network
 * permission and no pairing, so this does nothing there.
 *
 * A scan session is sent once its OCR is done (the core writes `complete.json`), or once
 * it has been left unfinished for [STALE_MS]. Sent items are deleted from the phone;
 * unsent ones wait until the machine is reachable (next app start, next scan, "Send now").
 * The connection is TLS to exactly the paired certificate, with a bearer token.
 */
class FeedbackUploader(
    private val context: Context,
    private val diagnostics: Diagnostics,
    private val scope: CoroutineScope,
) {
    val configured: Boolean = BuildConfig.FEEDBACK_URL.isNotBlank()

    /** The paired machine, for display. */
    val endpoint: String = BuildConfig.FEEDBACK_URL

    private val _status = MutableStateFlow(FeedbackStatus())
    val status: StateFlow<FeedbackStatus> = _status.asStateFlow()

    private var job: Job? = null
    private var watchUntil = 0L

    /**
     * Sends whatever is ready. With [watchMs], keeps checking that long for sessions still
     * being read (call after a scan finishes).
     */
    @Synchronized
    fun kick(watchMs: Long = 0) {
        if (!configured || !diagnostics.enabled) return
        watchUntil = maxOf(watchUntil, System.currentTimeMillis() + watchMs)
        if (job?.isActive == true) return
        job = scope.launch(Dispatchers.IO) {
            while (true) {
                val unfinished = sendReady()
                if (!unfinished || System.currentTimeMillis() > watchUntil) break
                delay(WATCH_INTERVAL_MS)
            }
        }
    }

    /**
     * Records a problem report (what the user saw, the page and its shot images) and sends
     * it. Works whenever diagnostics are on; without pairing it waits to be shared from
     * Settings.
     */
    suspend fun note(
        text: String,
        screen: String,
        bookId: Long? = null,
        pageKey: Long? = null,
        label: String? = null,
        pageText: String? = null,
        images: List<String> = emptyList(),
    ) = withContext(Dispatchers.IO) {
        val root = diagnostics.dir() ?: return@withContext
        val dir = File(root, "notes/note-${System.currentTimeMillis()}").apply { mkdirs() }
        val attached = images.mapNotNull { path ->
            val source = File(path)
            if (!source.isFile) return@mapNotNull null
            source.copyTo(File(dir, "shot-${source.name}"), overwrite = true).name
        }
        val json = JSONObject()
            .put("text", text)
            .put("screen", screen)
            .put("created_at_ms", System.currentTimeMillis())
            .put("book_id", bookId)
            .put("page_key", pageKey)
            .put("label", label)
            .put("page_text", pageText)
            .put("images", org.json.JSONArray(attached))
        File(dir, "note.json").writeText(json.toString(2))
        kick()
    }

    /** One pass: sends each ready item. Returns whether sessions are still being read. */
    private fun sendReady(): Boolean {
        val root = diagnostics.dir() ?: return false
        val now = System.currentTimeMillis()
        val sessions = root.listFiles { file -> file.isDirectory && file.name.startsWith("session-") }.orEmpty()
        val ready = sessions.filter { File(it, "complete.json").exists() || now - lastModified(it) > STALE_MS }
        val notes = File(root, "notes").listFiles { file -> file.isDirectory }.orEmpty().toList()
        val items = (notes + ready).sortedBy { it.lastModified() }
        _status.update { it.copy(waiting = items.size) }
        for (item in items) {
            _status.update { it.copy(sending = true) }
            val error = runCatching { send(item, root) }.exceptionOrNull()
            if (error != null) {
                Log.w(TAG, "feedback.send_failed item=${item.name}", error)
                _status.update { it.copy(sending = false, lastError = describe(error)) }
                return false
            }
            item.deleteRecursively()
            _status.update {
                it.copy(
                    sending = false,
                    sent = it.sent + 1,
                    waiting = (it.waiting - 1).coerceAtLeast(0),
                    lastSentAt = System.currentTimeMillis(),
                    lastError = null,
                )
            }
            toast("Sent ${if (item.name.startsWith("note")) "your report" else "scan diagnostics"} to the dev machine")
        }
        return sessions.size > ready.size
    }

    private fun send(item: File, root: File) {
        val zip = File(context.cacheDir, "feedback-${item.name}.zip")
        try {
            ZipOutputStream(zip.outputStream().buffered()).use { out ->
                out.putNextEntry(ZipEntry("device.json"))
                out.write(deviceJson().toByteArray())
                out.closeEntry()
                item.walkTopDown().filter { it.isFile }.forEach { file ->
                    out.putNextEntry(ZipEntry(file.relativeTo(root).path))
                    file.inputStream().use { it.copyTo(out) }
                    out.closeEntry()
                }
            }
            val name = URLEncoder.encode("${item.name}.zip", "UTF-8")
            val connection = URL("${BuildConfig.FEEDBACK_URL}/upload?name=$name").openConnection() as HttpsURLConnection
            connection.sslSocketFactory = pinnedSocketFactory(BuildConfig.FEEDBACK_PIN)
            // The pinned certificate is the identity; the address is a LAN IP.
            connection.hostnameVerifier = javax.net.ssl.HostnameVerifier { _, _ -> true }
            connection.requestMethod = "POST"
            connection.doOutput = true
            connection.connectTimeout = CONNECT_TIMEOUT_MS
            connection.readTimeout = READ_TIMEOUT_MS
            connection.setFixedLengthStreamingMode(zip.length())
            connection.setRequestProperty("Authorization", "Bearer ${BuildConfig.FEEDBACK_TOKEN}")
            connection.setRequestProperty("Content-Type", "application/zip")
            try {
                connection.outputStream.use { out -> zip.inputStream().use { it.copyTo(out) } }
                val code = connection.responseCode
                if (code != 200) {
                    val body = (connection.errorStream ?: connection.inputStream)?.bufferedReader()?.readText().orEmpty()
                    throw IllegalStateException("the dev machine answered $code ${body.take(200)}")
                }
            } finally {
                connection.disconnect()
            }
        } finally {
            zip.delete()
        }
    }

    private fun deviceJson(): String = JSONObject()
        .put("model", "${Build.MANUFACTURER} ${Build.MODEL}")
        .put("android", Build.VERSION.RELEASE)
        .put("sdk", Build.VERSION.SDK_INT)
        .put("app_version", BuildConfig.VERSION_NAME)
        .put("app_version_code", BuildConfig.VERSION_CODE)
        .put("sent_at_ms", System.currentTimeMillis())
        .toString(2)

    private fun lastModified(dir: File): Long = dir.walkTopDown().maxOfOrNull { it.lastModified() } ?: dir.lastModified()

    private fun describe(error: Throwable): String = when (error) {
        is java.net.ConnectException, is java.net.SocketTimeoutException, is java.net.NoRouteToHostException ->
            "can't reach ${BuildConfig.FEEDBACK_URL} (same Wi-Fi? receiver running?)"
        is javax.net.ssl.SSLException -> "the dev machine's certificate doesn't match this build"
        else -> error.message ?: error.javaClass.simpleName
    }

    private fun toast(text: String) {
        scope.launch(Dispatchers.Main) { Toast.makeText(context, text, Toast.LENGTH_SHORT).show() }
    }

    companion object {
        private const val TAG = "BocrFeedback"
        private const val WATCH_INTERVAL_MS = 5_000L
        private const val STALE_MS = 10 * 60_000L
        private const val CONNECT_TIMEOUT_MS = 4_000
        private const val READ_TIMEOUT_MS = 120_000

        /** Trusts exactly the certificate whose DER SHA-256 is [pinHex], nothing else. */
        fun pinnedSocketFactory(pinHex: String): SSLSocketFactory {
            val expected = pinHex.lowercase().toByteArray()
            val trust = object : X509TrustManager {
                override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) =
                    throw CertificateException("client certificates are not accepted")

                override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {
                    val leaf = chain.firstOrNull() ?: throw CertificateException("no certificate")
                    val digest = MessageDigest.getInstance("SHA-256").digest(leaf.encoded)
                        .joinToString("") { "%02x".format(it) }.toByteArray()
                    if (expected.isEmpty() || !MessageDigest.isEqual(digest, expected)) {
                        throw CertificateException("certificate does not match the paired machine")
                    }
                }

                override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
            }
            return SSLContext.getInstance("TLS").apply { init(null, arrayOf(trust), SecureRandom()) }.socketFactory
        }
    }
}
