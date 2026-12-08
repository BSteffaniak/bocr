package io.bocr.android.tts

import android.app.PendingIntent
import android.content.Intent
import android.os.Looper
import androidx.annotation.OptIn
import androidx.media3.common.MediaItem
import androidx.media3.common.MediaMetadata
import androidx.media3.common.Player
import androidx.media3.common.SimpleBasePlayer
import androidx.media3.common.util.UnstableApi
import androidx.media3.session.MediaSession
import androidx.media3.session.MediaSessionService
import com.google.common.util.concurrent.Futures
import com.google.common.util.concurrent.ListenableFuture
import io.bocr.android.BocrApplication
import io.bocr.android.MainActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

/**
 * Background listening: a media session over [ListenController], so playback continues
 * with the screen off and shows lock-screen / notification controls. Media3 runs it in
 * the foreground while playing.
 */
class PlaybackService : MediaSessionService() {
    private var session: MediaSession? = null
    private var player: ListenPlayer? = null

    @OptIn(UnstableApi::class)
    override fun onCreate() {
        super.onCreate()
        val controller = (application as BocrApplication).listen
        val listenPlayer = ListenPlayer(controller)
        player = listenPlayer
        val open = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java)
                .putExtra(MainActivity.EXTRA_ROUTE, MainActivity.ROUTE_LISTEN)
                .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        session = MediaSession.Builder(this, listenPlayer).setSessionActivity(open).build()
    }

    override fun onGetSession(controllerInfo: MediaSession.ControllerInfo): MediaSession? = session

    override fun onTaskRemoved(rootIntent: Intent?) {
        if (player?.playWhenReady != true) stopSelf()
    }

    override fun onDestroy() {
        session?.release()
        session = null
        player?.dispose()
        player = null
        super.onDestroy()
    }
}

/** A media3 Player whose state mirrors [ListenController]; commands go back to it. */
@OptIn(UnstableApi::class)
class ListenPlayer(private val controller: ListenController) : SimpleBasePlayer(Looper.getMainLooper()) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    init {
        scope.launch {
            controller.state
                .map { Triple(it.playing, it.bookId, it.current) to it.finished }
                .distinctUntilChanged()
                .collect { invalidateState() }
        }
    }

    override fun getState(): State {
        val listen = controller.state.value
        val commands = Player.Commands.Builder()
            .addAll(
                Player.COMMAND_PLAY_PAUSE,
                Player.COMMAND_STOP,
                Player.COMMAND_SEEK_TO_NEXT,
                Player.COMMAND_SEEK_TO_PREVIOUS,
                Player.COMMAND_GET_CURRENT_MEDIA_ITEM,
                Player.COMMAND_GET_METADATA,
                Player.COMMAND_GET_TIMELINE,
            )
            .build()
        val builder = State.Builder().setAvailableCommands(commands)
        val bookId = listen.bookId
        if (bookId == null || listen.segmentCount == 0) {
            return builder.setPlaybackState(Player.STATE_IDLE).build()
        }
        val sentence = controller.currentSegment?.text?.take(120)
        val item = MediaItemData.Builder("book-$bookId")
            .setMediaItem(MediaItem.Builder().setMediaId("book-$bookId").build())
            .setMediaMetadata(
                MediaMetadata.Builder()
                    .setTitle(listen.title)
                    .setArtist(listen.author)
                    .setSubtitle(sentence)
                    .build(),
            )
            .build()
        return builder
            .setPlaylist(listOf(item))
            .setPlayWhenReady(listen.playing, Player.PLAY_WHEN_READY_CHANGE_REASON_USER_REQUEST)
            .setPlaybackState(if (listen.finished) Player.STATE_ENDED else Player.STATE_READY)
            .build()
    }

    override fun handleSetPlayWhenReady(playWhenReady: Boolean): ListenableFuture<*> {
        if (playWhenReady) controller.play() else controller.pause()
        return Futures.immediateVoidFuture()
    }

    override fun handleStop(): ListenableFuture<*> {
        controller.pause()
        return Futures.immediateVoidFuture()
    }

    override fun handleSeek(mediaItemIndex: Int, positionMs: Long, seekCommand: Int): ListenableFuture<*> {
        when (seekCommand) {
            Player.COMMAND_SEEK_TO_NEXT, Player.COMMAND_SEEK_TO_NEXT_MEDIA_ITEM -> controller.skip(1)
            Player.COMMAND_SEEK_TO_PREVIOUS, Player.COMMAND_SEEK_TO_PREVIOUS_MEDIA_ITEM -> controller.skip(-1)
        }
        return Futures.immediateVoidFuture()
    }

    fun dispose() {
        scope.cancel()
        release()
    }
}
