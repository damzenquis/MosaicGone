package com.mosaicgone.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.SystemClock
import kotlin.concurrent.thread

/** The job's notification: its progress with Pause and Cancel, or the paused video with Resume and Cancel. */
object JobNotice {
    /** the progress: belongs to the service */
    const val ID = 1
    /**
     * How the job ended. Not the same one: when a service lets go of its notification, Android shows that once more a
     * moment later, and would sometimes put "Saving" back over "Finished", for good.
     */
    private const val RESULT_ID = 2
    private const val CHANNEL = "job"
    /** how long "Cancel this video?" waits for an answer while the job goes on */
    private const val ASK_MS = 30_000L

    /** when Cancel was tapped (0 = not waiting for an answer) */
    @Volatile var askedAt = 0L

    private fun manager(ctx: Context) = ctx.getSystemService(NotificationManager::class.java)

    /** Not among the silent ones, which Android shows folded up, without their buttons; but it makes no sound either. */
    fun createChannel(ctx: Context) = manager(ctx).run {
        deleteNotificationChannel("jobs") // up to 0.6.1
        createNotificationChannel(NotificationChannel(CHANNEL, "Processing", NotificationManager.IMPORTANCE_DEFAULT).apply { setSound(null, null); enableVibration(false); setShowBadge(false) })
    }

    fun show(ctx: Context, n: Notification) = manager(ctx).notify(ID, n)

    fun showResult(ctx: Context, n: Notification) = manager(ctx).notify(RESULT_ID, n)

    fun removeResult(ctx: Context) = manager(ctx).cancel(RESULT_ID)

    fun remove(ctx: Context) { manager(ctx).cancel(ID); removeResult(ctx) }

    fun running(ctx: Context, st: JobStatus.Running): Notification {
        val step = Step.of(st.step)
        val percent = Step.percent(step, st.done, st.total)?.toInt()
        val b = builder(ctx, "", ongoing = true)
        val stop = Jobs.stop
        when {
            stop != Stop.NONE -> return b.setContentTitle(if (stop == Stop.PAUSE) "Pausing…" else if (stop == Stop.DISCARD) "Cancelling…" else "Stopping after this step…").setProgress(0, 0, true).build()
            askedAt > 0 && SystemClock.elapsedRealtime() - askedAt < ASK_MS -> ask(ctx, b, "Keep going", null)
            else -> {
                askedAt = 0
                b.setContentTitle(step.title + if (percent != null) ", $percent%" else "")
                if (step != Step.SAVE) {
                    if (Jobs.request?.isVideo == true) b.addAction(action(ctx, "Pause", JobActions.PAUSE))
                    b.addAction(action(ctx, "Cancel", if (Jobs.request?.isVideo == true) JobActions.ASK else JobActions.DISCARD))
                }
            }
        }
        return b.setProgress(100, percent ?: 0, percent == null || step == Step.SAVE).build()
    }

    /** [inApp]: only the open app may continue the job (Android's time limit was reached) */
    fun paused(ctx: Context, text: String, inApp: Boolean, asking: Boolean = false): Notification {
        val b = builder(ctx, text, ongoing = false).setAutoCancel(false)
        if (asking) return ask(ctx, b, "Keep it", text, inApp).build()
        val resume = if (inApp) PendingIntent.getActivity(ctx, 1, Intent(ctx, MainActivity::class.java).setAction(MainActivity.RESUME).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP), FLAGS)
        else PendingIntent.getForegroundService(ctx, 1, Intent(ctx, ProcessingService::class.java).setAction(ProcessingService.RESUME), FLAGS)
        return b.addAction(Notification.Action.Builder(null, "Resume", resume).build()).addAction(action(ctx, "Cancel", JobActions.ASK, text, inApp)).build()
    }

    fun ended(ctx: Context, text: String): Notification = builder(ctx, text, ongoing = false).build()

    private fun ask(ctx: Context, b: Notification.Builder, keep: String, text: String?, inApp: Boolean = false) = b
        .setContentTitle("Cancel this video?")
        .setContentText("Its finished part is deleted. Your original stays.")
        .setStyle(Notification.BigTextStyle().bigText("Its finished part is deleted. Your original stays."))
        .addAction(action(ctx, "Yes, cancel", JobActions.DISCARD)).addAction(action(ctx, keep, JobActions.KEEP, text, inApp))

    private fun builder(ctx: Context, text: String, ongoing: Boolean): Notification.Builder {
        val open = PendingIntent.getActivity(ctx, 0, Intent(ctx, RunActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), FLAGS)
        return Notification.Builder(ctx, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_mosaic)
            .setContentTitle(text.substringBefore(". "))
            .setContentText(text.substringAfter(". ", ""))
            .setStyle(if (ongoing) null else Notification.BigTextStyle().bigText(text.substringAfter(". ", "")))
            .setContentIntent(open)
            .setOngoing(ongoing)
            .setAutoCancel(!ongoing)
            .setOnlyAlertOnce(true)
    }

    private fun action(ctx: Context, title: String, what: String, text: String? = null, inApp: Boolean = false): Notification.Action {
        val i = Intent(ctx, JobActions::class.java).setAction(what).putExtra(JobActions.TEXT, text).putExtra(JobActions.IN_APP, inApp)
        return Notification.Action.Builder(null, title, PendingIntent.getBroadcast(ctx, 0, i, FLAGS)).build()
    }

    private const val FLAGS = PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
}

/** The notification's buttons, for the running job or (also after the app was closed) the paused one. Resume starts the service itself. */
class JobActions : BroadcastReceiver() {
    override fun onReceive(ctx: Context, intent: Intent) {
        val busy = Jobs.isBusy
        val text = intent.getStringExtra(TEXT)
        val inApp = intent.getBooleanExtra(IN_APP, false)
        when (intent.action) {
            PAUSE -> if (busy && Jobs.stop == Stop.NONE) Jobs.stop = Stop.PAUSE
            ASK -> if (busy) JobNotice.askedAt = SystemClock.elapsedRealtime() else if (text != null) return JobNotice.showResult(ctx, JobNotice.paused(ctx, text, inApp, asking = true))
            KEEP -> if (busy) JobNotice.askedAt = 0 else if (text != null) return JobNotice.showResult(ctx, JobNotice.paused(ctx, text, inApp))
            DISCARD -> if (busy) { if (Jobs.stop == Stop.NONE) Jobs.stop = Stop.DISCARD } else {
                JobNotice.remove(ctx)
                val done = goAsync()
                thread { try { JobStore.discard(ctx) } finally { Jobs.status.value = JobStatus.Idle; done.finish() } }
                return
            }
        }
        // show the answer at once: the job's next progress can take seconds
        (Jobs.status.value as? JobStatus.Running)?.let { JobNotice.show(ctx, JobNotice.running(ctx, it)) }
    }

    companion object {
        const val PAUSE = "pause"
        const val ASK = "ask"
        const val KEEP = "keep"
        const val DISCARD = "discard"
        const val TEXT = "text"
        const val IN_APP = "in_app"
    }
}
