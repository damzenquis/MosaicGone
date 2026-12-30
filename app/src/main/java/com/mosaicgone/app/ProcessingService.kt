package com.mosaicgone.app

import android.app.Notification
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import android.net.Uri
import com.mosaicgone.core.CancelledException
import com.mosaicgone.core.Timing
import kotlin.concurrent.thread

/** Keeps a job running while the screen is off or another app is open. */
class ProcessingService : Service() {

    enum class StartAction { NOTHING_TO_RUN, ALREADY_RUNNING, START_JOB }

    private var wakeLock: PowerManager.WakeLock? = null
    private var lastNotify = 0L
    @Volatile private var wakeRenewed = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        JobGuard.installCrashLog(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Resume in the notification: the job may be from before the app was closed
        val req = if (intent?.action == RESUME && !jobActive) JobStore.peek(this)?.let { j -> JobStore.request(j).also { prepare(it) } } else Jobs.request
        val action = startAction(req != null, jobActive)
        if (action == StartAction.NOTHING_TO_RUN && intent?.action != RESUME) {
            // restarted by the system after the app's process ended: nothing to resume, clear the old notification
            JobNotice.remove(this)
            stopSelf(startId)
            return START_NOT_STICKY
        }
        // every startForegroundService() must be answered with startForeground(), or Android ends the app
        JobNotice.createChannel(this)
        val type = if (Build.VERSION.SDK_INT >= 35) ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
        else ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        if (action == StartAction.ALREADY_RUNNING) {
            (Jobs.status.value as? JobStatus.Running ?: STARTING).let { startForeground(JobNotice.ID, JobNotice.running(this, it), type) }
            return START_NOT_STICKY
        }
        try {
            startForeground(JobNotice.ID, JobNotice.running(this, STARTING), type)
            JobNotice.removeResult(this)
        } catch (e: IllegalStateException) {
            // Android's time limit for background work is used up: only opening the app gives new time
            if (intent?.action != RESUME) throw e
            Jobs.status.value = JobStatus.Idle
            JobNotice.showResult(this, JobNotice.paused(this, "Paused. Open MosaicGone to continue.", inApp = true))
            stopSelf(startId)
            return START_NOT_STICKY
        }
        if (action == StartAction.NOTHING_TO_RUN) {
            // Resume, but the unfinished video is gone
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf(startId)
            return START_NOT_STICKY
        }
        wakeLock = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MosaicGone:job").apply { setReferenceCounted(false); acquire(WAKE_MS) }
        wakeRenewed = SystemClock.elapsedRealtime()

        jobActive = true
        thread(name = "mosaicgone-job") { runJob(req!!, startId) }
        return START_NOT_STICKY
    }

    private fun runJob(req: JobRequest, startId: Int) {
        val t0 = SystemClock.elapsedRealtime()
        val timing = Timing()
        JobGuard.jobStarted(applicationContext, req.displayName)
        // a continued video goes on in its own log file
        val earlier = if (req.resume || req.saveOnly) JobLog.earlier(applicationContext) else null
        // progress updates arrive from several threads: only one of them writes the log copy per 5 s
        val logCopyDue = JobGuard.Every(5000)
        lateinit var progress: JobProgress
        progress = JobProgress(applicationContext, timing) { st ->
            Jobs.status.value = st
            val now = SystemClock.elapsedRealtime()
            // the stay-awake request is short and renewed while the job makes progress, however long it takes
            if (now - wakeRenewed > WAKE_MS / 4) { wakeRenewed = now; if (jobActive && !Jobs.cancelRequested) wakeLock?.acquire(WAKE_MS) }
            if (now - lastNotify > 1000 && Jobs.stop != Stop.TIME_LIMIT) {
                lastNotify = now
                JobNotice.show(this, JobNotice.running(this, st))
            }
            // if Android ends the process, the next app start can still show what happened
            if (logCopyDue.due(now)) JobGuard.saveLog(applicationContext, progress.text())
        }
        var logName = "${req.displayName.substringBeforeLast('.').ifEmpty { "job" }}_log.txt"
        var warning: String? = null
        var compareAt: CompareAt? = null
        val result: Result<Pair<Uri, String>> = try {
            val runner = JobRunner(applicationContext, req, progress, timing)
            logName = runner.logName
            Result.success(runner.run()).also { warning = runner.warning; compareAt = runner.compareAt }
        } catch (e: Throwable) {
            Result.failure(e)
        }
        val error = result.exceptionOrNull()
        when (error) {
            null -> progress.log("Finished! Saved to ${result.getOrThrow().second}" + (warning?.let { "\nWarning: $it" } ?: ""))
            is JobPaused -> progress.log(error.message!!)
            is CancelledException -> progress.log("Cancelled.")
            else -> progress.log("ERROR: $error\n" + error.stackTraceToString().lines().take(12).joinToString("\n"))
        }
        // the full log as a .txt next to the user's downloads, linked from the result screen
        val logFile = try {
            JobLog.save(applicationContext, earlier, progress.text(), logName, unfinished = req.isVideo && JobStore.exists(applicationContext))
        } catch (e: Exception) {
            progress.log("Could not save the log file: ${e.message}")
            null
        }
        val final: JobStatus = when (error) {
            null -> result.getOrThrow().let { (uri, savedAs) ->
                JobStatus.Done(uri, req.isVideo, req.media, savedAs, (SystemClock.elapsedRealtime() - t0) / 1000, progress.log, logFile, warning, compareAt)
            }
            is JobPaused -> JobStatus.Paused(error.message!!, progress.log, logFile)
            is CancelledException -> JobStatus.Cancelled(progress.log, logFile)
            is OutOfMemoryError -> JobStatus.Failed(
                "Not enough memory. Try a smaller video size (Fine-tune → Video → Largest size) or a smaller photo.", progress.log, logFile,
            )
            else -> JobStatus.Failed(error.message ?: error.toString(), progress.log, logFile)
        }
        JobGuard.jobEnded(applicationContext)
        end(
            when (final) {
                is JobStatus.Done -> JobNotice.ended(this, (if (final.warning == null) "Finished! Saved to " else "Finished with a warning: saved to ") + final.savedAs)
                is JobStatus.Paused -> JobNotice.paused(this, final.message, inApp = Jobs.stop == Stop.TIME_LIMIT)
                is JobStatus.Failed -> JobNotice.ended(this, "Error: ${final.message}")
                else -> JobNotice.ended(this, "Cancelled")
            },
        )
        wakeLock?.let { if (it.isHeld) it.release() }
        // the service is done with this job before the screens hear of it: a job started from the result screen
        // then finds it free (and this stop only applies if no newer start came in)
        jobActive = false
        stopSelf(startId)
        Jobs.status.value = final
    }

    /** From the job's progress to how it ended: Android takes the first away with the service, the other is a new one. */
    private fun end(result: Notification) {
        stopForeground(STOP_FOREGROUND_REMOVE)
        JobNotice.showResult(this, result)
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        // Android 15 limits background media processing time and ends the app if the service is still there a few
        // seconds later. The AI step in progress can take longer than that, so the service stops now, not after it;
        // everything finished is already in the job's folder.
        if (Jobs.stop == Stop.NONE) Jobs.stop = Stop.TIME_LIMIT
        end(JobNotice.paused(this, JobPaused.text(Stop.TIME_LIMIT, 0, 0), inApp = true))
        stopSelf()
    }

    override fun onDestroy() {
        wakeLock?.let { if (it.isHeld) it.release() }
        super.onDestroy()
    }

    companion object {
        const val RESUME = "resume"
        private val STARTING = JobStatus.Running("Starting", 0, 0, -1, emptyList())
        private const val WAKE_MS = 30 * 60_000L
        /** a job's thread is running and has not finished its wind-down (notification, wake lock, service stop) */
        @Volatile private var jobActive = false

        /** What a start request does: run [Jobs.request], or (no request, or a job still running) only acknowledge it. */
        fun startAction(hasRequest: Boolean, jobActive: Boolean) = when {
            !hasRequest -> StartAction.NOTHING_TO_RUN
            jobActive -> StartAction.ALREADY_RUNNING
            else -> StartAction.START_JOB
        }

        private fun prepare(req: JobRequest) {
            Jobs.request = req
            Jobs.stop = Stop.NONE
            JobNotice.askedAt = 0
            Jobs.preview.value = null
            Jobs.status.value = STARTING
        }

        fun start(ctx: Context, req: JobRequest) {
            prepare(req)
            ctx.startForegroundService(Intent(ctx, ProcessingService::class.java))
        }
    }
}
