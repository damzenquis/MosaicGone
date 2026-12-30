package com.mosaicgone.app

import android.content.Intent
import android.os.Bundle
import android.view.View
import android.widget.LinearLayout
import android.widget.MediaController
import android.widget.TextView
import android.widget.VideoView
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.isVisible
import androidx.core.view.updateLayoutParams
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** The running job (its newest finished frame, progress, Stop) and then its result. */
class RunActivity : AppCompatActivity() {

    private lateinit var preview: RevealView
    private lateinit var compare: CompareView
    private lateinit var video: VideoView
    private var shownResult: JobStatus.Done? = null
    private var stopWindow: android.app.Dialog? = null
    private var logFile: LogFile? = null
    private var sourceShown = false

    private fun <T : View> v(id: Int): T = findViewById(id)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_run)
        Insets.apply(v(R.id.screen), v(R.id.header))
        preview = v(R.id.preview)
        compare = v(R.id.compare)
        video = v(R.id.video)
        // the picture: what is left of the screen's height, but never so tall that the rest is out of sight
        v<View>(R.id.stage).updateLayoutParams {
            height = (resources.configuration.screenHeightDp * 0.42f).toInt().coerceIn(180, 420).let { (it * resources.displayMetrics.density).toInt() }
        }
        Wide.split(v<LinearLayout>(R.id.screen).getChildAt(1) as LinearLayout, v(R.id.stage), v(R.id.viewChoice))
        v<TextView>(R.id.title).text = Jobs.request?.displayName ?: getString(R.string.app_name)
        v<View>(R.id.backBtn).setOnClickListener { goBack() }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) { override fun handleOnBackPressed() = goBack() })
        v<View>(R.id.againBtn).setOnClickListener { goBack() }
        v<View>(R.id.details).setOnClickListener { details(!v<View>(R.id.detailsBody).isVisible) }
        details(savedInstanceState?.getBoolean("details") == true)
        v<View>(R.id.logLink).apply {
            setOnClickListener { logFile?.let { openLog(it) } }
            setOnLongClickListener { logFile?.let { shareLog(it) }; true }
        }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch { Jobs.status.collect { render(it) } }
                // stopped in the notification
                launch { Jobs.stopping.collect { if (Jobs.isBusy) render(Jobs.status.value) } }
                launch { Jobs.preview.collect { if (shownResult == null && it != null) { sourceShown = true; preview.push(it) } } }
            }
        }
        // until the first frame is finished: the file itself
        Jobs.request?.let { r ->
            lifecycleScope.launch {
                val b = withContext(Dispatchers.IO) {
                    runCatching { if (r.isVideo) Media.videoFrame(this@RunActivity, r.media, (r.opt.startTime * 1e6).toLong() + 1_000_000, SIDE, quick = true) else Media.decodeBitmap(this@RunActivity, r.media, maxSide = SIDE) }.getOrNull()
                }
                if (!sourceShown && shownResult == null) preview.set(b)
            }
        }
    }

    override fun onSaveInstanceState(out: Bundle) {
        super.onSaveInstanceState(out)
        out.putBoolean("details", v<View>(R.id.detailsBody).isVisible)
    }

    /** To the start page (also when this screen was opened from the notification). A running job goes on. */
    private fun goBack() {
        if (!Jobs.isBusy) Jobs.status.value = JobStatus.Idle else home()
    }

    private fun home() {
        if (isFinishing) return
        startActivity(Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP))
        finish()
    }

    private fun details(open: Boolean) {
        v<View>(R.id.detailsBody).isVisible = open
        v<View>(R.id.detailsArrow).rotation = if (open) 180f else 0f
    }

    // ------------------------------------------------------------------ stopping

    private fun stop(how: Stop) {
        if (!Jobs.isBusy) return
        Jobs.stop = how
    }

    private fun askStop() {
        if (Jobs.request?.isVideo != true) return stop(Stop.DISCARD)
        stopWindow = Sheet.show(
            this, "Stop this video?", "It keeps running while you choose.",
            listOf(
                Sheet.Choice("Keep going", "Back to the progress", main = true) {},
                Sheet.Choice("Save what's done", "Stop and get the finished part as a video") { stop(Stop.SAVE) },
                Sheet.Choice("Discard", "Deletes this job. Your original stays.") { stop(Stop.DISCARD) },
            ),
        )
    }

    // ------------------------------------------------------------------ the result's files

    /** results keep the source's format (JPEG/PNG/WebP/GIF/MP4) */
    private fun resultType(d: JobStatus.Done) = contentResolver.getType(d.result) ?: if (d.isVideo) "video/mp4" else "image/*"

    private fun share(d: JobStatus.Done) {
        val send = Intent(Intent.ACTION_SEND).setType(resultType(d)).putExtra(Intent.EXTRA_STREAM, d.result).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, "Share result"))
    }

    private fun open(d: JobStatus.Done) {
        val view = Intent(Intent.ACTION_VIEW).setDataAndType(d.result, resultType(d)).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        runCatching { startActivity(view) }
    }

    private fun openLog(f: LogFile) {
        val view = Intent(Intent.ACTION_VIEW).setDataAndType(f.uri, "text/plain").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            startActivity(view)
        } catch (e: android.content.ActivityNotFoundException) {
            shareLog(f) // no text viewer installed
        }
    }

    private fun shareLog(f: LogFile) {
        val send = Intent(Intent.ACTION_SEND).setType("text/plain")
            .putExtra(Intent.EXTRA_STREAM, f.uri)
            .putExtra(Intent.EXTRA_SUBJECT, f.name)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, "Share log"))
    }

    // ------------------------------------------------------------------ what is shown

    private fun fmt(sec: Long) = if (sec >= 3600) "%d:%02d:%02d".format(sec / 3600, sec / 60 % 60, sec % 60) else "%d:%02d".format(sec / 60, sec % 60)

    private fun left(sec: Long) = when {
        sec < 0 -> ""
        sec < 60 -> "Less than 1 min left"
        sec < 90 * 60 -> "About ${(sec + 30) / 60} min left"
        else -> "About ${"%.1f".format(java.util.Locale.US, sec / 3600.0)} h left"
    }

    private fun buttons(left: String?, onLeft: () -> Unit, right: String? = null, onRight: () -> Unit = {}) {
        v<MaterialButton>(R.id.leftBtn).apply { text = left; isVisible = left != null; isEnabled = true; setOnClickListener { onLeft() } }
        v<MaterialButton>(R.id.rightBtn).apply { text = right; isVisible = right != null; setOnClickListener { onRight() } }
        v<View>(R.id.gap).isVisible = left != null && right != null
    }

    private fun render(s: JobStatus) {
        val running = s is JobStatus.Running
        if (!running) { stopWindow?.dismiss(); stopWindow = null } // nothing left to stop
        v<View>(R.id.running).isVisible = running
        v<View>(R.id.againBtn).isVisible = s is JobStatus.Done
        val step = v<TextView>(R.id.step)
        val message = v<TextView>(R.id.message)
        fun ended(title: String, text: String, log: List<String>, file: LogFile?) {
            step.text = title
            message.text = text
            v<TextView>(R.id.log).text = log.takeLast(40).joinToString("\n")
            showLogLink(file)
        }
        fun retry() = Jobs.request?.takeIf { it.isVideo && !it.saveOnly }
        when (s) {
            is JobStatus.Idle -> home()
            is JobStatus.Running -> {
                val st = Step.of(s.step)
                val p = Step.percent(st, s.done, s.total)
                v<TextView>(R.id.percent).text = "${(p ?: 0.0).toInt()}%"
                v<TileBar>(R.id.bar).percent = p
                // the search is the short part: its own time left would look like the whole job's
                v<TextView>(R.id.eta).text = if (st == Step.CLEAN) left(s.etaSec) else ""
                v<TextView>(R.id.count).text = if (s.total > 1) "Frame ${s.done} of ${s.total}" else ""
                step.text = st.title
                message.text = when {
                    Jobs.request?.isVideo != true -> "You can leave the app while it works."
                    st == Step.FIND -> "First every frame is searched, then the mosaic is cleaned. The time left shows once cleaning starts."
                    else -> "Saved as it goes. You can leave the app or lock the phone."
                }
                v<TextView>(R.id.log).text = s.log.takeLast(24).joinToString("\n")
                showLogLink(null)
                val stop = Jobs.stop
                val label = when (stop) { Stop.NONE -> R.string.stop; Stop.DISCARD -> R.string.cancelling; Stop.PAUSE -> R.string.pausing; else -> R.string.stopping }
                val pause = stop == Stop.NONE && Jobs.request?.isVideo == true && st != Step.SAVE
                buttons(getString(label), ::askStop, if (pause) getString(R.string.pause) else null) { stop(Stop.PAUSE) }
                v<View>(R.id.leftBtn).isEnabled = stop == Stop.NONE
            }
            is JobStatus.Done -> {
                v<TextView>(R.id.title).setText(R.string.done)
                ended(s.savedAs.substringAfterLast('/'), "Saved to ${s.savedAs.substringBeforeLast('/')}, took ${fmt(s.seconds)}", s.log, s.logFile)
                v<TextView>(R.id.warning).apply { text = s.warning; isVisible = s.warning != null }
                buttons(getString(R.string.open), { open(s) }, getString(R.string.share), { share(s) })
                showResult(s)
            }
            is JobStatus.Failed -> {
                ended("Something went wrong", s.message, s.log, s.logFile)
                buttons(getString(R.string.back), ::goBack)
            }
            // the start page has a card to continue it later
            is JobStatus.Paused -> {
                ended("Paused", s.message, s.log, s.logFile)
                val r = retry()
                buttons(getString(R.string.back), ::goBack, r?.let { getString(R.string.resume) }) { ProcessingService.start(this, r!!.copy(resume = true)) }
            }
            is JobStatus.Cancelled -> goBack()
        }
    }

    private fun showLogLink(f: LogFile?) {
        logFile = f
        v<View>(R.id.logHint).isVisible = f != null
        v<TextView>(R.id.logLink).apply {
            isVisible = f != null
            if (f != null) text = android.text.SpannableString(f.name).apply { setSpan(android.text.style.UnderlineSpan(), 0, length, 0) }
        }
    }

    private fun showResult(d: JobStatus.Done) {
        if (shownResult == d) return
        shownResult = d
        if (d.isVideo) {
            Segments(this, listOf("compare" to getString(R.string.compare), "play" to getString(R.string.play)), v(R.id.viewChoice)) { play(d, it == "play") }
        }
        lifecycleScope.launch {
            val (before, after) = withContext(Dispatchers.IO) {
                fun pic(source: Boolean) = runCatching {
                    val uri = if (source) d.source else d.result
                    if (!d.isVideo) Media.decodeBitmap(this@RunActivity, uri, maxSide = SIDE)
                    else d.compareAt?.let { Media.videoFrame(this@RunActivity, uri, if (source) it.source else it.result, SIDE) }
                }.getOrNull()
                pic(true) to pic(false)
            }
            if (after == null) { if (d.isVideo) play(d, true); return@launch }
            compare.before = before
            compare.after = after
            preview.isVisible = false
            compare.isVisible = true
            v<View>(R.id.viewChoice).isVisible = d.isVideo
        }
    }

    private fun play(d: JobStatus.Done, on: Boolean) {
        preview.isVisible = false
        compare.isVisible = !on
        video.isVisible = on
        if (on) {
            video.setMediaController(MediaController(this).also { it.setAnchorView(video) })
            video.setVideoURI(d.result)
            video.setOnPreparedListener { it.isLooping = true; video.start() }
        } else video.stopPlayback()
    }

    private companion object {
        /** longest side of the pictures shown */
        const val SIDE = 1440
    }
}
