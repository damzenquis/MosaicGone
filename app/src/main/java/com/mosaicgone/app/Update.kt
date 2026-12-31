package com.mosaicgone.app

import android.os.SystemClock
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.isVisible
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.lifecycleScope
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/**
 * The side panel's Update window: compares this version with the latest release on GitHub. It is the only part of the app
 * that uses the internet: when the app is opened, where it says nothing unless there is a newer version, and when the
 * window is opened. The browser downloads the new version.
 */
object Update {
    private const val RELEASES = "https://github.com/damzenquis/MosaicGone/releases"
    /** GitHub sends this address on to the newest published release (no drafts or pre-releases) */
    const val LATEST = "$RELEASES/latest"

    class Release(val version: String, /** the APK, or the release's page if it has none by the usual name */ val url: String)

    /** when GitHub last answered; coming back to the app soon after, as from the file picker, is not opening it */
    private var answered = 0L
    private const val AGAIN_MS = 60 * 60 * 1000L
    private var quiet: Job? = null

    /** Checks each time [a] is opened and shows the window if there is a newer version; never while a job runs. */
    fun checkOnOpen(a: AppCompatActivity) = a.lifecycle.addObserver(LifecycleEventObserver { _, e ->
        val recent = answered > 0 && SystemClock.elapsedRealtime() - answered < AGAIN_MS
        if (e != Lifecycle.Event.ON_START || recent || Jobs.isBusy || quiet?.isActive == true) return@LifecycleEventObserver
        quiet = a.lifecycleScope.launch {
            // no connection, or no usable answer: nothing to say
            val r = try { withContext(Dispatchers.IO) { latest() } } catch (e: CancellationException) { throw e } catch (_: Exception) { return@launch }
            if (isNewer(r.version, installed(a))) {
                // the user has gone on to something else: the next time
                if (Jobs.isBusy || !a.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) return@launch
                show(a, r)
            }
            answered = SystemClock.elapsedRealtime()
        }
    })

    private fun installed(a: AppCompatActivity) = a.packageManager.getPackageInfo(a.packageName, 0).versionName.orEmpty()

    /** [known]: what was just found; otherwise the window looks itself. */
    fun show(a: AppCompatActivity, known: Release? = null) {
        if (known == null) quiet?.cancel()
        val current = installed(a)
        val view = a.layoutInflater.inflate(R.layout.dialog_update, null)
        val status = view.findViewById<TextView>(R.id.updateStatus)
        val note = view.findViewById<TextView>(R.id.updateNote)
        val button = view.findViewById<Button>(R.id.updateBtn)
        view.findViewById<TextView>(R.id.updateVersion).text = a.getString(R.string.update_installed, current)
        var job: Job? = null
        fun offer(r: Release) {
            status.text = a.getString(R.string.update_available, r.version)
            // installing closes the app, and an unfinished video can only be continued by the version that began it
            note.isVisible = Jobs.isBusy || JobStore.exists(a)
            button.text = a.getString(R.string.update_download, r.version)
            button.setOnClickListener { Links.openInBrowser(a, r.url) }
            button.isVisible = true
        }
        fun check() {
            status.setText(R.string.update_checking)
            note.isVisible = false
            button.isVisible = false
            job = a.lifecycleScope.launch {
                val r = try {
                    withContext(Dispatchers.IO) { latest() }
                } catch (e: CancellationException) {
                    throw e
                } catch (_: Exception) {
                    null
                }
                if (r != null) answered = SystemClock.elapsedRealtime()
                when {
                    r == null -> {
                        status.setText(R.string.update_failed)
                        button.setText(R.string.update_retry)
                        button.setOnClickListener { check() }
                        button.isVisible = true
                    }
                    isNewer(r.version, current) -> offer(r)
                    else -> status.setText(R.string.update_none)
                }
            }
        }
        MaterialAlertDialogBuilder(a).setTitle(R.string.update).setView(view).setPositiveButton("Close", null)
            .setOnDismissListener { job?.cancel() }
            .show()
        if (known != null) offer(known) else check()
    }

    private fun latest(): Release {
        val version = versionOf(ask(LATEST).second) ?: throw IOException("no release found")
        val apk = "$RELEASES/download/v$version/MosaicGone-v$version.apk"
        return Release(version, if (ask(apk).first in 200..399) apk else LATEST)
    }

    /** The answer's code and the address it sends on to; nothing is downloaded. */
    private fun ask(url: String): Pair<Int, String?> {
        val c = URL(url).openConnection() as HttpURLConnection
        try {
            c.requestMethod = "HEAD"
            c.instanceFollowRedirects = false
            c.connectTimeout = 10_000
            c.readTimeout = 10_000
            // Android's own name for it would tell the phone's model
            c.setRequestProperty("User-Agent", "MosaicGone")
            return c.responseCode to c.getHeaderField("Location")
        } finally {
            c.disconnect()
        }
    }

    /** ".../releases/tag/v0.7.1" -> "0.7.1" */
    fun versionOf(url: String?): String? = url?.let { Regex("""/releases/tag/v(\d+(?:\.\d+)*)$""").find(it)?.groupValues?.get(1) }

    fun isNewer(latest: String, current: String): Boolean {
        fun parts(s: String) = s.split('.').map { p -> p.takeWhile(Char::isDigit).toIntOrNull() ?: 0 }
        val a = parts(latest)
        val b = parts(current)
        for (i in 0 until maxOf(a.size, b.size)) (a.getOrElse(i) { 0 } compareTo b.getOrElse(i) { 0 }).let { if (it != 0) return it > 0 }
        return false
    }
}
