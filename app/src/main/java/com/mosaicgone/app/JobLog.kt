package com.mosaicgone.app

import android.content.Context
import android.net.Uri
import java.io.File

/**
 * One log file per video, however often it is paused: the log so far is kept with the job's work, and each time the job
 * stops, the same file in Download/MosaicGone is written again with everything up to then.
 */
object JobLog {
    class Earlier(val text: String, val uri: Uri?)

    private fun text(ctx: Context) = File(JobStore.dir(ctx), "log")
    private fun place(ctx: Context) = File(JobStore.dir(ctx), "log_uri")

    /** what the unfinished video logged before, or null */
    fun earlier(ctx: Context): Earlier? = runCatching {
        Earlier(text(ctx).readText(), place(ctx).takeIf { it.exists() }?.let { Uri.parse(it.readText()) })
    }.getOrNull()

    /** Writes [text] after the [earlier] one into the same file, or into a new one. While the job is unfinished it is kept for the next time. */
    fun save(ctx: Context, earlier: Earlier?, text: String, name: String, unfinished: Boolean): LogFile {
        val all = if (earlier == null) text else earlier.text.trimEnd() + "\n\n" + text
        val uri = earlier?.uri?.takeIf { Media.rewriteText(ctx, it, all) } ?: Media.saveText(ctx, all, name)
        if (unfinished) runCatching { text(ctx).writeText(all); place(ctx).writeText(uri.toString()) }
        return LogFile(uri, Media.savedName(ctx, uri, name))
    }

    /** The unfinished video is discarded: its log ends with that. */
    fun discarded(ctx: Context) {
        val e = earlier(ctx) ?: return
        e.uri?.let { Media.rewriteText(ctx, it, e.text.trimEnd() + "\nDiscarded.\n") }
    }
}
