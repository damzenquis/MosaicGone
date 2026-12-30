package com.mosaicgone.app

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.os.ParcelFileDescriptor
import android.os.ProxyFileDescriptorCallback
import android.os.storage.StorageManager
import android.system.ErrnoException
import android.system.OsConstants
import com.mosaicgone.core.FragmentedMp4
import com.mosaicgone.core.JoinedTimes
import com.mosaicgone.core.TsRepair
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Reads a file's compressed pictures and sound with Android's MediaExtractor, whose methods it has, except where that
 * would end too early:
 * - fragmented MP4: Android can take a fragment without a picture for the end; the samples come from the file's own list
 *   ([FragmentedMp4]).
 * - MPEG-TS with other bytes between its segments: Android gets the stream without them ([TsRepair]).
 * - streams joined with a clock that starts again: their times are put one after the other ([JoinedTimes]).
 *
 * [quick]: for the screens; a file that would have to be read through first is taken as Android sees it, which can be
 * without its length.
 */
class SampleReader(private val ctx: Context, private val uri: Uri, private val quick: Boolean = false) : AutoCloseable {
    private var ex = MediaExtractor()
    private var fd: ParcelFileDescriptor? = null
    private var file: FileChannel? = null
    private var base = 0L
    private var index: FragmentedMp4? = null
    private var track: FragmentedMp4.Track? = null
    private var i = 0
    private var clean: TsRepair? = null
    private var size = 0L
    private var kind = ""
    private var found: Found? = null
    /** an MPEG-TS file's clock, from its packets */
    private val clock: JoinedTimes? get() = found?.clock
    private var times: JoinedTimes? = null
    /** what length and pictures per second are taken from: the times as they are read where the clock restarts */
    private val counted get() = times?.takeIf { it.joined } ?: clock ?: times
    /** the part of a joined file being read, and the latest time in it */
    private var part = 0
    private var chosen = 0
    /** the picture track is selected */
    private var picture = false
    private var latest = Long.MIN_VALUE

    init {
        try {
            ex.setDataSource(ctx, uri, null)
            // only MP4 files have fragments; a file that cannot be read at any place is left to Android's reader
            runCatching {
                val a = ctx.contentResolver.openAssetFileDescriptor(uri, "r")!!
                fd = a.parcelFileDescriptor
                base = a.startOffset
                val ch = FileInputStream(a.fileDescriptor).channel
                file = ch
                val length = if (a.length >= 0) a.length else ch.size() - base
                size = length
                kind = read(0, 12).let { h -> if (h.size == 12 && h.drop(4).all { it in 32..126 }) String(h, 4, 8, Charsets.US_ASCII).trim() else h.take(8).joinToString(" ") { "%02x".format(it) } }
                synchronized(SampleReader) {
                    val key = "$uri $length"
                    if (last?.key != key) last = TsRepair.inspect(length) { at, n -> read(at, n) }.let { ts -> Found(key, FragmentedMp4.open(length) { at, n -> read(at, n) }, ts?.clean, ts != null, ts?.clock?.takeIf { it.pictures > 1 }) }
                    val f = last!!
                    found = f
                    index = f.index
                    clean = f.clean?.over { at, n -> read(at, n) }
                    clean?.let { openClean(it) }
                    // reading the whole file through can take minutes: only where its length is not known or its clock restarts
                    if (f.looked) times = f.times
                    else if (!quick && index == null && (if (f.ts) clock?.joined != false else unknownLength())) lookOnce()
                }
            }.onFailure { index = null; clean = null; times = null; found = null }
            if (index == null && clean == null) closeFile()
        } catch (t: Throwable) {
            close()
            throw t
        }
    }

    /** Android's own reader and frame grabber would not find every picture of this file at the right time */
    val special get() = index != null || clean != null || (times ?: clock)?.joined == true

    /** a place in the file can be found without reading it through first */
    val seekable get() = index != null || found?.ts != true || found?.looked == true

    /** what kind of file it is and how it is read, for the log; null if it cannot be looked at */
    val note: String? get() {
        val t = times
        val what = listOfNotNull(
            index?.let { "MP4 in fragments, read by the app" },
            clean?.let { "MPEG-TS in segments with ${it.skipped} other byte(s) between them, read without them" },
            if (t?.joined == true) "joined from ${t.shifts.size} streams that each start their own clock" else null,
            if (t != null && !t.joined && clean == null) "length counted by reading it through" else null,
            percentRead.takeIf { it >= 0 }?.let { "$it% of it is picture and sound" },
        )
        return if (kind.isEmpty()) null else (listOf("%.1f MB, starts with %s".format(java.util.Locale.US, size / 1e6, kind)) + what).joinToString(" · ")
    }

    /** how much of the file its pictures and sound are; little can mean that the rest could not be read. -1 = not looked at */
    val percentRead: Int get() {
        val b = index?.tracks?.sumOf { it.bytes() } ?: times?.bytes ?: return -1
        return if (size > 0) (b * 100 / size).toInt() else -1
    }

    /** Android's reader at the start of the file again. */
    private fun reopen() {
        val c = clean
        if (c != null) return openClean(c)
        val e = MediaExtractor()
        try { e.setDataSource(ctx, uri, null) } catch (t: Throwable) { e.release(); throw t }
        ex.release()
        ex = e
    }

    /** Gives Android the clean stream as if it were a file: it then reads large pieces at once, unlike from a MediaDataSource. */
    private fun openClean(c: TsRepair) {
        val e = MediaExtractor()
        try {
            val view = object : ProxyFileDescriptorCallback() {
                override fun onGetSize() = c.size
                override fun onRead(offset: Long, size: Int, data: ByteArray): Int = try { maxOf(0, c.read(offset, data, 0, size)) } catch (_: IOException) { throw ErrnoException("read", OsConstants.EIO) }
                override fun onRelease() {}
            }
            ctx.getSystemService(StorageManager::class.java).openProxyFileDescriptor(ParcelFileDescriptor.MODE_READ_ONLY, view, handler).use { e.setDataSource(it.fileDescriptor, 0, c.size) }
        } catch (t: Throwable) {
            e.release()
            throw t
        }
        ex.release()
        ex = e
    }

    private fun unknownLength() = findTrack("video/")?.let { v -> ex.getTrackFormat(v).let { !it.containsKey(MediaFormat.KEY_DURATION) || it.getLong(MediaFormat.KEY_DURATION) <= 0 } } ?: false

    private fun lookOnce() = synchronized(SampleReader) {
        val f = found!!
        if (!f.looked) { f.times = look(); f.looked = true }
        times = f.times
    }

    /** Reads through the first picture and sound track once. */
    private fun look(): JoinedTimes? {
        val v = findTrack("video/") ?: return null
        val a = findTrack("audio/")
        ex.selectTrack(v); a?.let { ex.selectTrack(it) }
        val t = JoinedTimes()
        while (ex.sampleTime >= 0) {
            t.add(ex.sampleTrackIndex == v, ex.sampleTime, ex.sampleSize, ex.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0)
            if (!ex.advance()) break
        }
        reopen()
        return t.takeIf { it.pictures > 0 }
    }

    private fun read(at: Long, n: Int): ByteArray {
        val b = ByteBuffer.allocate(n)
        fill(b, at)
        return b.array().copyOf(b.position())
    }

    private fun fill(b: ByteBuffer, at: Long) {
        var p = base + at
        while (b.hasRemaining()) { val r = file!!.read(b, p); if (r <= 0) break; p += r }
    }

    val trackCount get() = ex.trackCount

    fun findTrack(prefix: String): Int? = (0 until trackCount).firstOrNull { ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith(prefix) == true }

    /** the list for Android's track [t]: the first picture or sound track, which are the ones the app reads */
    private fun listFor(t: Int): FragmentedMp4.Track? {
        val video = ex.getTrackFormat(t).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
        return index?.tracks?.firstOrNull { it.video == video }
    }

    fun getTrackFormat(t: Int): MediaFormat = ex.getTrackFormat(t).also { f ->
        // what the file does not state
        listFor(t)?.takeIf { it.durationUs > 0 }?.let {
            f.setLong(MediaFormat.KEY_DURATION, it.durationUs)
            if (!f.containsKey(MediaFormat.KEY_BIT_RATE)) f.setInteger(MediaFormat.KEY_BIT_RATE, (it.bytes() * 8e6 / it.durationUs).toInt())
        }
        counted?.let { if (it === times) it.durationUs else it.durationUs - it.startUs }?.takeIf { it > 0 }?.let { f.setLong(MediaFormat.KEY_DURATION, it) }
    }

    /** pictures per second counted from the file's own list, or 0 */
    fun countedRate(t: Int): Double = listFor(t)?.sampleUs?.takeIf { it > 0 }?.let { 1e6 / it } ?: counted?.rate ?: 0.0

    fun selectTrack(t: Int) {
        ex.selectTrack(t)
        track = listFor(t)
        if (index != null && track == null) throw IOException("The file's list of samples has no such track.")
        chosen = t
        picture = ex.getTrackFormat(t).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
        i = 0
        restart()
    }

    private fun restart() { part = 0; latest = ex.sampleTime }

    private fun joinedTime(): Long { val t = ex.sampleTime; val s = times?.takeIf { it.joined }?.shifts; return if (s == null || t < 0) t else t + s[minOf(part, s.size - 1)] }

    val sampleTime: Long get() = track.let { t -> if (t == null) joinedTime() else if (i < t.count) t.time(i) else -1L }
    val sampleFlags: Int get() = track.let { t -> if (t == null) ex.sampleFlags else if (i < t.count && t.sync(i)) MediaExtractor.SAMPLE_FLAG_SYNC else 0 }

    fun advance() {
        if (track != null) { i++; return }
        ex.advance()
        val t = ex.sampleTime
        if (t >= 0) latest = if (JoinedTimes.restarts(latest, t)) { part++; t } else maxOf(latest, t)
    }

    /** to the last sync sample at or before [us] */
    fun seekBefore(us: Long) {
        val t = track
        // Android only guesses where a time is in MPEG-TS
        if (t == null && found?.ts == true && us > 0 && !quick) lookOnce()
        val j = times
        if (t != null) i = t.syncBefore(us)
        else if (found?.ts == true && (us <= 0 || j == null)) { reopen(); ex.selectTrack(chosen); restart() }
        else if (j == null) ex.seekTo(us, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        else {
            // the same time can come several times (so even 0 can be somewhere else): open it again and count the pictures
            // from the start; sound is read through up to the time
            reopen()
            ex.selectTrack(chosen)
            restart()
            if (picture) repeat(j.syncBefore(us)) { advance() }
        }
    }

    /** Puts the current sample at the start of [b] and returns its size, or -1 at the end. */
    fun readSampleData(b: ByteBuffer): Int {
        val t = track ?: return ex.readSampleData(b, 0)
        if (i >= t.count) return -1
        val n = t.size(i)
        if (n > b.capacity()) throw IOException("A picture in the file is larger than the decoder accepts ($n bytes).")
        b.clear(); b.limit(n)
        // a decoder's buffers use the phone's byte order, the file's numbers do not
        b.order(ByteOrder.BIG_ENDIAN)
        fill(b, t.offset(i))
        if (b.position() < n) throw IOException("The file ended early.")
        // decoders want a start code where MP4 has the length of each unit
        if (t.nalLength == 4) {
            var p = 0
            while (p + 4 <= n) { val len = b.getInt(p); if (len < 0 || len > n - p - 4) throw IOException("The file is damaged."); b.putInt(p, 1); p += 4 + len }
        } else if (t.nalLength > 0) return widen(b, n, t.nalLength)
        b.position(0)
        return n
    }

    private fun widen(b: ByteBuffer, n: Int, size: Int): Int {
        val src = ByteArray(n).also { b.position(0); b.get(it) }
        b.clear()
        var p = 0
        while (p + size <= n) {
            var len = 0
            repeat(size) { len = len shl 8 or (src[p++].toInt() and 255) }
            if (len < 0 || len > n - p) throw IOException("The file is damaged.")
            b.putInt(1); b.put(src, p, len); p += len
        }
        return b.position().also { b.position(0); b.limit(it) }
    }

    private fun closeFile() { runCatching { file?.close() }; runCatching { fd?.close() }; file = null; fd = null }

    override fun close() { ex.release(); closeFile() }

    /** what was found out about a file */
    private class Found(val key: String, val index: FragmentedMp4?, val clean: TsRepair?, val ts: Boolean, val clock: JoinedTimes?, var looked: Boolean = false, var times: JoinedTimes? = null)

    private companion object {
        /** the last file's: a job opens its file several times */
        var last: Found? = null
        /** answers Android's reads of a clean stream */
        val handler by lazy { Handler(HandlerThread("mosaicgone-clean").apply { start() }.looper) }
    }
}
