package com.mosaicgone.app

import android.annotation.SuppressLint
import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import com.mosaicgone.core.Found
import com.mosaicgone.core.Options
import com.mosaicgone.core.VideoCheckpoint
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException
import java.io.File
import java.io.FileDescriptor
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.util.zip.CRC32

/**
 * A file that only grows: records of [length, CRC, bytes]. A process that dies while writing can only damage the last
 * record; opening the file again drops it.
 */
class RecordFile(private val file: File) : AutoCloseable {
    private var out: FileOutputStream? = null
    private var lastSync = 0L

    /** Reads every whole record ([block] gets its bytes; false = stop here) and cuts the file after the last good one. */
    fun load(block: (ByteArray) -> Boolean) {
        if (!file.exists()) return
        var good = 0L
        DataInputStream(BufferedInputStream(FileInputStream(file), 1 shl 16)).use { d ->
            try {
                while (true) {
                    val n = d.readInt()
                    val crc = d.readInt()
                    if (n < 0 || n > file.length()) break
                    val b = ByteArray(n)
                    d.readFully(b)
                    if (crc(b) != crc || !block(b)) break
                    good += 8 + n
                }
            } catch (_: EOFException) {
            }
        }
        if (good < file.length()) RandomAccessFile(file, "rw").use { it.setLength(good) }
    }

    fun add(b: ByteArray) {
        val o = out ?: FileOutputStream(file, true).also { out = it }
        val rec = ByteBuffer.allocate(8 + b.size).putInt(b.size).putInt(crc(b)).put(b).array()
        o.write(rec) // one write: it survives the app's process as soon as this returns
        val now = System.nanoTime()
        if (now - lastSync > 5_000_000_000L) { lastSync = now; o.fd.sync() } // and a power cut after a few seconds
    }

    val length get() = file.length()

    override fun close() { out?.let { runCatching { it.fd.sync() }; it.close() }; out = null }

    private fun crc(b: ByteArray) = CRC32().apply { update(b) }.value.toInt()
}

/** An encoded video or audio sample. */
class Sample(val ptsUs: Long, val flags: Int, val data: ByteArray)

/**
 * One video job's work on disk (filesDir/job): its settings, what detection found, every encoded frame and the sound.
 * It exists from the start of a job until the result is saved or the user discards it, so it is also the record that a
 * job is unfinished. One job at a time.
 */
class JobStore private constructor(private val dir: File, val json: JSONObject) : VideoCheckpoint, AutoCloseable {
    private val detect = RecordFile(File(dir, "detect"))
    private val video = RecordFile(File(dir, "video"))

    // ---- detection
    override val found = ArrayList<Found>()
    override var frameW = 0; private set
    override var frameH = 0; private set
    override var searched = false; private set
    /** result time of every frame read so far */
    val pts = ArrayList<Long>()

    // ---- encoded frames: runs of samples with the same encoder settings
    class Run(val format: MediaFormat, var samples: Int = 0)
    val runs = ArrayList<Run>()
    override var written = 0; private set
    var lastPts = -1L; private set
    private var audioFormat: MediaFormat? = null

    private fun open() {
        detect.load { b ->
            val d = DataInputStream(b.inputStream())
            when (d.readByte().toInt()) {
                0 -> {
                    val p = d.readLong(); frameW = d.readInt(); frameH = d.readInt()
                    val x = d.readInt(); val y = d.readInt(); val s = d.readInt(); val w = d.readInt(); val h = d.readInt()
                    pts.add(p); found.add(Found(x, y, s, w, h, d.readBytes()))
                }
                1 -> searched = true
            }
            true
        }
        // encoders may write frames out of order: keep only samples up to a point where no earlier frame is missing
        var n = 0; var max = -1L; var keep = 0
        val headers = ArrayList<Int>()
        video.load { b -> if (b[0].toInt() == 0) headers.add(n) else { n++; max = maxOf(max, ByteBuffer.wrap(b, 1, 8).long); if (max == pts.getOrNull(n - 1)) keep = n }; true }
        n = 0
        if (keep >= 0) video.load { b ->
            if (b[0].toInt() == 0) { if (n >= keep && keep > 0 || keep == 0) return@load false; runs.add(Run(readFormat(b))); true }
            else if (n >= keep) false
            else { n++; runs.last().samples++; lastPts = maxOf(lastPts, ByteBuffer.wrap(b, 1, 8).long); true }
        }
        written = keep
        // only looked at, never cut: it was written whole and renamed into place
        Reader(File(dir, "audio")).use { audioFormat = it.format() }
    }

    @Synchronized override fun found(f: Found, frameW: Int, frameH: Int) {
        this.frameW = frameW; this.frameH = frameH
        val i = found.size
        found.add(f)
        detect.add(ByteBuffer.allocate(37 + f.mask.size).put(0).putLong(pts[i]).putInt(frameW).putInt(frameH).putInt(f.x).putInt(f.y).putInt(f.size)
            .putInt(f.maskW).putInt(f.maskH).put(f.mask).array())
    }

    override fun searched() { searched = true; detect.add(byteArrayOf(1)) }

    // ---- video

    fun startRun(f: MediaFormat) {
        fun key(x: MediaFormat) = listOf(x.getString(MediaFormat.KEY_MIME), x.getInteger(MediaFormat.KEY_WIDTH), x.getInteger(MediaFormat.KEY_HEIGHT)) +
            listOf("csd-0", "csd-1").map { k -> x.takeIf { it.containsKey(k) }?.getByteBuffer(k)?.duplicate() }
        if (runs.isNotEmpty() && key(runs.last().format) == key(f)) return
        runs.add(Run(f)); video.add(writeFormat(f))
    }

    fun addVideo(ptsUs: Long, flags: Int, buf: ByteBuffer) {
        val n = buf.remaining()
        val b = ByteBuffer.allocate(13 + n).put(1).putLong(ptsUs).putInt(flags).put(buf).array()
        video.add(b); runs.last().samples++; written++
        if (ptsUs > lastPts) lastPts = ptsUs
    }

    val videoBytes get() = video.length
    val size get() = dir.listFiles()?.sumOf { it.length() } ?: 0L

    // ---- audio

    /** Copies the source's sound once, at the start, so the result has it even if the source is gone later. */
    fun copyAudio(ctx: Context, uri: Uri, startUs: Long, endUs: Long, log: (String) -> Unit) {
        if (json.optBoolean("audio")) return
        File(dir, "audio").delete()
        var ex: SampleReader? = null
        try {
            ex = SampleReader(ctx, uri)
            val at = ex.findTrack("audio/")
            if (at != null) {
                audioFormat = ex.getTrackFormat(at)
                DataOutputStream(BufferedOutputStream(FileOutputStream(File(dir, "audio.tmp")), 1 shl 18)).use { o ->
                    fun rec(b: ByteArray) { o.writeInt(b.size); o.writeInt(CRC32().apply { update(b) }.value.toInt()); o.write(b) }
                    rec(writeFormat(audioFormat!!))
                    ex.selectTrack(at)
                    ex.seekBefore(startUs)
                    val buf = ByteBuffer.allocateDirect(1 shl 20)
                    var lastSound = 0L
                    while (true) {
                        val n = ex.readSampleData(buf)
                        if (n < 0) break
                        val t = ex.sampleTime
                        if (endUs > 0 && t >= endUs) break
                        lastSound = t
                        if (t >= startUs) {
                            val b = ByteArray(13 + n)
                            ByteBuffer.wrap(b).put(1).putLong(t - startUs).putInt(if (ex.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0)
                            buf.position(0); buf.get(b, 13, n); buf.clear()
                            rec(b)
                        }
                        ex.advance()
                    }
                    json.put("soundEnd", lastSound)
                }
                File(dir, "audio.tmp").renameTo(File(dir, "audio"))
            }
            json.put("audio", true); save()
        } catch (e: Exception) {
            log("The sound could not be read (${e.message}); the result will be silent.")
            json.put("noSound", true); save()
        } finally {
            ex?.close()
        }
    }

    // ---- result

    /** Writes run [k] with its sound as a finished MP4. Returns its frame count; throws if anything is missing. */
    fun mux(k: Int, fd: FileDescriptor, frameUs: Long): Int {
        val m = MediaMuxer(fd, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        try {
            val vt = m.addTrack(runs[k].format)
            val at = audioFormat?.let { m.addTrack(it) }
            m.start()
            val skip = runs.take(k).sumOf { it.samples }
            val info = MediaCodec.BufferInfo()
            // both files are read side by side, so the sound sits next to its frames in the result
            Reader(File(dir, "audio")).use { a ->
                Reader(File(dir, "video")).use { v ->
                    repeat(skip) { v.next() }
                    var from = -1L; var last = 0L; var n = 0
                    var s = a.next()
                    fun sound(until: Long) {
                        while (at != null && s != null && s!!.ptsUs < until) {
                            val x = s!!
                            if (x.ptsUs >= from) { info.set(0, x.data.size, x.ptsUs, x.flags); m.writeSampleData(at, ByteBuffer.wrap(x.data), info) }
                            s = a.next()
                        }
                    }
                    while (n < runs[k].samples) {
                        val x = v.next() ?: break
                        if (from < 0) from = if (k == 0) 0 else x.ptsUs
                        last = maxOf(last, x.ptsUs)
                        sound(x.ptsUs)
                        info.set(0, x.data.size, x.ptsUs, x.flags)
                        m.writeSampleData(vt, ByteBuffer.wrap(x.data), info)
                        n++
                    }
                    sound(last + frameUs)
                    m.stop()
                    if (n != runs[k].samples) throw IOException("$n of ${runs[k].samples} frames")
                    return n
                }
            }
        } finally {
            m.release()
        }
    }

    private class Reader(f: File) : AutoCloseable {
        private val d = if (f.exists()) DataInputStream(BufferedInputStream(FileInputStream(f), 1 shl 18)) else null
        fun format(): MediaFormat? = d?.let { it.readInt().let { n -> it.readInt(); readFormat(ByteArray(n).also(it::readFully)) } }
        fun next(): Sample? {
            while (true) {
                val n = try { d?.readInt() ?: return null } catch (_: EOFException) { return null }
                d.readInt()
                val b = ByteArray(n); d.readFully(b)
                if (b[0].toInt() == 0) continue
                val h = ByteBuffer.wrap(b, 1, 12)
                return Sample(h.long, h.int, b.copyOfRange(13, n))
            }
        }
        override fun close() { d?.close() }
    }

    fun save() {
        val t = File(dir, "job.tmp"); t.writeText(json.toString()); t.renameTo(File(dir, "job"))
    }

    override fun close() { detect.close(); video.close() }

    fun delete() { close(); dir.deleteRecursively() }

    companion object {
        internal fun dir(ctx: Context) = File(ctx.filesDir, "job")
        private val INTS = listOf(MediaFormat.KEY_WIDTH, MediaFormat.KEY_HEIGHT, MediaFormat.KEY_COLOR_STANDARD, MediaFormat.KEY_COLOR_RANGE,
            MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.KEY_SAMPLE_RATE, MediaFormat.KEY_CHANNEL_COUNT, MediaFormat.KEY_AAC_PROFILE, MediaFormat.KEY_PROFILE, MediaFormat.KEY_LEVEL,
            MediaFormat.KEY_BIT_RATE, MediaFormat.KEY_MAX_INPUT_SIZE)

        private fun writeFormat(f: MediaFormat): ByteArray {
            val o = JSONObject().put("mime", f.getString(MediaFormat.KEY_MIME))
            for (k in INTS) if (f.containsKey(k)) runCatching { o.put(k, f.getInteger(k)) }
            for (k in listOf("csd-0", "csd-1", "csd-2")) f.takeIf { it.containsKey(k) }?.getByteBuffer(k)?.let { b ->
                val a = ByteArray(b.remaining()); b.duplicate().get(a); o.put(k, android.util.Base64.encodeToString(a, android.util.Base64.NO_WRAP))
            }
            return byteArrayOf(0) + o.toString().toByteArray()
        }

        private fun readFormat(b: ByteArray): MediaFormat {
            val o = JSONObject(String(b, 1, b.size - 1))
            val f = MediaFormat()
            f.setString(MediaFormat.KEY_MIME, o.getString("mime"))
            for (k in INTS) if (o.has(k)) f.setInteger(k, o.getInt(k))
            for (k in listOf("csd-0", "csd-1", "csd-2")) if (o.has(k)) f.setByteBuffer(k, ByteBuffer.wrap(android.util.Base64.decode(o.getString(k), android.util.Base64.NO_WRAP)))
            return f
        }

        fun exists(ctx: Context) = File(dir(ctx), "job").exists()

        /** A new job; whatever an older one left is removed (the screens ask about it first). */
        fun create(ctx: Context, req: JobRequest): JobStore {
            val d = dir(ctx); d.deleteRecursively(); d.mkdirs()
            val j = JSONObject().put("uri", req.media.toString()).put("name", req.displayName).put("source", fingerprint(ctx, req.media))
                .put("app", ctx.packageManager.getPackageInfo(ctx.packageName, 0).longVersionCode).put("opt", options(req.opt))
            return JobStore(d, j).also { it.save() }
        }

        /** The unfinished job, or null. */
        fun open(ctx: Context): JobStore? {
            val d = dir(ctx)
            val j = runCatching { JSONObject(File(d, "job").readText()) }.getOrNull() ?: return null
            return JobStore(d, j).also { it.open() }
        }

        /** What the unfinished job is, without reading its work; null if there is none. */
        fun peek(ctx: Context): JSONObject? = runCatching { JSONObject(File(dir(ctx), "job").readText()) }.getOrNull()

        fun discard(ctx: Context) { JobLog.discarded(ctx); dir(ctx).deleteRecursively() }

        /** Why the job cannot be continued (what is finished can still be saved), or null. */
        fun blocked(ctx: Context, j: JSONObject): String? {
            if (j.getLong("app") != ctx.packageManager.getPackageInfo(ctx.packageName, 0).longVersionCode) return "MosaicGone was updated since this job started."
            val now = runCatching { fingerprint(ctx, Uri.parse(j.getString("uri"))) }.getOrElse { return "The original video cannot be opened any more." }
            return if (now != j.getString("source")) "The original video was changed." else null
        }

        fun request(j: JSONObject) = JobRequest(Uri.parse(j.getString("uri")), true, j.getString("name"), options(j.getJSONObject("opt")), resume = true)

        /** size and a checksum of the start and end of the file */
        private fun fingerprint(ctx: Context, uri: Uri): String = ctx.contentResolver.openAssetFileDescriptor(uri, "r")!!.use { fd ->
            val crc = CRC32(); val b = ByteArray(1 shl 16)
            val n = fd.length
            FileInputStream(fd.fileDescriptor).channel.let { ch ->
                for (at in listOf(0L, maxOf(0L, n - b.size))) { val bb = ByteBuffer.wrap(b); val r = ch.read(bb, fd.startOffset + at); if (r > 0) crc.update(b, 0, r) }
            }
            "$n:${crc.value}"
        }

        fun options(o: Options) = JSONObject().apply {
            put("mode", o.mode); put("modelName", o.modelName); put("fps", o.fps); put("startTime", o.startTime); put("lastTime", o.lastTime)
            put("maskThreshold", o.maskThreshold); put("noFeather", o.noFeather); put("allMosaicArea", o.allMosaicArea); put("medfiltNum", o.medfiltNum)
            put("minMosaicSize", o.minMosaicSize); put("exMult", o.exMult); put("denoiseStrength", o.denoiseStrength); put("enhancePatch", o.enhancePatch)
            put("srModel", o.srModel); put("maxVideoSize", o.maxVideoSize); put("threads", o.threads); put("affinity", o.affinity); put("parallel", o.parallel)
            put("parallelSharpen", o.parallelSharpen); put("parallelColor", o.parallelColor)
        }

        fun options(j: JSONObject) = Options(
            j.getString("mode"), j.getString("modelName"), j.getInt("fps"), j.getDouble("startTime"), j.getDouble("lastTime"), j.getInt("maskThreshold"),
            j.getBoolean("noFeather"), j.getBoolean("allMosaicArea"), j.getInt("medfiltNum"), j.getInt("minMosaicSize"), j.getString("exMult"), j.getDouble("denoiseStrength"),
            j.getBoolean("enhancePatch"), j.getString("srModel"), j.getInt("maxVideoSize"), j.getInt("threads"), j.getBoolean("affinity"), j.getBoolean("parallel"),
            j.getBoolean("parallelSharpen"), j.getBoolean("parallelColor"),
        ).resolve()
    }
}
