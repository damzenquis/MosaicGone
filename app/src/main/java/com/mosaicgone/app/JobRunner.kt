package com.mosaicgone.app

import ai.onnxruntime.OrtEnvironment
import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import com.mosaicgone.core.Enhancer
import com.mosaicgone.core.FrameSink
import com.mosaicgone.core.FrameSource
import com.mosaicgone.core.Gif
import com.mosaicgone.core.Img
import com.mosaicgone.core.AutoTune
import com.mosaicgone.core.MaskNet
import com.mosaicgone.core.Net
import com.mosaicgone.core.Options
import com.mosaicgone.core.PackedImages
import com.mosaicgone.core.Pipeline
import com.mosaicgone.core.Progress
import com.mosaicgone.core.Restorer
import com.mosaicgone.core.RowPool
import com.mosaicgone.core.Timing
import com.mosaicgone.core.CancelledException
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

/**
 * Progress -> Jobs.status / Jobs.preview, with ETA like util.counttime.
 * Keeps the full time-stamped log (saved as a .txt at the end). Called from several threads.
 */
class JobProgress(
    private val ctx: Context,
    private val timing: Timing,
    private val onChange: (JobStatus.Running) -> Unit,
) : Progress {
    private val t0 = SystemClock.elapsedRealtime()
    private val lines = ArrayList<String>()
    private var step = "Starting"
    private var stepStart = t0
    private var lastPreview = 0L
    private var lastStatus = 0L
    private var done = 0
    private var total = 0
    /** what a continued job had finished before this step began: not counted in the time left */
    private var doneAtStart = -1
    private var cachedStatus = ""
    private var cachedStatusAt = 0L

    @Volatile var binder: CoreBinder? = null

    val log: List<String> get() = synchronized(lines) { lines.toList() }

    /** Whole log for the .txt file */
    fun text(): String = synchronized(lines) { lines.joinToString("\n", postfix = "\n") }

    override fun step(text: String) {
        synchronized(this) {
            step = text
            stepStart = SystemClock.elapsedRealtime()
            done = 0; total = 0; doneAtStart = -1
        }
        log(text)
    }

    override fun progress(done: Int, total: Int) {
        val now = SystemClock.elapsedRealtime()
        if (now - lastTick > 1000) { lastTick = now; onTick?.invoke() }
        val publishNow = synchronized(this) {
            if (doneAtStart < 0) doneAtStart = done - 1
            this.done = done
            this.total = total
            now - lastStatus > 250 || done >= total
        }
        if (publishNow) publish()
    }

    override fun preview(img: Img) = show(null, img)

    override fun preview(before: Img, after: Img) = show(before, after)

    private fun show(before: Img?, after: Img) {
        val now = SystemClock.elapsedRealtime()
        synchronized(this) {
            // the search only has its black and white mask to show
            if (now - lastPreview < 500 || Step.of(step) == Step.FIND) return
            lastPreview = now
        }
        Jobs.preview.value = timing.measure("preview") { Preview(before?.let { Media.previewBitmap(it) }, Media.previewBitmap(after)) }
    }

    override fun log(msg: String) {
        val sec = (SystemClock.elapsedRealtime() - t0) / 1000.0
        val stamp = "[${Timing.fmtDuration(sec)}]"
        synchronized(lines) {
            msg.trimEnd().lines().forEachIndexed { i, l -> lines.add(if (i == 0) "$stamp $l" else " ".repeat(stamp.length + 1) + l) }
        }
        publish()
    }

    override fun status(): String = synchronized(this) {
        val now = SystemClock.elapsedRealtime()
        if (now - cachedStatusAt > 2000) {
            cachedStatus = runCatching { DeviceStatus.describe(ctx) }.getOrDefault("")
            cachedStatusAt = now
        }
        cachedStatus
    }

    /** called about once per second from progress updates */
    @Volatile var onTick: (() -> Unit)? = null
    private var lastTick = 0L

    override fun heartbeat() {
        binder?.heartbeat()
    }

    override val isCancelled get() = Jobs.cancelRequested

    private fun publish() {
        val st = synchronized(this) {
            lastStatus = SystemClock.elapsedRealtime()
            val elapsed = (lastStatus - stepStart) / 1000.0
            val now = done - doneAtStart
            val eta = if (done > 0 && total > done) (elapsed / now * (total - done)).toLong() else -1L
            JobStatus.Running(step, done, total, eta, emptyList())
        }
        onChange(st.copy(log = log.takeLast(40)))
    }
}

/** The original or the app changed since the job started: only what is finished can be saved. */
class CannotContinue(why: String) : IOException(why)

/** The job stopped but its finished work is kept: it can be continued or saved. */
class JobPaused(message: String) : Exception(message) {
    companion object {
        fun text(why: Stop, done: Int, total: Int): String {
            val at = if (done > 0 && total > 0) " at ${Step.percent(Step.CLEAN, done, total)!!.toInt()}%" else ""
            return when (why) {
                Stop.TIME_LIMIT -> "Paused$at: Android's time limit for background work was reached. Open MosaicGone to continue."
                Stop.STORAGE -> "Paused$at: the phone's storage is almost full. Free some space, then continue."
                else -> "Paused$at. Continue any time, even after a restart."
            }
        }
    }
}

/** Runs one job on the calling (worker) thread. */
class JobRunner(
    private val ctx: Context,
    private val req: JobRequest,
    private val progress: JobProgress,
    private val timing: Timing,
) {
    private val opt = req.opt
    private val nets = ArrayList<Net>()
    private val topo = CpuTopology.current
    private val binder = CoreBinder(opt.affinity, progress::log).also { progress.binder = it }
    private var framesOut = 0

    /** videos: where to compare the original and the result */
    var compareAt: CompareAt? = null
        private set

    /** set when the result was saved but some of it could not be cleaned (see [noteUncleaned]) */
    var warning: String? = null
        private set

    /** Frames that had a mosaic but were saved unchanged (the log says why): the result screen says so too. */
    private fun noteUncleaned(pipe: Pipeline, total: Int) {
        val n = pipe.uncleanedFrames
        if (n > 0) warning = "$n of $total frames could not be cleaned and were saved unchanged (details in the log)."
    }

    /** AI threads: --threads, else one per performance core (or up to 4 on phones with equal cores). */
    val threads: Int = when {
        opt.threads > 0 -> opt.threads
        topo.heterogeneous -> topo.perf.size
        else -> min(4, topo.cores.size)
    }.coerceIn(1, maxOf(1, topo.cores.size))

    private fun baseName(): String = req.displayName.substringBeforeLast('.').ifEmpty { "result" }

    private fun suffix(): String = "clean"

    val logName: String get() = "${baseName()}_${suffix()}_log.txt"

    private fun header() {
        val pi = ctx.packageManager.getPackageInfo(ctx.packageName, 0)
        val am = ctx.getSystemService(ActivityManager::class.java)
        val mem = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val soc = if (Build.VERSION.SDK_INT >= 31) " · SoC ${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else ""
        val ortVersion = runCatching { OrtEnvironment.getEnvironment().version }.getOrDefault("?")
        progress.log(
            """
            MosaicGone v${pi.versionName} (build ${pi.longVersionCode}) · job log
            Started ${SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())}
            Device: ${Build.MANUFACTURER} ${Build.MODEL}$soc · Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})
            Memory: ${"%.1f".format(Locale.US, mem.totalMem / 1e9)} GB RAM, ${"%.1f".format(Locale.US, mem.availMem / 1e9)} GB free, app heap limit ${Runtime.getRuntime().maxMemory() / (1 shl 20)} MB
            CPU: ${topo.describe()}
            AI engine: ONNX Runtime $ortVersion (CPU) · threads $threads ${if (opt.threads > 0) "(--threads)" else "(auto)"} · idle spinning off · image handling ${if (opt.parallel) "in parallel threads" else "sequential (--no_parallel)"}
            Affinity: ${binder.status}
            Device state: ${progress.status()}
            Media: ${req.displayName} (${if (req.isVideo) "video" else "image"})
            Options: ${opt.toCommandLine(req.displayName)}
            """.trimIndent(),
        )
        if (binder.active && threads > topo.perf.size) {
            progress.log("   note: $threads AI threads on ${topo.perf.size} performance cores; threads will share cores")
        }
    }

    private fun load(name: String, threads: Int = this.threads): Net {
        progress.log("Loading model $name" + if (threads != this.threads) " ($threads thread per call)" else "")
        val before = Affinity.threadIds()
        val net = timing.measure("load") { ModelRegistry.open(ctx, name, threads) }
        binder.adoptOrtThreads(before)
        return net.also { nets.add(it) }
    }

    /**
     * Efficiency cores left for helper pools (--parallel_sharpen, --parallel_color) besides the reader and writer
     * threads; on phones without a big/little split, the cores the AI threads do not use.
     */
    private val spareCores: Int = if (topo.heterogeneous) topo.eff.size - 2 else topo.cores.size - threads - 2

    /** --parallel_sharpen: Real-ESRGAN pool size (0 = sharpening on the AI thread only, e.g. no spare cores) */
    private val sharpenThreads: Int = if (opt.parallelSharpen && opt.enhancePatch && spareCores >= 1) spareCores.coerceIn(1, 6) else 0

    /** --parallel_color: helper threads for YUV <-> RGB, shared by the reader and writer */
    private val colorPool: RowPool? = if (opt.parallelColor && spareCores >= 1) {
        RowPool(spareCores.coerceIn(1, 4)) { binder.bindCurrentAsIo() }
    } else null

    /** frame rate of the processed frames, for the detection timeline in the log */
    private var frameRate = 0.0

    /** --enhance_patch (off by default): Real-ESRGAN only on the cleaned area, never on the whole picture/video. */
    private fun patchEnhancer(): Enhancer? {
        if (!opt.enhancePatch) return null
        if (opt.srModel == Options.SR_GENERAL && opt.denoiseLevel != opt.denoiseStrength) {
            progress.log("   denoise strength ${opt.denoiseStrength} -> ${opt.denoiseLevel} (bundled levels: 0, 0.5, 1)")
        }
        progress.log(
            "   sharpening the cleaned area with Real-ESRGAN ${opt.srFile(opt.srModel)}" +
                if (sharpenThreads > 0) " on $sharpenThreads parallel thread(s)${if (binder.active) " (efficiency cores)" else ""} " +
                    "with the AI thread (performance cores) helping (--parallel_sharpen)" else " on the AI thread (performance cores)",
        )
        // in the pool each call runs on its own pool thread (1 ONNX Runtime thread), so it never competes for the AI cores
        return Enhancer(if (sharpenThreads > 0) load(opt.srFile(opt.srModel), threads = 1) else load(opt.srFile(opt.srModel)))
    }

    /** YOLOX-Nano, which finds the mosaic */
    private fun maskNet(): MaskNet = MaskNet(load(Options.DETECTOR))

    /** The chosen restorer (ours or Lada's); [video]: also the 16-frame export (photos only need the 4-frame one) */
    private fun restorer(video: Boolean) =
        Restorer(if (video) load(opt.modelName) else null, lazy(LazyThreadSafetyMode.NONE) { load(opt.modelName + "_t4") })

    private fun pipeline() = Pipeline(
        opt, progress, timing = timing, threadInit = { binder.bindCurrentAsIo() }, patchSr = patchEnhancer(),
        sharpenThreads = sharpenThreads, frameRate = frameRate,
    )

    fun run(): Pair<Uri, String> {
        val wall0 = System.nanoTime()
        binder.bindCurrentAsAi()
        header()
        colorPool?.let { progress.log("   colour conversion split over ${it.threads + 1} threads (--parallel_color)") }
        if (opt.parallelColor && colorPool == null) progress.log("   --parallel_color: no spare cores on this phone, colour conversion stays on one thread")
        try {
            return when {
                req.saveOnly -> saveUnfinished()
                req.isVideo -> runVideo()
                Media.isGif(ctx, req.media) -> runGif()
                else -> runImage()
            }
        } finally {
            colorPool?.close()
            nets.forEach { runCatching { it.close() } }
            progress.log(Timing.report("Whole job", framesOut, System.nanoTime() - wall0, timing.snapshot()))
            progress.log(binder.summary())
            progress.log("Device state at end: ${progress.status()}")
        }
    }

    /** Java heap still free for pictures, keeping some for the models' input/output buffers and the app itself. */
    private fun heapBudget(): Long {
        val rt = Runtime.getRuntime()
        val free = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())
        return maxOf(32L shl 20, free - (96L shl 20))
    }

    private fun mb(bytes: Long) = bytes shr 20

    private fun runImage(): Pair<Uri, String> {
        progress.step("Reading image")
        // no size limit of our own: full size unless this phone's app memory cannot hold it
        // (pixels live in the Java heap ~5 bytes each: the RGB image, the mask, small buffers; bitmaps are outside it)
        val maxPixels = (heapBudget() / 5).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        val photo = timing.measure("read") { Media.decodePhoto(ctx, req.media, maxPixels) }
        val img = timing.measure("read") { Media.toImg(photo.bitmap) }
        photo.bitmap.recycle()
        progress.log(
            String.format(
                Locale.US, "Image %dx%d %s, %.2f bits/pixel · colour space %s%s", photo.sourceWidth, photo.sourceHeight,
                photo.mime.removePrefix("image/").uppercase(), photo.sourceBpp, photo.colorSpace.name,
                if (img.w != photo.sourceWidth) " · processing at ${img.w}x${img.h}: this phone gives the app ${mb(Runtime.getRuntime().maxMemory())} MB, " +
                    "not enough for ${photo.sourceWidth.toLong() * photo.sourceHeight / 1_000_000} MP at full size" else "",
            ),
        )
        val pipe = pipeline()
        val netM = maskNet()
        val out = pipe.cleanMosaicImg(img, netM, restorer(video = false), inPlace = true)
        progress.preview(out)
        progress.step("Saving")
        val saved = timing.measure("save") { Media.savePhoto(ctx, out, "${baseName()}_${suffix()}", photo) }
        progress.log("   saved as ${saved.note}")
        framesOut = 1
        return saved.uri to "Pictures/MosaicGone/${saved.name}"
    }

    /**
     * Animated GIF: every frame is cleaned like a video and written back as GIF with the source's size, frame delays,
     * loop count and per-frame palettes.
     */
    private fun runGif(): Pair<Uri, String> {
        progress.step("Reading GIF")
        val bytes = Media.readBytes(ctx, req.media)
        val anim = timing.measure("read") { Gif.decode(bytes) }
        val totalCs = anim.frames.sumOf { it.delayCs }
        progress.log(
            String.format(
                Locale.US, "GIF %dx%d, %d frame(s), %.1f s, %s, %d bytes%s", anim.width, anim.height, anim.frames.size, totalCs / 100.0,
                if (anim.loopCount == 0) "loops forever" else if (anim.loopCount > 0) "loops ${anim.loopCount}x" else "plays once", bytes.size,
                if (anim.hasTransparency) " · has transparency" else "",
            ),
        )
        if (totalCs > 0) frameRate = anim.frames.size * 100.0 / totalCs
        // frames stay deflated in memory (source and result), so long GIFs fit
        val frames = anim.frames
        val open = {
            object : FrameSource {
                var i = 0
                override val estimatedFrames = frames.size
                override fun next() = if (i < frames.size) frames[i++].image else null
                override fun close() {}
            }
        }
        val out = PackedImages()
        val sink = object : FrameSink {
            override fun write(img: Img) { out.add(img) }
            override fun close() {}
        }
        val pipe = pipeline()
        val netM = maskNet()
        pipe.cleanMosaicVideoRestorer(open, sink, restorer(video = true), netM)
        noteUncleaned(pipe, out.size)
        progress.step("Saving")
        val gif = timing.measure("save") { Gif.encode(anim, out) }
        val name = "${baseName()}_${suffix()}.gif"
        val uri = timing.measure("save") { Media.saveGif(ctx, gif, name) }
        progress.log(String.format(Locale.US, "   saved GIF with the source palettes: %d bytes (source %d, %.0f%%)", gif.size, bytes.size, 100.0 * gif.size / bytes.size))
        framesOut = out.size
        return uri to "Pictures/MosaicGone/${Media.savedName(ctx, uri, name)}"
    }

    private fun runVideo(): Pair<Uri, String> {
        progress.step("Step:1/4 -- Reading video")
        val info = VideoProbe.probe(ctx, req.media)
        var (outW, outH) = info.outputSize(opt.maxVideoSize)
        // no size limit of our own: the source's size unless this phone's app memory cannot hold the frames in flight
        // (AutoTune.HELD_FRAMES; ~16 more bytes/pixel of work buffers)
        val need = outW.toLong() * outH * (3 * AutoTune.HELD_FRAMES + 16)
        val budget = heapBudget()
        var memoryNote = ""
        if (need > budget) {
            val s = kotlin.math.sqrt(budget.toDouble() / need)
            val fit = info.outputSize(maxOf(2, (minOf(outW, outH) * s).toInt()))
            memoryNote = " (reduced from ${outW}x$outH: this phone gives the app ${mb(Runtime.getRuntime().maxMemory())} MB, the source size needs ~${mb(need)} MB)"
            outW = fit.first; outH = fit.second
        }
        val outFps = if (opt.fps > 0) min(opt.fps.toDouble(), info.fps) else info.fps
        val startUs = (opt.startTime * 1e6).toLong()
        val endUs = if (opt.lastTime > 0) startUs + (opt.lastTime * 1e6).toLong() else 0L
        if (startUs >= info.durationUs && info.durationUs > 0) throw IllegalArgumentException("Start time is after the end of the video.")
        progress.log(
            "Video ${info.displayWidth}x${info.displayHeight} @ %.2f fps, %.1f s, %s%s -> processing at ${outW}x$outH$memoryNote, %.2f fps"
                .format(
                    Locale.US, info.fps, info.durationUs / 1e6, info.mime.removePrefix("video/").uppercase(),
                    if (info.color.spec.isHdr) " HDR ${info.color.spec.transfer}" else if (info.tenBit) " 10-bit" else "", outFps,
                ),
        )
        info.note?.let { progress.log("   file: $it") }
        frameRate = outFps
        clearTemp()
        val store = if (req.resume) JobStore.open(ctx) ?: throw IOException("The unfinished job's files are gone.") else JobStore.create(ctx, req)
        var decoderLogged = false
        val cancelled = { progress.isCancelled }
        val openAt = { from: Int ->
            val announce = !decoderLogged
            decoderLogged = true
            VideoFrameSource(ctx, req.media, info, outW, outH, startUs, endUs, opt.fps, store.pts, timing, progress::log, colorPool, announce, from, cancelled)
        }
        val total = { store.found.size }
        try {
            if (req.resume) {
                JobStore.blocked(ctx, store.json)?.let { throw CannotContinue(it) }
                // same size as before, whatever memory is free now: the frames must match
                outW = store.json.getInt("w"); outH = store.json.getInt("h")
                progress.log("   continuing an unfinished job: ${store.found.size} frame(s) searched, ${store.written} finished")
            } else {
                store.json.put("w", outW).put("h", outH).put("fps", outFps); store.save()
            }
            if (info.hasAudio) timing.measure("audio") { store.copyAudio(ctx, req.media, startUs, endUs, progress::log) }
            progress.onTick = { watchStorage(store) }
            val sink = VideoFrameSink(store, outFps, progress::log, timing, info, colorPool, cancelled)
            sink.use {
                val pipe = pipeline()
                val netM = maskNet()
                try {
                    pipe.cleanVideo(openAt, sink, restorer(video = true), netM, store)
                } finally {
                    if (pipe.uncleanedFrames > 0) { store.json.put("uncleaned", store.json.optInt("uncleaned") + pipe.uncleanedFrames); store.save() }
                }
                progress.step("Step:4/4 -- Convert images to video")
                if (sink.frameCount == 0) throw IllegalStateException("No frames were produced.")
            }
            // a source that stopped being readable partway must not pass as a complete video. The search can only notice an
            // end that came too early by the length the file states; cleaning is checked against what the search found.
            // A file that states none is compared with its sound.
            val length = if (info.durationUs > 0) info.durationUs else store.json.optLong("soundEnd")
            val want = (if (endUs > 0) min(endUs, length) else length) - startUs
            val missing = want - (store.pts.lastOrNull() ?: 0L) - (1e6 / info.fps).toLong()
            if (missing > max(1_000_000L, want / 50)) {
                store.json.put("missing", missing / 1e6); store.save()
                progress.log("   the video or its sound is %.1f s long but could be read only up to %.1f s".format(Locale.US, want / 1e6, (want - missing) / 1e6))
            }
            if (info.percentRead in 0 until 50) { store.json.put("percent", info.percentRead); store.save() }
            if (store.written < store.found.size) throw IOException("The original video could not be read to its end (${store.written} of ${store.found.size} frames).")
            return saveStore(store, "${baseName()}_${suffix()}", outFps)
        } catch (e: Throwable) {
            store.close()
            framesOut = store.written
            when {
                e is CancelledException && Jobs.stop == Stop.SAVE -> return saveStore(store, "${baseName()}_${suffix()}_partial", outFps)
                e is CancelledException && Jobs.stop == Stop.DISCARD -> { store.delete(); throw e }
                e is CancelledException -> throw JobPaused(JobPaused.text(Jobs.stop, store.written, total()))
                // nothing finished: nothing to keep
                store.written == 0 && store.found.isEmpty() -> { store.delete(); throw e }
                e is CannotContinue -> throw IOException("${e.message} It cannot continue." + if (store.written > 0) " The finished part can still be saved from the start screen." else "")
                isFull(e) -> throw JobPaused(JobPaused.text(Stop.STORAGE, store.written, total()))
                else -> throw IOException("${e.message ?: e}\n\nThe finished part is kept (${store.written} of ${total()} frames). You can try to continue, or save it.", e)
            }
        } finally {
            progress.onTick = null
        }
    }

    private fun isFull(e: Throwable): Boolean = generateSequence(e) { it.cause }.any { (it as? android.system.ErrnoException)?.errno == android.system.OsConstants.ENOSPC || it.message?.contains("ENOSPC") == true }

    /** Stops the job while there is still room to save what is finished. */
    private fun watchStorage(store: JobStore) {
        if (Jobs.stop == Stop.NONE && ctx.filesDir.usableSpace < store.videoBytes * 11 / 10 + RESERVE) {
            progress.log("   storage is almost full: pausing the job while its work can still be saved")
            Jobs.stop = Stop.STORAGE
        }
    }

    /** Only makes the video from what an unfinished job left. */
    fun saveUnfinished(): Pair<Uri, String> {
        val store = JobStore.open(ctx) ?: throw IOException("The unfinished job's files are gone.")
        if (store.written == 0) throw IOException("No frame was finished yet.")
        return saveStore(store, "${baseName()}_${suffix()}_partial", store.json.getDouble("fps"))
    }

    /** Makes the finished video(s) straight in the Gallery; the job's folder is deleted only after that worked. */
    private fun saveStore(store: JobStore, base: String, fps: Double): Pair<Uri, String> {
        progress.step("Saving")
        framesOut = store.written
        compareAt = compareFrame(store)
        // the app was closed while it saved: remove the hidden, unfinished Gallery entry that left
        store.json.optString("saving").takeIf { it.isNotEmpty() }?.let { u -> if (Media.isPending(ctx, Uri.parse(u))) runCatching { ctx.contentResolver.delete(Uri.parse(u), null, null) } }
        var first: Pair<Uri, String>? = null
        for (k in store.runs.indices) {
            val name = if (k == 0) "$base.mp4" else "${base}_part${k + 1}.mp4"
            val uri = timing.measure("save") { 
                Media.writeVideo(ctx, name, { store.json.put("saving", it.toString()); store.save() }) { fd -> store.mux(k, fd, (1e6 / fps).toLong()) }
             }
            val savedAs = "Movies/MosaicGone/${Media.savedName(ctx, uri, name)}"
            if (first == null) first = uri to savedAs else progress.log("   also saved $savedAs")
        }
        if (store.runs.size > 1) warn("The phone continued with a different video encoder, so the video was saved as ${store.runs.size} files (the others end in _part2 and so on).")
        store.json.optInt("uncleaned").let { if (it > 0) warn("$it of ${store.written} frames could not be cleaned and were saved unchanged (details in the log).") }
        store.json.optDouble("missing", 0.0).let { if (it > 0) warn("The last %.0f seconds of the original could not be read, so they are missing.".format(Locale.US, it)) }
        store.json.optInt("percent").let { if (it > 0) warn("Only $it% of the original file could be read, so the video may be shorter than the original.") }
        if (store.json.optBoolean("noSound")) warn("The sound could not be read, so the video is silent.")
        val r = first ?: throw IllegalStateException("No frames were produced.")
        store.delete()
        return r
    }

    /** A finished frame with a mosaic, near the middle of the video, for the before / after picture (times in µs). */
    private fun compareFrame(store: JobStore): CompareAt? {
        val n = minOf(store.runs.firstOrNull()?.samples ?: 0, store.found.size, store.pts.size)
        val biggest = (0 until n).maxOfOrNull { store.found[it].size } ?: return null
        val i = (0 until n).filter { store.found[it].size * 2 > biggest }.minByOrNull { kotlin.math.abs(it - n / 2) } ?: return null
        return CompareAt((opt.startTime * 1e6).toLong() + store.pts[i], store.pts[i])
    }

    private fun warn(s: String) { warning = listOfNotNull(warning, s).joinToString("\n") }

    /** Removes temporary videos that version 0.6 left behind. */
    private fun clearTemp() {
        ctx.cacheDir.listFiles { f -> f.name.startsWith(TEMP_NAME) }?.forEach { it.delete() }
    }

    private companion object {
        const val TEMP_NAME = "mosaicgone_out"
        /** kept free besides the room for the finished video */
        const val RESERVE = 100L shl 20
    }
}
