package com.mosaicgone.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** A job stopped anywhere and continued gives exactly the frames of an uninterrupted one. */
class ResumeTest {
    private val quiet = object : Progress { override fun log(msg: String) { if ("continuing" in msg) println("LAB   $msg") } }
    private val clip = File(PipelineTest.gt, "shapes/mosaic").listFiles { f -> f.name.endsWith(".png") }!!.sortedBy { it.name }.map { PipelineTest.load(it) }
    private val plain = Img(clip[0].w, clip[0].h, 3)
    /** 47 frames: mosaic, a gap without any, then mosaic again */
    private val video = clip + clip.takeLast(3).reversed() + List(8) { plain } + clip.take(15)

    private inner class Src(from: Int) : FrameSource {
        var i = from
        override val estimatedFrames = video.size
        override fun next() = video.getOrNull(i++)
        override fun close() {}
    }

    private class Stop : RuntimeException()

    /** keeps what is saved, like the job folder on the phone; stops the job after [stopFound] / [stopWritten] */
    private class Saved(var stopFound: Int = Int.MAX_VALUE, var stopWritten: Int = Int.MAX_VALUE) : VideoCheckpoint, FrameSink {
        override val found = ArrayList<Found>()
        val out = ArrayList<Img>()
        override var frameW = 0; override var frameH = 0; override var searched = false
        override val written get() = out.size
        override fun found(f: Found, frameW: Int, frameH: Int) { if (found.size >= stopFound) throw Stop(); found.add(f); this.frameW = frameW; this.frameH = frameH }
        override fun searched() { searched = true }
        override fun write(img: Img) { if (out.size >= stopWritten) throw Stop(); out.add(img) }
        override fun close() {}
    }

    private fun run(s: Saved, model: String = Options.RESTORER, parallel: Boolean = true) =
        Pipeline(Options(modelName = model, parallel = parallel).resolve(), quiet).cleanVideo({ Src(it) }, s, PipelineTest.restorer(model = model), PipelineTest.maskNet(), s)

    @Test fun stoppedAnywhereIsIdentical() {
        val old = ArrayList<Img>()
        Pipeline(Options(modelName = Options.RESTORER).resolve(), quiet).cleanMosaicVideoRestorer({ Src(0) }, object : FrameSink {
            override fun write(img: Img) { old.add(img) }
            override fun close() {}
        }, PipelineTest.restorer(), PipelineTest.maskNet())
        val full = Saved().also { run(it) }
        same("with saving on", old, full.out)
        for (stop in listOf(1, 11, 12, 13, 16, 23, 24, 30, 33, 40, 46)) {
            val s = Saved(stopWritten = stop)
            try { run(s) } catch (e: Stop) { }
            assertEquals(stop, s.written)
            s.stopWritten = Int.MAX_VALUE
            run(s)
            same("stopped after $stop written", old, s.out)
        }
        // twice, during the search and the cleaning
        val s = Saved(stopFound = 20)
        try { run(s) } catch (e: Stop) { }
        s.stopFound = Int.MAX_VALUE; s.stopWritten = 14
        try { run(s) } catch (e: Stop) { }
        s.stopWritten = Int.MAX_VALUE
        run(s)
        same("stopped in the search and in the cleaning", old, s.out)
    }

    private fun same(what: String, a: List<Img>, b: List<Img>) {
        assertEquals(what, a.size, b.size)
        val d = a.indices.count { !a[it].data.contentEquals(b[it].data) }
        println("LAB $what: ${a.size} frames, $d differ")
        assertTrue(what, d == 0)
    }
}
