package com.mosaicgone.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer

class FragmentedMp4Test {
    private fun ints(vararg v: Int): ByteArray = ByteBuffer.allocate(4 * v.size).apply { v.forEach { putInt(it) } }.array()
    private fun box(t: String, vararg parts: ByteArray): ByteArray = ByteArrayOutputStream().apply {
        write(ints(8 + parts.sumOf { it.size })); write(t.toByteArray()); parts.forEach { write(it) }
    }.toByteArray()

    /** track 1 = pictures (scale 1000, H.264), track 2 = sound (scale 1000) */
    private fun trak(id: Int, kind: String) = box(
        "trak", box("tkhd", ints(0, 0, 0, id, 0, 0)),
        box(
            "mdia", box("mdhd", ints(0, 0, 0, 1000, 0, 0)), box("hdlr", ints(0, 0), kind.toByteArray(), ints(0, 0, 0)),
            box("minf", box("stbl", box("stsd", ints(0, 1), if (kind == "vide") box("avc1", ByteArray(78), box("avcC", byteArrayOf(1, 100, 0, 30, -1, 0, 0))) else box("mp4a", ByteArray(28))), box("stsz", ints(0, 0, 0)))),
        ),
    )

    private val head = box("ftyp", "iso5".toByteArray(), ints(0)) +
        box("moov", box("mvhd", ints(0, 0, 0, 1000, 0)), trak(1, "vide"), trak(2, "soun"), box("mvex", box("trex", ints(0, 1, 1, 0, 0, 0)), box("trex", ints(0, 2, 1, 0, 0, 0))))

    /** a fragment of one track: [n] samples of 10 bytes, 100 ms each, the first one a sync sample */
    private fun fragment(track: Int, time: Int, n: Int): ByteArray {
        fun moof(data: Int) = box(
            "moof", box("mfhd", ints(0, 1)),
            box("traf", box("tfhd", ints(0x20000, track)), box("tfdt", ints(0, time)), box("trun", ints(0x701, n, data), *Array(n) { ints(100, 10, if (it == 0) 0x2000000 else 0x1010000) })),
        )
        return moof(moof(0).size + 8) + box("mdat", ByteArray(10 * n) { track.toByte() })
    }

    private fun open(b: ByteArray) = FragmentedMp4.open(b.size.toLong()) { at, n -> b.copyOfRange(at.toInt(), minOf(b.size, at.toInt() + n)) }
    private fun FragmentedMp4.video() = tracks.first { it.video }

    @Test fun readsOnPastFragmentsWithoutAPicture() {
        val b = head + fragment(1, 0, 10) + fragment(2, 0, 5) + fragment(2, 500, 5) + fragment(1, 1000, 10) + fragment(2, 1000, 10) + fragment(1, 2000, 3)
        val v = open(b)!!.video()
        assertEquals(23, v.count)
        assertEquals(2_300_000L, v.durationUs)
        assertEquals(4, v.nalLength)
        for (i in 0 until v.count) { assertEquals(i * 100_000L, v.time(i)); assertEquals(1.toByte(), b[v.offset(i).toInt()]); assertEquals(1.toByte(), b[v.offset(i).toInt() + 9]) }
        assertEquals(10, v.syncBefore(1_950_000)); assertEquals(20, v.syncBefore(2_000_000)); assertEquals(0, v.syncBefore(0))
    }

    @Test fun joinedStreamsAndMidStreamClocksGiveOneTimeline() {
        val joined = open(head + fragment(1, 0, 10) + fragment(1, 1000, 10) + head + fragment(1, 0, 10))!!.video()
        assertEquals((0 until 30).map { it * 100_000L }, (0 until 30).map { joined.time(it) })
        assertEquals(0L, open(head + fragment(1, 900_000, 10))!!.video().time(0))
    }

    @Test fun cutOffDownloadsKeepWhatIsThereAndOtherFilesAreLeftAlone() {
        val whole = head + fragment(1, 0, 10) + fragment(1, 1000, 10)
        assertEquals(17, open(whole.copyOf(whole.size - 25))!!.video().count)
        assertNotNull(open(whole))
        assertNull(open(head)); assertNull(open(ByteArray(100) { 0x47 })); assertNull(open(ByteArray(0)))
        assertNull(open(box("ftyp", ints(0)) + box("moov", box("mvhd", ints(0, 0, 0, 1000, 0)), trak(1, "vide")) + box("mdat", ByteArray(50))))
    }

    @Test fun headersWithoutTheFragmentTableAndDamagedPlacesAreReadToo() {
        val bare = box("ftyp", ints(0)) + box("moov", box("mvhd", ints(0, 0, 0, 1000, 0)), trak(1, "vide"))
        assertEquals(20, open(bare + fragment(1, 0, 10) + fragment(1, 1000, 10))!!.video().count)
        assertEquals(20, open(head + fragment(1, 0, 10) + ByteArray(333) + fragment(1, 1000, 10))!!.video().count)
    }
}
