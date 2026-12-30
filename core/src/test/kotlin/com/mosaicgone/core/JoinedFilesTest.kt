package com.mosaicgone.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class JoinedFilesTest {
    private fun packet(pid: Int, count: Int, start: Boolean = false, body: ByteArray = ByteArray(184) { pid.toByte() }) =
        byteArrayOf(0x47, ((if (start) 0x40 else 0) or (pid shr 8)).toByte(), pid.toByte(), (0x10 or (count and 15)).toByte()) + body.copyOf(184)

    private fun table(id: Int, body: ByteArray) = byteArrayOf(0, id.toByte(), 0xb0.toByte(), (body.size + 9).toByte(), 0, 1, 0xc1.toByte(), 0, 0) + body + ByteArray(4)
    private fun b(vararg v: Int) = ByteArray(v.size) { v[it].toByte() }

    /** a segment: its tables, then [n] picture and sound packets */
    private fun segment(video: Int, audio: Int, pmt: Int, n: Int): ByteArray {
        var s = packet(0, 0, true, table(0, b(0, 1, 0xe0 or (pmt shr 8), pmt))) +
            packet(pmt, 0, true, table(2, b(0xe0 or (video shr 8), video, 0xf0, 0, 0x1b, 0xe0 or (video shr 8), video, 0xf0, 0, 0x0f, 0xe0 or (audio shr 8), audio, 0xf0, 0)))
        for (i in 0 until n) s += packet(video, i) + packet(audio, i)
        return s
    }

    private fun open(f: ByteArray) = TsRepair.open(f.size.toLong()) { at, n -> f.copyOfRange(at.toInt(), minOf(f.size, at.toInt() + n)) }
    private fun TsRepair.all() = ByteArray(size.toInt()).also { out ->
        var p = 0
        while (p < out.size) p += read(p.toLong(), out, p, minOf(1000, out.size - p)) // not in whole packets, like Android asks
        assertEquals(-1, read(size, out, 0, 10))
    }
    private fun pid(b: ByteArray, k: Int) = (b[k * 188 + 1].toInt() and 31 shl 8) or (b[k * 188 + 2].toInt() and 255)
    private fun counts(b: ByteArray, id: Int) = (0 until b.size / 188).filter { pid(b, it) == id }.map { b[it * 188 + 3].toInt() and 15 }

    @Test fun cleanStreamsAndOtherFilesAreLeftAlone() {
        assertNull(open(segment(256, 257, 4096, 40)))
        assertNull(open(ByteArray(5000) { 1 })); assertNull(open(ByteArray(0)))
    }

    @Test fun bytesBetweenSegmentsAreLeftOut() {
        val a = segment(256, 257, 4096, 21)
        val r = open(a + ByteArray(700) { (it * 7).toByte() } + a + ByteArray(3) + a)!!
        val out = r.all()
        assertEquals(3 * a.size, out.size)
        assertEquals((0 until 63).map { it and 15 }, counts(out, 256))
        assertEquals((0 until 63).map { it and 15 }, counts(out, 257))
    }

    @Test fun otherTrackNumbersBecomeTheFirstOnes() {
        // the second segment swaps the two numbers
        val out = open(segment(256, 257, 4096, 5) + segment(257, 256, 4100, 5) + segment(256, 257, 4096, 5))!!.all()
        assertEquals(15, counts(out, 256).size); assertEquals(15, counts(out, 257).size)
        val pictures = (0 until out.size / 188).filter { pid(out, it) == 256 }.map { out[it * 188 + 100].toInt() }
        assertEquals(List(5) { 0 } + List(5) { 1 } + List(5) { 0 }, pictures)
    }

    @Test fun theClockIsReadFromThePackets() {
        fun pes(ms: Long): ByteArray { val t = ms * 90; return b(0, 0, 1, 0xe0, 0, 0, 0x80, 0x80, 5, 0x21 or (t shr 29).toInt(), (t shr 22).toInt(), (t shr 14).toInt() or 1, (t shr 7).toInt(), (t shl 1).toInt() or 1) }
        fun part(from: Long): ByteArray { var s = segment(256, 257, 4096, 0); for (i in 0 until 50) s += packet(256, i, true, pes(from + i * 40)) + packet(257, i, true, pes(from + i * 40)); return s }
        fun clock(f: ByteArray) = TsRepair.inspect(f.size.toLong()) { at, n -> f.copyOfRange(at.toInt(), minOf(f.size, at.toInt() + n)) }!!.clock
        val one = clock(part(1400) + part(3400))
        assertFalse(one.joined); assertEquals(100, one.pictures); assertEquals(1_400_000L, one.startUs)
        assertEquals(4_000_000L, one.durationUs - one.startUs); assertEquals(25.0, one.rate, 0.01)
        assertTrue(clock(part(90_000_000) + part(1400)).joined)
        assertEquals(90_000_000_000L, clock(part(90_000_000)).startUs)
    }

    @Test fun clocksThatStartAgainBecomeOne() {
        val t = JoinedTimes()
        for (part in 0 until 3) for (i in 0 until 50) {
            t.add(true, 1_000_000L + i * 40_000L, 10, i % 25 == 0)
            t.add(false, 1_000_000L + i * 40_000L, 1, true)
        }
        assertTrue(t.joined)
        assertEquals(150, t.pictures); assertEquals(1650L, t.bytes)
        assertEquals(listOf(0L, 2_000_000L, 4_000_000L), t.shifts.toList())
        assertEquals(7_000_000L, t.durationUs); assertEquals(25.0, t.rate, 0.01)
        assertEquals(0, t.syncBefore(1_500_000)); assertEquals(75, t.syncBefore(4_000_000)); assertEquals(125, t.syncBefore(9_000_000))
    }

    @Test fun picturesStoredOutOfOrderAreOneStream() {
        val t = JoinedTimes()
        for (i in listOf(0, 3, 1, 2, 6, 4, 5)) t.add(true, i * 40_000L, 1, i == 0)
        assertFalse(t.joined); assertEquals(280_000L, t.durationUs)
    }
}
