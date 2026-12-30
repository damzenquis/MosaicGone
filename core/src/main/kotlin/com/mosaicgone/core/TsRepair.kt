package com.mosaicgone.core

/**
 * An MPEG-TS file as one clean stream. Downloaded streams are often segments put one after the other, with other bytes
 * between them or new track numbers in some of them; Android's reader stops at the first, and leaves out the second. This
 * presents the same packets without the bytes between them and with the first segment's track numbers.
 */
class TsRepair private constructor(private val file: FragmentedMp4.Bytes, private val runs: List<Run>, private val epochs: List<Epoch>, /** bytes left out */ val skipped: Long) {
    private class Run(val at: Long, val first: Long, var packets: Long)
    /** from packet [first] on: [pids] get another number; [drop]: the tables are left out, as the first ones stay valid */
    private class Epoch(val first: Long, val pids: Map<Int, Int>, val drop: Set<Int>, /** added to the packets' counters, by their number in the file: a jump there would cost a picture */ val count: HashMap<Int, Int> = HashMap())

    val size: Long get() = runs.last().let { (it.first + it.packets) * PACKET }

    /** The same view over another opening of the same file. */
    fun over(other: FragmentedMp4.Bytes) = TsRepair(other, runs, epochs, skipped)

    /** the packets read last, as Android asks for a few at a time */
    private var ahead = ByteArray(0)
    private var aheadAt = 0L

    /** Reads up to [n] bytes at [pos] into [out]; -1 at the end. */
    @Synchronized
    fun read(pos: Long, out: ByteArray, offset: Int, n: Int): Int {
        if (pos >= size) return -1
        var done = 0
        while (done < n && pos + done < size) {
            val p = pos + done
            if (p < aheadAt || p >= aheadAt + ahead.size) { ahead = packets(p / PACKET) ?: break; aheadAt = p / PACKET * PACKET }
            val from = (p - aheadAt).toInt()
            val m = minOf(n - done, ahead.size - from)
            ahead.copyInto(out, offset + done, from, from + m)
            done += m
        }
        return if (done == 0 && n > 0) -1 else done
    }

    /** Packet [k] and those after it, from one run. */
    private fun packets(k: Long): ByteArray? {
        val r = runs.getOrNull(runs.binarySearch { if (it.first > k) 1 else if (it.first + it.packets <= k) -1 else 0 }) ?: return null
        val b = file.read(r.at + (k - r.first) * PACKET, minOf(r.first + r.packets - k, AHEAD).toInt() * PACKET) ?: return null
        if (b.size < PACKET) return null
        if (epochs.isNotEmpty()) for (i in 0 until b.size / PACKET) patch(b, i * PACKET, k + i)
        return if (b.size % PACKET == 0) b else b.copyOf(b.size / PACKET * PACKET)
    }

    private fun patch(b: ByteArray, p: Int, k: Long) {
        // the last one that starts at or before it
        val e = epochs.getOrNull(epochs.binarySearch { if (it.first <= k) -1 else 1 }.inv() - 1) ?: return
        val pid = pid(b, p)
        e.count[pid]?.let { b[p + 3] = (b[p + 3].toInt() and 0xf0 or (b[p + 3] + it and 15)).toByte() }
        val to = if (pid in e.drop) EMPTY else e.pids[pid] ?: return
        b[p + 1] = (b[p + 1].toInt() and 0xe0 or (to ushr 8)).toByte(); b[p + 2] = to.toByte()
    }

    companion object {
        const val PACKET = 188
        private const val EMPTY = 0x1fff
        private const val AHEAD = 2048L
        private const val CHUNK = PACKET * 8192
        private val VIDEO = setOf(0x01, 0x02, 0x10, 0x1b, 0x24)
        private val AUDIO = setOf(0x03, 0x04, 0x0f, 0x11, 0x81, 0x87)

        private fun pid(b: ByteArray, p: Int) = b[p + 1].toInt() and 0x1f shl 8 or (b[p + 2].toInt() and 255)

        fun isTs(head: ByteArray) = head.size > 4 * PACKET && (0..4).all { head[it * PACKET].toInt() == 0x47 }

        /** What a pass over the packets found: the clean view if one is needed, and the clock of the pictures and sound. */
        class Found(val clean: TsRepair?, val clock: JoinedTimes)

        /** null if the file is not MPEG-TS */
        fun inspect(length: Long, file: FragmentedMp4.Bytes): Found? = runCatching {
            if (!isTs(file.read(0, 5 * PACKET) ?: return null)) return null
            val s = Scan(length, file)
            Found(s.run(), s.clock)
        }.getOrNull()

        /** The clean view, or null if the file is not MPEG-TS or needs none. */
        fun open(length: Long, file: FragmentedMp4.Bytes): TsRepair? = inspect(length, file)?.clean

        private class Scan(val length: Long, val file: FragmentedMp4.Bytes) {
            val runs = ArrayList<Run>()
            val epochs = ArrayList<Epoch>()
            val clock = JoinedTimes()
            var packets = 0L
            /** the counter each track should go on with, by its number in the clean stream */
            val next = HashMap<Int, Int>()
            var pmt = -1
            /** the first table: kind of track (coding) to number */
            var tracks: Map<Int, Int>? = null
            var current: Map<Int, Int>? = null

            fun run(): TsRepair? {
                var at = 0L
                var skipped = 0L
                var lost = false
                while (at + PACKET <= length) {
                    val b = file.read(at, CHUNK + 3 * PACKET) ?: break
                    val end = at + b.size >= length
                    var p = 0
                    while (p + PACKET <= b.size && (p < CHUNK || end)) {
                        // a packet ends where the next one starts; after other bytes, three in a row make a new start
                        val ok = b[p].toInt() == 0x47 && (p + PACKET >= b.size || b[p + PACKET].toInt() == 0x47 || !lost && packets > 0) &&
                            (!lost || (1..3).all { p + it * PACKET >= b.size || b[p + it * PACKET].toInt() == 0x47 })
                        if (ok) {
                            val pos = at + p
                            // the last packet before other bytes can itself be cut off
                            val last = runs.lastOrNull()
                            if (last != null && last.at + last.packets * PACKET == pos) last.packets++ else { runs.add(Run(pos, packets, 1)); if (last != null) epochs.add(epochs.lastOrNull()?.let { Epoch(packets, it.pids, it.drop) } ?: Epoch(packets, emptyMap(), emptySet())) }
                            tables(b, p)
                            count(b, p)
                            time(b, p)
                            packets++; p += PACKET; lost = false
                        } else { lost = true; p++; skipped++ }
                    }
                    if (p == 0) break
                    at += p
                }
                if (runs.isEmpty() || runs.size == 1 && epochs.isEmpty()) return null
                return TsRepair(file, runs, epochs, skipped)
            }

            /** Where segments meet, the counters go on without a jump. */
            private fun count(b: ByteArray, p: Int) {
                val e = epochs.lastOrNull()
                val pid = pid(b, p)
                val out = e?.pids?.get(pid) ?: pid
                if (pid == EMPTY || b[p + 3].toInt() and 0x10 == 0) return
                val c = b[p + 3].toInt() and 15
                if (e != null && pid !in e.count) e.count[pid] = ((next[out] ?: c) - c) and 15
                next[out] = c + (e?.count?.get(pid) ?: 0) + 1 and 15
            }

            /** Each picture and piece of sound starts with a header that has its time (90 000 per second). */
            private fun time(b: ByteArray, p: Int) {
                if (b[p + 1].toInt() and 0x40 == 0 || b[p + 3].toInt() and 0x10 == 0) return
                val type = current?.entries?.firstOrNull { it.value == pid(b, p) }?.key ?: return
                var q = p + 4
                if (b[p + 3].toInt() and 0x20 != 0) q += 1 + u(b, q)
                if (q + 14 > p + PACKET || u(b, q) or u(b, q + 1) != 0 || u(b, q + 2) != 1 || u(b, q + 7) and 0x80 == 0) return
                val t = (u(b, q + 9) shr 1 and 7).toLong() shl 30 or (u(b, q + 10).toLong() shl 22) or (u(b, q + 11).toLong() shr 1 shl 15) or (u(b, q + 12).toLong() shl 7) or (u(b, q + 13).toLong() shr 1)
                clock.add(type in VIDEO, t * 100 / 9, 0, false)
            }

            private fun u(b: ByteArray, i: Int) = b[i].toInt() and 255

            /** Follows the tables that say which number is the picture and which the sound (each fits in one packet). */
            private fun tables(b: ByteArray, p: Int) {
                val id = pid(b, p)
                if (id != 0 && id != pmt || b[p + 1].toInt() and 0x40 == 0 || b[p + 3].toInt() and 0x10 == 0) return
                var q = p + 4
                if (b[p + 3].toInt() and 0x20 != 0) q += 1 + u(b, q)
                q += 1 + (if (q < p + PACKET) u(b, q) else return)
                val end = p + PACKET
                if (q + 12 > end) return
                val stop = minOf(end, q + 3 + (u(b, q + 1) and 15 shl 8 or u(b, q + 2)) - 4)
                if (id == 0 && u(b, q) == 0) {
                    var i = q + 8
                    while (i + 4 <= stop) { val n = u(b, i + 2) and 31 shl 8 or u(b, i + 3); if (u(b, i) or u(b, i + 1) != 0) { if (n != pmt) { pmt = n; renumber(current) }; return }; i += 4 }
                } else if (id == pmt && u(b, q) == 2) {
                    val found = LinkedHashMap<Int, Int>()
                    var i = q + 12 + (u(b, q + 10) and 15 shl 8 or u(b, q + 11))
                    while (i + 5 <= stop) {
                        val type = u(b, i)
                        if ((type in VIDEO && found.keys.none { it in VIDEO }) || (type in AUDIO && found.keys.none { it in AUDIO })) found[type] = u(b, i + 1) and 31 shl 8 or u(b, i + 2)
                        i += 5 + (u(b, i + 3) and 15 shl 8 or u(b, i + 4))
                    }
                    if (tracks == null) { if (found.keys.any { it in VIDEO }) { tracks = found; current = found; firstPmt = pmt } }
                    else if (found != current && found.isNotEmpty()) { current = found; renumber(found) }
                }
            }

            private var firstPmt = -1

            private fun renumber(now: Map<Int, Int>?) {
                val first = tracks ?: return
                val same = now == first && pmt == firstPmt
                val map = now.orEmpty().mapNotNull { (type, n) -> first[type]?.let { n to it } }.toMap()
                epochs.add(if (same) Epoch(packets, emptyMap(), emptySet()) else Epoch(packets, map, setOf(0, pmt)))
            }
        }
    }
}
