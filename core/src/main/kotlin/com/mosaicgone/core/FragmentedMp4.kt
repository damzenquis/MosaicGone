package com.mosaicgone.core

import java.nio.ByteBuffer

/**
 * Where every sample of a fragmented MP4 is. Streamed and downloaded videos are often made of fragments, without stating
 * their length. Android's reader takes a fragment without a picture (only sound) for the end of the video, so it can stop
 * after a few seconds without an error; this list is read from the file itself and is complete.
 */
class FragmentedMp4 private constructor(val tracks: List<Track>) {

    /** One track's samples in the order they are stored (decoding order); times in µs. */
    class Track(val video: Boolean, val id: Int, internal val scale: Long, internal val shift: Long, /** 0, or the size of the length before each NAL unit (H.264, HEVC) */ val nalLength: Int) {
        private var at = LongArray(256); private var pts = LongArray(256); private var len = IntArray(256); private var key = BooleanArray(256)
        var count = 0
            private set
        /** where the next fragment starts if it does not say, in the track's own time */
        internal var next = 0L
        /** added to the fragments' times: a file joined from several streams starts again at 0 */
        internal var jump = 0L

        internal fun add(offset: Long, size: Int, time: Long, sync: Boolean) {
            if (count == at.size) { val n = count * 2; at = at.copyOf(n); pts = pts.copyOf(n); len = len.copyOf(n); key = key.copyOf(n) }
            at[count] = offset; len[count] = size; pts[count] = Math.floorDiv((time - shift) * 1_000_000L, scale); key[count] = sync; count++
        }

        internal fun rebase(us: Long) { for (i in 0 until count) pts[i] -= us }
        internal val first get() = (0 until count).minOfOrNull { pts[it] } ?: 0L

        fun offset(i: Int) = at[i]
        fun size(i: Int) = len[i]
        fun time(i: Int) = pts[i]
        fun sync(i: Int) = key[i]
        fun bytes(): Long { var s = 0L; for (i in 0 until count) s += len[i]; return s }

        /** the time between two samples on average */
        val sampleUs: Double get() = if (count < 2) 0.0 else ((0 until count).maxOf { pts[it] } - first) / (count - 1.0)
        val durationUs: Long get() = if (count == 0) 0L else (0 until count).maxOf { pts[it] } + sampleUs.toLong()

        /** the last sync sample that is not after [us], or the first one */
        fun syncBefore(us: Long): Int {
            var best = -1
            for (i in 0 until count) if (key[i] && (best < 0 || pts[i] <= us)) best = i
            return maxOf(best, 0)
        }
    }

    /** Reads [n] bytes at a position of the file; null or fewer bytes at its end. */
    fun interface Bytes { fun read(at: Long, n: Int): ByteArray? }

    private class Defaults(val duration: Int, val size: Int, val flags: Int)

    companion object {
        /** The index, or null if the file is not a fragmented MP4 (or is encrypted, or not understood). */
        fun open(length: Long, file: Bytes): FragmentedMp4? = runCatching { Reader(length, file).read() }.getOrNull()

        private const val MAX_HEADER = 64 shl 20
        private const val NOT_SYNC = 0x10000
        private const val SEARCH = 1 shl 20
    }

    private class Reader(val length: Long, val file: Bytes) {
        val tracks = LinkedHashMap<Int, Track>()
        val defaults = HashMap<Int, Defaults>()
        var fragments = 0

        /** the start of the next fragment at or after [from], where the boxes no longer line up (a damaged file); -1 = none */
        private fun nextFragment(from: Long): Long {
            var at = from
            while (at + 16 <= length) {
                val b = file.read(at, SEARCH) ?: return -1
                val w = ByteBuffer.wrap(b)
                for (i in 0..b.size - 16) if (b[i + 4] == 'm'.code.toByte() && w.getInt(i + 4) == MOOF && w.getInt(i + 12) == MFHD) return at + i
                if (b.size < SEARCH) return -1
                at += SEARCH - 15
            }
            return -1
        }

        fun read(): FragmentedMp4? {
            var at = 0L
            // only looked at once a fragment is found, so an ordinary MP4 costs nothing
            var header: ByteBuffer? = null
            while (at + 8 <= length) {
                val h = file.read(at, 16) ?: break
                if (h.size < 8) break
                val b = ByteBuffer.wrap(h)
                var size = b.int.toLong() and 0xffffffffL
                val type = b.int
                var head = 8
                if (size == 1L) { if (h.size < 16) break; size = b.long; head = 16 } else if (size == 0L) size = length - at
                if (at == 0L && (size < head || !name(type).all { it in ' '..'~' })) return null
                if (size < head || !name(type).all { it in ' '..'~' }) { if (fragments == 0) break; at = nextFragment(at + 1); if (at < 0) break; continue }
                // the header boxes are small; a file cut off inside one has nothing usable after it
                if (type == MOOV || type == MOOF) {
                    if (at + size > length || size > MAX_HEADER) break
                    val body = file.read(at + head, (size - head).toInt()) ?: break
                    if (body.size < size - head) break
                    if (type == MOOV) { if (header == null) header = ByteBuffer.wrap(body) }
                    else {
                        if (fragments++ == 0) moov(header ?: return null)
                        moof(ByteBuffer.wrap(body), at)
                    }
                }
                at += size
            }
            if (fragments == 0) return null
            val list = tracks.values.filter { it.count > 0 }
            if (list.none { it.video }) return null
            // a recording taken from the middle of a stream keeps the stream's clock: start at 0
            val start = list.minOf { it.first }
            if (start > 1_000_000) list.forEach { it.rebase(start) }
            return FragmentedMp4(list)
        }

        private fun name(t: Int) = String(charArrayOf((t ushr 24 and 255).toChar(), (t ushr 16 and 255).toChar(), (t ushr 8 and 255).toChar(), (t and 255).toChar()))

        /** Every box in [b], as its own buffer. */
        private inline fun each(b: ByteBuffer, f: (Int, ByteBuffer) -> Unit) {
            while (b.remaining() >= 8) {
                val p = b.position()
                var n = b.int.toLong() and 0xffffffffL
                val t = b.int
                if (n == 1L) n = b.long else if (n == 0L) n = (b.limit() - p).toLong()
                if (n < b.position() - p || p + n > b.limit()) return
                f(t, (b.duplicate().limit((p + n).toInt()) as ByteBuffer).slice())
                b.position((p + n).toInt())
            }
        }

        private fun find(b: ByteBuffer, vararg path: Int): ByteBuffer? {
            var cur = b.duplicate()
            for (t in path) { var hit: ByteBuffer? = null; each(cur) { k, x -> if (k == t && hit == null) hit = x }; cur = hit ?: return null }
            return cur
        }

        private fun ByteBuffer.version(): Int = int ushr 24
        private fun ByteBuffer.skip(n: Int): ByteBuffer { position(position() + n); return this }

        private fun moov(b: ByteBuffer) {
            val movie = find(b, MVHD)?.let { if (it.version() == 1) it.skip(16).int else it.skip(8).int }?.toLong()?.coerceAtLeast(1) ?: 1000L
            each(b.duplicate()) { t, trak -> if (t == TRAK) trak(trak, movie) }
            find(b, MVEX)?.let { x -> each(x) { t, d -> if (t == TREX) { d.int; val id = d.int; d.int; defaults[id] = Defaults(d.int, d.int, d.int) } } }
        }

        private fun trak(b: ByteBuffer, movie: Long) {
            val id = find(b, TKHD)!!.let { if (it.version() == 1) it.skip(16).int else it.skip(8).int }
            val video = when (find(b, MDIA, HDLR)!!.skip(8).int) { VIDE -> true; SOUN -> false; else -> return }
            val scale = find(b, MDIA, MDHD)!!.let { if (it.version() == 1) it.skip(16).int else it.skip(8).int }.toLong()
            val stbl = find(b, MDIA, MINF, STBL)!!
            var nal = 0
            find(stbl, STSD)!!.skip(8).let { e ->
                each(e) { t, d ->
                    require(t != ENCV && t != ENCA) { "encrypted" }
                    if (video && nal == 0) {
                        d.skip(78)
                        find(d.slice(), AVCC)?.let { nal = (it.get(4).toInt() and 3) + 1 }
                        find(d.slice(), HVCC)?.let { nal = (it.get(21).toInt() and 3) + 1 }
                    }
                }
            }
            // an edit list moves the track: an empty edit delays it, a start inside the media cuts its beginning
            var shift = 0L
            find(b, EDTS, ELST)?.let { e ->
                val v = e.version()
                var delay = 0L
                for (i in 0 until e.int) {
                    val dur = if (v == 1) e.long else e.int.toLong() and 0xffffffffL
                    val start = if (v == 1) e.long else e.int.toLong()
                    e.int
                    if (start < 0) delay += dur else { shift = start; break }
                }
                shift -= delay * scale / movie
            }
            val t = Track(video, id, scale, shift, nal)
            tracks[id] = t
            stored(stbl, t)
        }

        /** Samples listed in the header itself: some recorders put the first seconds there. */
        private fun stored(stbl: ByteBuffer, t: Track) {
            val sz = find(stbl, STSZ) ?: return
            sz.int
            val same = sz.int
            val n = sz.int
            if (n <= 0) return
            val tts = find(stbl, STTS)!!.skip(8)
            val ctts = find(stbl, CTTS)?.skip(8)
            val keys = find(stbl, STSS)?.skip(4)?.let { k -> HashSet<Int>().apply { repeat(k.int) { add(k.int - 1) } } }
            val stco = find(stbl, STCO)?.skip(4)
            val co = stco ?: find(stbl, CO64)!!.skip(4)
            val chunks = co.int
            val stsc = find(stbl, STSC)!!.skip(4)
            var runs = stsc.int
            var per = 0
            var nextFirst = if (runs > 0) stsc.int else Int.MAX_VALUE
            var i = 0
            var left = 0; var delta = 0; var cLeft = 0; var c = 0
            for (chunk in 1..chunks) {
                if (chunk == nextFirst) { per = stsc.int; stsc.int; runs--; nextFirst = if (runs > 0) stsc.int else Int.MAX_VALUE }
                var at = if (stco != null) co.int.toLong() and 0xffffffffL else co.long
                repeat(per) {
                    if (i >= n) return
                    if (left == 0) { left = tts.int; delta = tts.int }
                    if (ctts != null && cLeft == 0) { cLeft = ctts.int; c = ctts.int }
                    val size = if (same > 0) same else sz.int
                    if (at + size <= length) t.add(at, size, t.next + c, keys == null || i in keys)
                    at += size; t.next += delta; left--; cLeft--; i++
                }
            }
        }

        private fun moof(b: ByteBuffer, moofAt: Long) {
            var dataEnd = moofAt
            each(b) { type, traf ->
                if (type == TRAF) {
                    val h = find(traf, TFHD)!!
                    val flags = h.int and 0xffffff
                    val id = h.int
                    val d = defaults[id]
                    val base = if (flags and 1 != 0) h.long else if (flags and 0x20000 != 0) moofAt else dataEnd
                    if (flags and 2 != 0) h.int
                    val duration = if (flags and 8 != 0) h.int else d?.duration ?: 0
                    val size = if (flags and 0x10 != 0) h.int else d?.size ?: 0
                    val sampleFlags = if (flags and 0x20 != 0) h.int else d?.flags ?: 0
                    val t = tracks[id]
                    if (t != null) find(traf, TFDT)?.let { x ->
                        val time = (if (x.version() == 1) x.long else x.int.toLong() and 0xffffffffL)
                        // back to the start in the middle of the file: another stream was joined on
                        if (t.count > 0 && time + t.jump < t.next - t.scale) t.jump = t.next - time
                        t.next = time + t.jump
                    }
                    var at = base
                    each(traf.duplicate().also { it.position(0) }) { k, r ->
                        if (k == TRUN) {
                            val v = r.int
                            val f = v and 0xffffff
                            val n = r.int
                            if (f and 1 != 0) at = base + r.int
                            val firstFlags = if (f and 4 != 0) r.int else null
                            for (i in 0 until n) {
                                val dur = if (f and 0x100 != 0) r.int else duration
                                val len = if (f and 0x200 != 0) r.int else size
                                val own = if (f and 0x400 != 0) r.int else if (i == 0 && firstFlags != null) firstFlags else sampleFlags
                                val c = if (f and 0x800 != 0) r.int.let { if (v ushr 24 == 0) it.toLong() and 0xffffffffL else it.toLong() } else 0L
                                if (t != null) {
                                    // a download that was cut off: only what is really in the file
                                    if (len > 0 && at + len <= length) t.add(at, len, t.next + c, own and NOT_SYNC == 0)
                                    t.next += dur
                                }
                                at += len
                            }
                        }
                    }
                    dataEnd = at
                }
            }
        }
    }
}

private fun box(s: String) = (s[0].code shl 24) or (s[1].code shl 16) or (s[2].code shl 8) or s[3].code
private val MOOV = box("moov"); private val MOOF = box("moof"); private val MVHD = box("mvhd"); private val TRAK = box("trak"); private val TKHD = box("tkhd")
private val MDIA = box("mdia"); private val MDHD = box("mdhd"); private val HDLR = box("hdlr"); private val MINF = box("minf"); private val STBL = box("stbl")
private val STSD = box("stsd"); private val STSZ = box("stsz"); private val STTS = box("stts"); private val CTTS = box("ctts"); private val STSS = box("stss")
private val STSC = box("stsc"); private val STCO = box("stco"); private val CO64 = box("co64"); private val EDTS = box("edts"); private val ELST = box("elst")
private val MFHD = box("mfhd"); private val MVEX = box("mvex"); private val TREX = box("trex"); private val TRAF = box("traf"); private val TFHD = box("tfhd"); private val TFDT = box("tfdt"); private val TRUN = box("trun")
private val VIDE = box("vide"); private val SOUN = box("soun"); private val AVCC = box("avcC"); private val HVCC = box("hvcC"); private val ENCV = box("encv"); private val ENCA = box("enca")
