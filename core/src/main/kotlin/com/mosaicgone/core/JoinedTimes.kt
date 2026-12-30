package com.mosaicgone.core

/**
 * One continuous clock for a file joined from streams that each have their own. Without it the pictures of the second
 * stream would be older than those already shown, and be left out.
 *
 * Feed every sample in file order with [add]; the tracks are counted separately, as they do not switch at the same sample.
 */
class JoinedTimes {
    private class Part(var first: Long, var last: Long, var pauses: Long = 0)
    private val parts = HashMap<Boolean, ArrayList<Part>>()
    /** the pictures' sync samples: number in the file, part */
    private val syncAt = ArrayList<IntArray>()
    private val syncTime = ArrayList<Long>()
    var pictures = 0; private set
    var bytes = 0L; private set

    fun add(video: Boolean, time: Long, size: Long, sync: Boolean) {
        val list = parts.getOrPut(video) { ArrayList() }
        val p = list.lastOrNull()
        if (p == null || restarts(p.last, time)) list.add(Part(time, time))
        else { if (time - p.last > 1_000_000) p.pauses += time - p.last; p.first = minOf(p.first, time); p.last = maxOf(p.last, time) }
        if (video) { if (sync) { syncAt.add(intArrayOf(pictures, list.size - 1)); syncTime.add(time) }; pictures++ }
        bytes += size
    }

    val joined get() = parts.values.any { it.size > 1 }

    /** what to add to the times of each part, the same for picture and sound so they stay together */
    val shifts: LongArray by lazy {
        val n = parts.values.maxOfOrNull { it.size } ?: 0
        val out = LongArray(n)
        var end = 0L
        for (k in 0 until n) {
            val here = parts.values.mapNotNull { it.getOrNull(k) }
            if (k > 0) out[k] = end + frameUs - here.minOf { it.first }
            end = maxOf(end, here.maxOf { it.last } + out[k])
        }
        out
    }

    private val frameUs: Long get() = parts[true]?.let { v -> val span = v.sumOf { it.last - it.first - it.pauses }; if (pictures > v.size) span / (pictures - v.size) else 0L } ?: 0L
    /** pictures per second, or 0 */
    val rate: Double get() = frameUs.let { if (it > 0) 1e6 / it else 0.0 }
    /** time of the first sample; Android counts from there */
    val startUs: Long get() = parts.values.minOfOrNull { it[0].first } ?: 0L
    /** length up to the end of the last picture */
    val durationUs: Long get() = parts[true]?.let { v -> v.indices.maxOf { v[it].last + shifts[it] } + frameUs } ?: 0L

    /** the number in the file of the last sync picture that is not after [us] (in the continuous clock) */
    fun syncBefore(us: Long): Int { var best = 0; for (i in syncAt.indices) if (syncTime[i] + shifts[syncAt[i][1]] <= us) best = syncAt[i][0]; return best }

    companion object {
        /** pictures are stored slightly out of order; a clock going back further than that is another stream's */
        fun restarts(latest: Long, time: Long) = time < latest - 1_000_000
    }
}
