package com.mosaicgone.app

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import android.view.accessibility.AccessibilityNodeInfo
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/** The logo's look in the app: square tiles in its colours. Used only for tiles; everything else has the theme's one colour. */
private object Tiles {
    /** the logo's colours from left to right */
    val colors = intArrayOf(
        0xFF3A5BFF.toInt(), 0xFF5A6CF5.toInt(), 0xFFFB2F4B.toInt(), 0xFFFB4438.toInt(), 0xFFFC6D34.toInt(), 0xFFFC8D2E.toInt(),
        0xFFFCCB3A.toInt(), 0xFFA6EE7A.toInt(), 0xFF5BE39A.toInt(), 0xFF4DCDE5.toInt(), 0xFF37AFFC.toInt(), 0xFF8FD0FF.toInt(),
    )

    /** the same scatter every time: 0..1 for tile [n] */
    fun scatter(n: Int): Float { val x = sin(n * 127.1 + 3) * 43758.5; return (x - kotlin.math.floor(x)).toFloat() }
}

/** Progress as a row of tiles; [percent] null: something is happening, but there is nothing to count yet. */
class TileBar @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    var percent: Double? = null
        set(v) { if (field != v) { field = v; invalidate() } }

    private val paint = Paint()
    private val empty = ctx.getColor(R.color.line)
    private val gap = 2.5f * resources.displayMetrics.density

    init { importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_YES }

    private fun side(w: Int) = (w - gap * (COUNT - 1)) / COUNT

    override fun onMeasure(w: Int, h: Int) {
        val width = MeasureSpec.getSize(w)
        setMeasuredDimension(width, min(side(width), 14 * resources.displayMetrics.density).toInt().coerceAtLeast(1))
    }

    override fun onDraw(canvas: Canvas) {
        val s = side(width)
        val p = percent
        val wave = SystemClock.uptimeMillis() % 1600 / 1600f * (COUNT + 6) - 3
        for (i in 0 until COUNT) {
            val on = if (p != null) p >= (i + 1) * 100.0 / COUNT - 0.01 else abs(i - wave) < 3
            paint.color = if (on) Tiles.colors[i * Tiles.colors.size / COUNT] else empty
            val x = i * (s + gap)
            canvas.drawRect(x, 0f, x + s, height.toFloat(), paint)
        }
        if (p == null && isShown && ValueAnimator.areAnimatorsEnabled()) postInvalidateDelayed(60)
    }

    override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        info.className = "android.widget.ProgressBar"
        percent?.let { info.rangeInfo = AccessibilityNodeInfo.RangeInfo.obtain(AccessibilityNodeInfo.RangeInfo.RANGE_TYPE_PERCENT, 0f, 100f, it.toFloat()) }
    }

    private companion object { const val COUNT = 24 }
}

/** The logo's tiles drifting away over the start screen, to the right of where the logo and the title are. */
class DissolveView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private val paint = Paint()

    init { importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO }

    override fun onDraw(canvas: Canvas) {
        val d = resources.displayMetrics.density
        val drift = ValueAnimator.areAnimatorsEnabled() && !Jobs.isBusy
        val time = if (drift) SystemClock.uptimeMillis() % 600_000 / 1000.0 else 0.0
        for (i in 0 until 120) {
            val u = Tiles.scatter(i)
            val v = Tiles.scatter(i + 200)
            val x = 0.46f + u * 0.56f
            val y = v * 0.84f
            // clear of the logo and of the title
            if (x < 0.86f && y > 0.10f && y < 0.56f || x < 0.62f && y > 0.56f) continue
            val size = (16 - u * 10) * (0.5f + Tiles.scatter(i + 90) * 0.7f) * d
            paint.color = Tiles.colors[min(11, 5 + (Tiles.scatter(i + 50) * 7).toInt())]
            paint.alpha = ((0.9f - u * 0.45f) * 255).toInt()
            val dx = if (i % 3 == 0) (sin(time * 0.9 + i) * 5 * d).toFloat() else 0f
            val dy = if (i % 3 == 0) (sin(time * 0.7 + i * 2) * 5 * d).toFloat() else 0f
            canvas.drawRect(x * width + dx, y * height + dy, x * width + dx + size, y * height + dy + size, paint)
        }
        if (drift && isShown) postInvalidateDelayed(50)
    }
}

/**
 * Shows a picture; [push] shows a finished frame by letting the mosaic it had fall away tile by tile. Frames that arrive
 * meanwhile wait (only the newest is kept), so every reveal can be seen.
 */
class RevealView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private class Tile(val x: Int, val y: Int, val leavesAt: Float)

    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var after: Bitmap? = null
    private var before: Bitmap? = null
    private var tiles = emptyList<Tile>()
    private var side = 1
    private var start = 0L
    private var next: Preview? = null
    private val showNext = Runnable { next?.let { next = null; show(it) } }
    private val from = Rect()
    private val to = RectF()

    init { importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO }

    fun set(picture: Bitmap?) {
        removeCallbacks(showNext)
        next = null; before = null; tiles = emptyList(); start = 0; after = picture
        invalidate()
    }

    fun push(p: Preview) {
        val left = start + TOTAL_MS - SystemClock.uptimeMillis()
        next = p
        removeCallbacks(showNext)
        if (left <= 0) showNext.run() else postDelayed(showNext, left)
    }

    private fun show(p: Preview) {
        after = p.after
        before = p.before?.takeIf { ValueAnimator.areAnimatorsEnabled() && it.width == p.after.width && it.height == p.after.height }
        tiles = before?.let { changed(it, p.after) }.orEmpty()
        start = if (tiles.isEmpty()) 0 else SystemClock.uptimeMillis()
        invalidate()
    }

    /** the tiles whose picture differs: where the mosaic was */
    private fun changed(a: Bitmap, b: Bitmap): List<Tile> {
        val w = a.width; val h = a.height
        side = max(4, max(w, h) / 36)
        val pa = IntArray(w * h).also { a.getPixels(it, 0, w, 0, 0, w, h) }
        val pb = IntArray(w * h).also { b.getPixels(it, 0, w, 0, 0, w, h) }
        val out = ArrayList<Tile>()
        for (ty in 0..(h - 1) / side) for (tx in 0..(w - 1) / side) {
            var diff = 0; var n = 0
            for (y in ty * side until min(h, (ty + 1) * side) step 2) for (x in tx * side until min(w, (tx + 1) * side) step 2) {
                val p = pa[y * w + x]; val q = pb[y * w + x]
                diff += abs(Color.red(p) - Color.red(q)) + abs(Color.green(p) - Color.green(q)) + abs(Color.blue(p) - Color.blue(q)); n++
            }
            if (diff > 6 * n) out += Tile(tx * side, ty * side, 0f)
        }
        val l = out.minOfOrNull { it.x } ?: return out
        val span = max(1, out.maxOf { it.x } - l)
        return out.map { Tile(it.x, it.y, Tiles.scatter(it.x * 13 + it.y * 29) * 0.5f + (it.x - l) / span.toFloat() * 0.3f) }
    }

    override fun onDraw(canvas: Canvas) {
        val a = after ?: return
        val s = min(width.toFloat() / a.width, height.toFloat() / a.height)
        val l = (width - a.width * s) / 2
        val t = (height - a.height * s) / 2
        to.set(l, t, l + a.width * s, t + a.height * s)
        canvas.drawBitmap(a, null, to, paint)
        val b = before ?: return
        val time = (SystemClock.uptimeMillis() - start - HOLD_MS) / SWEEP_MS.toFloat()
        if (time >= 1) { before = null; tiles = emptyList(); return }
        for (tile in tiles) {
            val z = ((tile.leavesAt + 0.2f - time) / 0.2f).coerceIn(0f, 1f)
            if (z == 0f) continue
            from.set(tile.x, tile.y, min(b.width, tile.x + side), min(b.height, tile.y + side))
            val cx = l + (from.left + from.right) * s / 2; val cy = t + (from.top + from.bottom) * s / 2
            val hw = from.width() * s * z / 2 + 0.3f; val hh = from.height() * s * z / 2 + 0.3f
            to.set(cx - hw, cy - hh, cx + hw, cy + hh)
            canvas.drawBitmap(b, from, to, paint)
        }
        postInvalidateOnAnimation()
    }

    override fun onDetachedFromWindow() { removeCallbacks(showNext); super.onDetachedFromWindow() }

    private companion object {
        const val HOLD_MS = 350
        const val SWEEP_MS = 1100
        /** then the clean picture stays a moment */
        const val TOTAL_MS = HOLD_MS + SWEEP_MS + 900
    }
}
