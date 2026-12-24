package com.mosaicgone.app

import android.util.TypedValue
import android.view.View
import android.view.ViewGroup
import android.view.ViewTreeObserver
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updateLayoutParams
import androidx.core.view.updatePadding
import com.google.android.material.textfield.TextInputLayout

/**
 * Sizes the main screen's controls so everything fits without scrolling, whatever the screen: smaller on small
 * screens, a little larger on tall ones, with the same space above every control in [stack]. [expanding] (More Options)
 * is left out of the sum, so opening it scrolls instead of shrinking the rest. Text never goes below [MIN_TEXT] of its
 * size, so a very large system font on a tiny screen can still need scrolling.
 *
 * @param columns the halves of the screen (stacked, or side by side)
 * @param stack the controls of the last column that are evenly spaced, from top to bottom; what is then still free goes
 *   above and below the last one
 * @param checkRow the one in [stack] that is taller than it looks (a check box's tap area), evened out in the spacing
 * @param content changes whenever a text on the screen does, which may need a new fit
 */
class ScreenFit(
    private val scroll: ScrollView,
    private val columns: List<LinearLayout>,
    private val sideBySide: Boolean,
    private val stack: List<View>,
    private val checkRow: ViewGroup,
    private val expanding: View,
    private val content: () -> Any,
) : ViewTreeObserver.OnPreDrawListener {

    private class Base(
        val view: View, val height: Int, val marginTop: Int, val marginBottom: Int,
        val padTop: Int, val padBottom: Int, val minHeight: Int, val textPx: Float,
        /** the text inside a text box: at least as tall as a drop-down's arrow, so boxes in a row stay equal */
        val inBox: Boolean,
    )

    private val density = scroll.resources.displayMetrics.density
    private val bases = ArrayList<Base>()
    private var fitted: Any? = null

    init {
        columns.forEach { c -> for (i in 0 until c.childCount) collect(c.getChildAt(i)) }
        scroll.viewTreeObserver.addOnPreDrawListener(this)
    }

    private fun collect(v: View, inBox: Boolean = false) {
        if (v === expanding) return
        val lp = v.layoutParams as ViewGroup.MarginLayoutParams
        bases += Base(v, lp.height, lp.topMargin, lp.bottomMargin, v.paddingTop, v.paddingBottom, v.minimumHeight, (v as? TextView)?.textSize ?: 0f, inBox)
        // a text box lays out its own frame and label; only the text inside is sized
        if (v is TextInputLayout) v.editText?.let { collect(it, inBox = true) }
        else if (v is ViewGroup) for (i in 0 until v.childCount) collect(v.getChildAt(i))
    }

    override fun onPreDraw(): Boolean {
        val keyboard = ViewCompat.getRootWindowInsets(scroll)?.isVisible(WindowInsetsCompat.Type.ime()) == true
        // with the keyboard up the screen scrolls, as before, instead of shrinking under the user's fingers
        if (keyboard || scroll.height == 0) return true
        val state = listOf(scroll.width, scroll.height, content())
        if (state == fitted) return true
        fitted = state
        fit()
        return false // lay out again with the new sizes before anything is drawn
    }

    private fun fit() {
        val frame = scroll.getChildAt(0)
        val room = scroll.height - scroll.paddingTop - scroll.paddingBottom - frame.paddingTop - frame.paddingBottom
        val largest = (room / density / ROOM_AT_FULL_SIZE).coerceIn(1f, MAX_SCALE)
        var scale = largest
        if (gapAt(largest, room) < MIN_GAP_DP * density * largest) {
            var lo = MIN_SCALE
            var hi = largest
            repeat(7) { val mid = (lo + hi) / 2; if (gapAt(mid, room) >= MIN_GAP_DP * density * mid) lo = mid else hi = mid }
            scale = lo
        }
        val even = gapAt(scale, room)
        val gap = even.coerceIn(MIN_GAP_DP * density * scale, MAX_GAP_DP * density * scale)
        val rest = ((even - gap) * (stack.size + 1)).coerceAtLeast(0f)
        val hidden = hiddenInCheckRow()
        for ((i, v) in stack.withIndex()) {
            var top = gap
            if (v === checkRow) top -= hidden
            if (i > 0 && stack[i - 1] === checkRow) top -= hidden
            if (i == stack.lastIndex && !sideBySide) top += rest / 2
            v.updateLayoutParams<ViewGroup.MarginLayoutParams> { topMargin = top.toInt() }
        }
    }

    /** the space above each control of the [stack], and below the last, that fills the screen with everything at [scale] */
    private fun gapAt(scale: Float, room: Int): Float {
        size(scale)
        val h = columns.map { heightOf(it) }
        // side by side, a first column that is too tall must shrink as well
        if (sideBySide && h.dropLast(1).any { it > room }) return Float.NEGATIVE_INFINITY
        val used = if (sideBySide) h.last() else h.sum()
        return (room - used + 2 * hiddenInCheckRow()) / (stack.size + 1)
    }

    /** empty part of the check box's tap area above (and below) what is seen of the row */
    private fun hiddenInCheckRow(): Float {
        var seen = CHECK_DP * density
        for (i in 1 until checkRow.childCount) seen = maxOf(seen, checkRow.getChildAt(i).measuredHeight.toFloat())
        return ((checkRow.measuredHeight - seen) / 2).coerceAtLeast(0f)
    }

    private fun heightOf(c: LinearLayout): Int {
        c.measure(
            View.MeasureSpec.makeMeasureSpec(c.width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
        )
        return c.measuredHeight - if (expanding.parent === c && expanding.visibility != View.GONE) expanding.measuredHeight else 0
    }

    private fun size(scale: Float) {
        val text = scale.coerceIn(MIN_TEXT, MAX_TEXT)
        fun px(base: Int) = (base * scale).toInt()
        for (b in bases) {
            b.view.updateLayoutParams<ViewGroup.MarginLayoutParams> {
                // buttons stay big enough to tap
                if (b.height > 0) height = maxOf(px(b.height), minOf(b.height, (MIN_TAP_DP * density).toInt()))
                topMargin = if (b.view in stack) 0 else px(b.marginTop)
                bottomMargin = px(b.marginBottom)
            }
            b.view.updatePadding(top = px(b.padTop), bottom = px(b.padBottom))
            val min = if (b.inBox) (BOX_DP * density).toInt()
            else maxOf(px(b.minHeight), minOf(b.minHeight, (MIN_TAP_DP * density).toInt()))
            if (min > 0) {
                b.view.minimumHeight = min
                (b.view as? TextView)?.minHeight = min // a text view keeps its own minimum as well
            }
            if (b.textPx > 0) (b.view as TextView).setTextSize(TypedValue.COMPLEX_UNIT_PX, b.textPx * text)
        }
    }

    private companion object {
        const val MIN_SCALE = 0.3f
        const val MAX_SCALE = 1.4f
        const val MIN_TEXT = 0.75f
        const val MAX_TEXT = 1.25f
        const val MIN_TAP_DP = 40
        const val BOX_DP = 48
        /** what is seen of a check box */
        const val CHECK_DP = 20
        const val MIN_GAP_DP = 14
        const val MAX_GAP_DP = 30
        /** below this much room (dp) nothing is made larger than designed */
        const val ROOM_AT_FULL_SIZE = 860f
    }
}
