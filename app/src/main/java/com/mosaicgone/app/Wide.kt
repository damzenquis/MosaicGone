package com.mosaicgone.app

import android.content.res.Configuration
import android.view.View
import android.view.ViewGroup
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.widget.LinearLayout

/** A phone held sideways: the picture beside the controls instead of above them. */
object Wide {
    fun isWide(v: View) = v.resources.configuration.let { it.orientation == Configuration.ORIENTATION_LANDSCAPE && it.screenHeightDp < 600 }

    /**
     * Splits [page], a vertical column: [left] moves into a column of its own at the start (its first view takes the
     * height there is), everything else stays together in a second one. The space at the sides stays the page's own.
     */
    fun split(page: LinearLayout, vararg left: View) {
        if (!isWide(page)) return
        val ctx = page.context
        val space = (16 * page.resources.displayMetrics.density).toInt()
        val a = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }
        val b = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }
        for (v in left) { val p = v.layoutParams; (v.parent as ViewGroup).removeView(v); a.addView(v, p) }
        left[0].minimumHeight = 0
        left[0].layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f)
        while (page.childCount > 0) { val v = page.getChildAt(0); val p = v.layoutParams; page.removeViewAt(0); b.addView(v, p) }
        page.orientation = LinearLayout.HORIZONTAL
        page.addView(a, LinearLayout.LayoutParams(0, MATCH_PARENT, 1f).apply { marginStart = if (page.paddingLeft == 0) space else 0; topMargin = if (page.paddingTop == 0) space / 2 else 0; bottomMargin = if (page.paddingBottom == 0) space else 0 })
        page.addView(b, LinearLayout.LayoutParams(0, MATCH_PARENT, 1f).apply { marginStart = if (page.paddingLeft == 0) 0 else space })
    }
}
