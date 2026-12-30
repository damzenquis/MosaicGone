package com.mosaicgone.app

import android.app.Activity
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.view.ViewCompat
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.bottomsheet.BottomSheetDialog

/** A question with its answers as a panel from the bottom of the screen: one line of explanation under each. */
object Sheet {
    class Choice(val title: String, val text: String, val main: Boolean = false, val act: () -> Unit)

    fun show(a: Activity, title: String, text: String?, choices: List<Choice>): BottomSheetDialog {
        val d = a.resources.displayMetrics.density
        fun dp(v: Int) = (v * d).toInt()
        val dialog = BottomSheetDialog(a)
        val box = LinearLayout(a).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(16), dp(22), dp(16), dp(20)) }
        fun line(parent: LinearLayout, s: String, style: Int, color: Int, size: Float) = parent.addView(TextView(a, null, 0, style).apply {
            this.text = s; textSize = size; setTextColor(a.getColor(color))
        })
        line(box, title, R.style.Title, R.color.ink, 21f)
        ViewCompat.setAccessibilityHeading(box.getChildAt(0), true)
        if (text != null) line(box, text, R.style.Small, R.color.muted, 15f)
        choices.forEachIndexed { i, c ->
            val row = LinearLayout(a).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundResource(if (c.main) R.drawable.chosen else R.drawable.card)
                foreground = a.obtainStyledAttributes(intArrayOf(android.R.attr.selectableItemBackground)).let { t -> t.getDrawable(0).also { t.recycle() } }
                clipToOutline = true
                setPadding(dp(14), dp(11), dp(14), dp(12))
                isClickable = true; isFocusable = true
                setOnClickListener { dialog.dismiss(); c.act() }
            }
            line(row, c.title, R.style.Title, if (c.main) android.R.color.white else R.color.ink, 17f)
            line(row, c.text, R.style.Small, if (c.main) android.R.color.white else R.color.muted, 14f)
            box.addView(row, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { topMargin = dp(if (i == 0) 16 else 8) })
        }
        dialog.setContentView(ScrollView(a).apply { addView(box) })
        dialog.behavior.state = BottomSheetBehavior.STATE_EXPANDED
        dialog.behavior.skipCollapsed = true
        dialog.show()
        return dialog
    }
}
