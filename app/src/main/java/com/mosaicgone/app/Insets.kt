package com.mosaicgone.app

import android.view.View
import android.view.ViewGroup
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding

/**
 * Android 15 draws apps behind the status and navigation bars and ignores the status bar colour: the header grows
 * upwards behind the status bar, so both have its colour, and the rest stays clear of the bars and the keyboard.
 * [screen] holds the header and, below it, the rest. Older versions report no insets here and colour the status bar from the theme.
 */
object Insets {
    fun apply(screen: ViewGroup, header: View, panelHeader: View? = null) {
        ViewCompat.setOnApplyWindowInsetsListener(screen) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            val keyboard = insets.getInsets(WindowInsetsCompat.Type.ime())
            header.updatePadding(left = bars.left, top = bars.top, right = bars.right)
            panelHeader?.updatePadding(top = bars.top)
            screen.updatePadding(bottom = maxOf(bars.bottom, keyboard.bottom))
            screen.getChildAt(1).updatePadding(left = bars.left, right = bars.right)
            insets
        }
    }
}
