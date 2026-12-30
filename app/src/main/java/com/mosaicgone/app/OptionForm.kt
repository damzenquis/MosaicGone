package com.mosaicgone.app

import android.annotation.SuppressLint
import android.app.Activity
import android.graphics.Typeface
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.widget.SwitchCompat
import com.mosaicgone.core.OptionError
import com.mosaicgone.core.Options

/**
 * Fine-tune: every option of a job, in groups that open one at a time. The values are plain text by name ([values]), so
 * they can be compared, saved and put back as a whole; [options] turns them into a job's [Options].
 */
class OptionForm(private val a: Activity, private val parent: LinearLayout, private val onChange: () -> Unit) {

    private class Item(val get: () -> String, val set: (String) -> Unit)
    private class Group(val key: String, val body: LinearLayout, val sub: TextView, val arrow: ImageView, val summary: () -> String)

    private val items = LinkedHashMap<String, Item>()
    private val groups = ArrayList<Group>()
    private var quiet = false
    private lateinit var command: TextView

    /** the restorer, chosen on the settings page */
    var model = Options.RESTORER
        set(v) { if (field != v) { field = v; changed() } }

    /** the name shown in the command */
    var fileName = ""

    private val watcher = object : TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
        override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
        override fun afterTextChanged(s: Editable?) = changed()
    }

    init {
        items["model"] = Item({ model }, { model = it })
        build()
        openGroup(null)
    }

    val values: Map<String, String> get() = items.mapValues { it.value.get() }

    operator fun get(key: String) = items.getValue(key).get()

    operator fun set(key: String, v: String) = items.getValue(key).set(v)

    /** Puts back [v] (names it does not know are ignored) as one change. */
    fun restore(v: Map<String, String>) = all { for ((k, x) in v) items[k]?.set?.invoke(x) }

    /** The options a tuned job sets; model, FPS, start, length and the typed options stay. */
    fun apply(o: Options) = all {
        this["mask_threshold"] = o.maskThreshold.toString()
        this["medfilt_num"] = o.medfiltNum.toString()
        this["min_mosaic_size"] = o.minMosaicSize.toString()
        this["ex_mult"] = o.exMult
        this["feather"] = (!o.noFeather).toString()
        this["all_mosaic_area"] = o.allMosaicArea.toString()
        this["enhance_patch"] = o.enhancePatch.toString()
        this["sr_model"] = o.srModel
        this["denoise"] = o.denoiseLevel.toString()
        this["max_video"] = o.maxVideoSize.toString()
        this["threads"] = o.threads.toString()
        this["affinity"] = o.affinity.toString()
        this["parallel_sharpen"] = o.parallelSharpen.toString()
        this["parallel_color"] = o.parallelColor.toString()
    }

    private fun all(block: () -> Unit) {
        quiet = true
        try { block() } finally { quiet = false }
        changed()
    }

    private fun changed() {
        if (quiet || !::command.isInitialized) return
        command.text = try { options().toCommandLine(fileName.ifEmpty { "<file>" }) } catch (e: OptionError) { "⚠ ${e.message}" }
        groups.forEach { it.sub.text = it.summary() }
        onChange()
    }

    private fun int(key: String, name: String) = this[key].trim().ifEmpty { "0" }.toIntOrNull() ?: throw OptionError("$name must be a whole number")

    /** Builds Options from the form, then applies the typed options on top. */
    fun options(): Options {
        val o = Options(
            mode = this["mode"],
            modelName = model,
            fps = int("fps", "Frame rate"),
            startTime = Options.parseTime(this["start"].ifBlank { "0" }),
            lastTime = Options.parseTime(this["duration"].ifBlank { "0" }),
            maskThreshold = this["mask_threshold"].trim().ifEmpty { "128" }.toIntOrNull() ?: throw OptionError("Detection threshold must be a whole number"),
            enhancePatch = this["enhance_patch"].toBoolean(),
            srModel = this["sr_model"],
            denoiseStrength = this["denoise"].toDouble(),
            noFeather = !this["feather"].toBoolean(),
            allMosaicArea = this["all_mosaic_area"].toBoolean(),
            medfiltNum = int("medfilt_num", "Smoothing"),
            minMosaicSize = int("min_mosaic_size", "Smallest mosaic"),
            exMult = this["ex_mult"].trim().ifEmpty { "auto" },
            maxVideoSize = int("max_video", "Largest size"),
            threads = int("threads", "AI threads"),
            affinity = this["affinity"].toBoolean(),
            parallelSharpen = this["parallel_sharpen"].toBoolean(),
            parallelColor = this["parallel_color"].toBoolean(),
        )
        Options.applyArgs(o, this["extra"])
        return o
    }

    // ------------------------------------------------------------------ the options

    private fun build() {
        group("clean", "Cleaning", { "Threshold ${this["mask_threshold"]}, " + if (this["all_mosaic_area"].toBoolean()) "every mosaic" else "largest mosaic" }) {
            choice(it, "mode", "Mode", "Auto picks what suits the model. Both models clean mosaics, so the two do the same today.", listOf("auto" to "Auto", "clean" to "Clean"))
            number(it, "mask_threshold", "Detection threshold", "0 to 255. Higher only cleans spots the detector is sure about (fewer false spots, may miss faint mosaics); lower also cleans weaker detections.", 128, 8, 0, 255)
            number(it, "medfilt_num", "Smoothing", "Frames, an odd number. Higher keeps the cleaned area steadier but slower to follow movement; lower follows fast motion but may jitter.", 11, 2, 1, 99)
            number(it, "min_mosaic_size", "Smallest mosaic", "Pixels. Higher skips small mosaics so only big ones get cleaned; 0 uses the model's default (32).", 0, 16, 0, 2048)
            field(it, "ex_mult", "Area around the mosaic", "\"auto\" or a number. Higher repaints a wider margin around each mosaic (safer edges); lower stays tight around it; auto uses 1.5, what the restorer was trained on.", "auto")
            switch(it, "feather", "Soft edges", "Blends the cleaned area into the picture. Off: pastes it with a hard edge (slightly faster, the edge may show).", true)
            switch(it, "all_mosaic_area", "Find all mosaic areas", "Treats all mosaics in a frame as one area instead of cleaning only the largest. Use it when they are close together; far apart, they can be missed.", false)
        }
        group("sharpen", "Sharpening", { if (this["enhance_patch"].toBoolean()) "On, " + (if (this["sr_model"] == Options.SR_ANIME) "smooth" else "textured") else "Off" }) {
            switch(it, "enhance_patch", "Sharpen the cleaned area", "Real-ESRGAN sharpens the repaired area only (crisper, a few seconds more per video frame). For a more realistic look, use Textured with noise removal at 0.", false)
            choice(it, "sr_model", "Style", "Smooth (realesr-animevideov3) is best for animation; Textured (realesr-general-x4v3) keeps more real-photo texture.", listOf(Options.SR_ANIME to "Smooth", Options.SR_GENERAL to "Textured"))
            choice(it, "denoise", "Remove noise", "Textured only: 0 keeps grain and fine detail, 1 removes noise for a smoother look.", listOf("0.0" to "0", "0.5" to "0.5", "1.0" to "1"), 1)
            switch(it, "parallel_sharpen", "Sharpen on the spare cores", "Videos: sharpens while the next frames are cleaned (same result, usually much less waiting).", true)
        }
        group("video", "Video", { partText() + ", " + if (this["fps"].trim().ifEmpty { "0" } == "0") "original frame rate" else "${this["fps"]} FPS" }) {
            number(it, "fps", "Frame rate (FPS)", "0 keeps the original. Lower means fewer frames to clean, so it finishes sooner.", 0, 5, 0, 240)
            field(it, "start", "Start time", "HH:MM:SS. Where cleaning begins: a later time skips more of the video's start.", NO_TIME)
            field(it, "duration", "Length", "HH:MM:SS. How much to clean from the start time: shorter is a quicker test, 0 runs to the end.", NO_TIME)
            number(it, "max_video", "Largest size", "Pixels on the short side. Lower (e.g. 720) is faster with less detail; 0 keeps the video's own size.", 0, 120, 0, 8640)
        }
        group("speed", "Performance", { if (this["threads"].trim().ifEmpty { "0" } == "0") "AI threads automatic" else "AI threads: ${this["threads"]}" }) {
            number(it, "threads", "AI threads", "0 uses one per fast core. More is faster up to the number of fast cores but runs hotter; fewer is cooler and slower.", 0, 1, 0, 64)
            switch(it, "affinity", "Keep the AI on the fast cores", "Usually faster and steadier.", true)
            switch(it, "parallel_color", "Colour conversion on the spare cores", "Helps from 720p up and with HDR videos.", false)
            it.addView(text(a.getString(R.string.detected_cpu, CpuTopology.current.describe()), R.style.Small, 13f), params(top = 10, bottom = 6))
        }
        group("expert", "Expert", { "Typed options and the full command" }) {
            field(it, "extra", "Typed options", "Applied on top of everything above, e.g. --medfilt_num 7 --no_feather. Leave it empty if unsure.", "", wide = true)
            command = text("", R.style.Small, 11f).apply {
                typeface = Typeface.MONOSPACE
                setTextColor(a.getColor(R.color.code_ink)); setBackgroundResource(R.drawable.box); setPadding(dp(8), dp(8), dp(8), dp(8)); setTextIsSelectable(true)
            }
            it.addView(command, params(top = 6, bottom = 6))
        }
    }

    /** which part of the video is cleaned, in words */
    fun partText(): String {
        val (s, d) = try { Options.parseTime(this["start"].ifBlank { "0" }) to Options.parseTime(this["duration"].ifBlank { "0" }) } catch (_: OptionError) { return "Check the times" }
        fun t(x: Double) = x.toLong().let { if (it >= 3600) "%d:%02d:%02d".format(it / 3600, it / 60 % 60, it % 60) else "%d:%02d".format(it / 60, it % 60) }
        return when {
            s == 0.0 && d == 0.0 -> "Whole video"
            s == 0.0 && d < 60 -> "First ${d.toLong()} seconds"
            d == 0.0 -> "From ${t(s)}"
            else -> "${t(s)} to ${t(s + d)}"
        }
    }

    // ------------------------------------------------------------------ groups and rows

    private fun dp(v: Int) = (v * a.resources.displayMetrics.density).toInt()
    private fun params(top: Int = 0, bottom: Int = 0, w: Int = MATCH_PARENT, h: Int = WRAP_CONTENT) = LinearLayout.LayoutParams(w, h).apply { topMargin = dp(top); bottomMargin = dp(bottom) }
    private fun text(s: String, style: Int, size: Float) = TextView(a, null, 0, style).apply { text = s; textSize = size }
    private fun ripple(v: View) { v.foreground = a.obtainStyledAttributes(intArrayOf(android.R.attr.selectableItemBackground)).let { t -> t.getDrawable(0).also { t.recycle() } } }

    private fun group(key: String, title: String, summary: () -> String, fill: (LinearLayout) -> Unit) {
        val card = LinearLayout(a).apply { orientation = LinearLayout.VERTICAL; setBackgroundResource(R.drawable.card); clipToOutline = true }
        val names = LinearLayout(a).apply { orientation = LinearLayout.VERTICAL }
        val sub = text("", R.style.Small, 14f)
        names.addView(text(title, R.style.Title, 17f)); names.addView(sub)
        val arrow = ImageView(a).apply { setImageResource(R.drawable.ic_down) }
        val head = LinearLayout(a).apply { gravity = Gravity.CENTER_VERTICAL; minimumHeight = dp(62); setPadding(dp(14), dp(8), dp(14), dp(8)); ripple(this) }
        head.addView(names, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f)); head.addView(arrow, dp(24), dp(24))
        val body = LinearLayout(a).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(14), 0, dp(14), dp(8)) }
        fill(body)
        card.addView(head, params()); card.addView(body, params())
        parent.addView(card, params(top = 8))
        val g = Group(key, body, sub, arrow, summary)
        groups += g
        head.setOnClickListener {
            openGroup(if (g.body.visibility == View.VISIBLE) null else key)
            // a group near the bottom opens out of sight: bring it up
            card.post { card.requestRectangleOnScreen(android.graphics.Rect(0, 0, card.width, card.height)) }
        }
    }

    /** the open group, or null */
    val openKey get() = groups.firstOrNull { it.body.visibility == View.VISIBLE }?.key

    fun openGroup(key: String?) = groups.forEach {
        val on = it.key == key
        it.body.visibility = if (on) View.VISIBLE else View.GONE
        it.arrow.rotation = if (on) 180f else 0f
        (it.arrow.parent as View).stateDescription(if (on) "Open" else "Closed")
    }

    private fun View.stateDescription(s: String) = androidx.core.view.ViewCompat.setStateDescription(this, s)

    /** a line above, the row itself, and what it does under it */
    private fun row(p: LinearLayout, row: View, help: String) {
        p.addView(View(a).apply { setBackgroundColor(a.getColor(R.color.line)) }, params(h = dp(1)))
        p.addView(row, params(top = 8))
        p.addView(text(help, R.style.Small, 13f), params(top = 2, bottom = 12))
    }

    private fun label(title: String) = text(title, R.style.Title, 16f).apply { typeface = Typeface.DEFAULT }

    private fun switch(p: LinearLayout, key: String, title: String, help: String, default: Boolean) {
        val s = SwitchCompat(a).apply {
            text = title; textSize = 16f; setTextColor(a.getColor(R.color.ink)); minHeight = dp(44)
            showText = false; setThumbResource(R.drawable.switch_thumb); setTrackResource(R.drawable.switch_track); thumbTintList = null; trackTintList = null
            switchMinWidth = dp(44); switchPadding = dp(12); isChecked = default
            setOnCheckedChangeListener { _, _ -> changed() }
        }
        items[key] = Item({ s.isChecked.toString() }, { s.isChecked = it.toBoolean() })
        row(p, s, help)
    }

    // lint (SetTextI18n) asks for locale-formatted numbers; these boxes are read back with toIntOrNull(), which only
    // understands plain ASCII digits, so locale digits (e.g. Arabic) would break the options: plain text is right
    @SuppressLint("SetTextI18n")
    private fun edit(key: String, title: String, value: String, number: Boolean) = EditText(a).apply {
        setText(value); textSize = 16f; setTextColor(a.getColor(R.color.ink)); setBackgroundResource(R.drawable.box); gravity = Gravity.CENTER
        setPadding(dp(6), 0, dp(6), 0); isSingleLine = true; contentDescription = title
        inputType = if (number) InputType.TYPE_CLASS_NUMBER else InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        addTextChangedListener(watcher)
        items[key] = Item({ text.toString() }, { if (text.toString() != it) setText(it) })
    }

    private fun number(p: LinearLayout, key: String, title: String, help: String, default: Int, step: Int, min: Int, max: Int) {
        val e = edit(key, title, default.toString(), number = true)
        fun button(sign: String, by: Int, says: String) = TextView(a).apply {
            text = sign; textSize = 21f; gravity = Gravity.CENTER; setTextColor(a.getColor(R.color.ink)); setBackgroundResource(R.drawable.box); ripple(this)
            contentDescription = "$says, $title"; isFocusable = true
            setOnClickListener { e.setText(((e.text.toString().trim().toIntOrNull() ?: default).toLong() + by).coerceIn(min.toLong(), max.toLong()).toString()) }
        }
        val r = LinearLayout(a).apply { gravity = Gravity.CENTER_VERTICAL }
        r.addView(label(title), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        r.addView(button("−", -step, "Less"), dp(44), dp(44))
        r.addView(e, LinearLayout.LayoutParams(dp(62), dp(44)).apply { marginStart = dp(4); marginEnd = dp(4) })
        r.addView(button("+", step, "More"), dp(44), dp(44))
        row(p, r, help)
    }

    private fun field(p: LinearLayout, key: String, title: String, help: String, default: String, wide: Boolean = false) {
        val e = edit(key, title, default, number = false)
        val r = LinearLayout(a).apply { gravity = Gravity.CENTER_VERTICAL; if (wide) orientation = LinearLayout.VERTICAL }
        if (wide) { e.gravity = Gravity.START or Gravity.CENTER_VERTICAL; r.addView(label(title), params(bottom = 6)); r.addView(e, params(h = dp(44))) }
        else { r.addView(label(title), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f)); r.addView(e, dp(110), dp(44)) }
        row(p, r, help)
    }

    private fun choice(p: LinearLayout, key: String, title: String, help: String, values: List<Pair<String, String>>, default: Int = 0) {
        val r = LinearLayout(a).apply { orientation = LinearLayout.VERTICAL }
        val seg = Segments(a, values) { changed() }.also { it.value = values[default].first }
        r.addView(label(title), params(bottom = 6)); r.addView(seg.view, params(h = dp(44)))
        items[key] = Item({ seg.value }, { v -> if (values.any { it.first == v }) seg.value = v })
        row(p, r, help)
    }

    companion object {
        const val NO_TIME = "00:00:00"
        /** the choices automatic settings leave alone, so they can follow them */
        val KEPT = setOf("model", "mode", "fps", "start", "duration", "extra")
        /** belong to one video, not to the user's taste */
        val PER_FILE = setOf("start", "duration")
    }
}

/** A few choices side by side, one of them chosen. [values]: name to label. */
class Segments(a: Activity, values: List<Pair<String, String>>, val view: LinearLayout = LinearLayout(a), private val onPick: (String) -> Unit) {
    private val parts = values.map { (name, label) ->
        name to TextView(a).apply {
            text = label; textSize = 15f; gravity = Gravity.CENTER; isFocusable = true
            setOnClickListener { if (value != name) { value = name; onPick(name) } }
        }
    }
    private val on = a.getColor(android.R.color.white)
    private val off = a.getColor(R.color.ink)

    var value: String = values[0].first
        set(v) {
            field = v
            for ((name, t) in parts) {
                val chosen = name == v
                t.isSelected = chosen
                t.setTextColor(if (chosen) on else off)
                if (chosen) t.setBackgroundResource(R.drawable.chosen) else t.background = null
            }
        }

    init {
        view.setBackgroundResource(R.drawable.outline)
        parts.forEach { view.addView(it.second, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)) }
        value = values[0].first
    }
}
