package com.mosaicgone.app

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Size
import android.view.MotionEvent
import android.view.View
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.GravityCompat
import androidx.core.view.ViewCompat
import androidx.core.view.isVisible
import androidx.drawerlayout.widget.DrawerLayout
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.navigation.NavigationView
import com.mosaicgone.core.AutoTune
import com.mosaicgone.core.Gif
import com.mosaicgone.core.OptionError
import com.mosaicgone.core.Options
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** Select, tune, run: the start page, the chosen file with the settings picked for it, and Fine-tune with every option. */
class MainActivity : AppCompatActivity() {

    private enum class Page { START, SETTINGS, FINE }

    private var page = Page.START
    private var mediaUri: Uri? = null
    private var mediaIsVideo = false
    private var mediaName = ""
    /** size, length and frame rate of the chosen file; null until they are read */
    private var spec: AutoTune.Media? = null
    private var reasons = emptyList<String>()
    /** the form as the automatic settings left it: for this file, and (following a changed model or FPS) just now */
    private var auto = emptyMap<String, String>()
    private var followed = emptyMap<String, String>()

    private lateinit var form: OptionForm
    private lateinit var drawer: DrawerLayout

    private val prefs by lazy { getSharedPreferences("options", MODE_PRIVATE) }
    private val lastSettings by lazy { getSharedPreferences("last_settings", MODE_PRIVATE) }

    private fun <T : View> v(id: Int): T = findViewById(id)

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    // ------------------------------------------------------------------ choosing a file

    private val pickMedia = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) setMedia(uri)
    }

    /** any file from any folder or app (the gallery picker only lists what the media library indexed) */
    private val openFile = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) setMedia(uri)
    }

    private fun chooseMedia() {
        if (Jobs.isBusy) { openJob(); return } // one job at a time
        Sheet.show(
            this, "Choose a photo or video", null,
            listOf(
                Sheet.Choice("Gallery", "Photos and videos on this phone") { pickMedia.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo)) },
                Sheet.Choice("Files", "Any folder, SD card, USB drive or cloud app") { openFile.launch(arrayOf("image/*", "video/*", "application/octet-stream")) },
            ),
        )
    }

    /**
     * Shows the file and chooses its settings. Everything about it comes from the app that provides it (a cloud app may
     * even download it to answer), so it is read off the main thread. [restored]: the form's values from before the
     * screen was rebuilt, instead of new automatic ones.
     */
    private fun setMedia(uri: Uri, restored: Bundle? = null) {
        mediaUri = uri
        mediaName = ""
        spec = null
        v<RevealView>(R.id.picture).set(null)
        if (restored == null) show(Page.SETTINGS)
        lifecycleScope.launch {
            val info = withContext(Dispatchers.IO) {
                runCatching { Triple(Media.isVideo(this@MainActivity, uri), Media.displayName(this@MainActivity, uri), mediaSpec(uri)) }
            }
            if (mediaUri != uri) return@launch // another file was chosen meanwhile
            info.onFailure {
                mediaUri = null
                show(Page.START)
                toast(getString(R.string.cannot_read_file, it.message ?: it.javaClass.simpleName))
                return@launch
            }
            info.getOrThrow().let { (video, name, s) -> mediaIsVideo = video; mediaName = name; spec = s }
            form.fileName = mediaName
            if (restored == null) autoSelect()
            else {
                @Suppress("UNCHECKED_CAST", "DEPRECATION")
                (restored.getSerializable("auto") as? HashMap<String, String>)?.let { auto = it; followed = it }
                reasons = restored.getStringArrayList("reasons").orEmpty()
            }
            refresh()
            val picture = withContext(Dispatchers.IO) { picture(uri) }
            if (mediaUri == uri) v<RevealView>(R.id.picture).set(picture)
        }
    }

    private fun picture(uri: Uri): Bitmap? =
        runCatching { if (mediaIsVideo) Media.videoFrame(this, uri, ((spec?.durationSec ?: 0.0) * 1e6 / 3).toLong(), PICTURE, quick = true) else Media.decodeBitmap(this, uri, maxSide = PICTURE) }.getOrNull()
            ?: runCatching { contentResolver.loadThumbnail(uri, Size(PICTURE, PICTURE), null) }.getOrNull()

    // ------------------------------------------------------------------ pages

    private val back = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = show(if (page == Page.FINE) Page.SETTINGS else Page.START)
    }

    private fun show(p: Page) {
        page = p
        v<View>(R.id.pageStart).isVisible = p == Page.START
        v<View>(R.id.pageSettings).isVisible = p == Page.SETTINGS
        v<View>(R.id.pageFine).isVisible = p == Page.FINE
        back.isEnabled = p != Page.START
        currentFocus?.let { getSystemService(android.view.inputmethod.InputMethodManager::class.java).hideSoftInputFromWindow(it.windowToken, 0); it.clearFocus() }
        if (p == Page.START) loadUnfinished()
        refresh()
    }

    private fun isAuto() = auto.isEmpty() || form.values == auto

    /** Brings every text on the screen up to date with the file and the form. */
    private fun refresh() {
        if (!::form.isInitialized) return
        val ready = spec != null
        v<View>(R.id.backBtn).isVisible = page != Page.START
        v<View>(R.id.themeBtn).isVisible = page == Page.START
        v<View>(R.id.menuBtn).isVisible = page == Page.START
        v<View>(R.id.resetBtn).isVisible = page == Page.FINE && !isAuto()
        v<TextView>(R.id.title).text = when (page) {
            Page.START -> getString(R.string.app_name)
            Page.SETTINGS -> mediaName
            Page.FINE -> getString(R.string.fine_tune)
        }
        v<TextView>(R.id.subtitle).apply { text = spec?.let { describe(it) }; isVisible = page == Page.SETTINGS && ready }

        v<View>(R.id.loading).isVisible = !ready
        v<View>(R.id.settings).isVisible = ready
        v<View>(R.id.runBtn).isEnabled = ready
        v<TextView>(R.id.setTitle).setText(if (isAuto()) R.string.settings_auto else R.string.settings_yours)
        v<MaterialButton>(R.id.autoBtn).apply {
            setText(if (isAuto()) R.string.auto else R.string.back_to_auto)
            contentDescription = getString(if (isAuto()) R.string.auto_why else R.string.back_to_auto)
        }
        v<View>(R.id.fast).isSelected = form.model == Options.RESTORER
        v<View>(R.id.detailed).isSelected = form.model == Options.LADA
        v<TextView>(R.id.sharpenValue).setText(if (form["enhance_patch"].toBoolean()) R.string.on else R.string.off)
        v<View>(R.id.rowPart).isVisible = mediaIsVideo
        v<TextView>(R.id.partValue).text = form.partText()
        v<TextView>(R.id.fineValue).text = ""
        v<TextView>(R.id.estimate).apply {
            val sec = spec?.let { s -> try { AutoTune.estimate(deviceSpec(), s, form.options()) } catch (_: OptionError) { null } }
            text = sec?.takeIf { it > 0 }?.let { "Up to ${AutoTune.fmtEstimate(it)} on this phone" }
            isVisible = text.isNotEmpty()
        }
        v<View>(R.id.whyBtn).isVisible = reasons.isNotEmpty()
        v<View>(R.id.lastBtn).isVisible = lastSettings.all.any { (k, x) -> k !in OptionForm.PER_FILE && form.values[k] != null && form.values[k] != x }
    }

    private fun describe(m: AutoTune.Media): String {
        val size = "${m.width} × ${m.height}"
        if (m.kind == AutoTune.Kind.IMAGE) return size
        val t = Math.round(m.durationSec)
        val length = if (t >= 3600) "%d:%02d:%02d".format(t / 3600, t / 60 % 60, t % 60) else "%d:%02d".format(t / 60, t % 60)
        return "$length, $size, ${"%.2f".format(java.util.Locale.US, m.fps).trimEnd('0').trimEnd('.')} FPS"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        drawer = v(R.id.drawer)
        Insets.apply(v(R.id.screen), v(R.id.header), v<NavigationView>(R.id.sidePanel).getHeaderView(0))
        onBackPressedDispatcher.addCallback(this, back)
        Update.checkOnOpen(this)
        v<ImageButton>(R.id.themeBtn).apply {
            val dark = Theme.isDark(this@MainActivity)
            setImageResource(if (dark) R.drawable.ic_sun else R.drawable.ic_moon)
            contentDescription = getString(if (dark) R.string.to_light else R.string.to_dark)
            setOnClickListener { Theme.set(this@MainActivity, !dark) }
        }
        Wide.split(v<View>(R.id.hero).parent as LinearLayout, v(R.id.hero))
        Wide.split(v(R.id.pageSettings), v(R.id.picture))
        if (Wide.isWide(drawer)) v<View>(R.id.logo).layoutParams = LinearLayout.LayoutParams(dp(150), dp(74)).apply { bottomMargin = dp(12) }
        form = OptionForm(this, v(R.id.groups), ::onFormChanged)

        v<View>(R.id.hero).setOnClickListener { chooseMedia() }
        v<View>(R.id.chooseBtn).setOnClickListener { chooseMedia() }
        v<View>(R.id.supportBtn).setOnClickListener { Links.openInBrowser(this, Links.KO_FI) }
        v<View>(R.id.backBtn).setOnClickListener { back.handleOnBackPressed() }
        v<View>(R.id.fast).setOnClickListener { form.model = Options.RESTORER }
        v<View>(R.id.detailed).setOnClickListener { form.model = Options.LADA }
        v<View>(R.id.rowSharpen).setOnClickListener { form["enhance_patch"] = (!form["enhance_patch"].toBoolean()).toString() }
        v<View>(R.id.rowPart).setOnClickListener { choosePart() }
        v<View>(R.id.rowFine).setOnClickListener { show(Page.FINE) }
        v<View>(R.id.autoBtn).setOnClickListener { if (isAuto()) showReasons() else autoSelect() }
        v<View>(R.id.resetBtn).setOnClickListener { autoSelect() }
        v<View>(R.id.whyBtn).setOnClickListener { showReasons() }
        v<View>(R.id.lastBtn).setOnClickListener { form.restore(lastSettings.all.filterKeys { it !in OptionForm.PER_FILE }.mapValues { it.value.toString() }) }
        v<View>(R.id.fineDone).setOnClickListener { show(Page.SETTINGS) }
        v<View>(R.id.runBtn).setOnClickListener { onRun() }
        setUpSidePanel()

        // switching the theme rebuilds this screen: put back what was chosen and typed
        savedInstanceState?.let { b ->
            @Suppress("UNCHECKED_CAST", "DEPRECATION")
            (b.getSerializable("form") as? HashMap<String, String>)?.let { form.restore(it) }
            form.openGroup(b.getString("group"))
            @Suppress("DEPRECATION")
            val uri = b.getParcelable("media") as Uri?
            // a file whose settings were still being chosen is simply read again
            if (uri != null) setMedia(uri, b.takeIf { it.getBoolean("ready") })
            page = Page.valueOf(b.getString("page") ?: Page.START.name)
        }
        show(if (mediaUri == null) Page.START else page)

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                Jobs.status.collect { if (it is JobStatus.Running) unfinished = null else loadUnfinished(); showJob() }
            }
        }
        if (savedInstanceState == null) resumeIfAsked(intent)
        JobGuard.installCrashLog(this)
        // a fresh process with no job: if one was running when Android ended the app, say so (with its log)
        if (!Jobs.isBusy) lifecycleScope.launch {
            stopped = withContext(Dispatchers.IO) { runCatching { JobGuard.checkInterrupted(applicationContext) }.getOrNull() } ?: return@launch
            // a video's finished part is kept, and its card on the start page says why it stopped
            if (withContext(Dispatchers.IO) { JobStore.exists(this@MainActivity) }) loadUnfinished() else showInterrupted(stopped!!)
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        resumeIfAsked(intent)
    }

    /** Resume in the notification, when only the open app may continue the job */
    private fun resumeIfAsked(i: Intent) {
        if (i.action != RESUME || Jobs.isBusy) return
        i.action = null
        lifecycleScope.launch { readUnfinished()?.takeIf { it.blocked == null }?.let { launchJob(it.request) } }
    }

    override fun onSaveInstanceState(out: Bundle) {
        super.onSaveInstanceState(out)
        out.putString("page", page.name)
        out.putParcelable("media", mediaUri)
        out.putBoolean("ready", spec != null)
        out.putSerializable("form", HashMap(form.values))
        out.putSerializable("auto", HashMap(auto))
        out.putStringArrayList("reasons", ArrayList(reasons))
        out.putString("group", form.openKey)
    }

    // ------------------------------------------------------------------ Side panel

    /** Support, Help, About, Credits and License: opened with the header's menu button or a swipe from the right edge. */
    private fun setUpSidePanel() {
        findViewById<View>(R.id.menuBtn).setOnClickListener { drawer.openDrawer(GravityCompat.END) }
        findViewById<NavigationView>(R.id.sidePanel).setNavigationItemSelectedListener { item ->
            drawer.closeDrawer(GravityCompat.END)
            when (item.itemId) {
                R.id.support -> showSupport()
                R.id.update -> Update.show(this)
                R.id.help -> showHelp()
                R.id.about -> showAbout()
                R.id.credits -> showCredits()
                R.id.license -> showLicense()
            }
            false // these open a window; none stays selected
        }
        val back = object : OnBackPressedCallback(drawer.isDrawerOpen(GravityCompat.END)) {
            override fun handleOnBackPressed() = drawer.closeDrawer(GravityCompat.END)
        }
        onBackPressedDispatcher.addCallback(this, back)
        drawer.addDrawerListener(object : DrawerLayout.SimpleDrawerListener() {
            override fun onDrawerOpened(v: View) { back.isEnabled = true }
            override fun onDrawerClosed(v: View) { back.isEnabled = false }
            override fun onDrawerStateChanged(state: Int) { panelDragged = state == DrawerLayout.STATE_DRAGGING }
        })
        // with gesture navigation a swipe from the very edge means Back: ask Android to leave the middle of the panel's
        // edge to the app (it allows 200 dp per side); elsewhere the swipe can start just inside the edge (see below)
        drawer.addOnLayoutChangeListener { _, l, t, r, b, _, _, _, _ ->
            val x = if (isRtl()) 0 else r - l - dp(32)
            val y = (b - t) / 2
            ViewCompat.setSystemGestureExclusionRects(drawer, listOf(Rect(x, y - dp(100), x + dp(32), y + dp(100))))
        }
    }

    private fun isRtl() = drawer.layoutDirection == View.LAYOUT_DIRECTION_RTL

    /** the panel is already following the finger (DrawerLayout's own edge swipe) */
    private var panelDragged = false
    private var swipeStart: PointF? = null
    private var swipeTaken = false

    /** Opens the side panel on a sideways swipe that starts near its edge, but too far in for DrawerLayout to notice. */
    override fun dispatchTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val fromEdge = if (isRtl()) e.x else drawer.width - e.x
                swipeTaken = false
                swipeStart = if (fromEdge <= dp(64) && !drawer.isDrawerVisible(GravityCompat.END)) PointF(e.x, e.y) else null
            }
            MotionEvent.ACTION_MOVE -> swipeStart?.let { s ->
                val inward = if (isRtl()) e.x - s.x else s.x - e.x
                val along = kotlin.math.abs(e.y - s.y)
                if (panelDragged || along > dp(24) && along > inward) swipeStart = null
                else if (inward > dp(32) && inward > 2 * along) {
                    swipeStart = null
                    swipeTaken = true
                    // whatever was under the finger must not take this as a tap
                    val cancel = MotionEvent.obtain(e).apply { action = MotionEvent.ACTION_CANCEL }
                    super.dispatchTouchEvent(cancel)
                    cancel.recycle()
                    drawer.openDrawer(GravityCompat.END)
                }
            }
        }
        return swipeTaken || super.dispatchTouchEvent(e)
    }

    private fun toast(text: CharSequence) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()

    // ------------------------------------------------------------------ the one job: running, finished or unfinished

    private class Unfinished(val name: String, val done: Int, val total: Int, val searched: Boolean, val mb: Long, val blocked: String?, val request: JobRequest) {
        val percent get() = if (searched) Step.percent(Step.CLEAN, done, total) else null
        val where get() = percent?.let { "${it.toInt()}% done" } ?: "still looking for the mosaic"
    }

    private var unfinished: Unfinished? = null
    /** why Android ended the app while a job ran, if it did */
    private var stopped: JobGuard.Interrupted? = null
    /** the job folder is read by one at a time, and never while a job starts */
    private val store = Mutex()

    /** The job folder's content, if there is one. */
    private suspend fun readUnfinished(): Unfinished? = store.withLock {
        withContext(Dispatchers.IO) {
            if (Jobs.isBusy) null
            else runCatching {
                JobStore.open(this@MainActivity)?.use { s ->
                    Unfinished(s.json.getString("name"), s.written, s.found.size, s.searched, s.size shr 20, JobStore.blocked(this@MainActivity, s.json), JobStore.request(s.json))
                }
            }.getOrNull()
        }
    }

    private fun loadUnfinished() {
        if (Jobs.isBusy) return
        lifecycleScope.launch { unfinished = readUnfinished(); showJob() }
    }

    private fun openJob() = startActivity(Intent(this, RunActivity::class.java))

    /** The card under the start page's picture. */
    private fun showJob() {
        val s = Jobs.status.value
        val u = unfinished
        val card = v<View>(R.id.jobCard)
        card.isVisible = s is JobStatus.Running || s is JobStatus.Done || u != null
        if (!card.isVisible) return
        fun fill(title: String, text: String?, percent: Double?, bar: Boolean, main: String?, onMain: () -> Unit, other: String? = null, onOther: () -> Unit = {}) {
            v<TextView>(R.id.jobTitle).text = title
            v<TextView>(R.id.jobText).apply { this.text = text; isVisible = !text.isNullOrEmpty() }
            v<TextView>(R.id.jobPercent).text = percent?.let { "${it.toInt()}%" }
            v<TileBar>(R.id.jobBar).apply { this.percent = percent; isVisible = bar }
            v<MaterialButton>(R.id.jobMain).apply { this.text = main; isVisible = main != null; setOnClickListener { onMain() } }
            v<MaterialButton>(R.id.jobOther).apply { this.text = other; isVisible = other != null; setOnClickListener { onOther() } }
        }
        val name = Jobs.request?.displayName ?: ""
        when {
            s is JobStatus.Running -> fill(Step.of(s.step).title, name, Step.percent(Step.of(s.step), s.done, s.total), true, "See progress", ::openJob)
            s is JobStatus.Done -> fill("Finished", name, null, false, "See the result", ::openJob)
            u != null -> {
                val why = u.blocked?.let { "$it It cannot continue." + if (u.done > 0) " The finished part can still be saved." else "" }
                    ?: stopped?.takeIf { it.job == u.name }?.let { "Stopped: ${it.reason.substringBefore(" [")}" }
                val text = listOfNotNull(if (u.searched) "${u.name}, ${u.mb.coerceAtLeast(1)} MB kept" else "${u.name}, ${u.where}", why).joinToString("\n")
                val save = { launchJob(u.request.copy(saveOnly = true)) }
                if (u.blocked == null) fill("Unfinished video", text, u.percent ?: 0.0, true, getString(R.string.resume), { launchJob(u.request) }, "Other options", { askUnfinished(u, null) })
                else if (u.done > 0) fill("Unfinished video", text, u.percent, true, "Save what's done", save, "Discard", { discard(null) })
                else fill("Unfinished video", text, null, false, null, {}, "Discard", { discard(null) })
            }
        }
    }

    private fun discard(then: (() -> Unit)?) {
        JobNotice.remove(this)
        lifecycleScope.launch {
            store.withLock { withContext(Dispatchers.IO) { JobStore.discard(this@MainActivity) } }
            unfinished = null
            stopped = null
            showJob()
            then?.invoke()
        }
    }

    /** [then]: a new video waits for the answer, because only one unfinished video is kept */
    private fun askUnfinished(u: Unfinished, then: (() -> Unit)?) {
        val choices = ArrayList<Sheet.Choice>()
        if (u.blocked == null) choices += Sheet.Choice(getString(R.string.resume), "Continue where it stopped", main = true) { launchJob(u.request) }
        if (u.done > 0) choices += Sheet.Choice("Save what's done", "Get the finished part as a video") { launchJob(u.request.copy(saveOnly = true)) }
        choices += Sheet.Choice(if (then == null) "Discard" else "Discard it and start the new one", "Deletes this job. Your original stays.") { discard(then) }
        val text = "${u.name}: ${u.where}." + (u.blocked?.let { " $it It cannot continue." } ?: "")
        Sheet.show(this, if (then == null) "Unfinished video" else "One video at a time", text, choices)
    }

    private fun launchJob(r: JobRequest) {
        lifecycleScope.launch {
            store.withLock { ProcessingService.start(this@MainActivity, r) }
            unfinished = null
            stopped = null
            openJob()
        }
    }

    private fun showInterrupted(s: JobGuard.Interrupted) {
        MaterialAlertDialogBuilder(this)
            .setTitle("The last job was stopped")
            .setMessage(
                "Android closed MosaicGone while it was cleaning ${s.job}, so that job was lost.\n\n" +
                    "Reason: ${s.reason}\n\n" +
                    (if (s.savedLog != null) "Its log was saved to ${s.savedLog}.\n\n" else "") +
                    "To avoid this, allow MosaicGone to run in the background: Settings → Apps → MosaicGone → Battery → Unrestricted.",
            )
            .setPositiveButton("OK", null)
            .setNeutralButton("Battery settings") { _, _ ->
                runCatching {
                    startActivity(Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")))
                }
            }
            .show()
    }

    // ------------------------------------------------------------------ settings

    /** Fresh settings for this file and phone (see [AutoTune]). */
    private fun autoSelect() {
        val s = spec ?: return
        val r = AutoTune.choose(deviceSpec(), s, Options(modelName = Options.RESTORER))
        reasons = r.reasons
        // while the form fills, nothing may follow or compare with the old automatic settings
        auto = emptyMap(); followed = emptyMap()
        form.restore(DEFAULTS)
        form.apply(r.options)
        auto = form.values; followed = auto
        refresh()
    }

    /** The automatic settings depend on the model, FPS and part: they follow a change there until one of them is changed by hand. */
    private fun onFormChanged() {
        val s = spec
        fun others(m: Map<String, String>) = m.filterKeys { it !in OptionForm.KEPT }
        if (s != null && followed.isNotEmpty() && others(form.values) == others(followed) && form.values != followed) {
            try {
                val r = AutoTune.choose(deviceSpec(), s, form.options())
                followed = emptyMap() // the change below comes back here
                reasons = r.reasons
                form.apply(r.options)
                followed = form.values
            } catch (_: OptionError) {} // something half typed
        }
        refresh()
    }

    private fun showReasons() {
        MaterialAlertDialogBuilder(this).setTitle(R.string.why)
            .setMessage("For this phone (${CpuTopology.current.describe()}) and $mediaName:\n\n" + reasons.joinToString("\n\n") { "• $it" })
            .setPositiveButton("OK", null).show()
    }

    private fun choosePart() {
        Sheet.show(
            this, "Part to clean", null,
            listOf(
                Sheet.Choice("Whole video", "From start to end") { form.restore(mapOf("start" to OptionForm.NO_TIME, "duration" to OptionForm.NO_TIME)) },
                Sheet.Choice("First 10 seconds", "A quick test") { form.restore(mapOf("start" to OptionForm.NO_TIME, "duration" to "00:00:10")) },
                Sheet.Choice("Choose start and length", "In Fine-tune, under Video") { form.openGroup("video"); show(Page.FINE) },
            ),
        )
    }

    private fun deviceSpec(): AutoTune.Device {
        val topo = CpuTopology.current
        fun ghz(cs: List<Int>) = cs.mapNotNull { topo.maxKHz[it] }.maxOrNull()?.div(1e6) ?: 2.0
        return AutoTune.Device(
            perfCores = topo.perf.size, effCores = topo.eff.size, perfGHz = ghz(topo.perf), effGHz = ghz(topo.eff),
            heterogeneous = topo.heterogeneous, heapMB = Runtime.getRuntime().maxMemory() shr 20,
        )
    }

    private fun mediaSpec(uri: Uri): AutoTune.Media = when {
        Media.isVideo(this, uri) -> VideoProbe.probe(this, uri, quick = true).let {
            AutoTune.Media(AutoTune.Kind.VIDEO, it.displayWidth, it.displayHeight, it.fps, it.durationUs / 1e6, it.color.spec.isHdr, it.tenBit)
        }
        Media.isGif(this, uri) -> Gif.decode(Media.readBytes(this, uri)).let { a ->
            val sec = a.frames.sumOf { it.delayCs } / 100.0
            AutoTune.Media(AutoTune.Kind.GIF, a.width, a.height, if (sec > 0) a.frames.size / sec else 10.0, sec)
        }
        else -> {
            val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
            contentResolver.openInputStream(uri)?.use { android.graphics.BitmapFactory.decodeStream(it, null, o) }
            AutoTune.Media(AutoTune.Kind.IMAGE, o.outWidth.coerceAtLeast(1), o.outHeight.coerceAtLeast(1))
        }
    }

    // ------------------------------------------------------------------ Run

    private fun onRun() {
        if (Jobs.isBusy) { openJob(); return }
        if (mediaUri == null) return
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED &&
            !prefs.getBoolean("asked_notifications", false)
        ) {
            prefs.edit().putBoolean("asked_notifications", true).apply()
            askNotifications.launch(Manifest.permission.POST_NOTIFICATIONS)
            return
        }
        checkBatteryThenRun()
    }

    private val askNotifications = registerForActivityResult(ActivityResultContracts.RequestPermission()) { checkBatteryThenRun() }

    /** back from Android's "let the app run in the background?" dialog, whatever was answered */
    private val askBattery = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { startRun() }

    /**
     * Once: ask Android to leave MosaicGone out of battery optimisation. With it on, Android (and Samsung's battery
     * management above all) may end a long job's process when the app is not on screen, and the job is lost.
     */
    // lint (BatteryLife): Google Play's policy limits this request. MosaicGone is distributed as an APK, not on Play, and
    // a long video job is exactly what the exemption is for; revisit before any Play Store release
    @SuppressLint("BatteryLife")
    private fun checkBatteryThenRun() {
        val pm = getSystemService(android.os.PowerManager::class.java)
        if (pm == null || pm.isIgnoringBatteryOptimizations(packageName) || prefs.getBoolean("asked_battery", false)) {
            startRun()
            return
        }
        prefs.edit().putBoolean("asked_battery", true).apply()
        MaterialAlertDialogBuilder(this)
            .setTitle("Keep jobs running in the background")
            .setMessage(
                "Cleaning a video can take a while. So that Android does not stop MosaicGone when you leave the app, " +
                    "allow it to run in the background on the next screen (you can change this later in the app's battery settings).",
            )
            .setPositiveButton("Continue") { _, _ ->
                val ok = runCatching {
                    askBattery.launch(
                        Intent(android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName")),
                    )
                }.isSuccess
                if (!ok) startRun()
            }
            .setNegativeButton("Not now") { _, _ -> startRun() }
            .setCancelable(false)
            .show()
    }

    private fun startRun() {
        val uri = mediaUri ?: return
        val opt = try {
            form.options().resolve()
        } catch (e: OptionError) {
            MaterialAlertDialogBuilder(this).setTitle("Please check the settings").setMessage(e.message).setPositiveButton("OK", null).show()
            return
        }
        if (mediaIsVideo) lifecycleScope.launch {
            readUnfinished()?.let { old -> return@launch askUnfinished(old) { startRun() } }
            val note = withContext(Dispatchers.IO) { runCatching { spaceNote(uri, opt) }.getOrNull() }
            if (note == null) begin(uri, opt)
            else MaterialAlertDialogBuilder(this@MainActivity).setTitle("Not enough free space?").setMessage(note)
                .setPositiveButton("Start anyway") { _, _ -> begin(uri, opt) }.setNegativeButton("Cancel", null).show()
        } else begin(uri, opt)
    }

    /** Room for the finished frames and the video made from them, next to the reserve; null when there is enough. */
    private fun spaceNote(uri: Uri, opt: Options): String? {
        val info = VideoProbe.probe(this, uri, quick = true)
        val sec = AutoTune.seconds(opt, info.durationUs / 1e6)
        val need = (sec * (info.videoBitrate + 192_000) / 8 * 2.1).toLong() + (100L shl 20)
        val free = filesDir.usableSpace
        return if (free >= need) null else "This video needs about ${need shr 20} MB while it is cleaned, and ${free shr 20} MB is free. The job would pause when space runs out."
    }

    private fun begin(uri: Uri, opt: Options) {
        if (Jobs.isBusy) { openJob(); return }
        // the job may continue after a restart: keep the access to this file (and only this one)
        if (mediaIsVideo) {
            contentResolver.persistedUriPermissions.forEach { if (it.uri != uri) runCatching { contentResolver.releasePersistableUriPermission(it.uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) } }
            runCatching { contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        }
        lastSettings.edit().clear().apply { form.values.forEach { (k, x) -> putString(k, x) } }.apply()
        launchJob(JobRequest(uri, mediaIsVideo, mediaName, opt))
        // back on this screen, the next file is chosen
        mediaUri = null
        spec = null
        show(Page.START)
    }

    companion object {
        const val RESUME = "com.mosaicgone.app.RESUME"
        /** longest side of the picture on the settings page */
        private const val PICTURE = 1080
        private val DEFAULTS = mapOf("model" to Options.RESTORER, "mode" to "auto", "fps" to "0", "start" to OptionForm.NO_TIME, "duration" to OptionForm.NO_TIME, "extra" to "")
    }

    // ------------------------------------------------------------------ Help / About

    private fun showHelp() {
        MaterialAlertDialogBuilder(this)
            .setTitle("Help")
            .setMessage(
                """
                1. Choose an image or video: from the Gallery, or from Files (any folder, SD card, USB drive or cloud app).
                2. MosaicGone reads the file and this phone and chooses the settings. Pick Fast or Detailed, and change anything else you like: every option is under Fine-tune, each one explained.
                3. Tap Run. You can leave the app or lock the phone.
                4. Find the result in your Gallery: Pictures/MosaicGone or Movies/MosaicGone.

                Unfinished videos
                • A video is saved as it is cleaned. If the phone restarts, the battery dies or Android closes the app, open MosaicGone and tap Resume: it continues where it stopped.
                • Pause and Resume are on the job's screen and in its notification. Stop lets you save the part that is done, or discard the job. An unfinished video waits on the start screen.
                • One unfinished video is kept at a time. After an app update it can no longer continue, but its finished part can still be saved.
                • Photos and GIFs are quick, so they are not kept: run them again if they were interrupted.

                Models
                • ${ModelRegistry.DETECTOR_TITLE}: finds the mosaics in every frame.
                • ${ModelRegistry.RESTORER_TITLE}: restores what the mosaic hides, for photos, GIFs and videos, real footage and animation. It cleans each stretch of video 16 frames at a time, looking backwards and forwards, so the cleaned area stays steady.
                • ${ModelRegistry.LADA_TITLE}: Lada's full-size restorer, used the same way. Cleaner on animation faces, about the same on real footage, about 2x slower.

                Sharpen cleaned area (Real-ESRGAN, off by default)
                • Fine-tune → Sharpening → "Sharpen the cleaned area". Real-ESRGAN runs on the repaired patch before it is blended back, so the cleaned area is less blurry. The rest of the picture or video is never changed.
                • Costs a few extra seconds per video frame (see "enhance" in the log's timing table).
                • Model: realesr-animevideov3 (default, smooth result) or realesr-general-x4v3 (with a denoise strength: 0 keeps grain, 1 removes it).

                Output quality
                • Videos are encoded at the source's bitrate (HEVC if the source is HEVC), with the source's colour standard and range.
                • Photos keep their format and bits per pixel (PNG stays lossless; HEIC is saved as JPEG at 2× its bits per pixel) and their colour profile (e.g. Display P3).
                • Animated GIFs are cleaned frame by frame and saved as GIF with the source's palettes, size and timing.
                • No size or length limit: pictures and videos are processed at their own size. Only if the phone cannot spare the memory is the size reduced, and the log says so.
                • 10-bit and HDR (HLG / PQ) videos are read at full precision and converted to standard (SDR) colours.
                • Readable videos: MP4, MOV, 3GP, MKV, WebM, MPEG-TS (H.264, HEVC, VP8/VP9, AV1 where the phone has a decoder). AVI, WMV and FLV need converting first.

                Tips for phones
                • Video is slow (a few seconds per frame). Set Frame rate to 10–15 and use Part to clean to try a short part first.
                • "Largest size" (default 0 = the source's size): set e.g. 720 to process big videos faster at a lower resolution.
                • Processing keeps running with the screen off; follow it in the notification.
                • Fine-tune → Expert accepts typed --options (e.g. --fps 10) and shows the full command.

                Measuring speed
                • Every job writes a log with a per-step timing breakdown (read/decode, pre-processing, AI, post-processing, encoding), the CPU layout, thermal state and clock speeds. Tap its name on the result screen; it is saved in Download/MosaicGone.
                • AI threads (0 = one per performance core) and "Keep the AI on the fast cores" are in Fine-tune → Performance.
                • --no_parallel runs image handling on the AI thread instead of in parallel, for A/B comparisons.
                • "Sharpen on the spare cores" (--parallel_sharpen, on by default): with sharpening on, Real-ESRGAN runs on the spare (efficiency) cores while the restorer works on the next frames, and the AI thread helps when they fall behind. Same result, much less extra time.
                • "Colour conversion on the spare cores" (--parallel_color, off by default): spreads the per-frame colour conversion over the spare cores; helps from 720p up and with HDR.
                • The log lists which stretches of a video were cleaned and which were left untouched, and why (no mosaic found, too small, or dropped by the smoothing), with timestamps, and the sizes of the mosaics rejected as too small.
                • "Smallest mosaic" (--min_mosaic_size, 0 = the restorer's default of 32 px): raise it to leave small mosaics alone.
                • If another app takes the phone's video decoder or encoder while a job runs (e.g. watching videos), the job continues with another one. If a job still fails, the part finished so far is saved as …_clean_partial.mp4.
                """.trimIndent(),
            )
            .setPositiveButton("OK", null)
            .show()
    }

    private fun showAbout() {
        val version = packageManager.getPackageInfo(packageName, 0).versionName
        showWithLinks(
            "About",
            "MosaicGone v$version\n\n" +
                "This app finds and removes mosaics in pictures and videos, running fully offline on your device " +
                "(ONNX Runtime, CPU). MosaicGone's own trained models are YOLOX-Nano for mosaic detection and BasicVSR++ " +
                "scaled down to a size that allows effective performance on mobile devices. This app also includes the " +
                "original Lada restoration model for those who wish to use that model instead, but it is not optimized to " +
                "run on mobile; we cannot guarantee its performance. We've also included sharpening effects using " +
                "Real-ESRGAN as an additional feature.\n\n" +
                "See Credits for a full list of every project this app was built on. Thanks, and enjoy!",
        )
    }

    /** Where to find the author's other projects and how to support the app; same bubble as About. */
    private fun showSupport() {
        showWithLinks(
            "Support",
            "• View the Source Code of this app at GitHub: https://github.com/damzenquis/MosaicGone\n\n" +
                "• View my projects at GitHub: https://github.com/damzenquis\n\n" +
                "• Buy me a coffee and drop an idea while you're at it: ${Links.KO_FI}",
        )
    }

    /** The projects and models MosaicGone took from: one line each, what it did for us. Same bubble as About. */
    private fun showCredits() {
        showWithLinks(
            "Credits",
            """
            • DeepMosaics by HypoX64 (https://github.com/HypoX64/DeepMosaics) (GPL-3.0) = Used to develop the pipeline for ensuring the scope of this project worked on Android.

            • Lada by ladaapp (https://github.com/ladaapp/lada) (AGPL-3.0) = Its original restoration model is included as a second restorer, and its models and dataset tools guided our training.

            • Real-ESRGAN by Xintao Wang et al. (https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause) = Included as a feature to allow users to sharpen the media selected.

            • YOLOX by Megvii (https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0) = The design and starting weights of our YOLOX-Nano mosaic detector.

            • BasicVSR++ by Kelvin C.K. Chan et al. (https://github.com/ckkelvinchan/BasicVSR_PlusPlus) (Apache-2.0) = The design of our restorer, scaled down to run on mobile devices.

            • MMagic by OpenMMLab (https://github.com/open-mmlab/mmagic) (Apache-2.0) = Its SPyNet motion-estimation weights are part of our restorer.

            • APISR by Boyang Wang et al. (https://github.com/Kiteretsu77/APISR) (GPL-3.0) = Its ideas shaped how we trained our restorer on animation.

            • Danbooru pretrained ResNet50 by Matthew Baas (https://github.com/RF5/danbooru-pretrained) (MIT, adapted) = Used to judge how anime-like our restorer's results looked during training.
            """.trimIndent(),
        )
    }

    /** Source, license and contact (the AGPL's "Appropriate Legal Notices"), with the full license and notices bundled in assets/legal. */
    private fun showLicense() {
        val version = packageManager.getPackageInfo(packageName, 0).versionName
        MaterialAlertDialogBuilder(this)
            .setTitle("Source, License & Contact")
            .setMessage(
                Links.linkify(
                    "MosaicGone v$version\nCopyright (C) 2026 damzenquis\n\n" +
                        "MosaicGone is free software: you can redistribute it and/or modify it under the terms of the GNU " +
                        "Affero General Public License, version 3 (AGPL-3.0), as published by the Free Software Foundation.\n\n" +
                        "MosaicGone is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even " +
                        "the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero " +
                        "General Public License (Full license, below) for more details.\n\n" +
                        "It includes models and code from other projects, each under its own license: Lada (AGPL-3.0), " +
                        "DeepMosaics (GPL-3.0), Real-ESRGAN (BSD-3-Clause), YOLOX, MMagic and the Android and Kotlin " +
                        "libraries (Apache-2.0), ONNX Runtime (MIT). See Credits, and Notices below.\n\n" +
                        "Source code, including the models and how they were made: https://github.com/damzenquis/MosaicGone\n" +
                        "Questions and bug reports: https://github.com/damzenquis",
                ),
            )
            .setPositiveButton("OK", null)
            .setNeutralButton("Full license") { _, _ -> showLegalFile("GNU AGPL-3.0", "legal/LICENSE.txt") }
            .setNegativeButton("Notices") { _, _ -> chooseNotice() }
            .show()
            .also { Links.enable(it) }
    }

    /** The bundled notices: THIRD_PARTY_NOTICES.md first, then every license text in third_party_licenses/. */
    private fun chooseNotice() {
        fun files(dir: String): List<String> = assets.list(dir).orEmpty().sorted().flatMap { name ->
            val path = "$dir/$name"
            if (assets.list(path).isNullOrEmpty()) listOf(path) else files(path)
        }
        val paths = listOf("legal/THIRD_PARTY_NOTICES.md") + files("legal/third_party_licenses")
        // "legal/third_party_licenses/real-esrgan/LICENSE" -> "real-esrgan · LICENSE"
        val labels = paths.map { it.removePrefix("legal/").removePrefix("third_party_licenses/").replace("/", " · ") }
        MaterialAlertDialogBuilder(this)
            .setTitle("Third-party notices")
            .setItems(labels.toTypedArray()) { _, i -> showLegalFile(labels[i], paths[i]) }
            .setPositiveButton("Close", null)
            .show()
    }

    private fun showLegalFile(title: String, path: String) {
        lifecycleScope.launch {
            val text = withContext(Dispatchers.IO) { runCatching { assets.open(path).bufferedReader().use { it.readText() } } }
            text.onSuccess { showWithLinks(title, it) }
                .onFailure { showWithLinks(title, "Could not open $path: ${it.message}") }
        }
    }

    private fun showWithLinks(title: String, text: String) {
        MaterialAlertDialogBuilder(this)
            .setTitle(title)
            .setMessage(Links.linkify(text))
            .setPositiveButton("OK", null)
            .show()
            .also { Links.enable(it) }
    }
}
