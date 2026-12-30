package com.mosaicgone.app

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import com.mosaicgone.core.Net
import com.mosaicgone.core.Options
import kotlinx.coroutines.flow.MutableStateFlow
import java.io.FileInputStream
import java.nio.channels.FileChannel

data class JobRequest(val media: Uri, val isVideo: Boolean, val displayName: String, val opt: Options, val resume: Boolean = false, val saveOnly: Boolean = false)

/** Why a running job is asked to stop. All but [DISCARD] keep the finished work. */
enum class Stop { NONE, DISCARD, PAUSE, SAVE, TIME_LIMIT, STORAGE }

sealed interface JobStatus {
    data object Idle : JobStatus
    data class Running(val step: String, val done: Int, val total: Int, val etaSec: Long, val log: List<String>) : JobStatus
    data class Done(
        val result: Uri, val isVideo: Boolean, val source: Uri, val savedAs: String,
        val seconds: Long, val log: List<String>, val logFile: LogFile?,
        /** saved, but not everything went right (e.g. frames left uncleaned); shown under the result */
        val warning: String? = null,
        val compareAt: CompareAt? = null,
    ) : JobStatus
    data class Failed(val message: String, val log: List<String>, val logFile: LogFile?) : JobStatus
    data class Cancelled(val log: List<String>, val logFile: LogFile?) : JobStatus
    /** stopped with its finished work kept */
    data class Paused(val message: String, val log: List<String>, val logFile: LogFile?) : JobStatus
}

/** The same moment in the original and in the result, in µs. */
data class CompareAt(val source: Long, val result: Long)

/** The newest finished frame, small, with the original it was made from when it had a mosaic. */
class Preview(val before: Bitmap?, val after: Bitmap)

/** The parts of a job as the screens and the notification name them. */
enum class Step(val title: String) {
    PREPARE("Getting ready"), FIND("Finding the mosaic"), CLEAN("Cleaning the mosaic"), SAVE("Saving");

    companion object {
        /** [text]: the step as the log names it */
        fun of(text: String) = when {
            "Find mosaic" in text -> FIND
            "Clean Mosaic" in text -> CLEAN
            text.startsWith("Saving") || text.startsWith("Step:4") -> SAVE
            else -> PREPARE
        }

        /** the search's share of a video job: 0.2 of 1.5 seconds per frame on the reference phone (see AutoTune) */
        private const val FIND_SHARE = 13.0

        /** 0..100 for the whole job, or null while there is nothing to count */
        fun percent(step: Step, done: Int, total: Int): Double? {
            val part = if (total > 0) (done.toDouble() / total).coerceIn(0.0, 1.0) else null
            return when (step) {
                PREPARE -> null
                FIND -> FIND_SHARE * (part ?: 0.0)
                CLEAN -> part?.let { FIND_SHARE + (100 - FIND_SHARE) * it }
                SAVE -> 100.0
            }
        }
    }
}

/** The job log saved as text in Download/MosaicGone. */
data class LogFile(val uri: Uri, val name: String)

/** The one job that can run at a time; shared by the service and the screens. */
object Jobs {
    val status = MutableStateFlow<JobStatus>(JobStatus.Idle)
    val preview = MutableStateFlow<Preview?>(null)
    @Volatile var request: JobRequest? = null
    val stopping = MutableStateFlow(Stop.NONE)
    var stop: Stop by stopping::value
    val cancelRequested get() = stop != Stop.NONE

    val isBusy get() = status.value is JobStatus.Running
}

class ModelInfo(val name: String, val title: String, val description: String)

object ModelRegistry {
    /**
     * Models shown in Step 2: the restorers (ours, BasicVSR++ scaled to 32 channels / 5 blocks, and Lada's full-size
     * one), which always run with the YOLOX-Nano detector (mosaicgone_detector); their 4-frame "_t4" exports are used
     * for photos. Also
     * used internally: the Real-ESRGAN models for "Sharpen cleaned area" (realesr-animevideov3 by default;
     * realesr-general-x4v3 stored as three files with the denoise strength baked in, see Options.srFile).
     */
    val models = listOf(
        ModelInfo(Options.RESTORER, RESTORER_TITLE, "Our trained restorer. Lightweight and fast, tailored for mobile devices."),
        ModelInfo(
            Options.LADA, LADA_TITLE,
            "The original Lada restorer model by ladaapp (https://github.com/ladaapp). About 2x slower than our model on " +
                "mobile devices (depends on device's hardware).",
        ),
    )

    const val RESTORER_TITLE = "BasicVSR++, Scaled (32 channels, 5 blocks)"
    const val LADA_TITLE = "Lada BasicVSR++ generic v1.2 (64 channels, 15 blocks)"
    const val DETECTOR_TITLE = "YOLOX-Nano"

    fun find(name: String) = models.firstOrNull { it.name == name }

    /** Memory-maps the uncompressed asset straight from the APK; no copy, nothing on the Java heap. */
    fun open(ctx: Context, name: String, threads: Int): Net {
        ctx.assets.openFd("models/$name.onnx").use { afd ->
            FileInputStream(afd.fileDescriptor).channel.use { ch ->
                val buf = ch.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                return Net.fromBuffer(buf, threads)
            }
        }
    }
}
