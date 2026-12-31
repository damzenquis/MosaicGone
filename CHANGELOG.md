# Changelog

All notable changes to MosaicGone are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

What is planned next is in the README's [Roadmap](README.md#roadmap).

## [0.7.1] - 2026-12-30

### Added
- **Update,** in the side panel below Support: shows the installed version and whether there is a newer one, with a button
  to download it.
- **A check when the app is opened.** It shows the same window if there is a newer version, and nothing otherwise. It does
  not run while a job is running.

### Changed
- The app now has the internet permission, for this check only: it asks GitHub for the latest version's number. Nothing
  about you, your phone or your files is sent.

## [0.7.0] - 2026-12-29

### Added
- **Never lose a job.** Videos are saved as they are cleaned. After a crash, a restart, an empty battery or Android's time
  limit, the start screen offers to resume where it stopped. A resumed video is the same as one that was never stopped.
- **Pause and Resume** for videos, on the job's screen and in its notification, also after the app was closed. An
  unfinished video waits on the start screen.
- **Cancel in the notification.** For a video it asks first.
- **Save the part that is done.** Stop can save it instead of discarding the job.
- **Free-space check** before a video starts. If the phone fills up during a job, the job pauses.
- **Before and after for videos,** next to playing the result.
- **Settings chosen for you:** picking a file chooses its settings, with the longest it can take on your phone.

### Changed
- **A new design** made from the logo: square tiles, white and blue in the light theme, black and red in the dark theme.
- **Three steps:** choose a file, check the settings, run.
- **Fine-tune replaces More Options.** Every option is still there, Mode and FPS included, in groups that open one at a
  time.
- The models are called Fast (BasicVSR++, Scaled) and Detailed (Lada), and Fast is chosen to begin with.
- While a video is cleaned, the picture shows the mosaic being replaced by the restored frame.

### Fixed
- **Some videos were cut short without a warning.** Android's reader ends too early in some files: MP4 files made of
  small pieces, and streams saved in one file with other bytes between their parts or with a clock that starts again.
  The app now reads these to the end, and says so if most of a file could not be read.
- **A finished job's notification could stay on "Saving".**
- **One log file per video.** A video that is paused and continued, or stopped by Android, no longer leaves several.
- A video whose end cannot be read is no longer saved as if it were complete: the result says how much is missing.
- An unfinished, hidden video left in the Gallery when the app was closed while saving is now removed.

## [0.6.1] - 2026-12-24

### Fixed
- **A video job could fail at the very end and save nothing** if another app took the phone's video encoder while it
  ran. The job carried on with a new encoder, but the two halves could not be joined. They are now joined correctly
  into one complete video with its sound.
- **If the halves cannot be joined,** for example because the phone continued with a different encoder, they are saved
  as separate videos, and the result screen says so.
- **An encoder lost at the very start or end of a video** no longer causes a failed job or missing last frames.
- **A full phone is now reported as a full phone.** Before, the app said the video encoder was lost.
- Temporary videos left behind by a failed or interrupted job are now deleted.

## [0.6.0] - 2026-12-24

### Added
- **Side panel** with Support, Help, About, Credits and License. Open it with the ☰ button next to the theme button, or
  by swiping in from the right edge.
- **Support! button** on the main screen, which opens the Ko-fi page in your browser.

### Changed
- **New colours:** the header, status bar and main buttons are light blue in the light theme and light red in the dark
  theme.
- **The main screen fits without scrolling** unless More Options is open. Its controls resize to the screen, are evenly
  spaced, and sit in two columns when the phone is held sideways.
- The sharpening tip is shorter, the "choose an image or video first" line is now a brief message shown when you tap
  Run!, and Run! reads "See running job" while a job is running.

### Fixed
- **Wrong file name shown after saving.** When a file with the same name already existed, Android saved the result as,
  for example, `photo_clean (1).jpg`, but the app still showed `photo_clean.jpg`. The app now shows the name the file
  was really saved under, for photos, GIFs, videos and logs.

## [0.5] - 2026-10-28

First public release.
