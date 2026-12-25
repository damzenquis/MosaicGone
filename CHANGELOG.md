# Changelog

All notable changes to MosaicGone are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

What is planned next is in the README's [Roadmap](README.md#roadmap).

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
