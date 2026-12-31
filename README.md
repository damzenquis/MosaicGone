<p align="center">
  <img src="branding/mosaicgone_logo.png" alt="MosaicGone logo" width="260">
</p>

<h1 align="center">MosaicGone</h1>

<p align="center">
  Open-source, on-device restoration of pixelated photos, GIFs and videos for Android.<br>
  Finds the mosaic, rebuilds the area, and leaves the rest of the picture alone.<br>
  No account, no uploads: your files never leave the phone.
</p>

<p align="center">
  <a href="https://github.com/damzenquis/MosaicGone/releases/latest"><b>Download the latest APK</b></a>
  · Version 0.7.1 · Android 10 or newer · License: AGPL-3.0
</p>

<p align="center">
  <img src="docs/screenshots/start-light.png" alt="Start screen, light theme" width="190">
  <img src="docs/screenshots/settings-light.png" alt="A video with the settings chosen for it, light theme" width="190">
  <img src="docs/screenshots/fine-tune-light.png" alt="Fine-tune, with each setting explained, light theme" width="190">
  <img src="docs/screenshots/unfinished-dark.png" alt="Start screen with an unfinished video to resume, dark theme" width="190">
</p>

> **Please use it responsibly.** Results are plausible reconstructions, not the original image. See
> [Responsible use](#responsible-use).

## Features

- **Photos, GIFs and videos:** pick from the Gallery, or from Files (any folder, SD card, USB drive or cloud app).
- **Two restoration models:**
  - **BasicVSR++, Scaled:** MosaicGone's own model, trained to be light and fast on phones.
  - **Lada BasicVSR++ generic v1.2:** the original full-size Lada model, about 2× slower on phones.
- **Steady video:** frames are restored 16 at a time, looking backwards and forwards, to keep the restored area from
  flickering.
- **Never lose a job:** long videos are saved as they go. Pause and continue later, or resume after a crash, a restart or
  Android's time limit. Stopping lets you keep the part that is done.
- **Three steps:** choose a file, check the settings, run. The settings are chosen for your phone and your file, each
  choice is explained, and you see how long a video can take at most.
- **Fine-tune:** frame rate, detection threshold, smoothing, start time and duration, size, threads and more, each
  explained in the app. By default the largest mosaic in each frame is restored; one option treats every mosaic in the
  frame as a single area. Use it only when they are close together: mosaics that are far apart can both be missed.
- **Optional sharpening:** Real-ESRGAN can sharpen the restored area only, never the rest of the picture.
- **Keeps the source's quality:**
  - Videos keep their audio, bitrate and colour standard, and HEVC stays HEVC where the phone allows it.
  - Photos keep their colour profile and format (HEIC is saved as JPEG).
  - GIFs keep their palettes, timing and size.
- **10-bit and HDR video:** read at full precision and converted to standard (SDR) colour.
- **Before and after:** drag to compare the result with the original.
- **Runs in the background:** jobs continue with the screen off. The notification shows the progress and has Pause,
  Resume and Cancel. If Android stops the app, the next start tells you why.
- **Detailed logs:** one file per job, with timing for each step, which parts of a video were restored, and why others were not.
- **Light and dark themes.**
- **Update check:** when a new version is out, the app says so when you open it, with a button to download it. You can also
  look under **Update** in the side panel.
- **Private by design:** everything runs on the phone, and your files are never uploaded. The app uses the internet only to
  ask GitHub for the latest version's number, when you open it or its Update window. It works the same without a
  connection.

## Install

1. Download the latest `MosaicGone-v<version>.apk` from the
   [releases page](https://github.com/damzenquis/MosaicGone/releases/latest).
2. Open it on your phone and allow installing from that source.

Requirements: Android 10 (API 29) or newer, on a 64-bit or 32-bit ARM phone. Updates install over the previous version.

## Use

1. Choose a photo, GIF or video.
2. Check the settings: **Fast** or **Detailed**, and anything else under **Fine-tune**.
3. Tap **Run**.

| Result | Saved in |
|---|---|
| Photos and GIFs | `Pictures/MosaicGone` |
| Videos | `Movies/MosaicGone` |
| Logs | `Download/MosaicGone` |

Video is slow: expect a second or more per frame, depending on the phone. Try a short part first with **Part to clean**.

**Video formats:** MP4, MOV, 3GP, MKV, WebM and MPEG-TS, with H.264, HEVC, VP8/VP9, or AV1 where the phone can decode it.
Convert AVI, WMV and FLV first.

## How it works

1. **Find:** a YOLOX-Nano detector with a mask head locates the pixelated area in every frame.
2. **Steady:** its position is smoothed over time, so the restored area does not jump around.
3. **Restore:** a BasicVSR++ network rebuilds the area, using neighbouring frames in videos and GIFs.
4. **Blend:** the result is feathered back into the original frame, after sharpening if you turned it on.

MosaicGone's own restorer was distilled from the larger Lada model, then fine-tuned with perceptual and adversarial
losses. Everything runs on the CPU through ONNX Runtime. [MODELS.md](MODELS.md) covers where each model came from, its
checksums, and how it was trained and converted.

## Building

The models are already in the repository. With JDK 17 and the Android SDK (platform 35):

```bat
gradlew.bat :app:assembleDebug
```

See [BUILDING.md](BUILDING.md) for setup and signed release builds. An APK you build yourself has a different signature,
so uninstall the official release before installing it.

## Testing

```bat
gradlew.bat :core:test :app:testDebugUnitTest
```

The engine tests run the real models on a PC, using sample images and a synthetic clip included in the repository. See
[core/testdata/README.md](core/testdata/README.md) for the fixtures.

## Project layout

```
app/                       The Android app: screens, background service, video and photo input and output
  src/main/assets/models/  The nine ONNX model files
core/                      The engine in plain Kotlin: finding, restoring, sharpening, automatic settings, and tests
model-development/         Model definitions, training, checking and export scripts
Releases/                  Original checkpoints for the AGPL-3.0 models
tools/                     Real-ESRGAN conversion and test clip scripts
branding/                  The logo
docs/screenshots/          The pictures on this page
third_party_licenses/      License texts of everything MosaicGone includes
```

## Changes

What changed in each version is listed in [CHANGELOG.md](CHANGELOG.md).

## Roadmap

### 0.8.0: Every mosaic, every shot, less waiting
- [ ] Separate mosaics in one picture are each restored, even when they are far apart
- [ ] Very wide or tall mosaics are restored from end to end
- [ ] Scene cuts are detected, so one shot no longer affects the next
- [ ] Preview a few seconds before starting a long job
- [ ] Better time estimates, shown before every video job
- [ ] Faster restoration, where tests on real phones show the picture stays as good
- [ ] Warning before a job that may pass Android's time limit, and a reminder before the limit is reached

## Responsible use

MosaicGone is for restoring images and video you own or are licensed to process, and for research on image restoration
and on the limits of pixelation as a privacy measure.

- Do not use it to reveal people, faces, text or other details that were pixelated to protect someone's privacy or
  identity.
- Do not use it on intimate or sexual imagery of any person without their consent, or to create such imagery.
- Results are estimates and can contain errors or invented detail. Do not treat them as evidence of what was hidden.
- You are responsible for complying with the laws that apply to you and to the material you process.

## Contributing and support

Bug reports and ideas are welcome in [Issues](https://github.com/damzenquis/MosaicGone/issues). For a bug, please attach
the job's log from `Download/MosaicGone`; it includes your file's name and phone model, so check it before posting.

If you like the app, you can [buy me a coffee](https://ko-fi.com/damzenquis).

## License and credits

MosaicGone is licensed under the [GNU Affero General Public License, version 3](LICENSE) (AGPL-3.0). You may use, change
and share it, including commercially; if you distribute it, or a changed version, you must also make the full source
available under the same license. Copyright (C) 2026 damzenquis.

It builds on [Lada](https://github.com/ladaapp/lada) (AGPL-3.0),
[DeepMosaics](https://github.com/HypoX64/DeepMosaics) (GPL-3.0),
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause),
[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0),
[BasicVSR++](https://github.com/ckkelvinchan/BasicVSR_PlusPlus) (Apache-2.0),
[MMagic](https://github.com/open-mmlab/mmagic) (Apache-2.0) and ONNX Runtime (MIT). The full list is in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and in the app under License › Notices.

Developed with assistance from AI coding tools.
