# images-01 — Image Showcase

**Version 0.9.1**


A drop-in effect for [unicorn-viz](https://github.com/iDoMeteor/unicorn-viz).

## Description

Loads still images from one directory and presents them as a full-screen,
audio-reactive slideshow with Ken Burns motion, beat-aware crossfades, ten
presentation styles, and subtle colour grading.

By default, it reads bundled images from `drop-ins/images-01/images/`.
If `[effects.ImageShowcase].image_dir` is set, that path is used instead.
The configured path is an override, not an additional search path.

For best performance, keep source images at or below the target display
resolution. Large source files can increase startup decode time even though
the effect caches the decoded textures after warmup.

## Visual Features

- Slow pan/zoom movement on each image
- Shuffled image order on load
- Soft beat-aware crossfades between slides
- Ten rotating presentation styles
- Mild audio-reactive colour grade and vignette
- Recursive loading from one image directory

## Audio Reactivity

| Signal  | Effect |
|---------|--------|
| `bass`  | Zoom pulse |
| `mid`   | Colour grade intensity |
| `beat`  | Slightly accelerates transition phase |

## Config

```toml
[effects.ImageShowcase]
image_dir = ""    # override path; empty = bundled images folder
speed = 1.0
mix_time = 10.0
```

## Adding Images

Put your images in `drop-ins/images-01/images/` to use the bundled folder,
or point `image_dir` at your own folder.

Supported formats: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tga`

## Hotkeys

No dedicated hotkeys. Standard `+` / `-` adjust `speed`.

## Tags

`images` · `audio` · `slideshow` · `drop-in`

## Changelog

- **0.9.1** — Speed changes no longer jump the picture: the showcase declares `SPEED_TIME_BIAS` / `SPEED_TIME_SCALE` 1 / 0, so core's `apply_speed` leaves its clock alone (audit 2026-11-26).
- **0.9.0** — New `[images] max_image_edge` (256–8192, default 2048): the decode/upload cap per image, for VRAM-tight machines. Applies at the next launch. No config-editor row: the showcase is an effect, not a controller, and the cap is load-time only.
- **0.8.1** — cache safety caps: at most 128 images per pack (logged when truncated) and images larger than 2048 px are downscaled at decode — pointing `image_dir` at a photo library previously grew RAM/VRAM unboundedly for the process lifetime.
- **0.8.0** — initial versioned release.
