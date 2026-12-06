"""Image Showcase drop-in effect.

Loads still images from one directory and presents them as a full-screen,
audio-reactive slideshow with slow Ken Burns motion, beat-aware crossfades,
and ten rotating presentation styles.

Directory selection policy:
- By default, images are loaded from `drop-ins/images-01/images/`.
- If `[effects.ImageShowcase].image_dir` is set, that path is used instead.
- The configured path is an override, not an additional search path.
"""
from __future__ import annotations

__version__ = '0.9.1'

import logging
import threading
from pathlib import Path
from typing import NamedTuple

import moderngl
from PIL import Image

from unicornviz.effects.base import BaseEffect, AudioData

log = logging.getLogger(__name__)


# (textures, sizes, paths) aligned by index; paths let each instance restrict
# playback to one directory group per activation.
_IMAGE_PACK_CACHE: dict[str, tuple[list[moderngl.Texture], list[tuple[int, int]], list[str]]] = {}
# Decoded bytes from background prefetch thread; consumed by _load_image_pack on GL thread
_IMAGE_DECODED_CACHE: dict[str, list[tuple[bytes, tuple[int, int], str]]] = {}
_IMAGE_PREFETCH_LOCK = threading.Lock()
_IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tga'}
# Safety caps: image_dir may point at an arbitrary user directory (a photo
# library), and the pack cache is module-lifetime — without bounds that is
# multi-GB RAM/VRAM growth. Oversized images are downscaled at decode.
_MAX_PACK_IMAGES = 128
_MAX_IMAGE_EDGE = 2048


def _cap_files(files: 'list[Path]', image_dir: 'Path') -> 'list[Path]':
    if len(files) > _MAX_PACK_IMAGES:
        log.warning(
            'ImageShowcase: %s has %d images — loading the first %d '
            '(alphabetical); split into subdirectories for full coverage',
            image_dir, len(files), _MAX_PACK_IMAGES,
        )
        return files[:_MAX_PACK_IMAGES]
    return files


def _image_edge_cap(cfg: 'dict | None') -> int:
    """``[images] max_image_edge`` (pixels, 256..8192), default 2048.

    Lower it on a VRAM-tight machine: every image in the pack is decoded
    and uploaded at up to this edge. Read at pack load, so a change lands
    at the next launch (the pack cache is module-lifetime).
    """
    try:
        raw = int((cfg or {}).get('max_image_edge', _MAX_IMAGE_EDGE) or _MAX_IMAGE_EDGE)
    except (TypeError, ValueError):
        raw = _MAX_IMAGE_EDGE
    return max(256, min(8192, raw))


def _decode_capped(path: 'Path', edge: int = _MAX_IMAGE_EDGE) -> 'Image.Image':
    """Decode one image, downscaled to the edge cap, GL-oriented."""
    img = Image.open(path).convert('RGB')
    if max(img.size) > edge:
        img.thumbnail((edge, edge))
    return img.transpose(Image.FLIP_TOP_BOTTOM)


def scan_groups(root: Path) -> list[list[Path]]:
    """Directory-group playback: each subdirectory containing images is one
    group; all loose images directly in ``root`` form one shared group. Returns
    a list of non-empty groups (empty when no images). Pure/testable."""
    if not root.exists() or not root.is_dir():
        return []
    groups: list[list[Path]] = []
    loose: list[Path] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            imgs = sorted(
                (p for p in entry.rglob('*')
                 if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
                key=lambda p: str(p).lower(),
            )
            if imgs:
                groups.append(imgs)
        elif entry.is_file() and entry.suffix.lower() in _IMAGE_EXTS:
            loose.append(entry)
    if loose:
        groups.append(loose)
    return groups


class _StylePreset(NamedTuple):
    name: str
    mix_shape: str
    zoom_a: float
    zoom_b: float
    drift_a: float
    drift_b: float
    color_mix: float
    palette_spin: float
    vignette: float
    grain: float


_STYLE_PRESETS: list[_StylePreset] = [
    _StylePreset('soft', 'smoothstep', 0.06, 0.06, 0.10, 1.40, 0.06, 0.05, 0.20, 0.00),
    _StylePreset('pulse', 'smoothstep', 0.08, 0.05, 0.20, 1.60, 0.10, 0.08, 0.24, 0.02),
    _StylePreset('drift', 'linear', 0.04, 0.08, 0.28, 1.05, 0.05, 0.03, 0.18, 0.01),
    _StylePreset('flash', 'hard', 0.05, 0.10, 0.40, 1.85, 0.12, 0.10, 0.22, 0.03),
    _StylePreset('cinema', 'smoothstep', 0.03, 0.04, 0.08, 1.10, 0.04, 0.02, 0.28, 0.04),
    _StylePreset('halo', 'smoothstep', 0.07, 0.07, 0.50, 1.30, 0.09, 0.12, 0.25, 0.05),
    _StylePreset('split', 'split', 0.06, 0.06, 0.65, 1.75, 0.08, 0.07, 0.21, 0.02),
    _StylePreset('glow', 'noise', 0.05, 0.05, 0.18, 1.95, 0.10, 0.09, 0.23, 0.06),
    _StylePreset('dream', 'smoothstep', 0.09, 0.09, 0.12, 1.25, 0.14, 0.14, 0.30, 0.05),
    _StylePreset('nervous', 'noise', 0.10, 0.11, 0.55, 2.20, 0.16, 0.11, 0.27, 0.08),
]

_VERT = """
#version 330
in vec2 in_vert;
out vec2 v_uv;
void main() {
    v_uv = in_vert * 0.5 + 0.5;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_FRAG = """
#version 330
uniform sampler2D texA;
uniform sampler2D texB;
uniform vec2 texASize;
uniform vec2 texBSize;
uniform vec2 iResolution;
uniform float iTime;
uniform float iBass;
uniform float iMid;
uniform float iTreble;
uniform float iMix;
uniform int iStyle;
uniform float iZoom;
in vec2 v_uv;
out vec4 fragColor;

vec3 palette(float t) {
    vec3 a = vec3(0.5);
    vec3 b = vec3(0.5);
    vec3 c = vec3(1.0);
    vec3 d = vec3(0.18, 0.10, 0.24);
    return a + b * cos(6.28318 * (c * t + d));
}

vec2 coverUV(vec2 uv, vec2 texSize, vec2 outSize) {
    float inAspect = texSize.x / max(texSize.y, 1.0);
    float outAspect = outSize.x / max(outSize.y, 1.0);
    vec2 st = uv;
    if (inAspect > outAspect) {
        float s = outAspect / inAspect;
        st.x = (uv.x - 0.5) * s + 0.5;
    } else {
        float s = inAspect / outAspect;
        st.y = (uv.y - 0.5) * s + 0.5;
    }
    return st;
}

vec3 sampleSlide(sampler2D tex, vec2 uv, vec2 texSize, vec2 outSize, float t, float drift, float zoom) {
    vec2 cuv = coverUV(uv, texSize, outSize);
    cuv = (cuv - 0.5) / zoom + 0.5;
    cuv += vec2(sin(t * 0.23 + drift), cos(t * 0.19 + drift)) * 0.03;
    return texture(tex, clamp(cuv, 0.0, 1.0)).rgb;
}

float styleBlend(float mixValue, vec2 uv, float noiseSeed) {
    if (iStyle == 0) {
        return smoothstep(0.0, 1.0, mixValue);
    } else if (iStyle == 1) {
        return smoothstep(0.08, 0.92, mixValue + sin(uv.y * 10.0) * 0.04);
    } else if (iStyle == 2) {
        return clamp(mixValue, 0.0, 1.0);
    } else if (iStyle == 3) {
        return step(0.5, mixValue);
    } else if (iStyle == 4) {
        return smoothstep(0.0, 1.0, mixValue * mixValue);
    } else if (iStyle == 5) {
        return smoothstep(0.12, 0.88, mixValue + 0.06 * sin(uv.x * 18.0));
    } else if (iStyle == 6) {
        return smoothstep(0.0, 1.0, mixValue + (noiseSeed - 0.5) * 0.06);
    } else if (iStyle == 7) {
        return smoothstep(0.0, 1.0, mixValue + 0.08 * sin(uv.x * 6.0 + uv.y * 4.0));
    } else if (iStyle == 8) {
        return smoothstep(0.0, 1.0, mixValue * 0.85 + 0.08 * sin(uv.y * 8.0));
    }
    return smoothstep(0.0, 1.0, mixValue + (noiseSeed - 0.5) * 0.12);
}

void main() {
    vec2 uv = v_uv;
    uv = (uv - 0.5) / max(iZoom, 0.01) + 0.5;
    float t = iTime;
    float stylePhase = float(iStyle) / 10.0;

    float zoomA = 1.0 + 0.04 * sin(t * (0.21 + stylePhase * 0.03)) + iBass * 0.04;
    float zoomB = 1.0 + 0.04 * cos(t * (0.17 + stylePhase * 0.02)) + iTreble * 0.04;

    vec3 a = sampleSlide(texA, uv, texASize, iResolution, t, 0.1, zoomA);
    vec3 b = sampleSlide(texB, uv, texBSize, iResolution, t, 1.4, zoomB);

    float wipe = smoothstep(0.0, 1.0, iMix);
    float noise = fract(sin(dot(uv * 200.0, vec2(12.9898, 78.233))) * 43758.5453);
    float blend = styleBlend(wipe, uv, noise);

    vec3 col = mix(a, b, blend);

    col = mix(col, col * palette(t * (0.05 + stylePhase * 0.03) + uv.y * 0.25), 0.06 + iMid * 0.07);

    vec2 p = uv * 2.0 - 1.0;
    float vig = 1.0 - dot(p, p) * (0.16 + stylePhase * 0.08);
    col *= vig;

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class ImageShowcase(BaseEffect):
    """Audio-reactive still-image slideshow using a single resolved image directory."""

    NAME = 'Image Showcase'
    AUTHOR = 'unicorn-viz drop-in'
    TAGS = ['media', 'images', 'slideshow', 'chill', 'groovy', 'energetic', 'intense', 'hard']
    # Motion is CPU-integrated: a speed change leaves self.time alone.
    SPEED_TIME_BIAS = 1.0
    SPEED_TIME_SCALE = 0.0

    def _init(self) -> None:
        self.parameters = {
            'speed': float(self.config.get('speed', 1.0)),
            'mix_time': float(self.config.get('mix_time', 10.0)),
            'zoom': float(self.config.get('zoom', 1.0)),
        }
        self.scale_when_framed = bool(self.config.get('scale_when_framed', True))

        self._prog = self._make_program(_VERT, _FRAG)
        self._vao, self._vbo = self._fullscreen_quad(self._prog)

        self._textures: list[moderngl.Texture] = []
        self._sizes: list[tuple[int, int]] = []
        self._paths: list[str] = []
        self._group_order: list[int] = []
        self._order_pos = 0
        self._current = 0
        self._next = 0
        self._timer = 0.0
        self._mix = 0.0
        self._bass = 0.0
        self._mid = 0.0
        self._treble = 0.0
        self._style_index = 0
        self._style_order: list[int] = list(range(len(_STYLE_PRESETS)))

        self._load_images()

    @classmethod
    def warm_cache(cls, ctx: moderngl.Context, cfg: dict) -> None:
        """Upload images to GPU.  If prefetch_async already decoded them, this
        only does texture uploads (fast).  Otherwise falls back to full load."""
        image_dir = cls._resolve_image_dir(cfg)
        cls._load_image_pack(ctx, image_dir, _image_edge_cap(cfg))

    @classmethod
    def prefetch_async(cls, cfg: dict) -> None:
        """Decode images from disk into raw bytes on a background thread.

        No OpenGL calls are made here.  When warm_cache (or _init) later calls
        _load_image_pack on the GL thread, the bytes are already in memory and
        only the fast GPU upload step remains.
        """
        image_dir = cls._resolve_image_dir(cfg)
        edge = _image_edge_cap(cfg)
        cache_key = str(image_dir.resolve()) if image_dir.exists() else str(image_dir)
        if cache_key in _IMAGE_PACK_CACHE or cache_key in _IMAGE_DECODED_CACHE:
            return

        def _decode() -> None:
            exts = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tga'}
            files: list[Path] = []
            if image_dir.exists():
                files = sorted(
                    p for p in image_dir.rglob('*')
                    if p.is_file() and p.suffix.lower() in exts
                )
            if not files:
                return
            files = _cap_files(files, image_dir)
            decoded: list[tuple[bytes, tuple[int, int], str]] = []
            for path in files:
                try:
                    img = _decode_capped(path, edge)
                    decoded.append((img.tobytes(), img.size, str(path)))
                except Exception as exc:
                    log.warning('ImageShowcase prefetch: failed %s: %s', path, exc)
            with _IMAGE_PREFETCH_LOCK:
                if cache_key not in _IMAGE_DECODED_CACHE:
                    _IMAGE_DECODED_CACHE[cache_key] = decoded
            log.info('ImageShowcase: prefetched %d images from %s', len(decoded), image_dir)

        threading.Thread(target=_decode, daemon=True, name='img-prefetch').start()

    @classmethod
    def prefetch_ready(cls, cfg: dict) -> bool:
        """Return True when prefetch has decoded bytes ready for GL upload."""
        image_dir = cls._resolve_image_dir(cfg)
        cache_key = str(image_dir.resolve()) if image_dir.exists() else str(image_dir)
        return cache_key in _IMAGE_DECODED_CACHE or cache_key in _IMAGE_PACK_CACHE

    @classmethod
    def _resolve_image_dir(cls, cfg: dict) -> Path:
        override = str(cfg.get('image_dir', '')).strip()
        if override:
            return Path(override).expanduser()
        return Path(__file__).resolve().parent / 'images'

    @classmethod
    def _load_image_pack(
        cls,
        ctx: moderngl.Context,
        image_dir: Path,
        edge: int = _MAX_IMAGE_EDGE,
    ) -> tuple[list[moderngl.Texture], list[tuple[int, int]], list[str]]:
        cache_key = str(image_dir.resolve()) if image_dir.exists() else str(image_dir)
        if cache_key in _IMAGE_PACK_CACHE:
            return _IMAGE_PACK_CACHE[cache_key]

        # Fast path: background prefetch already decoded the images to bytes.
        # Only GL uploads remain, which are much faster than disk I/O.
        with _IMAGE_PREFETCH_LOCK:
            pre = _IMAGE_DECODED_CACHE.pop(cache_key, None)

        if pre is not None:
            textures: list[moderngl.Texture] = []
            sizes: list[tuple[int, int]] = []
            paths: list[str] = []
            for raw_bytes, size, path_str in pre:
                try:
                    tex = ctx.texture(size, 3, raw_bytes)
                    tex.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
                    tex.build_mipmaps()
                    textures.append(tex)
                    sizes.append(size)
                    paths.append(path_str)
                except Exception as exc:
                    log.warning('ImageShowcase: failed to upload prefetched image: %s', exc)
            if textures:
                _IMAGE_PACK_CACHE[cache_key] = (textures, sizes, paths)
                log.info('ImageShowcase: uploaded %d prefetched images from %s', len(textures), image_dir)
                return textures, sizes, paths
            # fall through to full load if uploads all failed

        # Slow path: decode and upload synchronously (sorted; per-instance rng
        # handles group selection + shuffling).
        files: list[Path] = []
        if image_dir.exists():
            files = sorted(
                path for path in image_dir.rglob('*')
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTS
            )

        if not files:
            log.warning('ImageShowcase: no images found in %s', image_dir)
            tex = ctx.texture((1, 1), 3, bytes([255, 0, 255]))
            tex.filter = moderngl.LINEAR, moderngl.LINEAR
            result = ([tex], [(1, 1)], [''])
            _IMAGE_PACK_CACHE[cache_key] = result
            return result

        textures = []
        sizes = []
        paths = []

        files = _cap_files(files, image_dir)
        for path in files:
            try:
                img = _decode_capped(path, edge)
                tex = ctx.texture(img.size, 3, img.tobytes())
                tex.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
                tex.build_mipmaps()
                textures.append(tex)
                sizes.append(img.size)
                paths.append(str(path))
            except Exception as exc:
                log.warning('ImageShowcase: failed to load %s: %s', path, exc)

        if not textures:
            tex = ctx.texture((1, 1), 3, bytes([255, 0, 255]))
            tex.filter = moderngl.LINEAR, moderngl.LINEAR
            textures = [tex]
            sizes = [(1, 1)]
            paths = ['']

        _IMAGE_PACK_CACHE[cache_key] = (textures, sizes, paths)
        log.info('ImageShowcase: loaded %d images from %s', len(textures), image_dir)
        return textures, sizes, paths

    def _load_images(self) -> None:
        image_dir = self._resolve_image_dir(self.config)
        self._textures, self._sizes, self._paths = self._load_image_pack(
            self.ctx, image_dir, _image_edge_cap(self.config))
        self._style_index = 0
        self._style_order = [int(i) for i in self.rng.permutation(len(_STYLE_PRESETS))]
        self._set_group_order(image_dir)

    def _set_group_order(self, image_dir: Path) -> None:
        """Pick one directory group at random and order its texture indices.

        Each subdirectory is a group; all loose images are one shared group.
        The whole pack is loaded (cached), but this instance only cycles the
        chosen group's images, shuffled per activation.
        """
        n = len(self._textures)
        indices = list(range(n))
        groups = scan_groups(image_dir)
        if groups and n > 0:
            gi = int(self.rng.integers(len(groups)))
            chosen = {str(p.resolve()) for p in groups[gi]}
            picked = [i for i, p in enumerate(self._paths)
                      if p and str(Path(p).resolve()) in chosen]
            if picked:
                indices = picked
        self._group_order = [int(i) for i in self.rng.permutation(indices)] if indices else [0]
        self._order_pos = 0
        self._current = self._group_order[0]
        self._next = self._group_order[1 % len(self._group_order)]

    def _advance_group(self) -> None:
        """Advance to the next image in the shuffled group (reshuffle on wrap)."""
        if not self._group_order:
            return
        self._order_pos += 1
        if self._order_pos >= len(self._group_order):
            self._order_pos = 0
            if len(self._group_order) > 1:
                last = self._group_order[-1]
                self._group_order = [int(i) for i in self.rng.permutation(self._group_order)]
                if self._group_order[0] == last:
                    self._group_order[0], self._group_order[-1] = (
                        self._group_order[-1], self._group_order[0])
        self._current = self._group_order[self._order_pos]
        self._next = self._group_order[(self._order_pos + 1) % len(self._group_order)]

    def update(self, dt: float, audio: AudioData) -> None:
        super().update(dt, audio)
        self._bass = audio.bass
        self._mid = audio.mid
        self._treble = audio.treble

        self._timer += dt * max(0.1, self.parameters['speed'])
        mix_time = max(1.0, self.parameters['mix_time'])
        phase = self._timer / mix_time

        # Beats can encourage slightly faster transitions without hard-cuts.
        if audio.beat:
            phase = min(1.0, phase + 0.12)

        if phase >= 1.0:
            self._timer = 0.0
            self._mix = 0.0
            self._advance_group()
            self._style_index = (self._style_index + 1) % len(self._style_order)
            if self._style_index == 0:
                self._style_order = [int(i) for i in self.rng.permutation(len(_STYLE_PRESETS))]
        else:
            self._mix = phase

    def render(self) -> None:
        tex_a = self._textures[self._current]
        tex_b = self._textures[self._next]
        tex_a.use(location=0)
        tex_b.use(location=1)

        def set_uniform(name: str, value) -> None:
            try:
                self._prog[name].value = value
            except KeyError:
                pass

        set_uniform('texA', 0)
        set_uniform('texB', 1)
        set_uniform('texASize', tuple(float(v) for v in self._sizes[self._current]))
        set_uniform('texBSize', tuple(float(v) for v in self._sizes[self._next]))
        set_uniform('iResolution', (float(self.width), float(self.height)))
        set_uniform('iTime', self.time)
        set_uniform('iBass', self._bass)
        set_uniform('iMid', self._mid)
        set_uniform('iTreble', self._treble)
        set_uniform('iMix', self._mix)
        set_uniform('iStyle', int(self._style_order[self._style_index]))
        set_uniform('iZoom', float(self.parameters['zoom']))

        self._vao.render(moderngl.TRIANGLE_STRIP)

    def destroy(self) -> None:
        self._vao.release()
        self._vbo.release()
        self._prog.release()
