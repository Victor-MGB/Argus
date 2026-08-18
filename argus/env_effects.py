"""Synthetic environmental image degradation effects.

Each effect function takes a PIL Image and an intensity (0.0-1.0)
and returns a degraded PIL Image of the same size.

Effects model real-world visual conditions for robustness testing:
  fog, snow, dust, underwater, haze, rain, smoke, night
"""

from __future__ import annotations

import math
import random
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clamp(val: float, lo: float = 0.0, hi: float = 255.0) -> float:
    return max(lo, min(hi, val))


def _img_to_f32(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32)


def _f32_to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _apply_depth_map(h: int, w: int, variation: float = 0.3) -> np.ndarray:
    """Generate a synthetic depth map (0=near, 1=far) with gentle gradient."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    depth = (y / max(h - 1, 1)) * 0.6 + (x / max(w - 1, 1)) * 0.4
    noise = np.random.RandomState(42).rand(h, w).astype(np.float32) * variation
    depth = np.clip(depth + noise - noise.mean(), 0, 1)
    return depth


# ---------------------------------------------------------------------------
# FOG — Atmospheric scattering model
# ---------------------------------------------------------------------------

def apply_fog(img: Image.Image, intensity: float = 0.5,
              color: Tuple[int, int, int] = (220, 220, 220)) -> Image.Image:
    """Apply fog using the atmospheric scattering model.

    I(x) = J(x) * t(x) + A * (1 - t(x))
    where t(x) = exp(-beta * d(x)) and A is the atmospheric light.
    """
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]
    depth = _apply_depth_map(h, w)
    beta = 1.5 + intensity * 4.0
    t = np.exp(-beta * depth)[..., np.newaxis]
    A = np.array(color, dtype=np.float32)
    result = arr * t + A * (1.0 - t)
    return _f32_to_img(result)


# ---------------------------------------------------------------------------
# SNOW — Flake overlay + cold shift + motion blur
# ---------------------------------------------------------------------------

def apply_snow(img: Image.Image, intensity: float = 0.5,
               flake_count: int | None = None) -> Image.Image:
    """Add snowflakes, cold blue tint, and slight blur."""
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]
    n = flake_count or int(200 * intensity * (h * w) / (640 * 480))

    # Cold tint: boost blue, reduce red
    tint = np.array([0.92, 0.95, 1.1], dtype=np.float32)
    arr = arr * tint

    # Snowflakes
    overlay = np.zeros_like(arr)
    rng = random.Random(42)
    for _ in range(n):
        fy = rng.randint(0, h - 1)
        fx = rng.randint(0, w - 1)
        size = rng.randint(1, max(2, int(3 + intensity * 4)))
        brightness = rng.randint(180, 255)
        y0, y1 = max(0, fy - size), min(h, fy + size)
        x0, x1 = max(0, fx - size), min(w, fx + size)
        overlay[y0:y1, x0:x1] = brightness

    # Blend flakes with alpha based on intensity
    alpha = min(intensity * 0.8, 0.7)
    result = arr * (1 - alpha) + overlay * alpha

    out = _f32_to_img(result)
    if intensity > 0.3:
        out = out.filter(ImageFilter.GaussianBlur(radius=intensity * 1.5))
    return out


# ---------------------------------------------------------------------------
# DUST / SANDSTORM — Brown-orange haze + grain noise
# ---------------------------------------------------------------------------

def apply_dust(img: Image.Image, intensity: float = 0.5) -> Image.Image:
    """Apply dust/sandstorm effect: warm haze + grain."""
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]

    # Warm atmospheric light (brown-orange)
    A = np.array([180, 140, 90], dtype=np.float32)
    depth = _apply_depth_map(h, w, variation=0.2)
    beta = 1.0 + intensity * 3.5
    t = np.exp(-beta * depth)[..., np.newaxis]
    result = arr * t + A * (1.0 - t)

    # Grain noise
    noise = np.random.RandomState(42).rand(h, w, 1).astype(np.float32)
    noise = (noise - 0.5) * 60 * intensity
    result = result + noise

    return _f32_to_img(result)


# ---------------------------------------------------------------------------
# UNDERWATER — Blue-green tint + caustics + light attenuation
# ---------------------------------------------------------------------------

def apply_underwater(img: Image.Image, intensity: float = 0.5) -> Image.Image:
    """Simulate underwater conditions: colour shift, caustics, turbidity."""
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]

    # Water attenuates red more than green/blue
    absorption = np.array([0.7, 0.9, 1.0], dtype=np.float32)
    boost = 1.0 + intensity * 0.3
    arr = arr * absorption * boost

    # Caustic light patterns
    cx, cy = np.mgrid[0:h, 0:w].astype(np.float32)
    freq = 0.03 + intensity * 0.02
    caustic = (np.sin(cx * freq * 2 * math.pi) *
               np.cos(cy * freq * 2 * math.pi) + 1.0) / 2.0
    caustic = 0.85 + caustic * 0.15 * intensity
    arr = arr * caustic[..., np.newaxis]

    # Depth-based turbidity
    depth = _apply_depth_map(h, w, variation=0.15)
    turbidity = 1.0 - depth * intensity * 0.4
    arr = arr * turbidity[..., np.newaxis]

    # Blue-green tint
    tint = np.array([0.85, 1.05, 1.15], dtype=np.float32)
    arr = arr * tint

    # Slight blur for murkiness
    out = _f32_to_img(arr)
    if intensity > 0.2:
        out = out.filter(ImageFilter.GaussianBlur(radius=intensity * 2))
    return out


# ---------------------------------------------------------------------------
# HAZE — Veiling luminance (similar to fog but lighter, more uniform)
# ---------------------------------------------------------------------------

def apply_haze(img: Image.Image, intensity: float = 0.5) -> Image.Image:
    """Apply atmospheric haze: uniform veiling luminance + contrast loss."""
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]

    # Transmission map (less depth-dependent than fog)
    depth = _apply_depth_map(h, w, variation=0.15)
    beta = 0.5 + intensity * 2.0
    t = np.exp(-beta * depth)[..., np.newaxis]

    # Atmospheric light (bright, slightly warm)
    A = np.array([230, 225, 215], dtype=np.float32)
    result = arr * t + A * (1.0 - t)

    # Contrast reduction
    mean_val = result.mean()
    contrast = 1.0 - intensity * 0.3
    result = (result - mean_val) * contrast + mean_val

    return _f32_to_img(result)


# ---------------------------------------------------------------------------
# RAIN — Streak patterns + slight blur + puddle reflections
# ---------------------------------------------------------------------------

def apply_rain(img: Image.Image, intensity: float = 0.5,
               streak_count: int | None = None) -> Image.Image:
    """Add rain streaks and slight wet-surface darkening."""
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]
    n = streak_count or int(150 * intensity * (h * w) / (640 * 480))

    # Wet surface darkening
    arr = arr * (1.0 - intensity * 0.15)

    # Rain streaks (diagonal lines)
    overlay = np.zeros((h, w), dtype=np.float32)
    rng = random.Random(42)
    for _ in range(n):
        y0 = rng.randint(0, h - 1)
        x0 = rng.randint(0, w - 1)
        length = rng.randint(8, int(15 + intensity * 20))
        angle = math.radians(75 + rng.uniform(-10, 10))  # near-vertical
        y1 = int(y0 + length * math.cos(angle))
        x1 = int(x0 + length * math.sin(angle))
        y1 = min(y1, h - 1)
        x1 = min(x1, w - 1)
        # Draw line on overlay
        steps = max(abs(y1 - y0), abs(x1 - x0), 1)
        for s in range(steps):
            t = s / steps
            py = int(y0 + (y1 - y0) * t)
            px = int(x0 + (x1 - x0) * t)
            if 0 <= py < h and 0 <= px < w:
                overlay[py, px] = 200 + rng.randint(0, 55)

    # Blur streaks slightly
    overlay_img = Image.fromarray((overlay).astype(np.uint8))
    overlay_img = overlay_img.filter(ImageFilter.GaussianBlur(radius=0.8))
    overlay = np.asarray(overlay_img, dtype=np.float32)

    alpha = min(intensity * 0.6, 0.5)
    result = arr.copy()
    mask = overlay > 50
    result[mask] = result[mask] * (1 - alpha) + overlay[mask] * alpha

    return _f32_to_img(result)


# ---------------------------------------------------------------------------
# SMOKE — Turbulent gray-white veil
# ---------------------------------------------------------------------------

def apply_smoke(img: Image.Image, intensity: float = 0.5) -> Image.Image:
    """Apply smoke effect: turbulent gray veil + reduced visibility."""
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]

    # Perlin-like noise for turbulence
    rng = np.random.RandomState(42)
    coarse = rng.rand(h // 8 + 1, w // 8 + 1).astype(np.float32)
    # Upscale with interpolation
    import PIL.Image as _Img
    coarse_img = _Img.fromarray((coarse * 255).astype(np.uint8))
    coarse_img = coarse_img.resize((w, h), _Img.BILINEAR)
    noise = np.asarray(coarse_img, dtype=np.float32) / 255.0

    # Smoke: gray atmospheric light, density from noise
    A = np.array([200, 200, 200], dtype=np.float32)
    density = noise * intensity * 0.8
    t = (1.0 - density)[..., np.newaxis]
    result = arr * t + A * (1.0 - t)

    return _f32_to_img(result)


# ---------------------------------------------------------------------------
# NIGHT / LOW-LIGHT — Darkening + color shift + noise
# ---------------------------------------------------------------------------

def apply_night(img: Image.Image, intensity: float = 0.5) -> Image.Image:
    """Simulate low-light / night conditions."""
    arr = _img_to_f32(img)
    h, w = arr.shape[:2]

    # Darken
    brightness = 1.0 - intensity * 0.7
    arr = arr * brightness

    # Blue shift (night vision feel)
    shift = np.array([0.85, 0.9, 1.1], dtype=np.float32)
    arr = arr * shift

    # Gaussian noise
    noise = rng = np.random.RandomState(42).randn(h, w, 1).astype(np.float32)
    noise = noise * 20 * intensity
    arr = arr + noise

    return _f32_to_img(arr)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

EFFECTS = {
    "fog":         apply_fog,
    "snow":        apply_snow,
    "dust":        apply_dust,
    "underwater":  apply_underwater,
    "haze":        apply_haze,
    "rain":        apply_rain,
    "smoke":       apply_smoke,
    "night":       apply_night,
}

INTENSITIES = [0.2, 0.4, 0.6, 0.8, 1.0]


def apply_effect(img: Image.Image, effect_name: str,
                 intensity: float = 0.5) -> Image.Image:
    """Apply a named effect at a given intensity (0-1)."""
    fn = EFFECTS.get(effect_name)
    if fn is None:
        raise ValueError(f"Unknown effect '{effect_name}'. Available: {list(EFFECTS)}")
    return fn(img, intensity=intensity)
