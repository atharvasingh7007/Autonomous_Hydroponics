"""Vision symptom extraction and image quality gating for Hydroponics AI.

Extracts colour-symptom features:
  - uniform_yellow: generalized chlorosis across the leaf lamina
  - interveinal: chlorosis between greener veins (hallmark of Mg, Fe)
  - marginal_scorch: necrosis/browning concentrated along leaf borders (K deficiency)
  - purple: anthocyanin accumulation / purpling / bronze (P deficiency, cold stress)
  - affected_fraction: fraction of the segmented leaf area displaying symptoms

Also provides an image quality gate (blur, brightness, leaf presence).
"""
from __future__ import annotations

from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageStat


def check_image_quality(img: Image.Image) -> Dict[str, Any]:
    """Evaluate image sharpness, brightness, and leaf presence.

    Returns:
        Dict with keys: passed (bool), blur_score (float), brightness (float),
        contrast (float), leaf_present_ratio (float), warnings (List[str]).
    """
    warnings: List[str] = []
    rgb = img.convert("RGB")
    gray = img.convert("L")
    w, h = gray.size

    # 1. Blur detection via Laplacian variance
    gray_arr = np.array(gray, dtype=np.float32)
    if w >= 8 and h >= 8:
        padded = np.pad(gray_arr, 1, mode="reflect")
        laplacian = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * padded[1:-1, 1:-1]
        )
        blur_score = float(np.var(laplacian))
    else:
        blur_score = 0.0

    # 2. Brightness & Contrast
    stat = ImageStat.Stat(gray)
    brightness = float(stat.mean[0])
    contrast = float(stat.stddev[0])

    # 3. Leaf presence via HSV color filtering (excluding skin & non-plant red/brown unless foliage exists)
    rgb_arr = np.asarray(rgb, dtype=np.float32)
    r, g, b = rgb_arr[..., 0], rgb_arr[..., 1], rgb_arr[..., 2]
    hsv = np.asarray(rgb.convert("HSV")).astype(np.float32)
    hue = hsv[..., 0] * 360.0 / 255.0
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    skin_mask = (
        (val > 0.50)
        & (r > 135)
        & (r > g)
        & (g > b * 0.70)
        & ((r - g) > 25)
        & ((r - b) > 20)
        & ((hue <= 35) | (hue >= 325))
        & (sat >= 0.12)
        & (sat <= 0.65)
    )

    # Core green + chlorotic yellow plant tissue
    foliage_core = (~skin_mask) & (
        ((hue >= 55) & (hue <= 175) & (sat > 0.12) & (val > 0.12))  # green
        | ((hue >= 25) & (hue < 55) & (sat > 0.14) & (val > 0.14))  # yellow-chlorotic
    )
    total_pixels = float(w * h)
    foliage_ratio = round(float(np.sum(foliage_core)) / max(1.0, total_pixels), 4)

    # Secondary necrotic / anthocyanin leaf tissue only counts if actual foliage is also present
    if foliage_ratio >= 0.03:
        leaf_mask = foliage_core | (
            (~skin_mask)
            & (
                ((hue < 25) & (sat > 0.14) & (val > 0.12) & (val < 0.90))
                | ((hue >= 250) & (hue <= 345) & (sat > 0.12) & (val > 0.14))
                | ((r > g * 1.15) & (b > g * 0.78) & (sat > 0.14) & (val > 0.14))
            )
        )
    else:
        leaf_mask = foliage_core

    leaf_pixels = float(np.sum(leaf_mask))
    leaf_present_ratio = round(leaf_pixels / max(1.0, total_pixels), 4)

    # Threshold checks
    blur_threshold = 40.0
    brightness_min = 30.0
    brightness_max = 240.0
    contrast_min = 12.0
    leaf_ratio_min = 0.02  # at least 2% leaf area for closeups or small leaflets

    if blur_score < blur_threshold:
        warnings.append(
            f"Image appears blurry (sharpness score {blur_score:.1f} < {blur_threshold:.1f}). Hold camera steady."
        )
    if brightness < brightness_min:
        warnings.append(
            f"Image is underexposed/too dark (brightness {brightness:.1f} < {brightness_min:.1f}). Increase lighting."
        )
    elif brightness > brightness_max:
        warnings.append(
            f"Image is overexposed/glared (brightness {brightness:.1f} > {brightness_max:.1f}). Avoid direct flash/glare."
        )
    if contrast < contrast_min:
        warnings.append(
            f"Image contrast is very low ({contrast:.1f} < {contrast_min:.1f})."
        )
    if leaf_present_ratio < leaf_ratio_min:
        warnings.append(
            f"No prominent plant leaf detected (leaf area {leaf_present_ratio*100:.1f}% < {leaf_ratio_min*100:.1f}%). Focus on a leaf."
        )

    passed = (
        blur_score >= blur_threshold
        and (brightness_min <= brightness <= brightness_max)
        and (leaf_present_ratio >= leaf_ratio_min)
    )

    return {
        "passed": passed,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "leaf_present_ratio": leaf_present_ratio,
        "foliage_ratio": foliage_ratio,
        "warnings": warnings,
    }


def extract_symptoms(img: Image.Image) -> Dict[str, float]:
    """Extract quantitative colour-symptom features from leaf image.

    Returns:
        Dict with keys: uniform_yellow, interveinal, marginal_scorch, purple, affected_fraction
        All values are floats in range [0.0, 1.0].
    """
    rgb = img.convert("RGB")
    rgb_arr = np.asarray(rgb, dtype=np.float32)
    r, g, b = rgb_arr[..., 0], rgb_arr[..., 1], rgb_arr[..., 2]

    hsv_arr = np.asarray(rgb.convert("HSV")).astype(np.float32)
    hue = hsv_arr[..., 0] * 360.0 / 255.0
    sat = hsv_arr[..., 1] / 255.0
    val = hsv_arr[..., 2] / 255.0

    # 1. Skin detection filter: prevents human fingers/hands holding leaves from being classified as foliage
    skin_mask = (
        (val > 0.50)
        & (r > 135)
        & (r > g)
        & (g > b * 0.70)
        & ((r - g) > 25)
        & ((r - b) > 20)
        & ((hue <= 35) | (hue >= 325))
        & (sat >= 0.12)
        & (sat <= 0.65)
    )

    # 2. Plant foliage mask (excluding non-foliage / neutral background and human skin)
    plant_mask = (
        (val > 0.10)
        & ~skin_mask
        & (
            ((hue >= 55) & (hue <= 175) & (sat > 0.12) & (val > 0.12))  # green
            | ((hue >= 25) & (hue < 55) & (sat > 0.14) & (val > 0.14))  # yellow-chlorotic
            | (((hue < 28) | (hue >= 335)) & (sat > 0.12) & (val > 0.12) & (val < 0.90) & (r > b))  # necrotic / brown
            | ((hue >= 240) & (hue <= 350) & (sat > 0.12) & (val > 0.10))  # purple / violet
            | ((r > g * 1.15) & (r > b) & (b > g * 0.60) & (sat > 0.12) & (val > 0.12))  # anthocyanin bronze
        )
    )

    plant_pixels = float(np.sum(plant_mask))
    if plant_pixels < 30:
        return {
            "uniform_yellow": 0.0,
            "interveinal": 0.0,
            "marginal_scorch": 0.0,
            "purple": 0.0,
            "affected_fraction": 0.0,
        }

    # Border mask for edge-specific symptom evaluation
    dist = cv2.distanceTransform(plant_mask.astype(np.uint8), cv2.DIST_L2, 5)
    max_d = float(dist.max())
    border_thresh = max(4.0, min(14.0, max_d * 0.28))
    border_mask = plant_mask & (dist <= border_thresh)
    inner_mask = plant_mask & (dist > border_thresh)

    border_plant_pixels = float(np.sum(border_mask))
    inner_plant_pixels = float(np.sum(inner_mask))

    # Healthy green mask
    healthy_green = plant_mask & (hue >= 70) & (hue <= 160) & (sat > 0.18) & (val > 0.18)
    green_pixels = float(np.sum(healthy_green))
    green_ratio = green_pixels / plant_pixels

    # 1. Necrotic / Brown mask (dead tissue, scorch; val > 0.20 excludes anti-aliasing against dark backdrops)
    necrotic_mask = plant_mask & (
        ((hue < 28) & (sat > 0.14) & (val > 0.20) & (val <= 0.70) & (r > g))
        | ((hue >= 28) & (hue <= 45) & (val > 0.20) & (val < 0.40) & (r > g))
    )
    necrotic_pixels = float(np.sum(necrotic_mask))
    necrotic_ratio = necrotic_pixels / plant_pixels

    # Marginal scorch: evaluate whether necrosis is concentrated on the outer leaf border
    # In agronomy, potassium deficiency scorch surrounds a healthy green leaf core (green_ratio > 0.20)
    nec_scorch = 0.0
    if green_ratio > 0.20 and border_plant_pixels > 0 and inner_plant_pixels > 0 and necrotic_pixels > 0:
        border_necrotic = float(np.sum(necrotic_mask & border_mask))
        inner_necrotic = necrotic_pixels - border_necrotic
        nec_share = border_necrotic / (necrotic_pixels + 1e-5)
        border_density = border_necrotic / border_plant_pixels
        inner_density = inner_necrotic / inner_plant_pixels
        contrast = border_density / (inner_density + 1e-5)

        if contrast > 1.8 and nec_share > 0.40:
            contrast_weight = min(1.0, (contrast - 1.8) / 3.0)
            share_weight = min(1.0, (nec_share - 0.40) / 0.30)
            nec_scale = min(1.0, necrotic_ratio * 15.0)
            scorch_raw = contrast_weight * share_weight * nec_scale * min(1.0, border_density * 5.0) * 1.8
            nec_scorch = round(float(np.clip(scorch_raw, 0.0, 1.0)), 3)

    # 2. Anthocyanin / Purpling / Bronze mask (excluding marginal necrotic tissue & brown/soil shadows)
    # In phosphorus deficiency, anthocyanins elevate BOTH red and blue relative to green
    marginal_necrotic = border_mask & necrotic_mask
    purple_mask = plant_mask & (~marginal_necrotic) & (
        ((hue >= 250) & (hue <= 345) & (sat > 0.14) & (val > 0.16))
        | ((r > g + 12) & (b >= g * 0.80) & (sat > 0.14) & (val >= 0.16) & (val < 0.72))
    )
    purple_pixels = float(np.sum(purple_mask))
    purple_ratio = purple_pixels / plant_pixels
    purple_score = float(np.clip(max(0.0, purple_ratio - 0.015) * 4.5, 0.0, 1.0))

    # 3. Chlorotic / Yellow mask (not purple, not necrotic)
    yellow_mask = plant_mask & (~purple_mask) & (~necrotic_mask) & (hue >= 28) & (hue <= 68) & (sat > 0.18) & (val > 0.25) & (g >= r - 12)
    yellow_pixels = float(np.sum(yellow_mask))
    yellow_ratio = yellow_pixels / plant_pixels

    # 4. Chlorotic yellow marginal scorch (early to mid-stage K deficiency)
    # Require strong outer-border concentration so interveinal Mg chlorosis does not trigger marginal_scorch
    y_marginal = 0.0
    if border_plant_pixels > 0 and inner_plant_pixels > 0 and yellow_pixels > 0:
        b_y = float(np.sum(yellow_mask & border_mask))
        i_y = yellow_pixels - b_y
        b_dens = b_y / border_plant_pixels
        i_dens = i_y / inner_plant_pixels
        y_contrast = b_dens / (i_dens + 1e-5)
        if y_contrast > 1.55 and b_dens > 0.28 and green_ratio > 0.20 and yellow_ratio > 0.06 and (necrotic_ratio >= 0.01 or y_contrast > 1.75):
            c_weight = min(1.0, (y_contrast - 1.45) * 2.5)
            y_marginal = c_weight * min(1.0, yellow_ratio * 4.0) * min(1.0, green_ratio * 2.0)

    marginal_scorch = round(float(np.clip(max(nec_scorch, y_marginal), 0.0, 1.0)), 3)

    # 5. Affected fraction (sum of non-healthy leaf areas)
    affected_pixels = yellow_pixels + necrotic_pixels + purple_pixels
    affected_fraction = min(1.0, max(0.0, affected_pixels / plant_pixels))

    # 6. Interveinal vs Uniform Yellow
    if yellow_ratio > 0.02 and green_pixels > 0:
        greenness = (2.0 * g - r - b) / (2.0 * g + r + b + 1.0)
        leaf_greenness = greenness[plant_mask & (~purple_mask)]
        local_std = float(np.std(leaf_greenness)) if len(leaf_greenness) > 0 else 0.0

        # Only strongly dampen interveinal when true necrotic border scorch dominates
        scorch_dampen = max(0.0, 1.0 - 0.65 * nec_scorch - 0.25 * y_marginal)
        interveinal_raw = min(1.0, (local_std / 0.20) * min(1.0, yellow_ratio * 3.8)) * scorch_dampen
        interveinal = round(interveinal_raw, 3)
        uniform_yellow = round(min(1.0, yellow_ratio * 1.2 * (1.0 - 0.45 * interveinal) * max(0.0, 1.0 - 0.60 * marginal_scorch)), 3)
    else:
        interveinal = 0.0
        uniform_yellow = round(min(1.0, yellow_ratio * 1.5 * max(0.0, 1.0 - 0.60 * marginal_scorch)), 3)

    return {
        "uniform_yellow": float(np.clip(uniform_yellow, 0.0, 1.0)),
        "interveinal": float(np.clip(interveinal, 0.0, 1.0)),
        "marginal_scorch": float(np.clip(marginal_scorch, 0.0, 1.0)),
        "purple": float(np.clip(round(purple_score, 3), 0.0, 1.0)),
        "affected_fraction": float(np.clip(round(affected_fraction, 3), 0.0, 1.0)),
    }
