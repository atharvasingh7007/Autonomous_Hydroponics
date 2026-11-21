"""Unit tests for vision/canopy.py — classic CV canopy and yellowing metrics."""
import os
import tempfile
import pytest
import numpy as np
from PIL import Image
from pathlib import Path

from vision.canopy import (
    canopy_metrics,
    canopy_ratio_to_cm2,
    parse_timestamp_from_filename,
    process_folder,
)


def test_all_green_image():
    """An entirely green image should have canopy_ratio=1.0, green_ratio=1.0, yellow_share=0.0."""
    # Pure vibrant green (0, 255, 0)
    img = Image.new("RGB", (100, 100), (0, 255, 0))
    res = canopy_metrics(img)
    assert pytest.approx(res["canopy_ratio"], abs=1e-3) == 1.0
    assert pytest.approx(res["green_ratio"], abs=1e-3) == 1.0
    assert pytest.approx(res["yellow_share"], abs=1e-3) == 0.0


def test_all_background_images():
    """Non-plant backgrounds (black, white, blue) should yield 0.0 for all canopy metrics."""
    # Black background (soil / shadow / dark reservoir)
    black_img = Image.new("RGB", (100, 100), (0, 0, 0))
    res_black = canopy_metrics(black_img)
    assert res_black["canopy_ratio"] == 0.0
    assert res_black["green_ratio"] == 0.0
    assert res_black["yellow_share"] == 0.0

    # White background (grow-light reflection / PVC pipe)
    white_img = Image.new("RGB", (100, 100), (255, 255, 255))
    res_white = canopy_metrics(white_img)
    assert res_white["canopy_ratio"] == 0.0
    assert res_white["green_ratio"] == 0.0
    assert res_white["yellow_share"] == 0.0

    # Blue background (water or blue hardware)
    blue_img = Image.new("RGB", (100, 100), (0, 0, 255))
    res_blue = canopy_metrics(blue_img)
    assert res_blue["canopy_ratio"] == 0.0
    assert res_blue["green_ratio"] == 0.0
    assert res_blue["yellow_share"] == 0.0


def test_green_with_some_yellow():
    """Images with known proportion of green and yellow pixels."""
    # 300x100 image: 150 pixels green, 150 pixels yellow
    arr = np.zeros((100, 300, 3), dtype=np.uint8)
    arr[:, :150, :] = [0, 255, 0]    # Green
    arr[:, 150:, :] = [255, 255, 0]  # Yellow
    img = Image.fromarray(arr)

    res = canopy_metrics(img)
    assert pytest.approx(res["canopy_ratio"], abs=0.02) == 1.0
    assert pytest.approx(res["green_ratio"], abs=0.02) == 0.50
    assert pytest.approx(res["yellow_share"], abs=0.02) == 0.50

    # 400x100 image: 200 green, 100 yellow, 100 black background
    arr2 = np.zeros((100, 400, 3), dtype=np.uint8)
    arr2[:, :200, :] = [0, 255, 0]    # Green (50% of total)
    arr2[:, 200:300, :] = [255, 255, 0] # Yellow (25% of total)
    # Remaining 100 columns are [0, 0, 0] (black background, 25% of total)
    img2 = Image.fromarray(arr2)

    res2 = canopy_metrics(img2)
    # canopy = 75%
    assert pytest.approx(res2["canopy_ratio"], abs=0.02) == 0.75
    # green = 50%
    assert pytest.approx(res2["green_ratio"], abs=0.02) == 0.50
    # yellow share of canopy = 25% / 75% = 1/3
    assert pytest.approx(res2["yellow_share"], abs=0.02) == 1.0 / 3.0


def test_tiny_and_empty_images(tmp_path):
    """Tiny (1x1), zero-size (0x0), and 0-byte files should handle safely without throwing."""
    # 1x1 green image
    tiny_green = Image.new("RGB", (1, 1), (0, 255, 0))
    res_tg = canopy_metrics(tiny_green)
    assert pytest.approx(res_tg["canopy_ratio"], abs=1e-3) == 1.0

    # 1x1 black image
    tiny_black = Image.new("RGB", (1, 1), (0, 0, 0))
    res_tb = canopy_metrics(tiny_black)
    assert res_tb["canopy_ratio"] == 0.0

    # 0x0 empty PIL image
    zero_img = Image.new("RGB", (0, 0))
    res_z = canopy_metrics(zero_img)
    assert res_z == {"canopy_ratio": 0.0, "green_ratio": 0.0, "yellow_share": 0.0}

    # 0-byte file on disk
    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")
    res_ef = canopy_metrics(str(empty_file))
    assert res_ef == {"canopy_ratio": 0.0, "green_ratio": 0.0, "yellow_share": 0.0}


def test_timestamp_parsing():
    """Verify timestamp extraction and validation from filenames."""
    # Valid formats
    assert parse_timestamp_from_filename("20261028_123045.jpg") == "2026-10-28 12:30:45"
    assert parse_timestamp_from_filename("img_20261028_091500.png") == "2026-10-28 09:15:00"
    assert parse_timestamp_from_filename("2026-10-28_15-45-00.jpg") == "2026-10-28 15:45:00"
    assert parse_timestamp_from_filename("tower1_2026-10-28T08-30-00.webp") == "2026-10-28 08:30:00"

    # Invalid names must fail clearly with ValueError
    with pytest.raises(ValueError, match="does not match expected timestamp format"):
        parse_timestamp_from_filename("leaf_photo.jpg")

    with pytest.raises(ValueError, match="does not match expected timestamp format"):
        parse_timestamp_from_filename("tomato_early_blight_001.png")

    with pytest.raises(ValueError, match="Invalid date/time values"):
        parse_timestamp_from_filename("20261399_999999.jpg")


def test_process_folder_success_and_failure(tmp_path):
    """Verify processing an entire folder into chronological CSV records and failure on bad name."""
    # Create valid timestamped test images
    img1 = Image.new("RGB", (64, 64), (0, 255, 0))
    img2 = Image.new("RGB", (64, 64), (0, 0, 0))

    p1 = tmp_path / "20261028_100000.jpg"
    p2 = tmp_path / "20261028_090000.jpg"
    img1.save(p1)
    img2.save(p2)

    csv_out = tmp_path / "metrics.csv"
    records = process_folder(tmp_path, output_csv=csv_out)

    assert len(records) == 2
    # Verify sorted chronologically (09:00:00 before 10:00:00)
    assert records[0]["timestamp"] == "2026-10-28 09:00:00"
    assert records[0]["canopy_ratio"] == 0.0
    assert records[1]["timestamp"] == "2026-10-28 10:00:00"
    assert pytest.approx(records[1]["canopy_ratio"], abs=1e-2) == 1.0

    assert csv_out.exists()

    # Now add an invalid filename to folder — must fail clearly
    bad_img = tmp_path / "unlabeled_leaf.jpg"
    img1.save(bad_img)

    with pytest.raises(ValueError, match="does not match expected timestamp format"):
        process_folder(tmp_path)


def test_canopy_ratio_to_cm2():
    """Verify conversion of canopy pixel ratios to physical cm^2."""
    assert canopy_ratio_to_cm2(0.0) == 0.0
    assert pytest.approx(canopy_ratio_to_cm2(0.5, tower_footprint_cm2=8000.0), abs=1e-3) == 4000.0
    assert pytest.approx(canopy_ratio_to_cm2(1.0, tower_footprint_cm2=8000.0), abs=1e-3) == 8000.0
    assert canopy_ratio_to_cm2(-0.1) == 0.0

