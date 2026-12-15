"""Raw ISRUC preparation: EDF reading, channel order, label alignment."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from edf_utils import write_edf
from isruc import (
    DEFAULT_CHANNELS,
    UNKNOWN_CODE,
    match_channels,
    read_edf_header,
    read_edf_signals,
    read_hypnogram,
)

ROOT = Path(__file__).resolve().parents[1]
FS = 200
EPOCH = 30 * FS

# EDF labels in a different order from the output, plus extra channels at
# another rate, as in a full PSG montage.
EDF_LABELS = ["X1", "F3-A2", "C3-A2", "O1-A2", "F4-A1", "C4-A1", "O2-A1",
              "LOC-A2", "ROC-A1", "SaO2"]
EDF_RATES = [200, 200, 200, 200, 200, 200, 200, 200, 200, 10]


def channel_value(label: str) -> float:
    """A distinct constant per channel so the output order can be checked."""
    return float(EDF_LABELS.index(label) * 10 - 40)


def make_recording(folder: Path, subject: str, n_epochs: int, codes: list[int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    signals = [
        np.full(n_epochs * 30 * rate, channel_value(label), dtype=np.float64)
        for label, rate in zip(EDF_LABELS, EDF_RATES)
    ]
    write_edf(folder / f"{subject}.rec", signals, EDF_LABELS, EDF_RATES)
    # Blank lines appear in the raw files and must be ignored.
    text = "\n".join(str(code) for code in codes) + "\n\n\n"
    (folder / f"{subject}_1.txt").write_text(text, encoding="utf-8")
    (folder / f"{subject}_2.txt").write_text(text, encoding="utf-8")


def test_edf_roundtrip(tmp_path: Path) -> None:
    t = np.arange(3 * FS) / FS
    signals = [50 * np.sin(2 * np.pi * 2 * t), np.linspace(-100, 100, 3 * FS)]
    write_edf(tmp_path / "a.rec", signals, ["F3-A2", "C4-A1"], [FS, FS])
    header = read_edf_header(tmp_path / "a.rec")
    assert header.labels == ["F3-A2", "C4-A1"]
    assert header.n_records == 3
    assert header.sampling_rate(0) == FS
    decoded = read_edf_signals(header, [0, 1])
    for original, result in zip(signals, decoded):
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, original, atol=0.01)


def test_match_channels_aliases_and_errors() -> None:
    assert match_channels(["E1-M2", "c3 - a2"], ["LOC", "C3"]) == [0, 1]
    with pytest.raises(KeyError, match="Labels in file"):
        match_channels(["F3-A2"], ["C4"])


def test_read_hypnogram_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "1_1.txt"
    path.write_text("0\n1\n\n5\n2\n\n", encoding="utf-8")
    np.testing.assert_array_equal(read_hypnogram(path), [0, 1, 5, 2])
    path.write_text("0\nW\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integer stage code"):
        read_hypnogram(path)


def test_prepare_isruc_end_to_end(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    # Subject 1: hypnogram shorter than the signal (5 lines, 6 epochs).
    make_recording(raw / "1", "1", n_epochs=6, codes=[0, 1, 2, 3, 5])
    # Subject 2: hypnogram longer than the signal (5 lines, 4 epochs).
    make_recording(raw / "2", "2", n_epochs=4, codes=[2, 2, 3, 5, 0])
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prepare_isruc.py"),
         "--raw-dir", str(raw), "--out-dir", str(out)],
        check=True, capture_output=True, text=True,
    )

    x1 = np.load(out / "1" / "input.npy")
    y1 = np.load(out / "1" / "labels.npy")
    assert x1.shape == (5, EPOCH, 8) and x1.dtype == np.float32
    np.testing.assert_array_equal(y1, [0, 1, 2, 3, 5])
    assert np.load(out / "2" / "input.npy").shape == (4, EPOCH, 8)
    np.testing.assert_array_equal(np.load(out / "2" / "labels.npy"), [2, 2, 3, 5])

    meta = json.loads((out / "1" / "channels.json").read_text(encoding="utf-8"))
    assert meta["channels"] == list(DEFAULT_CHANNELS)
    expected = {"LOC": "LOC-A2", "ROC": "ROC-A1", "F3": "F3-A2", "C3": "C3-A2",
                "O1": "O1-A2", "F4": "F4-A1", "C4": "C4-A1", "O2": "O2-A1"}
    for column, name in enumerate(DEFAULT_CHANNELS):
        assert meta["edf_labels"][column] == expected[name]
        np.testing.assert_allclose(x1[:, :, column], channel_value(expected[name]), atol=0.01)
    assert (out / "prep_report.csv").exists()


def test_prepare_isruc_rejects_wrong_rate(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    make_recording(raw / "1", "1", n_epochs=2, codes=[0, 1])
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prepare_isruc.py"),
         "--raw-dir", str(raw), "--out-dir", str(tmp_path / "out"),
         "--target-fs", "100"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "not 100 Hz" in result.stdout + result.stderr


def test_build_labels_replaces_padded_wake(tmp_path: Path) -> None:
    data = tmp_path / "data" / "7"
    data.mkdir(parents=True)
    np.save(data / "input.npy", np.zeros((8, 10, 8), dtype=np.float32))
    np.save(data / "labels.npy", np.asarray([2, 2, 3, 5, 0, 0, 0, 0], dtype=np.int8))
    raw = tmp_path / "raw" / "7"
    raw.mkdir(parents=True)
    (raw / "7_1.txt").write_text("2\n2\n3\n5\n0\n\n", encoding="utf-8")

    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_labels.py"),
         "--data-dir", str(tmp_path / "data"), "--raw-dir", str(tmp_path / "raw")],
        check=True, capture_output=True, text=True,
    )
    labels = np.load(data / "labels.npy")
    np.testing.assert_array_equal(labels, [2, 2, 3, 5, 0] + [UNKNOWN_CODE] * 3)
    np.testing.assert_array_equal(
        np.load(data / "labels_thesis.npy"), [2, 2, 3, 5, 0, 0, 0, 0]
    )
    report = (tmp_path / "data" / "label_rebuild_report.csv").read_text(encoding="utf-8")
    assert "former_wake_now_unknown" in report and ",3\n" in report


def test_find_raw_subjects_follows_linked_folders(tmp_path: Path) -> None:
    """Google Drive shortcuts can appear as links; rglob would skip them."""
    import os

    from isruc import find_raw_subjects

    real = tmp_path / "elsewhere" / "5"
    make_recording(real, "5", n_epochs=2, codes=[0, 1])
    raw = tmp_path / "raw"
    raw.mkdir()
    try:
        os.symlink(real, raw / "5", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks is not permitted here.")
    found = find_raw_subjects(raw)
    assert list(found) == ["5"]
    assert found["5"][0].name == "5.rec" and found["5"][1].name == "5_1.txt"


def test_prepare_exclude_skips_subject_and_records_it(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    raw = tmp_path / "raw"
    for subject in ("1", "8"):
        make_recording(raw / subject, subject, n_epochs=2, codes=[0, 1])
    out = tmp_path / "out"
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_isruc.py"
    cmd = [sys.executable, str(script), "--raw-dir", str(raw), "--out-dir", str(out)]
    result = subprocess.run(cmd + ["--exclude", "8"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (out / "1" / "labels.npy").exists()
    assert not (out / "8").exists()
    assert json.loads((out / "excluded_subjects.json").read_text()) == {"excluded": ["8"]}

    # Excluding a subject that was already prepared must fail loudly.
    (out / "8").mkdir()
    again = subprocess.run(cmd + ["--exclude", "8"], capture_output=True, text=True)
    assert again.returncode != 0
    assert "delete those folders" in again.stderr
