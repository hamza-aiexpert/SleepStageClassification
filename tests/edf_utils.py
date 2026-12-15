"""Minimal EDF writer used to build fake ISRUC recordings in tests."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _pad(text: str, width: int) -> bytes:
    raw = text.encode("ascii")[:width]
    return raw + b" " * (width - len(raw))


def write_edf(
    path: Path,
    signals: Sequence[np.ndarray],
    labels: Sequence[str],
    rates: Sequence[int],
    physical_range: float = 200.0,
    record_seconds: int = 1,
) -> None:
    """Write signals (physical units) as a 16-bit EDF file."""
    n = len(signals)
    spr = [int(rate * record_seconds) for rate in rates]
    n_records = min(signal.size // s for signal, s in zip(signals, spr))
    digital_min, digital_max = -32768, 32767

    header = b"".join([
        _pad("0", 8), _pad("X X X X", 80), _pad("Startdate X X X X", 80),
        _pad("01.01.01", 8), _pad("00.00.00", 8), _pad(str(256 * (n + 1)), 8),
        _pad("", 44), _pad(str(n_records), 8), _pad(str(record_seconds), 8),
        _pad(str(n), 4),
    ])
    fields = [
        [_pad(label, 16) for label in labels],
        [_pad("", 80)] * n,
        [_pad("uV", 8)] * n,
        [_pad(f"{-physical_range:g}", 8)] * n,
        [_pad(f"{physical_range:g}", 8)] * n,
        [_pad(str(digital_min), 8)] * n,
        [_pad(str(digital_max), 8)] * n,
        [_pad("", 80)] * n,
        [_pad(str(s), 8) for s in spr],
        [_pad("", 32)] * n,
    ]
    header += b"".join(b"".join(column) for column in fields)

    gain = (digital_max - digital_min) / (2 * physical_range)
    digital = [
        np.clip(
            np.round((signal[: n_records * s] + physical_range) * gain + digital_min),
            digital_min,
            digital_max,
        ).astype("<i2").reshape(n_records, s)
        for signal, s in zip(signals, spr)
    ]
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(np.concatenate(digital, axis=1).tobytes())
