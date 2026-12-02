"""audition.py: a stem's notes as a plain tone beside the stem, for the listener to confirm."""

import json

import numpy as np
import soundfile as sf

from refdissect import audition
from refdissect.grid import Grid

SR = 22050
GRID = Grid(150.0, 0.0)


def _peak_hz(x):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / SR)[spec.argmax()]


def test_the_stem_is_left_and_the_notes_a_tone_on_the_right(tmp_path):
    """Bars 2-3 of a stem that plays A4 under a 60 Hz hum: the left channel
    is the stem without the hum, the right the notes of those bars, at
    their places in them."""
    t = np.arange(int(4 * GRID.bar * SR)) / SR
    sf.write(tmp_path / "other.wav", 0.2 * np.sin(2 * np.pi * 440 * t) + 0.4 * np.sin(2 * np.pi * 60 * t), SR)
    notes = [{"pitch": 60, "t": 0.0, "end": 1.0},                      # bar 1: not heard
             {"pitch": 64, "t": GRID.bar, "end": GRID.bar + 0.8},      # bar 2, its first half
             {"pitch": 67, "t": 2 * GRID.bar + 0.8, "end": 3 * GRID.bar + 0.5}]  # bar 3's second half, cut at its end
    made = audition.write(tmp_path / "other.wav", notes, GRID, (2, 3), tmp_path / "out", "check")
    x, sr = sf.read(made["overlay"])
    assert sr == SR and x.shape == (int(2 * GRID.bar * SR), 2) and made["notes"] == 2
    half = int(0.8 * SR)
    left = np.abs(np.fft.rfft(x[:SR, 0]))  # a bin per Hz
    assert abs(_peak_hz(x[:, 0]) - 440) < 2 and left[60] < 0.05 * left[440]
    assert abs(_peak_hz(x[:half, 1]) - 329.63) < 3 and np.abs(x[half + 500:2 * half - 500, 1]).max() < 1e-6
    assert abs(_peak_hz(x[-half:, 1]) - 392.0) < 3
    then, _ = sf.read(made["then"])
    assert then.ndim == 1 and len(then) > 2 * len(x)


def test_the_notes_of_a_work_folder_by_layer(tmp_path):
    melodic = {"grid": {"bpm": 150.0, "phase": 0.0}, "source": {"stems": str(tmp_path)},
               "stems": {"other": {"notes": [{"pitch": 80, "start_time": 0.0, "duration": 1.0}],
                                   "line": {"notes": [{"pitch": 68, "start_time": 4.0, "duration": 4.0}]}}},
               "sustained": {"other": {"notes": [{"pitch": 49, "start_time": 0.0, "duration": 8.0}]}}}
    assert audition.layer_notes(melodic, "other", ("line",)) == [{"pitch": 68, "t": 1.6, "end": 3.2}]
    assert [n["pitch"] for n in audition.layer_notes(melodic, "other")] == [68, 49, 80]
    (tmp_path / "melodic.json").write_text(json.dumps(melodic))
    sf.write(tmp_path / "other.wav", np.zeros(int(2 * GRID.bar * SR)), SR)
    logs = []
    made = audition.run(tmp_path, "other", (2, 2), ("line",), log=logs.append)
    assert made["notes"] == 1 and made["overlay"].endswith("audition/other_line_bars2-2_overlay.wav")
    assert "the stem left, the notes right" in logs[0]


def test_bars_at_the_edges_of_the_audio(tmp_path):
    """A first bar line 40 ms before the audio's start: the stem and the
    notes stay aligned (the tone came 40 ms late). Bars that run past the
    end are padded with silence; bars past it altogether, and a layer there
    is none of, are refused in words."""
    import pytest
    grid = Grid(150.0, -0.04)
    n = int(2 * grid.bar * SR)
    x = np.zeros(n)
    click = int((grid.phase + 4 * grid.step) * SR)  # a click on bar 1's 5th 16th
    x[click:click + 40] = 0.5
    sf.write(tmp_path / "other.wav", x, SR)
    notes = [{"pitch": 81, "t": grid.phase + 4 * grid.step, "end": grid.phase + 8 * grid.step}]
    made = audition.write(tmp_path / "other.wav", notes, grid, (1, 3), tmp_path / "out", "edge")
    y, _ = sf.read(made["overlay"])
    assert len(y) == int(round(3 * grid.bar * SR))
    stem_at, tone_at = (int(np.argmax(np.abs(y[:, c]) > 0.05 * np.abs(y[:, c]).max())) for c in (0, 1))
    assert abs(stem_at - tone_at) < 0.01 * SR  # the tone fades in over 12 ms
    with pytest.raises(ValueError, match="after the end"):
        audition.write(tmp_path / "other.wav", notes, grid, (5, 6), tmp_path / "out", "past")
    with pytest.raises(ValueError, match="first-last"):
        audition.write(tmp_path / "other.wav", notes, grid, (3, 2), tmp_path / "out", "back")
    with pytest.raises(ValueError, match="no layer pads"):
        audition.layer_notes({"grid": {"bpm": 150.0}}, "other", ("line", "pads"))
    with pytest.raises(ValueError, match="no layer given"):
        audition.layer_notes({"grid": {"bpm": 150.0}}, "other", ())
    with pytest.raises(ValueError, match="no melodic.json"):
        audition.run(tmp_path / "nowhere", "other", (1, 1))
