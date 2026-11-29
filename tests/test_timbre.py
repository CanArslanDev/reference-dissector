import json

import numpy as np
import pytest
import scipy.signal as ss
import soundfile as sf

from refdissect import timbre
from refdissect.cli import main

SR = 44100


def _piano_like(seconds=4.0, seed=0, width=0.0, bright=1.0):
    """Decaying harmonic hits at 100 BPM; `width` mixes decorrelated copies into L/R,
    `bright` scales the upper partials."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t)
    for k, f0 in enumerate([138.6, 207.7, 277.2, 329.6] * 4):
        start = k * 0.3
        tt = t - start
        on = tt >= 0
        env = np.where(on, np.exp(-np.maximum(tt, 0) * 4), 0)
        for h in range(1, 12):
            x += env * (1.0 if h == 1 else bright / h) * np.sin(2 * np.pi * f0 * h * np.maximum(tt, 0))
    other = np.roll(x, 331) + 0.05 * rng.standard_normal(len(x)) * np.abs(x).max()
    left, right = x + width * other, x - width * other
    y = np.stack([left, right], axis=1)
    return 0.3 * y / np.abs(y).max()


def test_solo_spans_are_runs_where_one_stem_plays_alone():
    """İÇERİYE: bars 57-60 hold the piano alone (other, no drums, no 808)."""
    bars = ([{"bar": b, "sounds": [], "stems": ["other", "vocals"]} for b in range(1, 5)]
            + [{"bar": b, "sounds": ["808", "sound_1"], "stems": ["other"]} for b in range(5, 9)]
            + [{"bar": 9, "sounds": [], "stems": ["other"]}]
            + [{"bar": 10, "sounds": ["sound_1"], "stems": ["other"]}]
            + [{"bar": b, "sounds": [], "stems": ["other"]} for b in range(57, 61)])
    assert timbre.solo_spans(bars, "other") == [(57, 60)]
    assert timbre.solo_spans(bars, "other", least=1) == [(9, 9), (57, 60)]
    assert timbre.solo_spans(bars, "vocals") == []


def test_bar_seconds_follow_the_grid():
    grid = {"bpm": 100.0, "phase": 0.2719, "beats_per_bar": 4}
    assert timbre.bar_seconds(grid, 1) == pytest.approx(0.2719)
    assert timbre.bar_seconds(grid, 57) == pytest.approx(0.2719 + 56 * 2.4)


def test_profile_reads_width_and_brightness():
    dry, wide = timbre.profile(_piano_like(), SR), timbre.profile(_piano_like(width=1.0), SR)
    assert dry["lr_r"] == pytest.approx(1.0, abs=1e-3)
    assert dry["side_mid_db"] == timbre.WIDTH_FLOOR_DB  # mono: the floor, not -240 dB
    assert wide["side_mid_db"] > -3 and wide["lr_r"] < 0.5
    dark, bright = timbre.profile(_piano_like(bright=0.2), SR), timbre.profile(_piano_like(bright=3.0), SR)
    assert bright["centroid_hz"] > dark["centroid_hz"]
    assert bright["thirds_db"]["2000"] > dark["thirds_db"]["2000"] + 6
    assert dry["dynamics_db"] > 3  # decaying hits: contrast between them


def test_compare_names_what_to_change():
    ref = timbre.profile(_piano_like(width=1.0, bright=0.3), SR)
    same = timbre.compare(ref, timbre.profile(_piano_like(width=1.0, bright=0.3, seed=1), SR))
    off = timbre.compare(ref, timbre.profile(_piano_like(width=0.0, bright=3.0), SR))
    assert same["distance"] < off["distance"]
    assert same["advice"] == []
    assert any("cut it" in a for a in off["advice"])  # too bright up top
    assert any("widen it" in a for a in off["advice"])  # mono against a wide reference
    assert off["width_gap_db"] < -1.5


def _work(tmp_path, mix):
    stems = tmp_path / "stems"
    stems.mkdir()
    song = tmp_path / "song.wav"
    sf.write(song, mix, SR)
    sf.write(stems / "other.wav", mix * 0.5, SR)
    (stems / "separation.json").write_text(json.dumps({"audio": str(song)}))
    work = tmp_path / "work"
    work.mkdir()
    bars = [{"bar": 1, "sounds": ["sound_1"], "stems": ["other"]},
            {"bar": 2, "sounds": [], "stems": ["other"]}, {"bar": 3, "sounds": [], "stems": ["other"]}]
    (work / "analysis.json").write_text(json.dumps({
        "source": {"stems": str(stems)}, "grid": {"bpm": 100.0, "phase": 0.0, "beats_per_bar": 4}, "bars": bars}))
    return work


def test_reference_reads_the_mix_where_the_stem_is_alone(tmp_path):
    work = _work(tmp_path, np.concatenate([_piano_like(2.4, width=1.0)] * 3))
    ref = timbre.reference(work, "other")
    assert ref["read_from"] == "mix" and ref["bars"] == [2, 3] and "warning" not in ref
    assert ref["seconds"] == [pytest.approx(2.4), pytest.approx(7.2)]


def test_reference_falls_back_to_the_stem_with_a_warning(tmp_path):
    work = _work(tmp_path, np.concatenate([_piano_like(2.4)] * 3))
    a = json.loads((work / "analysis.json").read_text())
    for b in a["bars"]:
        b["stems"] = ["other", "vocals"]
    (work / "analysis.json").write_text(json.dumps(a))
    ref = timbre.reference(work, "other")
    assert ref["read_from"] == "stem" and ref["bars"] == [1, 3]
    assert "bass stem" in ref["warning"]


def test_cli_ranks_the_renders(tmp_path, capsys):
    work = _work(tmp_path, np.concatenate([_piano_like(2.4, width=1.0, bright=0.3)] * 3))
    near, far = tmp_path / "near.wav", tmp_path / "far.wav"
    sf.write(near, _piano_like(4.8, width=1.0, bright=0.3, seed=2), SR)
    b, a = ss.butter(2, 300, btype="high", fs=SR)
    sf.write(far, ss.lfilter(b, a, _piano_like(4.8, bright=3.0), axis=0), SR)
    main(["timbre", str(work), "--stem", "other", "--candidates", str(far), str(near)])
    out = json.loads((work / "timbre_other.json").read_text())
    assert [c["file"] for c in out["candidates"]] == [str(near), str(far)]
    assert "read from the mix, bars 2-3" in capsys.readouterr().out


def test_bar_seconds_count_the_beat_unit():
    """A 6/8 bar is three quarter notes (Grid.bar), not six."""
    grid = {"bpm": 120.0, "phase": 0.0, "beats_per_bar": 6, "beat_unit": 8}
    assert timbre.bar_seconds(grid, 2) == pytest.approx(1.5)


def test_a_solo_run_from_bar_one_with_a_negative_phase_is_read(tmp_path):
    """fit_grid lets the phase go to -0.05 s; the first bar must not slice from the end."""
    work = _work(tmp_path, np.concatenate([_piano_like(2.4, width=1.0)] * 3))
    a = json.loads((work / "analysis.json").read_text())
    a["grid"]["phase"] = -0.03
    a["bars"][0]["sounds"] = []
    (work / "analysis.json").write_text(json.dumps(a))
    ref = timbre.reference(work, "other")
    assert ref["bars"] == [1, 3] and ref["seconds"][0] == 0.0
    assert ref["profile"]["seconds"] > 7


def test_bars_given_are_kept_when_the_mix_is_missing(tmp_path):
    work = _work(tmp_path, np.concatenate([_piano_like(2.4)] * 3))
    (tmp_path / "song.wav").unlink()
    ref = timbre.reference(work, "other", (1, 1))
    assert ref["read_from"] == "stem" and ref["bars"] == [1, 1]
    assert ref["warning"].startswith("no mix found")


def test_bad_bars_and_untracked_stems_are_clear_errors(tmp_path):
    work = _work(tmp_path, np.concatenate([_piano_like(2.4)] * 3))
    with pytest.raises(ValueError, match="comes after"):
        timbre.reference(work, "other", (3, 1))
    with pytest.raises(ValueError, match="after the end"):
        timbre.reference(work, "other", (500, 510))
    with pytest.raises(ValueError, match="give --bars"):
        timbre.reference(work, "guitar")


def test_profile_edge_cases_stay_finite():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(SR)
    one_sided = timbre.profile(np.c_[noise, np.zeros(SR)], SR)
    assert one_sided["lr_r"] == 0.0
    json.dumps(one_sided, allow_nan=False)
    mono = timbre.profile(noise, SR)  # L == R
    assert mono["side_mid_db"] == timbre.WIDTH_FLOOR_DB
    assert all(v == timbre.WIDTH_FLOOR_DB for v in mono["width_db"].values())
    low = timbre.profile(rng.standard_normal((8000, 2)), 8000)  # 8 kHz: the top band is cut at Nyquist
    assert set(low["width_db"]) == {"60-200", "200-600", "600-2000", "2000-6000"}
    assert low["thirds_db"]["5000"] is None and low["thirds_db"]["2000"] is not None
    with pytest.raises(ValueError, match="too short"):
        timbre.profile(noise[:441], SR)
    silent = timbre.profile(np.zeros((SR, 2)), SR)
    json.dumps(silent, allow_nan=False)
