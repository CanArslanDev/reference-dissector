import json
import re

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
    assert "not the other stem alone" in ref["warning"]


def _split_width(x, low_side, high_side):
    """x with its side set to `low_side` x mid below 1 kHz and `high_side` x mid above
    (the side made from a delayed mid, so L and R decorrelate)."""
    mid = x.mean(axis=1)
    other = np.roll(mid, 331)
    lo = ss.sosfiltfilt(ss.butter(4, 1000, "low", fs=SR, output="sos"), other)
    side = low_side * lo + high_side * (other - lo)
    return np.c_[mid + side, mid - side]


def test_width_is_ranked_per_band():
    """İÇERİYE's piano alone: side/mid +1.8 dB (r -0.21) below 1 kHz, +8.1 dB (r -0.74)
    above. A render as wide overall but wide below 1 kHz and narrow above scored as
    close as the right one on 8dda52d (one overall side/mid in the distance)."""
    base = _piano_like(4.0, bright=1.5)
    ref = timbre.profile(_split_width(base, 0.6, 2.5), SR)
    assert ref["width_split"]["above"]["side_mid_db"] > ref["width_split"]["below"]["side_mid_db"] + 3
    assert ref["width_split"]["above"]["lr_r"] < ref["width_split"]["below"]["lr_r"]
    assert set(ref["lr_r_bands"]) == set(ref["width_db"])
    right = timbre.profile(_split_width(base, 0.6, 2.5), SR)
    # the side scaled down above 1 kHz and up below until the overall side/mid is the reference's
    gain = 10 ** ((ref["side_mid_db"] - timbre.profile(_split_width(base, 1.0, 0.1), SR)["side_mid_db"]) / 20)
    wrong_x = _split_width(base, gain, 0.1)
    wrong = timbre.profile(wrong_x, SR)
    assert abs(wrong["side_mid_db"] - ref["side_mid_db"]) < 0.5
    near, far = timbre.compare(ref, right), timbre.compare(ref, wrong)
    assert far["distance"] > near["distance"] + 3
    assert far["width_split_gap_db"]["above"] < -6
    assert any("above 1000 Hz" in a and "widen" in a for a in far["advice"])


def test_bars_given_where_other_things_play_are_not_read_from_the_mix(tmp_path):
    """8dda52d read --bars from the mix even where the drums played: on İÇERİYE
    --bars 1-56 read side/mid -12.3 dB (the centred vocal and 808) and put the dry
    Grand first."""
    work = _work(tmp_path, np.concatenate([_piano_like(2.4, width=1.0)] * 3))
    ref = timbre.reference(work, "other", (1, 3))  # bar 1 holds sound_1
    assert ref["read_from"] == "stem" and "not the other stem alone" in ref["warning"]
    assert ref["profile"]["reliable_hz"] == list(timbre.STEM_RELIABLE_HZ)
    assert timbre.reference(work, "other", (2, 3))["read_from"] == "mix"


def test_a_stem_read_ranks_only_its_reliable_bands():
    """A stem over the whole song: İÇERİYE's `other` read +4..+12 dB at 2-6.3 kHz
    and +7..+9 dB at 63-80 Hz over the piano alone; an EQ fitted to it is the stem-EQ
    trap. With reliable_hz those bands neither count nor are advised on."""
    ref = timbre.profile(_piano_like(bright=3.0, width=1.0), SR)
    ref["reliable_hz"] = list(timbre.STEM_RELIABLE_HZ)
    c = timbre.compare(ref, timbre.profile(_piano_like(bright=0.3, width=1.0, seed=1), SR))
    assert c["tone_hz"] == [250, 1600]
    named = [int(hz) for a in c["advice"] for m in re.findall(r" at (\d+)(?:-(\d+))? Hz", a) for hz in m if hz]
    assert all(250 <= hz <= 1600 for hz in named)
    full = timbre.compare({k: v for k, v in ref.items() if k != "reliable_hz"},
                          timbre.profile(_piano_like(bright=0.3, width=1.0, seed=1), SR))
    assert full["tone_rms_db"] > c["tone_rms_db"]


def test_solo_bars_without_a_mix_are_read_from_every_stem_added_up(tmp_path):
    """Demucs moved İÇERİYE's piano low end to `bass` and centre to `vocals`: where
    the layer plays alone, all stems added up are the mix again."""
    work = _work(tmp_path, np.concatenate([_piano_like(2.4, width=1.0)] * 3))
    (tmp_path / "song.wav").unlink()
    x = np.concatenate([_piano_like(2.4, width=1.0)] * 3)
    sf.write(tmp_path / "stems" / "bass.wav", x * 0.5, SR)  # other.wav holds the other half
    ref = timbre.reference(work, "other")
    assert ref["read_from"] == "stems summed" and ref["bars"] == [2, 3]
    assert "bass + other" in ref["warning"]
    assert ref["profile"]["level_db"] == pytest.approx(timbre.profile(x[int(2.4 * SR):], SR)["level_db"], abs=0.2)


def test_a_mono_stem_is_added_to_both_channels(tmp_path):
    """A mono stem added to the left channel alone reads as width that is not there."""
    work = _work(tmp_path, np.concatenate([_piano_like(2.4)] * 3))  # L == R
    (tmp_path / "song.wav").unlink()
    mono = np.concatenate([_piano_like(2.4)] * 3)[:, 0] * 0.5
    sf.write(tmp_path / "stems" / "bass.wav", mono, SR)
    ref = timbre.reference(work, "other")
    assert ref["read_from"] == "stems summed"
    assert ref["profile"]["side_mid_db"] == timbre.WIDTH_FLOOR_DB and ref["profile"]["lr_r"] == pytest.approx(1.0)


def test_note_names_follow_live():
    """Live names MIDI 60 C3; librosa's scientific names called it C4, and a name
    read without its convention put İÇERİYE's notes an octave off."""
    from refdissect.describe import live_note, note_name
    assert live_note(60) == "C3" and live_note(68) == "G#3" and live_note(0) == "C-2"
    assert note_name(261.63).startswith("C3 +0 cents (MIDI 60)")
    assert note_name(32.70 * 2 ** (26 / 1200)).startswith("C0 +26 cents (MIDI 24)")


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
    assert set(low["width_db"]) == {"60-250", "250-1000", "1000-4000"}
    assert low["thirds_db"]["5000"] is None and low["thirds_db"]["2000"] is not None
    with pytest.raises(ValueError, match="too short"):
        timbre.profile(noise[:441], SR)
    silent = timbre.profile(np.zeros((SR, 2)), SR)
    json.dumps(silent, allow_nan=False)


def _held_and_plucked(seconds=4.0, held=True):
    """A held chord (C3 E3 G3, steady) or the same pitches plucked on 8ths (60 ms decay)."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros(len(t))
    for k, m in enumerate((48, 52, 55)):
        tone = sum(0.1 / h * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * h * t + k) for h in range(1, 6))
        if held:
            x += tone
        else:
            x += tone * np.exp(-((t + k * 0.1) % 0.3) / 0.06)
    return np.stack([x, x], axis=1) * 0.3


def test_profile_reads_how_much_holds_still_and_compare_ranks_by_it():
    pad, plucks = timbre.profile(_held_and_plucked(), SR), timbre.profile(_held_and_plucked(held=False), SR)
    assert pad["held_share"] > 0.8 and plucks["held_share"] < 0.5
    c = timbre.compare(pad, plucks)
    assert c["held_gap"] < -0.3 and any("a sustaining sound" in a for a in c["advice"])
    assert c["distance"] >= timbre.HOLD_WEIGHT * abs(c["held_gap"])
    assert timbre.compare(pad, timbre.profile(_held_and_plucked(), SR))["held_gap"] == 0.0
    short = timbre.profile(_held_and_plucked(1.0), SR)  # too short to say
    assert short["held_share"] is None and timbre.compare(pad, short)["held_gap"] is None


def test_reference_reads_the_held_or_the_short_part(tmp_path):
    mix = _held_and_plucked(7.2) + _held_and_plucked(7.2, held=False)
    work = _work(tmp_path, mix)
    whole = timbre.reference(work, "other")
    pad = timbre.reference(work, "other", part="held")
    rest = timbre.reference(work, "other", part="short")
    assert pad["part"] == "held" and rest["part"] == "short"
    assert pad["profile"]["held_share"] > whole["profile"]["held_share"] > rest["profile"]["held_share"]
    with pytest.raises(ValueError):
        timbre.reference(work, "other", part="pad")


def test_render_plays_the_parts_notes_as_long_as_they_are(tmp_path):
    work = _work(tmp_path, np.concatenate([_piano_like(2.4)] * 3))
    (work / "melodic.json").write_text(json.dumps({
        "stems": {"other": {"notes": [{"pitch": 72, "start_time": 4.0, "duration": 0.25, "velocity": 100}]}},
        "sustained": {"other": {"notes": [{"pitch": 60, "start_time": 4.0, "duration": 4.0, "velocity": 100}]}}}))
    assert len(timbre.stem_notes(work, "other")) == 2
    assert [n["pitch"] for n in timbre.stem_notes(work, "other", "held")] == [60]
    t = np.arange(int(3 * SR)) / SR
    sample = tmp_path / "a4.wav"
    sf.write(sample, 0.3 * np.sin(2 * np.pi * 440 * t), SR)
    (tmp_path / "noise.txt").write_text("not a sound")
    made = timbre.render(work, "other", [sample, tmp_path / "noise.txt"], tmp_path / "out", (2, 3), part="held")
    assert made == [tmp_path / "out" / "a4.wav"]
    y, sr = sf.read(made[0])
    assert sr == SR and len(y) >= int(4.8 * SR)
    loud = np.abs(y) > 0.05
    on = np.flatnonzero(loud)
    assert on[0] / SR < 0.05 and on[-1] / SR > 2.3  # bar 2 from its start, the whole bar (4 beats at 100 BPM)
    f = np.fft.rfftfreq(SR, 1 / SR)
    spec = np.abs(np.fft.rfft(y[:SR]))
    assert abs(f[np.argmax(spec)] - 261.6) < 3  # C4 (MIDI 60), from the sample's A4


def test_cli_renders_the_held_part(tmp_path, capsys):
    work = _work(tmp_path, _held_and_plucked(7.2))
    (work / "melodic.json").write_text(json.dumps({"stems": {"other": {"notes": []}}, "sustained": {"other": {
        "notes": [{"pitch": 60, "start_time": 4.0, "duration": 8.0, "velocity": 100}]}}}))
    t = np.arange(int(5 * SR)) / SR
    sample = tmp_path / "pad.wav"
    sf.write(sample, 0.3 * np.sin(2 * np.pi * 440 * t), SR)
    main(["timbre", str(work), "--stem", "other", "--part", "held", "--render", str(sample)])
    out = json.loads((work / "timbre_other_held.json").read_text())
    assert out["part"] == "held" and out["candidates"][0]["file"].endswith("timbre_other_held/pad.wav")
    printed = capsys.readouterr().out
    assert "(held part)" in printed and "its held layer's" in printed and "holds" in printed
