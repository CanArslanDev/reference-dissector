"""held.py and the layer held through the song: MUAMMA's pad, cut into short notes by Basic Pitch."""

import json

import numpy as np
import soundfile as sf

from refdissect import held, sustained

SR = 44100
BPM = 150.0
BAR = 1.6  # s, 4/4 at 150 BPM
STEP = BAR / 16
GRID = {"bpm": BPM, "phase": 0.0, "beats_per_bar": 4, "beat_unit": 4}
PAD = (49, 56, 61)  # C#3 G#3 C#4 in scientific pitch (Live: C#2 G#2 C#3)
UPPER = {0: 68, 1: 69}  # G#4 in odd bars, A4 in even ones (bar % 2)
PLUCKS = (73, 75, 76, 78, 80, 83)


def _hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _tone(m, n, rng, amp=0.1):
    t = np.arange(n) / SR
    return sum(amp / h * np.sin(2 * np.pi * _hz(m) * h * t + rng.uniform(0, 6)) for h in range(1, 7))


def _song(bars=8, seed=0, plucks=True):
    """MUAMMA in small: a pad held all song (C#3 G#3 C#4, and G#4 / A4 by
    bar), swelling from half its level within each half bar, wider on the
    right; over it, plucks of 60 ms decay on random 16ths at random pitches
    of PLUCKS. Stereo; and the pad's notes in beats."""
    rng = np.random.default_rng(seed)
    n = int(bars * BAR * SR)
    t = np.arange(n) / SR
    swell = 0.5 + 0.5 * ((t % (BAR / 2)) / (BAR / 2))
    pad = sum(_tone(m, n, rng) for m in PAD)
    upper = np.zeros(n)
    for b in range(bars):
        a, z = int(b * BAR * SR), int((b + 1) * BAR * SR)
        upper[a:z] = _tone(UPPER[b % 2], z - a, rng)
    pad = (pad + upper) * swell
    x = np.zeros(n)
    if plucks:
        for k in range(bars * 16):
            if rng.random() < 0.5:
                continue
            a = int(k * STEP * SR)
            m = int(rng.choice(PLUCKS))
            seg = _tone(m, min(int(0.4 * SR), n - a), rng, 0.25)
            x[a:a + len(seg)] += seg * np.exp(-np.arange(len(seg)) / SR / 0.06)
    left, right = 0.4 * pad + x, 0.3 * pad + x
    return np.stack([left, right], axis=1) * 0.3


def _pieces(bars=8):
    """The pad as Basic Pitch heard MUAMMA's: short pieces (0.14 s) of its
    pitches on every beat, in beats from the audio's start."""
    out = []
    for b in range(bars):
        for beat in range(4):
            for m in (*PAD, UPPER[b % 2]):
                out.append({"pitch": m, "start_time": 4 * b + beat, "duration": 0.35, "velocity": 80})
    return out


def test_split_adds_up_and_puts_the_pad_in_the_held_part():
    x = _song()
    h, s = held.split(x, SR)
    assert h.shape == x.shape and np.allclose(h + s, x)
    only_pad = _song(plucks=False)
    hp, _ = held.split(only_pad, SR)
    assert held.share(hp, only_pad) > 0.8  # a pad holds still
    plucks = _song() - only_pad
    hk, _ = held.split(plucks, SR)
    assert held.share(hk, plucks) < 0.3  # plucks do not


def test_the_held_notes_are_the_pad_and_long():
    h, _ = held.split(_song(), SR)
    res = held.notes(h.mean(axis=1), SR, GRID)
    notes = res["notes"]
    sounding = {}
    for n in notes:
        sounding[n["pitch"]] = sounding.get(n["pitch"], 0.0) + n["duration"]
    total = 8 * 4  # beats
    for m in PAD:
        assert sounding.get(m, 0.0) > 0.6 * total, (m, sounding)
    # A4 (even bars) all through; G#4 is C#3's 3rd harmonic and G#3's 2nd, the same series in this synthetic pad,
    # so only what stands over their smooth series is its own: read in 7 of its 16 beats
    assert sounding.get(69, 0.0) >= 0.45 * total and sounding.get(68, 0.0) > 0.15 * total
    # the plucks are not held: none of their pitches sounds for long
    assert all(sounding.get(m, 0.0) < 0.15 * total for m in PLUCKS), sounding
    assert min(n["start_time"] for n in notes) >= 0
    assert np.median([n["duration"] for n in notes]) >= 1.0  # beats: a held sound, not pieces


def test_a_pitch_is_read_at_its_fundamental_not_an_octave_off():
    rng = np.random.default_rng(1)
    x = _tone(57, SR, rng)
    f, rows = held._spectra(x, SR, [0.25], 0.5)
    got = held.pitches(rows[0], f)
    assert got and got[0][0] == 57


def test_cover_counts_the_held_16ths_a_note_of_their_pitch_class_holds():
    want = [{"pitch": 61, "start_time": 0.0, "duration": 4.0}]
    assert held.cover([{"pitch": 49, "start_time": 0.0, "duration": 4.0}], want) == 1.0  # the octave below too
    assert held.cover([{"pitch": 61, "start_time": 0.0, "duration": 1.0}], want) == 0.25
    assert held.cover([{"pitch": 62, "start_time": 0.0, "duration": 4.0}], want) == 0.0
    assert held.cover([], []) is None


def test_through_finds_a_pad_held_all_song_that_the_notes_cut_short():
    x = _song()
    found = sustained.through(x, SR, GRID, 8, _pieces(), under_mix_db=8.0)
    assert found["mode"] == "through" and found["bars"] == [[1, 8]]
    assert found["cover"] < held.COVER_WARN
    assert found["home"] in PAD and found["short"].shape == x.shape
    assert sustained.doubled(_pieces(), found, GRID) == []  # the stem's notes come from its short part


def test_through_finds_none_where_the_notes_hold_it_or_the_stem_is_bleed():
    x = _song()
    whole = [{"pitch": m, "start_time": 4 * b, "duration": 4.0, "velocity": 80}
             for b in range(8) for m in (*PAD, UPPER[b % 2])]
    held_ok = sustained.through(x, SR, GRID, 8, whole, under_mix_db=8.0)
    assert "mode" not in held_ok and "holds" in held_ok["why_none"] and held_ok["cover"] >= held.COVER_WARN
    bleed = sustained.through(x, SR, GRID, 8, _pieces(), under_mix_db=28.0)
    assert "mode" not in bleed and "bleed" in bleed["why_none"]


def test_through_finds_none_where_the_held_notes_do_not_last_the_song():
    """A few held moments (the pad in 2 of 8 bars) and no notes heard: not a
    layer held through the song (a synthetic beat without a tonal part read
    8 held notes at F#6)."""
    x = _song()
    x[int(2 * BAR * SR):] = 0.0
    found = sustained.through(x, SR, GRID, 8, [], under_mix_db=8.0)
    assert "mode" not in found and "not held through" in found["why_none"] and found["span"] < sustained.THROUGH_SPAN
    assert sustained.through(_song(), SR, GRID, 8, [], under_mix_db=8.0)["span"] > 0.9


def test_the_hint_says_it_is_held_through_the_song():
    hint = sustained.hint({"mode": "through", "home": 61, "side_mid_db": -2.0, "cover": 0.33})
    assert hint == "held through the song, home MIDI 61; side over mid -2 dB; the stem's transcription held 33% of it"


def test_layer_writes_the_short_part_where_it_finds_one(tmp_path):
    x = _song()
    path = tmp_path / "other.wav"
    sf.write(path, x, SR, subtype="FLOAT")
    analysis = {"grid": GRID, "bars": [{"bar": b} for b in range(1, 9)], "source": {"duration_s": 8 * BAR}}
    found = sustained.layer(path, analysis, notes=_pieces(), under_mix_db=8.0, short_out=tmp_path / "held" / "o.wav")
    assert found["mode"] == "through" and found["short"] == str(tmp_path / "held" / "o.wav")
    short, sr = sf.read(found["short"])
    assert sr == SR and short.shape == x.shape
    json.dumps(found)  # all JSON
    plain = sustained.layer(path, analysis)  # without notes: the bar contrast only, as before
    assert plain["notes"] == [] and "mode" not in plain


def _pieces_transcribed(calls):
    """The Basic Pitch worker faked: `other` heard as the pad's pieces (0.14 s on
    every beat) from the whole stem, and as one pluck from its short part
    (held/other.wav); one note for any other stem."""
    from pathlib import Path

    from test_melodic import posteriorgram

    def fake(audio, out_dir, presets, files=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        calls.append([str(p) for p in audio])
        result = {"stems": {}, "model": "basic-pitch 0.4.0", "backend": "FAKE", "python": "3.11",
                  "settings": {"presets": presets, "files": files or {}}}
        beat = 60 / BPM
        for path in audio:
            name = Path(path).stem
            if name == "other" and Path(path).parent.name == "held":
                spans = [(0.4, 0.1, 80)]
            elif name == "other":
                spans = [(b * beat, 0.14, m) for b in range(32) for m in PAD]
            else:
                spans = [(1.0, 0.5, 68)]
            notes = [{"start_s": a, "end_s": a + d, "start_frame": 0, "end_frame": 1, "midi": m, "amplitude": 0.5,
                      "onset": 0.9, "bend": [0]} for a, d, m in sorted(spans)]
            (out_dir / f"{name}.json").write_text(json.dumps({"stem": name,
                                                              "notes": {"melodic": notes, "chord": notes}}))
            np.savez_compressed(out_dir / f"{name}.npz", note=posteriorgram([(0.0, 12.8, (49, 56, 61))], 12.8))
            result["stems"][name] = {"notes": str(out_dir / f"{name}.json"),
                                     "posteriorgram": str(out_dir / f"{name}.npz")}
        return result
    return fake


def test_the_melodic_step_takes_a_pad_held_all_song_apart_from_the_notes(monkeypatch, tmp_path):
    """MUAMMA: the pad is a track of its own with long notes, the stem's notes
    are transcribed again from what the pad leaves, and the plan says so."""
    from refdissect import basicpitch, pipeline
    stems = tmp_path / "stems"
    stems.mkdir()
    x = _song()
    sf.write(stems / "other.wav", x, SR, subtype="FLOAT")
    for name in ("drums", "bass", "vocals"):
        sf.write(stems / f"{name}.wav", np.zeros_like(x), SR)
    analysis = {"source": {"stems": str(stems), "duration_s": 8 * BAR}, "grid": GRID,
                "bars": [{"bar": b} for b in range(1, 9)], "tuning": {"per_stem": {}, "consensus": 0.0},
                "templates": {}, "events": {}, "notes_808": [], "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    calls = []
    monkeypatch.setattr(basicpitch, "transcribe", _pieces_transcribed(calls))
    logs = []
    out = pipeline.melodic(tmp_path, log=logs.append)
    assert len(calls) == 2 and calls[1] == [str(tmp_path / "held" / "other.wav")]
    found = out["sustained"]["other"]
    assert found["mode"] == "through" and found["bars"] == [[1, 8]] and found["cover"] < held.COVER_WARN
    other = out["stems"]["other"]
    assert other["from"] == "short" and other["notes_whole_stem"] == 96 and len(other["notes"]) == 1
    assert any("other   sustained layer in bars 1-8" in line and "held through the song" in line for line in logs)
    assert any("transcribed again without its held part: 96 -> 1 notes" in line for line in logs)
    plan = pipeline.plan(tmp_path, log=logs.append, lang="tr")
    tracks = plan["tracks"]["melodic"]
    assert len(tracks["other"]["notes"]) == 1 and "to_sustained" not in tracks["other"]
    pad = tracks["other_sustained"]
    assert pad["hint"].startswith("held through the song") and np.median([n["duration"] for n in pad["notes"]]) >= 1


def test_a_stem_whose_notes_hold_its_held_part_is_left_as_it_was(monkeypatch, tmp_path):
    """A piano whose transcribed notes last as long as it sounds: no layer
    held through, one transcription, no warning."""
    from refdissect import basicpitch, pipeline
    stems = tmp_path / "stems"
    stems.mkdir()
    x = _song()
    sf.write(stems / "other.wav", x, SR, subtype="FLOAT")
    analysis = {"source": {"stems": str(stems), "duration_s": 8 * BAR}, "grid": GRID,
                "bars": [{"bar": b} for b in range(1, 9)], "tuning": {"per_stem": {}, "consensus": 0.0},
                "templates": {}, "events": {}, "notes_808": [], "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    calls = []
    fake = _pieces_transcribed(calls)

    def whole(audio, out_dir, presets, files=None):
        res = fake(audio, out_dir, presets, files)
        path = res["stems"]["other"]["notes"]
        notes = [{"start_s": b * BAR, "end_s": (b + 1) * BAR, "start_frame": 0, "end_frame": 1, "midi": m,
                  "amplitude": 0.5, "onset": 0.9, "bend": [0]} for b in range(8) for m in (*PAD, UPPER[b % 2])]
        with open(path, "w") as fh:
            json.dump({"stem": "other", "notes": {"melodic": notes, "chord": notes}}, fh)
        return res
    monkeypatch.setattr(basicpitch, "transcribe", whole)
    logs = []
    out = pipeline.melodic(tmp_path, log=logs.append)
    assert len(calls) == 1 and "mode" not in out["sustained"]["other"]
    assert "holds" in out["sustained"]["other"]["why_none"] and not any("warning" in line for line in logs)


def test_a_stem_of_bleed_is_not_a_layer_and_not_warned_of(monkeypatch, tmp_path):
    from refdissect import basicpitch, pipeline
    stems = tmp_path / "stems"
    stems.mkdir()
    x = _song()
    sf.write(stems / "other.wav", x * 0.02, SR, subtype="FLOAT")  # 34 dB under the vocals
    sf.write(stems / "vocals.wav", x, SR, subtype="FLOAT")
    analysis = {"source": {"stems": str(stems), "duration_s": 8 * BAR}, "grid": GRID,
                "bars": [{"bar": b} for b in range(1, 9)], "tuning": {"per_stem": {}, "consensus": 0.0},
                "templates": {}, "events": {}, "notes_808": [], "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    calls = []
    monkeypatch.setattr(basicpitch, "transcribe", _pieces_transcribed(calls))
    logs = []
    out = pipeline.melodic(tmp_path, log=logs.append)
    assert len(calls) == 1 and "bleed" in out["sustained"]["other"]["why_none"]
    # its notes hold little of its held part (bleed holds no notes of its own): no warning for it (the dev suite's
    # empty stems, 34-36 dB under the mix, warned on 8 of 10 beats)
    assert out["sustained"]["other"]["cover"] < held.COVER_WARN
    assert not any("warning" in line for line in logs)


def test_short_notes_are_warned_of_where_no_layer_is_taken(monkeypatch, tmp_path):
    """A held part with too few notes to be a layer (THROUGH_MIN_NOTES), that
    the stem's notes still hold little of: the step says so."""
    from refdissect import basicpitch, pipeline
    stems = tmp_path / "stems"
    stems.mkdir()
    x = _song()
    sf.write(stems / "other.wav", x, SR, subtype="FLOAT")
    analysis = {"source": {"stems": str(stems), "duration_s": 8 * BAR}, "grid": GRID,
                "bars": [{"bar": b} for b in range(1, 9)], "tuning": {"per_stem": {}, "consensus": 0.0},
                "templates": {}, "events": {}, "notes_808": [], "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    calls = []
    monkeypatch.setattr(basicpitch, "transcribe", _pieces_transcribed(calls))
    monkeypatch.setattr(sustained, "THROUGH_MIN_NOTES", 1000)
    logs = []
    out = pipeline.melodic(tmp_path, log=logs.append)
    assert "notes (under 1000)" in out["sustained"]["other"]["why_none"]
    assert any("other   warning: its notes hold" in line for line in logs)
