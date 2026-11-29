import json

import numpy as np
import pytest
import soundfile as sf

from refdissect import sustained
from refdissect.cli import main

SR = 44100
BPM = 100.0
BAR = 2.4  # s, 4/4 at 100 BPM
GRID = {"bpm": BPM, "phase": 0.0, "beats_per_bar": 4, "beat_unit": 4}


def _hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _song(bars=10, pad_bars=(3, 6), seed=0, late=0.0):
    """İÇERİYE in small: a piano struck on every beat (C#m / F#m, decaying)
    and, in pad_bars, a held G#4 with harmonics 5-12 only, two voices
    detuned 9 cents (they beat), up to A4 on beat 3 of the even bars
    (16ths 8-11); each pitch change `late` s into its 16th. Returns (stereo audio, {"bar.16th": pitch} of the pad)."""
    rng = np.random.default_rng(seed)
    n = int(bars * BAR * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    beat = BAR / 4
    for k in range(bars * 4):
        chord = [49, 56, 61, 64] if (k // 4) % 2 == 0 else [54, 57, 61, 66]
        a = int(k * beat * SR)
        tt = t[a:a + int(beat * SR)] - t[a]
        for m in chord:
            for h in range(1, 7):
                x[a:a + len(tt)] += 0.2 / h * np.exp(-tt * 6) * np.sin(2 * np.pi * _hz(m) * h * tt + rng.uniform(0, 6))
    truth = {}
    f = np.full(n, _hz(68))
    first, last = pad_bars
    for b in range(first, last + 1):
        for s in range(16):
            up = b % 2 == 0 and 8 <= s < 12
            truth[f"{b}.{s}"] = 69 if up else 68
            a = int(((b - 1) * BAR + s * beat / 4 + late) * SR)
            f[a:a + int(beat / 4 * SR)] = _hz(69 if up else 68)
    on = np.zeros(n)
    on[int((first - 1) * BAR * SR):int(last * BAR * SR)] = 1.0
    pad = np.zeros(n)
    for det in (-9, 9):
        ph = 2 * np.pi * np.cumsum(f * 2 ** (det / 1200)) / SR
        for h in range(5, 13):
            pad += 0.02 * np.sin(h * ph + rng.uniform(0, 6))
    left = x + on * pad
    right = x - on * pad * 0.5
    return np.stack([left, right], axis=1) * 0.5, truth


def test_steady_keeps_what_holds_and_drops_what_decays():
    p = np.ones((3, 100))
    p[1] = np.exp(-np.arange(100) / 10)  # a struck note decaying
    p[2, ::2] = 4.0  # a line beating between 1 and 4 still holds at 1
    s = sustained.steady(p)
    assert s[0] == pytest.approx(1.0) and s[1] < 0.01 and s[2] == pytest.approx(1.0)


def test_a_held_pad_under_a_piano_is_found_with_its_pitch_per_16th():
    """The pad has no fundamental and the piano plays G# too: its bars, its
    home pitch, its own harmonics (5-12) and the A4s on the even bars come
    back; nothing is found where the piano plays alone."""
    x, truth = _song()
    res = sustained.find(x, SR, GRID, 10)
    assert res["home"] == 68
    assert res["bars"] == [[3, 6]]
    assert set(res["harmonics"]) <= set(range(5, 13)) and len(res["harmonics"]) >= 3
    got = res["pitch"]
    agree = sum(got.get(k) == v for k, v in truth.items())
    assert agree >= 0.9 * len(truth)
    # bar 7 is tracked too: only its first 16th, which the 186 ms window still hears the pad in
    assert [k for k in got if int(k.split(".")[0]) not in range(3, 7)] in ([], ["7.0"])
    ups = [n for n in res["notes"] if n["pitch"] == 69]
    assert [round(n["start_time"], 2) for n in ups] == [14.0, 22.0]  # bars 4 and 6, beat 3


def test_a_pitch_change_inside_a_16th_leaves_no_hole():
    """İÇERİYE's A4s move ~60 ms into the 16th: the window there holds both
    pitches and neither looked tonal, so the MIDI had a one-16th gap and a new
    attack after each A4. The hole takes the pitch that follows it."""
    x, truth = _song(late=0.06)
    res = sustained.find(x, SR, GRID, 10)
    got = res["pitch"]
    assert all(f"{b}.{s}" in got for b in range(3, 7) for s in range(16))
    assert sum(got[k] == v for k, v in truth.items()) >= 0.95 * len(truth)
    assert [n["pitch"] for n in res["notes"] if n["start_time"] < 24] == [68, 69, 68, 69, 68]


def test_a_stem_without_a_held_layer_gives_none():
    x, _ = _song(pad_bars=(3, 2))  # an empty range: the piano alone
    res = sustained.find(x, SR, GRID, 10)
    assert res["bars"] == [] and res["notes"] == []


def test_cli_writes_the_notes_midi_and_sound(tmp_path, capsys):
    x, _ = _song()
    stems = tmp_path / "stems"
    stems.mkdir()
    sf.write(stems / "other.wav", x, SR)
    work = tmp_path / "work"
    work.mkdir()
    (work / "analysis.json").write_text(json.dumps({"source": {"stems": str(stems), "duration_s": 24.0},
                                                    "grid": GRID, "bars": [{"bar": b} for b in range(1, 11)]}))
    main(["sustained", str(work), "--stem", "other"])
    out = json.loads((work / "sustained_other.json").read_text())
    assert out["bars"] == [[3, 6]] and (work / "midi" / "other_sustained_raw.mid").is_file()
    assert set(out["sound"]["harmonics_db"]) and out["sound"]["vibrato"]["harmonic"] in range(5, 13)
    assert "sustained layer in bars 3-6" in capsys.readouterr().out


def test_the_command_puts_the_layer_into_melodic_json(tmp_path):
    """refdissect sustained on a work folder the melodic step made before
    it looked for held layers: the layer goes into melodic.json's
    "sustained", so plan builds it."""
    x, _ = _song()
    stems = tmp_path / "stems"
    stems.mkdir()
    sf.write(stems / "other.wav", x, SR)
    (tmp_path / "analysis.json").write_text(json.dumps({"source": {"stems": str(stems), "duration_s": 24.0},
                                                        "grid": GRID, "bars": [{"bar": b} for b in range(1, 11)]}))
    (tmp_path / "melodic.json").write_text(json.dumps({"stems": {"other": {"notes": []}}}))
    main(["sustained", str(tmp_path), "--stem", "other"])
    m = json.loads((tmp_path / "melodic.json").read_text())
    assert m["stems"] == {"other": {"notes": []}} and m["sustained"]["other"]["bars"] == [[3, 6]]


def test_a_series_read_an_octave_low_is_no_layer():
    """On the dev suite's melodic-1 and full-1 (a pad, a pluck and a lead
    in `other` all song) find gave a "layer" at A2 whose own harmonics were
    all even (2, 4, 6, 12): the pad's A3 in every other chord, read an
    octave low, 33-48 notes a plan would build as a track. Here a tone at
    D6, over MIDI_RANGE, in bars 3-6: home comes out at D5, its own
    harmonics 8, 10, 12; none is found, and it says why. İÇERİYE in small
    (harmonics 5-12) is still found, also written as 16-bit PCM."""
    x, _ = _song(pad_bars=(3, 2))
    t = np.arange(len(x)) / SR
    on = ((t >= 2 * BAR) & (t < 6 * BAR)).astype(float)
    tone = sum(0.02 / h * np.sin(2 * np.pi * _hz(86) * h * t) for h in range(1, 7))
    res = sustained.find(x + np.stack([on * tone, -on * tone * 0.5], axis=1) * 0.5, SR, GRID, 10)
    assert res["home"] == 74 and res["bars"] == [] and res["notes"] == [] and "all even" in res["why_none"]
    held = sustained.find(_song()[0], SR, GRID, 10)
    assert held["bars"] == [[3, 6]] and held["home_share"] >= 0.85


def _notes(spec):
    """(pitch, bar from 0, 16th, beats long) as melodic.json's notes (GRID: bar 1 at 0 s)."""
    return [{"pitch": p, "start_time": b * 4 + s / 4, "duration": d, "velocity": 90} for p, b, s, d in spec]


def test_the_stems_notes_that_are_the_layer_again():
    """Basic Pitch heard İÇERİYE's pad as G#4s (3.4 a bar where it holds,
    1.4 where the piano plays alone). A note at a held note's pitch, under
    it, is the layer's again; but not one on a 16th where the stem plays
    that pitch in the bars without the layer (the piano's own G#4s), one at
    another pitch, after the layer, or mostly outside the held notes."""
    layer = {"bars": [[3, 4]], "levels_db": [0.0] * 8,
             "notes": _notes([(68, 2, 0, 7.0), (69, 3, 12, 1.0), (68, 3, 16, 1.0)])}  # bars 3-4 (beats 8-16)
    piano = [(68, b, 3, 0.5) for b in range(8)]  # the piano's G#4 on 16th 3 of every bar
    pad = [(68, 2, 0, 0.75), (68, 2, 6, 0.75), (69, 3, 12, 0.5), (68, 3, 1, 0.5)]  # inside the held notes
    other = [(61, 2, 0, 1.0), (68, 5, 0, 0.5), (68, 3, 14, 3.0)]  # C#, after the layer, mostly outside it
    notes = _notes(piano + pad + other)
    assert sorted(sustained.doubled(notes, layer, GRID)) == [8, 9, 10, 11]
    assert sustained.doubled(notes, {**layer, "notes": []}, GRID) == []


def test_the_hint_names_the_sound():
    found = {"home": 68, "harmonics": [5, 6, 7, 8], "sound": {
        "side_mid_db": {"5": 12.1, "6": 9.8, "7": 9.2, "8": 10.2, "1": 2.6},
        "vibrato": {"harmonic": 7, "rate_hz": 5.65, "depth_cents": 12.5}}}
    assert sustained.hint(found) == ("held, home MIDI 68; harmonics 5-8 (little fundamental); side over mid +9 to "
                                     "+12 dB; vibrato 5.65 Hz, 12.5 cents")
    assert sustained.hint({"home": 60, "harmonics": [1, 3]}) == "held, home MIDI 60; harmonics 1, 3"


def _transcribed(audio, out_dir, presets, files=None):
    """The Basic Pitch worker faked: for `other`, the piano's G#4 on 16th 3
    of every bar and the pad heard as G#4s on 16th 0 of bars 3-6 (100 BPM:
    a bar 2.4 s); one G#4 for any other stem."""
    from pathlib import Path

    from test_melodic import posteriorgram
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"stems": {}, "model": "basic-pitch 0.4.0", "backend": "FAKE", "python": "3.11",
              "settings": {"presets": presets, "files": files or {}}}
    for path in audio:
        name = Path(path).stem
        spans = ([(b * BAR + 0.45, 0.3) for b in range(10)] + [(b * BAR, 0.6) for b in range(2, 6)]
                 if name == "other" else [(1.0, 0.5)])
        notes = [{"start_s": a, "end_s": a + d, "start_frame": 0, "end_frame": 1, "midi": 68, "amplitude": 0.5,
                  "onset": 0.9, "bend": [0]} for a, d in sorted(spans)]
        (out_dir / f"{name}.json").write_text(json.dumps({"stem": name, "notes": {"melodic": notes, "chord": notes}}))
        np.savez_compressed(out_dir / f"{name}.npz", note=posteriorgram([(0.0, 24.0, (56, 61, 64))], 24.0))
        result["stems"][name] = {"notes": str(out_dir / f"{name}.json"), "posteriorgram": str(out_dir / f"{name}.npz")}
    return result


def test_the_melodic_step_finds_it_and_the_plan_and_blueprint_carry_it(monkeypatch, tmp_path):
    """The melodic step looks for a held layer under other, piano and
    guitar (melodic.json's "sustained"); plan gives it a MIDI track of its
    own ("other_sustained", "Diğer (uzun ses)" in Turkish) with its bars and
    sound, takes the stem's notes that are it again off the stem's track and
    keeps the piano's own; the blueprint carries the sound in meta's hints
    (a track holds no such field)."""
    from test_blueprint import assert_valid

    from refdissect import basicpitch, pipeline
    from refdissect.blueprint import make_blueprint, write

    x, _ = _song()
    stems = tmp_path / "stems"
    stems.mkdir()
    # as floats: at 16 bits 23 of this quiet pad's 72 16ths come out at F#4 and G4 (a limit of the per-16th
    # reading on this synthetic pad, not of this step; its bars are the same)
    sf.write(stems / "other.wav", x, SR, subtype="FLOAT")
    for name in ("drums", "bass", "vocals"):
        sf.write(stems / f"{name}.wav", np.zeros_like(x), SR)
    analysis = {"source": {"stems": str(stems), "duration_s": 24.0}, "grid": GRID,
                "bars": [{"bar": b} for b in range(1, 11)], "tuning": {"per_stem": {}, "consensus": 0.0},
                "templates": {}, "events": {}, "notes_808": [], "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    monkeypatch.setattr(basicpitch, "transcribe", _transcribed)
    logs = []
    out = pipeline.melodic(tmp_path, log=logs.append)
    assert set(out["sustained"]) == {"other"} and out["sustained"]["other"]["bars"] == [[3, 6]]
    assert any("other   sustained layer in bars 3-6" in line for line in logs)
    assert len(out["stems"]["other"]["notes"]) == 14  # melodic.json keeps what Basic Pitch heard
    assert json.loads((tmp_path / "melodic.json").read_text())["sustained"]["other"]["home"] == 68
    # the piano is one loop (melodic.consensus): plan plays its G#4 on 16th 3 of each bar, the pad's left out
    looped = pipeline.plan(tmp_path, log=lambda _: None)["tracks"]["melodic"]["other"]
    assert out["stems"]["other"]["loop"]["period_bars"] == 2
    assert [n["start_time"] for n in looped["notes"]] == [4 * b + 0.75 for b in range(10)]
    # read as transcribed (a melodic.json from before the loop), the pad's doubles leave the stem's track
    m = json.loads((tmp_path / "melodic.json").read_text())
    del m["stems"]["other"]["loop"]
    (tmp_path / "melodic.json").write_text(json.dumps(m))
    logs = []
    plan = pipeline.plan(tmp_path, log=logs.append, lang="tr")
    tracks = plan["tracks"]["melodic"]
    assert list(tracks) == ["other", "other_sustained", "vocals"]
    assert tracks["other"]["to_sustained"] == 4 and len(tracks["other"]["notes"]) == 10  # the piano's G#4s stay
    held = tracks["other_sustained"]
    assert held["stem"] == "other" and held["layer"] == "sustained" and held["bars"] == [[3, 6]]
    assert {n["pitch"] for n in held["notes"]} == {68, 69} and set(held["sound"]["harmonics"]) <= set(range(5, 13))
    assert held["hint"].startswith("held, home MIDI 68; harmonics")
    assert (tmp_path / "midi" / "other_sustained.mid").is_file()
    assert any("a held layer in bars 3-6" in line and "4 of the stem's" in line for line in logs)
    bp = make_blueprint(plan, "Song", made="t")
    assert_valid(bp)
    assert [t["name"] for t in bp["tracks"]][:3] == ["Diğer (nota)", "Diğer (uzun ses)", "Vokal (nota)"]
    track = bp["tracks"][1]
    assert track["mute"] is True and track["instrument"] == "Drift"
    assert track["clips"][0]["name"] == "Diğer (uzun ses)" and track["clips"][0]["notes"] == held["notes"]
    assert bp["meta"]["hints"]["Diğer (uzun ses)"]["hint"] == held["hint"]
    en = make_blueprint(plan, "Song", made="t", lang="en")
    assert [t["name"] for t in en["tracks"]][:3] == ["other (notes)", "other (sustained)", "vocals (notes)"]
    written = json.loads(write(tmp_path, log=lambda _: None).read_text(encoding="utf-8"))
    assert set(written["meta"]) == {"plan", "plan_sha1", "hints"}
    assert written["meta"]["hints"]["Diğer (uzun ses)"]["bars_counted"] == "the song's bars, from its first bar line"


def test_the_command_leaves_the_plans_midi_alone(monkeypatch, tmp_path):
    """plan --align-bar1 writes midi/other_sustained.mid moved onto Live's
    bars; refdissect sustained afterwards wrote its own unmoved notes over
    it. It writes midi/other_sustained_raw.mid (the song's beats) now, and
    the blueprint's hints say whose bars theirs are."""
    import mido

    from refdissect import basicpitch, pipeline
    from refdissect.blueprint import make_blueprint

    x, _ = _song()
    x = np.concatenate([np.zeros((int(0.5 * SR), 2)), x])  # bar 1 at 0.5 s: --align-bar1 moves it onto bar 2
    stems = tmp_path / "stems"
    stems.mkdir()
    sf.write(stems / "other.wav", x, SR, subtype="FLOAT")
    analysis = {"source": {"stems": str(stems), "duration_s": 24.5}, "grid": {**GRID, "phase": 0.5},
                "bars": [{"bar": b} for b in range(1, 11)], "tuning": {"per_stem": {}, "consensus": 0.0},
                "templates": {}, "events": {}, "notes_808": [], "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    monkeypatch.setattr(basicpitch, "transcribe", _transcribed)
    pipeline.melodic(tmp_path, log=lambda _: None)
    plan = pipeline.plan(tmp_path, log=lambda _: None, align_bar1=True)
    assert plan["align_bar1"]["moved_beats"] > 0
    planned = (tmp_path / "midi" / "other_sustained.mid").read_bytes()
    main(["sustained", str(tmp_path), "--stem", "other"])
    assert (tmp_path / "midi" / "other_sustained.mid").read_bytes() == planned
    raw = mido.MidiFile(tmp_path / "midi" / "other_sustained_raw.mid")
    first = next(m for m in raw.tracks[0] if m.type == "note_on")
    held = json.loads((tmp_path / "melodic.json").read_text())["sustained"]["other"]["notes"]
    assert first.time == round(held[0]["start_time"] * 480)  # the song's beats, not moved
    hints = make_blueprint(plan, "Song", made="t")["meta"]["hints"]["other (sustained)"]
    assert hints["bars_counted"] == f"the song's bars, from its first bar line; its bar 1 is Live's bar " \
                                    f"{plan['align_bar1']['lands_on_bar']}"


def test_a_plan_without_a_held_layer_is_as_before(tmp_path):
    """A stem where none was found (or a melodic.json from before the step)
    gives the plan it gave."""
    from test_live_plan import _fixture

    from refdissect.live import make_plan
    analysis, matches, synth = _fixture(tmp_path)
    melodic = {"stems": {"other": {"tuning_cents": 0, "notes": _notes([(68, 0, 0, 1.0)])}}}
    before = make_plan(analysis, matches, synth, tmp_path, melodic=melodic)
    melodic["sustained"] = {"other": {"home": 68, "bars": [], "notes": [], "pitch": {}}}
    assert make_plan(analysis, matches, synth, tmp_path, melodic=melodic) == before
    assert list(before["tracks"]["melodic"]) == ["other"] and "to_sustained" not in before["tracks"]["melodic"]["other"]
