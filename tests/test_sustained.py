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
    assert out["bars"] == [[3, 6]] and (work / "midi" / "other_sustained.mid").is_file()
    assert set(out["sound"]["harmonics_db"]) and out["sound"]["vibrato"]["harmonic"] in range(5, 13)
    assert "sustained layer in bars 3-6" in capsys.readouterr().out
