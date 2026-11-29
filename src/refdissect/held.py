"""A tonal stem split into what holds still and what does not, and the held part's notes.

MUAMMA (Mavi, 2026, 150 BPM, C# minor): its `other` stem is a pad held all song
(C#3-G#3-C#4-G#4, swelling within each bar, wide) under short plucks. Basic Pitch
cut the pad into 740 notes, 0.14 s each at the median and none longer than
0.86 s; sustained.find looked for bars without it to stand the pad against, found
none (it plays in every bar) and said "no sustained layer"; the plan played the
pieces on a strings sample, and the listener heard "not a long sound, a short one".
Held lines in the stem: half its power (-30.4 dB held for 0.8 s or more, -30.3 dB
the rest; bars 1-4 -28.1 against -29.3).

- `split`: the stem through a soft mask from a median over HOLD_S of each bin's
  magnitude (the held part) and the rest (the short part); they add up to the stem.
- `levels`: the held part's level per 16th, re its loudest.
- `notes`: the held part's pitches per 16th (a harmonic series at a time, up to
  MAX_VOICES, each taken out before the next is looked for), merged while a
  pitch holds, in quarter-note beats from the audio's start as melodic.json's.
- `cover`: of the 16ths the held notes hold, pitch class by pitch class, the share
  another transcription holds too: one that cut a held sound into short notes
  leaves most of them empty.
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss

HOLD_S = 0.8  # a bin's magnitude that holds this long (its median over this window) is the held part's
SPLIT_FFT, SPLIT_HOP = 4096, 1024
N_FFT, HOP = 8192, 1024
MIDI_RANGE = (36, 97)
HARMONICS = range(1, 9)
WINDOW_CENTS = 30.0
MAX_VOICES = 4
VOICE_DB = 9.0  # a further pitch within this of the 16th's strongest
TONAL_DB = 4.0  # a pitch's harmonics stand this far over the points half-way below them
ACTIVE_DB = 30.0  # a 16th whose held level is within this of the held part's p95 sounds
FUND_DB = 15.0  # a pitch whose fundamental lies this far under its strongest harmonic is its octave's
MIN_STEPS = 3  # a held note lasts this many 16ths at least
GAP_STEPS = 1  # a pitch missing for this many 16ths and back is the same note
HELD_SHARE = 0.35  # the held part's share of the stem's power that makes it a layer
COVER_WARN = 0.5  # under this share of the held 16ths with a note sounding, the notes are too short


def split(x: np.ndarray, sr: int, hold_s: float = HOLD_S) -> tuple[np.ndarray, np.ndarray]:
    """(held, short), each the shape of x (mono or (n, ch)); held + short = x."""
    x = np.asarray(x, dtype=np.float64)
    mono = x.ndim == 1
    chans = x[:, None] if mono else x
    k = max(3, int(round(hold_s * sr / SPLIT_HOP)) | 1)
    held = np.zeros_like(chans)
    for c in range(chans.shape[1]):
        y = chans[:, c]
        if len(y) < SPLIT_FFT:
            continue
        _, _, z = ss.stft(y, sr, nperseg=SPLIT_FFT, noverlap=SPLIT_FFT - SPLIT_HOP)
        mag = np.abs(z)
        med = nd.median_filter(mag, size=(1, k), mode="nearest")
        mask = np.minimum(med / (mag + 1e-12), 1.0)
        _, h = ss.istft(z * mask, sr, nperseg=SPLIT_FFT, noverlap=SPLIT_FFT - SPLIT_HOP)
        held[:, c] = np.pad(h, (0, max(0, len(y) - len(h))))[:len(y)]
    held = held[:, 0] if mono else held
    return held, x - held


def share(held: np.ndarray, x: np.ndarray) -> float:
    """The held part's share of the stem's power."""
    return float(np.sum(np.square(held)) / (np.sum(np.square(x)) + 1e-20))


def _hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _steps(grid: dict, n_samples: int, sr: int) -> tuple[float, float, int, list[float]]:
    """(a 16th in s, bar 1 in s, 16ths per bar, the start of every 16th from bar 1 to the end)."""
    step = 60.0 / float(grid["bpm"]) / 4
    quarters = int(grid.get("beats_per_bar", 4)) * 4 / int(grid.get("beat_unit", 4))
    phase = float(grid.get("phase", 0.0))
    first = phase - np.floor(phase / step) * step  # the 16ths before bar 1 count too, from 0 s on
    starts = list(np.arange(first, n_samples / sr - step / 2, step))
    return step, phase, int(round(quarters * 4)), starts


def _spectra(mono: np.ndarray, sr: int, starts: list[float], step: float) -> tuple[np.ndarray, np.ndarray]:
    """(freqs, power per 16th: rows are 16ths)."""
    f, t, z = ss.stft(mono, sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
    p = np.abs(z) ** 2
    rows = np.zeros((len(starts), len(f)))
    idx = np.searchsorted(t, np.asarray(starts))
    end = np.searchsorted(t, np.asarray(starts) + step)
    for i, (a, b) in enumerate(zip(idx, end)):
        if b > a:
            rows[i] = p[:, a:b].mean(axis=1)
        elif a < p.shape[1]:
            rows[i] = p[:, min(a, p.shape[1] - 1)]
    return f, rows


def _at(spec: np.ndarray, f: np.ndarray, hz: float, cents: float = WINDOW_CENTS) -> float:
    lo, hi = np.searchsorted(f, hz * 2 ** (-cents / 1200)), np.searchsorted(f, hz * 2 ** (cents / 1200))
    j = int(np.argmin(np.abs(f - hz)))
    lo, hi = min(lo, j), max(hi, j + 1)
    return float(spec[lo:hi].max()) if hi > lo else 0.0


def levels(held_mono: np.ndarray, sr: int, grid: dict) -> tuple[list[float], np.ndarray]:
    """(16th starts in s, the held part's level per 16th in dB re its p95)."""
    step, _, _, starts = _steps(grid, len(held_mono), sr)
    edges = (np.asarray(starts) * sr).astype(int)
    lv = np.array([10 * np.log10(np.mean(np.square(held_mono[max(a, 0):max(a, 0) + int(step * sr)])) + 1e-20)
                   for a in edges])
    return starts, lv - np.percentile(lv, 95)


def _series(f: np.ndarray, f0: float) -> list[tuple[int, int, int]]:
    """(k, lo, hi): the bins within WINDOW_CENTS of each harmonic of f0 (one bin at least)."""
    out = []
    for k in HARMONICS:
        hz = f0 * k
        if hz >= f[-1] * 0.95:
            break
        j = int(np.argmin(np.abs(f - hz)))
        lo = min(int(np.searchsorted(f, hz * 2 ** (-WINDOW_CENTS / 1200))), j)
        hi = max(int(np.searchsorted(f, hz * 2 ** (WINDOW_CENTS / 1200))), j + 1)
        out.append((k, lo, hi))
    return out


def pitches(spec: np.ndarray, f: np.ndarray) -> list[tuple[int, float]]:
    """A 16th's held pitches, strongest first: [(MIDI, salience dB)]. Of the
    harmonic series whose harmonics stand TONAL_DB over the points half-way
    below them and whose fundamental lies within FUND_DB of their strongest
    harmonic (else it is the octave below of a pitch above), the most salient
    is taken, its harmonics taken out of the spectrum, and the next looked
    for, up to MAX_VOICES within VOICE_DB of the first. The loudest series
    over all is often none of them: MUAMMA's pad (C#3-G#3-C#4-G#4) read
    G#5 loudest, its "harmonics" the pad's other partials (-1 to -4 dB
    over the half-way points)."""
    s = spec.copy()
    out: list[tuple[int, float]] = []
    table = {m: (_series(f, _hz(m)), _series(f, _hz(m) * 0.5)) for m in range(*MIDI_RANGE)}
    for _ in range(MAX_VOICES):
        best, best_sal = None, -np.inf
        for m, (ser, half) in table.items():
            if len(ser) < 2 or any(m == p for p, _ in out):
                continue
            hs = [float(s[lo:hi].max()) for _, lo, hi in ser]
            top = max(hs)
            if top <= 0 or 10 * np.log10((hs[0] + 1e-30) / top) < -FUND_DB:
                continue
            # half a harmonic below harmonic k is harmonic 2k - 1 of f0 / 2
            mids = {k: float(s[lo:hi].max()) for k, lo, hi in half}
            tone = np.mean([10 * np.log10((h + 1e-30) / (mids.get(2 * k - 1, 0.0) + 1e-30))
                            for (k, _, _), h in zip(ser, hs) if k > 1 and (2 * k - 1) in mids])
            if tone < TONAL_DB:
                continue
            sal = 10 * np.log10(sum(h / k for (k, _, _), h in zip(ser, hs)) + 1e-30)
            if sal > best_sal:
                best, best_sal = m, sal
        if best is None or (out and best_sal < out[0][1] - VOICE_DB):
            break
        out.append((int(best), float(best_sal)))
        ser, half = table[best]
        mids = {k: float(s[lo:hi].max()) for k, lo, hi in half}
        amps = np.array([float(s[lo:hi].max()) for _, lo, hi in ser])
        # its series out as far as a smooth one reaches (the mean of each harmonic and its neighbours, Klapuri's
        # spectral smoothness): what stands over that at a harmonic is another pitch's (MUAMMA's C#4 on C#3's 2nd
        # harmonic, G#4 on its 3rd), left for the next pass; taken out whole, the pad's C#4 and G#3 were never read
        smooth = np.convolve(np.pad(amps, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        for (k, lo, hi), a, sm in zip(ser, amps, smooth):
            floor = mids.get(2 * k - 1, 0.0)
            keep = max(a - min(a, sm), floor)
            if a > 0:
                s[lo:hi] = np.maximum(s[lo:hi] * (keep / a), min(floor, keep))
    return out


def notes(held_mono: np.ndarray, sr: int, grid: dict) -> dict:
    """The held part's notes: {notes: [{pitch, start_time, duration (beats
    from the audio's start), velocity}], active: the 16ths' start times (s)
    where it sounds, steps: every 16th's start (s)}."""
    held_mono = np.asarray(held_mono, dtype=np.float64)
    step, _, _, starts = _steps(grid, len(held_mono), sr)
    if len(held_mono) < N_FFT or not starts:
        return {"notes": [], "active": [], "steps": []}
    _, lv = levels(held_mono, sr, grid)
    f, rows = _spectra(held_mono, sr, starts, step)
    bps = float(grid["bpm"]) / 60
    seq: list[dict[int, float]] = []
    for i, spec in enumerate(rows):
        seq.append(dict(pitches(spec, f)) if lv[i] >= -ACTIVE_DB else {})
    out: list[dict] = []
    open_: dict[int, dict] = {}
    for i, here in enumerate(seq + [{}] * (GAP_STEPS + 1)):
        for m in list(open_):
            n = open_[m]
            if m in here:
                n["last"], n["sal"] = i, max(n["sal"], here[m])
            elif i - n["last"] > GAP_STEPS:
                out.append(open_.pop(m))
        for m, sal in here.items():
            if m not in open_:
                open_[m] = {"pitch": m, "first": i, "last": i, "sal": sal}
    out += open_.values()
    top = max((n["sal"] for n in out), default=0.0)
    res = []
    for n in sorted(out, key=lambda n: (n["first"], n["pitch"])):
        if n["last"] - n["first"] + 1 < MIN_STEPS:
            continue
        vel = int(np.clip(127 + 2.5 * (n["sal"] - top), 30, 127))
        res.append({"pitch": n["pitch"], "start_time": round(starts[n["first"]] * bps, 4),
                    "duration": round((n["last"] - n["first"] + 1) * step * bps, 4), "velocity": vel})
    return {"notes": res, "active": [float(starts[i]) for i in range(len(starts)) if lv[i] >= -ACTIVE_DB],
            "steps": [float(s) for s in starts]}


def cover(notes_: list[dict], held_notes: list[dict], step_beats: float = 0.25) -> float | None:
    """Of the 16ths the held notes hold (pitch by pitch), the share where a
    note of `notes_` (beats from the audio's start) of the same pitch class
    sounds; None without held notes. MUAMMA's Basic Pitch notes held 0.27
    of its pad's; a transcription that holds the pad holds most."""
    want = [(n["pitch"] % 12, n["start_time"] + (i + 0.5) * step_beats) for n in held_notes
            for i in range(max(1, int(round(n["duration"] / step_beats))))]
    if not want:
        return None
    by_pc: dict[int, list[tuple[float, float]]] = {}
    for n in notes_:
        by_pc.setdefault(n["pitch"] % 12, []).append((n["start_time"], n["start_time"] + n["duration"]))
    hit = sum(any(a <= t < z for a, z in by_pc.get(pc, ())) for pc, t in want)
    return round(hit / len(want), 3)
