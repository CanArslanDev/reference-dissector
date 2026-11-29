"""A melodic layer's sound, read where it plays alone, and how far a candidate is from it.

İÇERİYE (Khontkar, 2026, 100 BPM, C# minor): four picks for its piano missed by ear,
one after the other ("hiç alakası yok", "gitgide uzaklaşıyoruz"): an e-piano, an
upright, two piano loops. Every check behind them was mono: harmonic ratios and
CLAP. The piano was wide: in its outro, where it plays alone, the mix reads side/mid
+2.0 dB and L/R r = -0.23, side over mid above 600 Hz. A Grand Piano widened to
match was the first pick the listener called close; CLAP ranked it below the dry
upright (0.47 against 0.63).

The other trap was the stem. Demucs moves a piano's low end to the bass stem and
its centre to the vocals, so an EQ read from `other` alone added +6 dB at 2.5 kHz;
against the outro the piano was then 5 to 12 dB too bright from 1 to 4 kHz, heard
as "not as dark". So the layer is read from the mix wherever analyze() found it
alone: no drum sound, no 808, and none of the other stems it follows per bar
(other, piano, vocals; a bass stem counts through its 808 notes). From the stem
only when it never is.

- `solo_spans`: runs of bars where one stem plays alone.
- `profile`: 1/3-octave balance (re 200-800 Hz), centroid, roll-off, width per band,
  and the contrast between hits (p90 - p10 of the 20 ms level).
- `compare`: a candidate against the reference profile, a distance to rank by and
  what to change, in words.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.signal as ss

THIRDS = (63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000,
          5000, 6300)
NORM_HZ = (200, 800)  # the spectrum is read relative to its mean here: levels and gains drop out
TONE_HZ = (80, 5000)  # the bands that count in the distance
WIDTH_BANDS = ((60, 200), (200, 600), (600, 2000), (2000, 6000))
WIDTH_FLOOR_DB = -40.0  # side/mid of a mono render: below this it is mono, and -240 dB says no more
TRACKED_STEMS = ("other", "piano", "vocals")  # the stems analyze() reads per bar (pipeline.analyze)
MIN_SECONDS = 0.1
TONE_STEP_DB = 4.0  # a band this far off is named in the advice
WIDTH_STEP_DB = 1.5
DYNAMICS_STEP_DB = 2.0
MIN_SOLO_BARS = 2


def solo_spans(bars: list[dict], stem: str, least: int = MIN_SOLO_BARS) -> list[tuple[int, int]]:
    """(first, last) bar of each run of at least `least` bars where `stem` is the
    only stem playing and no drum sound or 808 is (analysis.json's "bars")."""
    out, start, prev = [], None, None
    for b in sorted(bars, key=lambda b: b["bar"]):
        alone = list(b.get("stems") or []) == [stem] and not b.get("sounds")
        if alone and start is not None and b["bar"] == prev + 1:
            prev = b["bar"]
            continue
        if start is not None and prev - start + 1 >= least:
            out.append((start, prev))
        start, prev = (b["bar"], b["bar"]) if alone else (None, None)
    if start is not None and prev - start + 1 >= least:
        out.append((start, prev))
    return out


def bar_seconds(grid: dict, bar: int) -> float:
    """Where bar `bar` (from 1) starts on analyze()'s grid (its meter's beat unit
    counted, as Grid.bar does: a 6/8 bar is three quarter notes)."""
    from .grid import Grid
    g = Grid(float(grid["bpm"]), float(grid["phase"]), int(grid.get("beats_per_bar", 4)), int(grid.get("beat_unit", 4)))
    return g.phase + (bar - 1) * g.bar


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12))


def thirds_db(mono: np.ndarray, sr: int) -> dict[str, float | None]:
    """Power per 1/3 octave (dB), relative to the mean of the bands in NORM_HZ;
    None for a band with no FFT bin (a short excerpt's lowest, or above Nyquist)."""
    p = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    f = np.fft.rfftfreq(len(mono), 1 / sr)
    lv = {}
    for c in THIRDS:
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        lv[c] = float(10 * np.log10(p[m].sum() + 1e-20)) if m.any() and c < sr / 2 else None
    norm = [v for c, v in lv.items() if NORM_HZ[0] <= c <= NORM_HZ[1] and v is not None]
    ref = float(np.mean(norm)) if norm else 0.0
    return {str(c): None if v is None else round(v - ref, 1) for c, v in lv.items()}


def _lr(left: np.ndarray, right: np.ndarray) -> float:
    """L/R correlation about zero (as space.band_correlation); 0 when a side is silent."""
    d = float(np.sqrt((left ** 2).sum() * (right ** 2).sum()))
    return float((left * right).sum() / d) if d else (1.0 if not left.any() and not right.any() else 0.0)


def _width(side: np.ndarray, mid: np.ndarray) -> float:
    return round(max(_db(side) - _db(mid), WIDTH_FLOOR_DB), 1)


def profile(x: np.ndarray, sr: int) -> dict:
    """The sound of a stereo (n, 2) or mono excerpt."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.shape[1] == 1:
        x = np.concatenate([x, x], axis=1)
    if len(x) < MIN_SECONDS * sr:
        raise ValueError(f"an excerpt of {len(x) / sr * 1000:.0f} ms is too short for a profile "
                         f"(at least {MIN_SECONDS * 1000:.0f} ms)")
    mid, side = x[:, :2].mean(axis=1), (x[:, 0] - x[:, 1]) / 2
    p = np.abs(np.fft.rfft(mid * np.hanning(len(mid)))) ** 2
    f = np.fft.rfftfreq(len(mid), 1 / sr)
    centroid = float((f * p).sum() / (p.sum() + 1e-20))
    rolloff = float(f[np.searchsorted(np.cumsum(p), 0.85 * p.sum())])
    width = {}
    for lo, hi in WIDTH_BANDS:
        if lo >= sr / 2 * 0.99:
            continue
        sos = ss.butter(4, (lo, min(hi, sr / 2 * 0.99)), btype="band", fs=sr, output="sos")
        width[f"{lo}-{hi}"] = _width(ss.sosfilt(sos, side), ss.sosfilt(sos, mid))
    hop = int(0.02 * sr)
    frames = mid[:len(mid) // hop * hop].reshape(-1, hop)
    env = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    loud = env[env > env.max() - 60]  # silence before or after does not count as contrast
    return {"thirds_db": thirds_db(mid, sr), "centroid_hz": round(centroid), "rolloff85_hz": round(rolloff),
            "side_mid_db": _width(side, mid), "lr_r": round(_lr(x[:, 0], x[:, 1]), 2), "width_db": width,
            "dynamics_db": round(float(np.percentile(loud, 90) - np.percentile(loud, 10)), 1),
            "level_db": round(_db(mid), 1), "seconds": round(len(mid) / sr, 2)}


def _runs(diffs: list[tuple[int, float]], step: float) -> list[tuple[int, int, float]]:
    """Neighbouring bands off by `step` dB or more in the same direction: (lo, hi, mean)."""
    out, cur = [], []
    for c, d in diffs + [(0, 0.0)]:
        if abs(d) >= step and (not cur or np.sign(d) == np.sign(cur[-1][1])):
            cur.append((c, d))
            continue
        if cur:
            out.append((cur[0][0], cur[-1][0], round(float(np.mean([v for _, v in cur])), 1)))
        cur = [(c, d)] if abs(d) >= step else []
    return out


def compare(ref: dict, cand: dict) -> dict:
    """How a candidate's profile differs from the reference's: per band (cand - ref,
    dB), a distance (tone RMS over TONE_HZ + half the width gap + 0.3 x the
    contrast gap) and the changes that would close it."""
    diff = {c: round(cand["thirds_db"][c] - v, 1) for c, v in ref["thirds_db"].items()
            if v is not None and cand["thirds_db"].get(c) is not None}
    tone = [(int(c), d) for c, d in diff.items() if TONE_HZ[0] <= int(c) <= TONE_HZ[1]]
    tone_rms = float(np.sqrt(np.mean([d ** 2 for _, d in tone]))) if tone else float("nan")
    width = cand["side_mid_db"] - ref["side_mid_db"]
    dyn = cand["dynamics_db"] - ref["dynamics_db"]
    advice = []
    for lo, hi, d in _runs(tone, TONE_STEP_DB):
        where = f"{lo} Hz" if lo == hi else f"{lo}-{hi} Hz"
        advice.append(f"{d:+.1f} dB at {where}: {'cut' if d > 0 else 'boost'} it")
    if abs(width) >= WIDTH_STEP_DB:
        advice.append(f"side/mid {width:+.1f} dB: {'narrow' if width > 0 else 'widen'} it (Utility Width)")
    if abs(dyn) >= DYNAMICS_STEP_DB:
        advice.append(f"contrast between hits {dyn:+.1f} dB: " + (
            "less (narrow the velocities, longer release)" if dyn > 0 else
            "more (wider velocities, shorter release)"))
    return {"diff_db": diff, "tone_rms_db": round(tone_rms, 2), "width_gap_db": round(width, 1),
            "dynamics_gap_db": round(dyn, 1),
            "centroid_ratio": round(cand["centroid_hz"] / max(ref["centroid_hz"], 1), 2),
            "distance": round(tone_rms + 0.5 * abs(width) + 0.3 * abs(dyn), 2), "advice": advice}


def reference(work: str | Path, stem: str, bars: tuple[int, int] | None = None) -> dict:
    """The stem's profile from analyze()'s work folder: from the mix over its
    longest solo run (or `bars`), else from the stem (over `bars`, or every bar it
    plays in) with a warning saying why."""
    import soundfile as sf
    work = Path(work)
    a = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    stems = Path(a["source"]["stems"])
    sep = stems / "separation.json"
    mix = Path(json.loads(sep.read_text(encoding="utf-8"))["audio"]) if sep.exists() else None
    if bars and bars[1] < bars[0]:
        raise ValueError(f"bars {bars[0]}-{bars[1]}: the first comes after the last")
    if not bars and stem not in TRACKED_STEMS:
        raise ValueError(f"analyze() follows {', '.join(TRACKED_STEMS)} per bar, not {stem}: give --bars")
    spans = [bars] if bars else solo_spans(a.get("bars", []), stem)
    warning = None
    if spans and mix is not None and mix.exists():
        b0, b1 = max(spans, key=lambda s: s[1] - s[0])
        src, read_from = mix, "mix"
    else:
        why = f"the {stem} stem never plays alone" if not spans else f"no mix found ({sep})"
        if bars:
            b0, b1 = bars
        else:
            played = [b["bar"] for b in a.get("bars", []) if stem in (b.get("stems") or [])]
            if not played:
                raise ValueError(f"the {stem} stem plays in no bar")
            b0, b1 = min(played), max(played)
        warning = (f"{why}: read from the stem, whose low end may sit in the bass stem and its centre in "
                   f"the vocals")
        src, read_from = stems / f"{stem}.wav", "stem"
    x, sr = sf.read(src, always_2d=True)
    t0, t1 = max(0.0, bar_seconds(a["grid"], b0)), bar_seconds(a["grid"], b1 + 1)
    if t0 >= len(x) / sr:
        raise ValueError(f"bars {b0}-{b1} start at {t0:.1f} s, after the end of {src.name} ({len(x) / sr:.1f} s)")
    out = {"stem": stem, "read_from": read_from, "file": str(src), "bars": [b0, b1],
           "seconds": [round(t0, 3), round(min(t1, len(x) / sr), 3)],
           "profile": profile(x[int(t0 * sr):int(t1 * sr)], sr)}
    if warning:
        out["warning"] = warning
    return out


def rank(ref: dict, files: list[str | Path]) -> list[dict]:
    """Candidate files (the reference's notes played by each sound) by distance."""
    import soundfile as sf
    out = []
    for f in files:
        x, sr = sf.read(f, always_2d=True)
        c = compare(ref["profile"], profile(x, sr))
        out.append({"file": str(f), **c})
    return sorted(out, key=lambda r: r["distance"])
