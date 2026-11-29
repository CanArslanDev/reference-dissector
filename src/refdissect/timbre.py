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
only when it never is, and then only 250-1600 Hz is ranked: over İÇERİYE's
whole song the stem read +4..+12 dB at 2-6.3 kHz against the piano alone.

- `solo_spans`: runs of bars where one stem plays alone.
- `profile`: 1/3-octave balance (re 200-800 Hz), centroid, roll-off, side/mid and
  L/R r per band and below/above 1 kHz, and the contrast between hits (p90 - p10
  of the 20 ms level).
- `compare`: a candidate against the reference profile, a distance to rank by (tone,
  width and r per band, contrast, how much of it holds still) and what to change, in words.
- `render`: the notes the plan plays for a stem (its own and its held layer's) over
  the reference's bars, on each candidate sample, for `rank`.

No harmonic ratios: a candidate is a render of the reference's own notes, so its
1/3-octave balance holds them, note for note; a ratio read on two notes at once
(a dyad) mixes their series.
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
WIDTH_BANDS = ((60, 250), (250, 1000), (1000, 4000), (4000, 8000))
SPLIT_HZ = 1000  # İÇERİYE's piano alone: side/mid +1.8 dB (r -0.21) below, +8.1 dB (r -0.74) above
WIDTH_FLOOR_DB = -40.0  # side/mid of a mono render: below this it is mono, and -240 dB says no more
TRACKED_STEMS = ("other", "piano", "vocals")  # the stems analyze() reads per bar (pipeline.analyze)
STEM_NAMES = ("drums", "bass", "other", "vocals", "guitar", "piano")
# A stem read over the whole song holds more than its instrument. İÇERİYE's `other` over bars 1-56 against its
# piano alone (bars 57-60): 63-80 Hz +7..+9 dB and 100-200 Hz -2..-5 dB (808 and kick bleed, the piano's low end
# in the bass stem), 2-6.3 kHz +4..+12 dB (the pad, hats); 250-1600 Hz within 3.6 dB; side/mid +1.5 dB wider.
STEM_RELIABLE_HZ = (250, 1600)
MIN_SECONDS = 0.1
TONE_STEP_DB = 4.0  # a band this far off is named in the advice
WIDTH_STEP_DB = 1.5
DYNAMICS_STEP_DB = 2.0
MIN_SOLO_BARS = 2
# How much of the sound holds still (held.split: over held.HOLD_S): MUAMMA's `other` 0.27-0.45 (a pad held all song
# under plucks); its 740 short transcribed notes played on a strings sample, ranked first by tone, held far less.
HOLD_WEIGHT = 20.0  # distance per unit of held-share gap (0.1 of the sound: 2, as 2 dB of tone RMS)
HOLD_STEP = 0.1  # a gap this large is named in the advice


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
    width, corr, split = {}, {}, {}
    top = WIDTH_BANDS[-1][1]
    for name, (lo, hi) in [(None, b) for b in WIDTH_BANDS] + [("below", (WIDTH_BANDS[0][0], SPLIT_HZ)),
                                                              ("above", (SPLIT_HZ, top))]:
        if lo >= sr / 2 * 0.99:
            continue
        sos = ss.butter(4, (lo, min(hi, sr / 2 * 0.99)), btype="band", fs=sr, output="sos")
        w = _width(ss.sosfilt(sos, side), ss.sosfilt(sos, mid))
        r = round(_lr(ss.sosfilt(sos, x[:, 0]), ss.sosfilt(sos, x[:, 1])), 2)
        if name:
            split[name] = {"hz": [lo, hi], "side_mid_db": w, "lr_r": r}
        else:
            width[f"{lo}-{hi}"], corr[f"{lo}-{hi}"] = w, r
    hop = int(0.02 * sr)
    frames = mid[:len(mid) // hop * hop].reshape(-1, hop)
    env = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    loud = env[env > env.max() - 60]  # silence before or after does not count as contrast
    from . import held
    held_share = round(held.share(held.split(mid, sr)[0], mid), 3) if len(mid) >= 2 * sr else None
    return {"thirds_db": thirds_db(mid, sr), "centroid_hz": round(centroid), "rolloff85_hz": round(rolloff),
            "held_share": held_share,
            "side_mid_db": _width(side, mid), "lr_r": round(_lr(x[:, 0], x[:, 1]), 2), "width_db": width,
            "lr_r_bands": corr, "width_split": split,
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
    dB), a distance and the changes that would close it.

    distance = tone RMS over TONE_HZ (within the reference's `reliable_hz`, when it
    has one) + 0.5 x the mean side/mid gap over WIDTH_BANDS + 2 x the mean L/R r
    gap over them + 0.3 x the contrast gap + HOLD_WEIGHT x the held-share gap (how
    much of the sound holds still: a pad against short notes). Width is read per band: a render as
    wide as the reference overall but wide below 1 kHz and narrow above (where
    İÇERİYE's piano is widest) is not the same sound."""
    diff = {c: round(cand["thirds_db"][c] - v, 1) for c, v in ref["thirds_db"].items()
            if v is not None and cand["thirds_db"].get(c) is not None}
    lo_hz, hi_hz = TONE_HZ
    if ref.get("reliable_hz"):
        lo_hz, hi_hz = max(lo_hz, ref["reliable_hz"][0]), min(hi_hz, ref["reliable_hz"][1])
    tone = [(int(c), d) for c, d in diff.items() if lo_hz <= int(c) <= hi_hz]
    tone_rms = float(np.sqrt(np.mean([d ** 2 for _, d in tone]))) if tone else float("nan")
    width = cand["side_mid_db"] - ref["side_mid_db"]
    bands = [b for b in ref.get("width_db", {}) if b in cand.get("width_db", {})]
    band_gap = {b: round(cand["width_db"][b] - ref["width_db"][b], 1) for b in bands}
    r_gap = {b: round(cand["lr_r_bands"][b] - ref["lr_r_bands"][b], 2) for b in bands
             if b in ref.get("lr_r_bands", {}) and b in cand.get("lr_r_bands", {})}
    width_term = (0.5 * float(np.mean(np.abs(list(band_gap.values())))) if band_gap else 0.5 * abs(width)) + (
        2.0 * float(np.mean(np.abs(list(r_gap.values())))) if r_gap else 0.0)
    dyn = cand["dynamics_db"] - ref["dynamics_db"]
    hold = (cand["held_share"] - ref["held_share"]) if (ref.get("held_share") is not None
                                                         and cand.get("held_share") is not None) else None
    advice = []
    for lo, hi, d in _runs(tone, TONE_STEP_DB):
        where = f"{lo} Hz" if lo == hi else f"{lo}-{hi} Hz"
        advice.append(f"{d:+.1f} dB at {where}: {'cut' if d > 0 else 'boost'} it")
    split = {k: cand["width_split"][k]["side_mid_db"] - v["side_mid_db"]
             for k, v in ref.get("width_split", {}).items() if k in cand.get("width_split", {})}
    off = {k: g for k, g in split.items() if abs(g) >= WIDTH_STEP_DB}
    if len(off) == 2 and np.sign(off["below"]) == np.sign(off["above"]):
        advice.append(f"side/mid {off['below']:+.1f} dB below {SPLIT_HZ} Hz, {off['above']:+.1f} dB above: "
                      f"{'narrow' if off['above'] > 0 else 'widen'} it (Utility Width)")
    else:
        for k, g in off.items():
            r = ref["width_split"][k]
            how = ("Utility Bass Mono" if k == "below" and g > 0 else
                   f"EQ Eight in M/S mode, the side {k} {SPLIT_HZ} Hz")
            advice.append(f"side/mid {g:+.1f} dB {k} {SPLIT_HZ} Hz (the reference: {r['side_mid_db']:+.1f} dB, "
                          f"r {r['lr_r']:+.2f}): {'narrow' if g > 0 else 'widen'} it there ({how})")
    if not split and abs(width) >= WIDTH_STEP_DB:
        advice.append(f"side/mid {width:+.1f} dB: {'narrow' if width > 0 else 'widen'} it (Utility Width)")
    if abs(dyn) >= DYNAMICS_STEP_DB:
        advice.append(f"contrast between hits {dyn:+.1f} dB: " + (
            "less (narrow the velocities, longer release)" if dyn > 0 else
            "more (wider velocities, shorter release)"))
    if hold is not None and abs(hold) >= HOLD_STEP:
        advice.append(f"holds {abs(hold):.0%} {'more' if hold > 0 else 'less'} of its sound still (the reference "
                      f"{ref['held_share']:.0%}): " + ("a shorter sound, or shorter notes" if hold > 0 else
                                                       "a sustaining sound (a pad, slow attack), or longer notes"))
    return {"diff_db": diff, "tone_rms_db": round(tone_rms, 2), "tone_hz": [lo_hz, hi_hz],
            "held_gap": None if hold is None else round(hold, 3),
            "width_gap_db": round(width, 1), "width_band_gap_db": band_gap, "lr_r_band_gap": r_gap,
            "width_split_gap_db": {k: round(g, 1) for k, g in split.items()},
            "dynamics_gap_db": round(dyn, 1),
            "centroid_ratio": round(cand["centroid_hz"] / max(ref["centroid_hz"], 1), 2),
            "distance": round(tone_rms + width_term + 0.3 * abs(dyn) + (HOLD_WEIGHT * abs(hold) if hold is not None
                                                                         else 0.0), 2), "advice": advice}


def _stem_sum(stems: Path) -> tuple[np.ndarray, int, list[str]]:
    """Every stem added up: the mix again, as near as the separation gets (İÇERİYE's
    bars 57-60: within 0.1 dB of the mix per 1/3 octave and per width band)."""
    import soundfile as sf
    parts = [(n, *sf.read(stems / f"{n}.wav", always_2d=True)) for n in STEM_NAMES if (stems / f"{n}.wav").is_file()]
    if not parts:
        raise ValueError(f"no stems in {stems}")
    out = np.zeros((max(len(x) for _, x, _ in parts), max(x.shape[1] for _, x, _ in parts)))
    for _, x, _ in parts:
        out[:len(x)] += x if x.shape[1] == out.shape[1] else x[:, :1]  # a mono stem goes to both channels
    return out, parts[0][2], [p[0] for p in parts]


PARTS = ("all", "held", "short")  # the stem, what of it holds still (held.split), or the rest


def reference(work: str | Path, stem: str, bars: tuple[int, int] | None = None, part: str = "all") -> dict:
    """The stem's profile from analyze()'s work folder.

    Where the stem plays alone (its longest solo run, or `bars` when each of them
    is solo) it is read from the mix, or from every stem added up when the mix is
    missing: nothing else plays there, and what Demucs moved to another stem is
    added back. Else from the stem (over `bars`, or every bar it plays in), with a
    warning and `reliable_hz` on the profile: compare() leaves the bands outside it
    out of the distance (STEM_RELIABLE_HZ).

    part "held" or "short": that part of the excerpt (held.split), so a held
    layer's sound is ranked against what holds still of the stem and the
    short notes' against the rest: MUAMMA's whole `other` (a pad under
    plucks) ranked a strings sample playing 740 short notes first."""
    import soundfile as sf
    if part not in PARTS:
        raise ValueError(f"part {part!r}: one of {', '.join(PARTS)}")
    work = Path(work)
    a = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    stems = Path(a["source"]["stems"])
    sep = stems / "separation.json"
    mix = Path(json.loads(sep.read_text(encoding="utf-8"))["audio"]) if sep.exists() else None
    if bars and bars[1] < bars[0]:
        raise ValueError(f"bars {bars[0]}-{bars[1]}: the first comes after the last")
    if not bars and stem not in TRACKED_STEMS:
        raise ValueError(f"analyze() follows {', '.join(TRACKED_STEMS)} per bar, not {stem}: give --bars")
    solo = solo_spans(a.get("bars", []), stem, least=1 if bars else MIN_SOLO_BARS)
    if bars:  # the mix over bars where other things play would be read as the stem's sound
        alone = {b for s0, s1 in solo for b in range(s0, s1 + 1)}
        spans = [bars] if all(b in alone for b in range(bars[0], bars[1] + 1)) else []
    else:
        spans = solo
    warning, reliable = None, None
    if spans:
        b0, b1 = max(spans, key=lambda s: s[1] - s[0])
        if mix is not None and mix.exists():
            x, sr = sf.read(mix, always_2d=True)
            src, read_from = str(mix), "mix"
        else:
            x, sr, names = _stem_sum(stems)
            src, read_from = str(stems), "stems summed"
            warning = f"no mix found ({sep}): read from {' + '.join(names)} added up"
    else:
        if bars:
            b0, b1 = bars
            why = f"bars {b0}-{b1} are not the {stem} stem alone"
        else:
            played = [b["bar"] for b in a.get("bars", []) if stem in (b.get("stems") or [])]
            if not played:
                raise ValueError(f"the {stem} stem plays in no bar")
            b0, b1 = min(played), max(played)
            why = f"the {stem} stem never plays alone"
        reliable = list(STEM_RELIABLE_HZ)
        warning = (f"{why}: read from the stem, whose low end may sit in the bass stem, its centre in the vocals, "
                   f"and which holds what else plays with it; only {reliable[0]}-{reliable[1]} Hz is ranked and "
                   f"its width may read wide")
        x, sr = sf.read(stems / f"{stem}.wav", always_2d=True)
        src, read_from = str(stems / f"{stem}.wav"), "stem"
    t0, t1 = max(0.0, bar_seconds(a["grid"], b0)), bar_seconds(a["grid"], b1 + 1)
    if t0 >= len(x) / sr:
        raise ValueError(f"bars {b0}-{b1} start at {t0:.1f} s, after the end of {Path(src).name} "
                         f"({len(x) / sr:.1f} s)")
    excerpt = x[int(t0 * sr):int(t1 * sr)]
    if part != "all":
        from .held import split
        excerpt = split(excerpt, sr)[0 if part == "held" else 1]
    out = {"stem": stem, "read_from": read_from, "file": src, "bars": [b0, b1], "part": part,
           "seconds": [round(t0, 3), round(min(t1, len(x) / sr), 3)],
           "profile": profile(excerpt, sr)}
    if reliable:
        out["profile"]["reliable_hz"] = reliable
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


def sample_root(x: np.ndarray, sr: int) -> float | None:
    """A sample's pitch (MIDI, fractional): the median of pYIN over its first 2 s."""
    import librosa
    mono = x.mean(axis=1) if x.ndim == 2 else x
    f0, _, _ = librosa.pyin(mono[:2 * sr].astype(np.float32), fmin=50, fmax=2000, sr=sr)
    f0 = f0[np.isfinite(f0)]
    return float(librosa.hz_to_midi(np.median(f0))) if len(f0) else None


def stem_notes(work: str | Path, stem: str, part: str = "all") -> list[dict]:
    """The notes the plan plays for a stem (melodic.json), in beats from the
    audio's start: its held layer's (part "held"), its own ("short"), or both."""
    m = json.loads((Path(work) / "melodic.json").read_text(encoding="utf-8"))
    own = (m.get("stems", {}).get(stem) or {}).get("notes") or []
    held = (m.get("sustained", {}).get(stem) or {}).get("notes") or []
    return {"held": held, "short": own}.get(part, [*own, *held])


def render(work: str | Path, stem: str, samples: list[str | Path], out_dir: str | Path,
           bars: tuple[int, int], notes: list[dict] | None = None, release_s: float = 0.05,
           part: str = "all") -> list[Path]:
    """Each sample playing the stem's notes (stem_notes of `part`, or `notes`) over
    `bars`, as long as each note is (a held note held, not cut to the sample's
    first moment), transposed by resampling from the sample's own pitch
    (sample_root), mono at the sample's rate: OUT_DIR/<sample>.wav. A file
    that does not read, or a sample whose pitch cannot be read, is skipped. Notes longer than the sample end
    with it."""
    import soundfile as sf
    from scipy.signal import resample_poly
    work = Path(work)
    a = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    g = a["grid"]
    bps = float(g["bpm"]) / 60
    t0, t1 = bar_seconds(g, bars[0]), bar_seconds(g, bars[1] + 1)
    notes = stem_notes(work, stem, part) if notes is None else notes
    inside = [n for n in notes if t0 <= n["start_time"] / bps < t1]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for path in samples:
        try:
            x, sr = sf.read(str(path), always_2d=True)
        except (sf.LibsndfileError, OSError):  # not a sound file this reads: skipped, as an unpitched one
            continue
        root = sample_root(x, sr)
        if root is None:
            continue
        y = x.mean(axis=1)
        mix = np.zeros(int((t1 - t0) * sr) + sr)
        for n in inside:
            semis = n["pitch"] + (n.get("cents", 0) or 0) / 100 - root
            ratio = 2 ** (semis / 12)
            up, down = 1000, max(1, int(round(1000 * ratio)))
            z = resample_poly(y, up, down)
            length = int((n["duration"] / bps + release_s) * sr)
            z = z[:length].copy()
            fade = min(int(release_s * sr), len(z))
            if fade:
                z[-fade:] *= np.linspace(1, 0, fade)
            i = int((n["start_time"] / bps - t0) * sr)
            z = z[:max(0, len(mix) - i)]
            mix[i:i + len(z)] += z * (n.get("velocity", 100) / 127)
        peak = float(np.abs(mix).max())
        if peak > 0:
            mix *= 0.5 / peak
        dest = out_dir / f"{Path(path).stem}.wav"
        sf.write(str(dest), mix, sr)
        written.append(dest)
    return written
