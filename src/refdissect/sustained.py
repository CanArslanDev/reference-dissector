"""A sustained layer (a pad, a held synth) hidden under another part of a tonal stem.

İÇERİYE (Khontkar, 2026, 100 BPM, C# minor): its `other` stem held a piano that
never stops and, in bars 3-4, 13-20, 29-36 and 45-52, a held G#4 (scientific
pitch, MIDI 68; G#3 in Live, where C3 = MIDI 60) that goes up
to A4 on beat 3 of every other bar. Basic Pitch's 794 notes mixed the two; the
pad never showed as notes of its own, as it has almost no fundamental (its
harmonics 5-12, 2-3 kHz, carry it) and the piano plays G# too. Read by eye it
was taken first for a melody (piano left over after a subtraction), then the
A4s for gaps, as only G#4's harmonics were followed. What found it: lines that
stay put through a bar while the piano's decay, on a harmonic series, and per
16th the candidate pitches compared.

- `steady`: per bar, the power present through it.
- `contrast`: how much a harmonic series on f0 stands out over the points
  half-way between its harmonics.
- `find`: the layer's home pitch, the bars it holds, its own harmonics, its
  pitch per 16th and notes merged from them.
- `describe`: harmonics re the strongest, side over mid per harmonic, and the
  vibrato on the strongest harmonic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.signal as ss

N_FFT = 8192
HOP = 512
PRESENT_PCT = 25  # what is present through a bar: this percentile of its frames
HARMONICS = range(1, 17)
F_MIN, F_MAX = 150.0, 9000.0  # where the harmonics are read
MIDI_RANGE = (45, 84)
WINDOW_CENTS = 25.0  # a harmonic is read this close to where it should be (a semitone is 100)
SALIENT_DB = 6.0  # the bars that hold a layer and the rest lie this far apart (their means) or it is none
BASE_PCT = 20  # a pitch's contrast is read against this percentile of its bars
HOME_DB = 3.0  # contrast this far over a pitch's median across the bars counts towards the home pitch
TONAL_DB = 6.0  # a 16th's own harmonics stand this far over the points half-way below them
OWN_DB = 10.0  # a harmonic this much louder in the layer's bars is its own; a 16th this far over the quiet bars sounds
MIN_BARS = 2
THROUGH_UNDER_MIX_DB = 20.0  # a stem this far under the mix is bleed (the dev suite's empty stems: 27-30 dB)
THROUGH_MIN_NOTES = 8
THROUGH_SPAN = 0.5  # the held notes sound in this share of the song's 16ths at least (MUAMMA's pad: 0.97)
SUSTAINED_STEMS = ("other", "piano", "guitar")  # the stems the melodic step looks for one in (not a bass, a vocal)
# A transcribed note of the stem at a sustained note's pitch, UNDER_SHARE of it or more under that note, is the
# layer's again, unless the stem starts that pitch at that 16th of the bar in KEEP_SHARE of the bars without the
# layer (the other part's own pattern: İÇERİYE's piano starts G#4 on 16ths 3, 10 and 13 in 28-47 % of its
# piano-only bars, on no other 16th in over 14 %)
UNDER_SHARE = 0.5
KEEP_SHARE = 0.25


def _stft(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, t, z = ss.stft(mono, sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
    return f, t, np.abs(z) ** 2


def steady(power: np.ndarray, pct: float = PRESENT_PCT) -> np.ndarray:
    """Per bin, the power present through these frames: its pct percentile
    (a held line stays; a struck note's partials decay under it). A ratio
    to the high percentile instead lost İÇERİYE's pad: its detuned voices
    beat 15 dB."""
    return np.percentile(power, pct, axis=1)


def _at(spec: np.ndarray, f: np.ndarray, hz: float, cents: float = WINDOW_CENTS) -> float:
    """The peak power within `cents` of hz (one bin at least): voices
    detuned a few cents split a harmonic into peaks either side of it."""
    lo, hi = hz * 2 ** (-cents / 1200), hz * 2 ** (cents / 1200)
    i0 = min(int(np.searchsorted(f, lo)), int(np.argmin(np.abs(f - hz))) - 1)
    i1 = max(int(np.searchsorted(f, hi)), int(np.argmin(np.abs(f - hz))) + 1)
    return float(spec[max(i0, 0):i1 + 1].max())


def _hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def contrast(spec: np.ndarray, f: np.ndarray, f0: float) -> float:
    """How much a harmonic series on f0 stands out: the mean, over its
    harmonics 2-16 in F_MIN-F_MAX, of each one's level over the level half a
    harmonic below it (dB). Read against the half-way points, f0 / 2 does
    not win, and a missing fundamental does not count."""
    ks = [k for k in HARMONICS if k > 1 and F_MIN <= f0 * (k - 0.5) and f0 * k <= F_MAX]
    if not ks:
        return 0.0
    return float(np.mean([10 * np.log10((_at(spec, f, f0 * k) + 1e-30) / (_at(spec, f, f0 * (k - 0.5)) + 1e-30))
                          for k in ks]))


def split(levels: np.ndarray) -> tuple[float, float]:
    """(the level that best splits these into a low and a high set, the
    gap between their means): the split with the most variance between the
    two sets (Otsu)."""
    v = np.sort(np.asarray(levels, dtype=float))
    if len(v) < 2:
        return float("inf"), 0.0
    best = (-1.0, float("inf"), 0.0)
    for i in range(1, len(v)):
        lo, hi = v[:i], v[i:]
        between = len(lo) * len(hi) * (hi.mean() - lo.mean()) ** 2
        if between > best[0]:
            best = (between, float(hi[0]), float(hi.mean() - lo.mean()))
    return best[1], best[2]


def find(x: np.ndarray, sr: int, grid: dict, n_bars: int, salient_db: float = SALIENT_DB,
         least: int = MIN_BARS) -> dict:
    """The sustained layer of a stem (stereo or mono), on analysis.json's
    grid: {home: its main pitch, bars: the runs of bars it holds, harmonics:
    the ones that carry it, pitch: per 16th ("bar.16th") where it sounds,
    notes: merged, in quarter-note beats from the audio's start as
    melodic.json's and the plan's are, levels_db: each bar's contrast at
    home}.

    1. Per bar, what is present through it (steady) and how much each
       pitch's series stands out (contrast); home is the pitch whose
       contrast rises most over its own BASE_PCT percentile across the bars
       (summed above HOME_DB): a layer that comes and goes, not the part that
       plays everywhere (a piano struck on every beat stood out more in every
       bar). Over the median instead, a layer in over half the bars set the
       median and the bars without it came out as the layer. A layer held
       through more than 1 - BASE_PCT of the bars has no quiet bars to stand
       against and is not found.
    2. The bars it holds: home's contrast over the split between the bars
       that hold it and the rest (split), where the two sets lie salient_db
       apart or more, in runs of `least` bars. A fixed margin over the quiet
       bars' 25th percentile took in quiet bars where the other part changes
       from bar to bar (a piano's two chords: -8 and +2 dB).
    3. Its own harmonics: those that rise in its bars within OWN_DB of the
       most any rises, and by OWN_DB at least (İÇERİYE: 5-12, 22-30 dB,
       where the piano is quiet; the fundamental and harmonics 2-4, which
       the piano's G#s share, rose 5-13 dB).
    4. Per 16th, in its bars and the bar after each run, the pitch near home
       (2 semitones either way) whose own harmonics hold the most, kept
       where that level is OWN_DB over the quiet bars' 16ths (the pad stops
       on beat 3 of bar 16 and of bar 36) and they stand TONAL_DB over the
       points half-way below them (a struck note's broadband click does
       not).
    A layer whose own harmonics are all even is none (why_none): that is
    the series of the octave above, home an octave low."""
    from .timbre import bar_seconds
    mono = x.mean(axis=1) if x.ndim == 2 else x
    if len(mono) < N_FFT:
        return {"home": None, "bars": [], "harmonics": [], "pitch": {}, "notes": [], "levels_db": []}
    f, t, p = _stft(mono, sr)
    step = 60.0 / float(grid["bpm"]) / 4  # a 16th
    quarters = int(grid.get("beats_per_bar", 4)) * 4 / int(grid.get("beat_unit", 4))  # a bar, in quarter notes
    steps = int(round(quarters * 4))
    origin = float(grid.get("phase", 0.0)) * float(grid["bpm"]) / 60  # bar 1, in beats from the audio's start
    spans = [(bar_seconds(grid, b), bar_seconds(grid, b + 1)) for b in range(1, n_bars + 1)]
    specs = []
    for a, z in spans:
        k = (t >= a) & (t < z)
        specs.append(steady(p[:, k]) if k.sum() >= 4 else None)
    pitches = range(*MIDI_RANGE)
    table = np.array([[contrast(sp, f, _hz(m)) if sp is not None else 0.0 for m in pitches] for sp in specs])
    excess = table - np.percentile(table, BASE_PCT, axis=0)  # what comes and goes, not what plays everywhere
    home = int(pitches[int(np.argmax(np.maximum(excess - HOME_DB, 0).sum(axis=0)))])
    levels = table[:, home - MIDI_RANGE[0]]
    floor, gap = split(levels)
    on = levels >= floor if gap >= salient_db else np.zeros(len(levels), bool)
    runs, start = [], None
    for b in range(n_bars + 1):
        if b < n_bars and on[b]:
            start = b if start is None else start
        elif start is not None:
            if b - start >= least:
                runs.append((start + 1, b))
            start = None
    out = {"home": home, "bars": [list(r) for r in runs], "split_db": round(floor, 1), "gap_db": round(gap, 1),
           "salient_db": salient_db,
           "levels_db": [round(float(v), 1) for v in levels], "harmonics": [], "pitch": {}, "notes": []}
    if not runs:
        return out
    held = [b for r in runs for b in range(r[0], r[1] + 1)]
    quiet = [b for b in range(1, n_bars + 1) if not on[b - 1] and specs[b - 1] is not None]
    if not quiet:
        return out
    f0 = _hz(home)

    def lv(b, k):
        return 10 * np.log10(_at(specs[b - 1], f, f0 * k) + 1e-30)
    rise = {k: float(np.median([lv(b, k) for b in held]) - np.median([lv(b, k) for b in quiet]))
            for k in HARMONICS if f0 * k <= F_MAX}
    top = max(rise.values())
    own = [k for k, d in rise.items() if d >= max(OWN_DB, top - OWN_DB)]
    out["harmonics"] = own
    if not own:
        out["bars"] = []  # nothing rises in those bars that the others lack: no layer of its own
        return out
    if all(k % 2 == 0 for k in own):
        # Its own harmonics all even: the series of the octave above, read an octave low. On the dev suite's
        # melodic-1 and full-1 (a pad, a pluck and a lead in `other` all song) home was A2 with own harmonics
        # 2, 4, 6, 12 and 2, 6, 12: the pad's A3 in the bars of every other chord, 33-48 notes flapping between
        # G2, A2 and B2 (on home in 44-47 % of their 16ths; İÇERİYE's pad 89 %); a plan built them as a track
        out["why_none"] = f"its own harmonics ({', '.join(map(str, own))}) are all even: the octave above's"
        out["bars"] = []
        return out

    def held_level(spec, m):
        return 10 * np.log10(sum(_at(spec, f, _hz(m) * k) for k in own) + 1e-30)

    def tonal(spec, m):  # its own harmonics over the points half-way below them: a click is broadband
        return float(np.mean([10 * np.log10((_at(spec, f, _hz(m) * k) + 1e-30)
                                            / (_at(spec, f, _hz(m) * (k - 0.5)) + 1e-30)) for k in own]))

    def sixteenths(b):
        a = spans[b - 1][0]
        for s in range(steps):
            k = (t >= a + s * step) & (t < a + (s + 1) * step)
            if k.any():
                yield s, p[:, k].mean(axis=1)
    base = float(np.median([held_level(spec, home) for b in quiet for _, spec in sixteenths(b)]))
    cands = range(home - 2, home + 3)
    bars = sorted({b for r in runs for b in range(r[0], min(r[1] + 1, n_bars) + 1)})
    seq = []  # (bar, 16th, pitch or None, its level held)
    for b in bars:
        for s, spec in sixteenths(b):
            m = max(cands, key=lambda c: held_level(spec, c))
            loud = held_level(spec, m) >= base + OWN_DB
            seq.append((b, s, int(m) if loud and tonal(spec, m) >= TONAL_DB else None, loud))
    # A 16th where the pitch changes holds both pitches in its window, so neither looks tonal
    # (İÇERİYE: 16th 12 after the A4s in 9 of 14 bars, 16th 8 in 2). The 186 ms window's
    # loudest pitch there lags; a 23 ms window put each move ~60 ms into the 16th, so most of
    # it is already the next pitch: a lone loud hole between two tracked 16ths takes the
    # pitch that follows it.
    for i in range(1, len(seq) - 1):
        b, s, m, loud = seq[i]
        if m is None and loud and seq[i - 1][2] is not None and seq[i + 1][2] is not None:
            seq[i] = (b, s, seq[i + 1][2], loud)
    for b, s, m, _ in seq:
        if m is None:
            continue
        out["pitch"][f"{b}.{s}"] = m
        at = origin + (b - 1) * quarters + s / 4
        last = out["notes"][-1] if out["notes"] else None
        if last and last["pitch"] == m and abs(last["start_time"] + last["duration"] - at) < 1e-6:
            last["duration"] += 0.25
        else:
            out["notes"].append({"pitch": m, "start_time": at, "duration": 0.25, "velocity": 100})
    tracked = list(out["pitch"].values())
    out["home_share"] = round(tracked.count(home) / len(tracked), 2) if tracked else 0.0  # İÇERİYE: 0.89
    return out


def describe(x: np.ndarray, sr: int, grid: dict, found: dict, n_bars: int) -> dict:
    """The layer's sound from find()'s result: its harmonics (dB re its
    strongest own harmonic; `shared` lists those the other part also plays,
    whose levels are uncertain), what its bars hold over the quiet bars, power for power, so
    the other part (the piano) drops out; side over mid per harmonic, the
    same way; and its vibrato (rate, depth in cents) on its strongest own
    harmonic."""
    from .timbre import bar_seconds
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.shape[1] == 1:
        x = np.concatenate([x, x], axis=1)
    mid, side = x[:, :2].mean(axis=1), (x[:, 0] - x[:, 1]) / 2
    f, t, pm = _stft(mid, sr)
    _, _, ps = _stft(side, sr)
    held = {b for r in found["bars"] for b in range(r[0], r[1] + 1)}

    def per_bar(p, bars):
        rows = []
        for b in bars:
            k = (t >= bar_seconds(grid, b)) & (t < bar_seconds(grid, b + 1))
            if k.sum() >= 4:
                rows.append(steady(p[:, k]))
        return np.median(np.array(rows), axis=0) if rows else np.zeros(len(f))
    quiet = [b for b in range(1, n_bars + 1) if b not in held]
    lm = np.maximum(per_bar(pm, held) - per_bar(pm, quiet), 0)
    ls = np.maximum(per_bar(ps, held) - per_bar(ps, quiet), 0)
    f0 = _hz(found["home"])
    h = {k: _at(lm, f, f0 * k) for k in HARMONICS if f0 * k <= F_MAX}
    own = [k for k in (found.get("harmonics") or list(h)) if k in h]
    top = max(h[k] for k in own) or 1e-30  # re its strongest own harmonic: the shared ones carry the other part
    out = {"harmonics_db": {str(k): round(10 * np.log10(v / top + 1e-30), 1) for k, v in h.items()},
           "side_mid_db": {str(k): round(10 * np.log10((_at(ls, f, f0 * k) + 1e-30) / (v + 1e-30)), 1)
                           for k, v in h.items()}}
    out["shared"] = [k for k in h if k not in own]  # the other part plays here too: these levels are uncertain
    k_top = max(own, key=lambda k: h.get(k, 0.0))
    first, last = found["bars"][0]
    seg = mid[int(bar_seconds(grid, first) * sr):int(bar_seconds(grid, last + 1) * sr)]
    lo, hi = f0 * k_top * 2 ** (-0.5 / 12), f0 * k_top * 2 ** (0.5 / 12)
    y = ss.sosfiltfilt(ss.butter(4, (lo, hi), btype="band", fs=sr, output="sos"), seg)
    inst = np.diff(np.unwrap(np.angle(ss.hilbert(y)))) * sr / (2 * np.pi)
    inst = ss.medfilt(inst, 1001)[sr // 10:-sr // 10] if len(inst) > sr // 2 else inst
    d = 1200 * np.log2(np.clip(inst, lo, hi) / (f0 * k_top))[::100]
    d = d - np.mean(d)
    rate = None
    if len(d) > 64:
        fr, pw = ss.welch(d, sr / 100, nperseg=min(len(d), 2048))
        band = (fr > 0.5) & (fr < 12)
        rate = float(fr[band][np.argmax(pw[band])]) if band.any() else None
    out["vibrato"] = {"harmonic": int(k_top), "rate_hz": round(rate, 2) if rate else None,
                      "depth_cents": round(float(np.percentile(np.abs(d), 90)), 1) if len(d) else None}
    return out


def layer(path: str | Path, analysis: dict, notes: list[dict] | None = None,
          under_mix_db: float | None = None, short_out: str | Path | None = None) -> dict:
    """find() on a stem's file (stereo as it is) on analysis.json's grid and
    bars, with describe()'s "sound" where it found notes. Where find() finds
    no bars (a layer held through more of the song than it leaves out has no
    quiet bars to stand against), through() looks for one held all song, given
    the stem's transcribed notes and how far under the mix it plays; the
    stem without its held part goes to short_out (the file's "short") where
    it finds one."""
    import soundfile as sf
    x, sr = sf.read(str(path), always_2d=True)
    g = analysis["grid"]
    bar_s = 60 / g["bpm"] * int(g.get("beats_per_bar", 4)) * 4 / int(g.get("beat_unit", 4))
    n_bars = len(analysis.get("bars", [])) or int(analysis["source"]["duration_s"] / bar_s) + 1
    res = find(x, sr, g, n_bars)
    if res["notes"]:
        res["sound"] = describe(x, sr, g, res, n_bars)
    elif notes is not None:
        res = {**res, **through(x, sr, g, n_bars, notes, under_mix_db)}
        short = res.pop("short", None)
        if short is not None and short_out is not None:
            Path(short_out).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(short_out), short, sr, subtype="FLOAT")
            res["short"] = str(short_out)
    return json.loads(json.dumps(res, default=float))  # numpy's numbers as JSON's


def through(x: np.ndarray, sr: int, grid: dict, n_bars: int, notes: list[dict],
            under_mix_db: float | None = None) -> dict:
    """A layer held through the song (held.py): the stem's held part (what
    holds still over held.HOLD_S), its notes, and how much of them the stem's
    transcribed notes hold (held.cover). It is the stem's layer, mode
    "through", where the stem plays within THROUGH_UNDER_MIX_DB of the mix
    (a stem of bleed does not count), the held part has THROUGH_MIN_NOTES
    notes or more, they sound in THROUGH_SPAN of the song's 16ths or more
    (span), and the transcription holds under held.COVER_WARN of them: the
    transcription cut a held sound into short notes. MUAMMA's pad: 740
    notes of 0.14 s at the median held 0.33 of it; its held notes span 0.93.
    A synthetic beat with no tonal part, whose transcription heard nothing,
    had 8 held notes at F#6 in 7 bars: no layer held through. Its "short" is the rest
    of the stem, for the step to transcribe again (pipeline.melodic).
    Otherwise none, with why_none and the cover."""
    from . import held as hd
    from .timbre import bar_seconds
    h, short = hd.split(x, sr)
    found = hd.notes(h.mean(axis=1) if h.ndim == 2 else h, sr, grid)
    cov = hd.cover(notes, found["notes"])
    bps = float(grid["bpm"]) / 60
    mids = np.asarray(found["steps"]) * bps + 0.125  # each 16th's middle, in beats
    on = np.zeros(len(mids), bool)
    for n in found["notes"]:
        on |= (mids >= n["start_time"]) & (mids < n["start_time"] + n["duration"])
    span = float(on.mean()) if len(on) else 0.0
    out: dict = {"held_share": round(hd.share(h, x), 3), "held_notes": len(found["notes"]), "cover": cov,
                 "span": round(span, 3)}
    why = None
    if under_mix_db is not None and under_mix_db > THROUGH_UNDER_MIX_DB:
        why = f"the stem plays {under_mix_db:.0f} dB under the mix (bleed: over {THROUGH_UNDER_MIX_DB:g})"
    elif len(found["notes"]) < THROUGH_MIN_NOTES:
        why = f"its held part has {len(found['notes'])} notes (under {THROUGH_MIN_NOTES})"
    elif span < THROUGH_SPAN:
        why = f"its held notes sound in {span:.0%} of the song (under {THROUGH_SPAN:.0%}): not held through it"
    elif cov is not None and cov >= hd.COVER_WARN:
        why = f"the transcription holds {cov:.0%} of its held part (a held layer of its own under {hd.COVER_WARN:.0%})"
    if why:
        out["why_none"] = why
        return out
    starts = [bar_seconds(grid, b) for b in range(1, n_bars + 2)]
    sounding = np.zeros(n_bars, bool)
    for n in found["notes"]:
        a, z = n["start_time"] / bps, (n["start_time"] + n["duration"]) / bps
        for b in range(n_bars):
            if a < starts[b + 1] and z > starts[b]:
                sounding[b] = True
    runs, start = [], None
    for b in range(n_bars + 1):
        if b < n_bars and sounding[b]:
            start = b if start is None else start
        elif start is not None:
            runs.append([start + 1, b])
            start = None
    pcs = [n["pitch"] for n in found["notes"] for _ in range(max(1, int(round(n["duration"] * 4))))]
    home = max(set(pcs), key=pcs.count)
    width = hd.share(h[:, 0] - h[:, 1], h[:, 0] + h[:, 1]) if h.ndim == 2 and h.shape[1] > 1 else None
    out.update({"mode": "through", "home": int(home), "bars": runs, "notes": found["notes"], "short": short,
                "side_mid_db": round(10 * np.log10(width + 1e-12), 1) if width is not None else None})
    return out


def doubled(notes: list[dict], found: dict, grid: dict) -> list[int]:
    """The indices of a stem's transcribed notes (melodic.json's, in beats
    from the audio's start) that are its sustained layer (find()'s) again:
    at a sustained note's pitch, UNDER_SHARE of their length or more under
    it, but for those the other part plays itself: started on a 16th of the
    bar where the stem starts that pitch in KEEP_SHARE of the bars without
    the layer or more (İÇERİYE: Basic Pitch's G#4s, 3.4 a bar where the pad
    holds, 1.4 where the piano plays alone). The bar after each run counts
    as the layer's (its notes run into it)."""
    layer_notes = found.get("notes") or []
    if found.get("mode") == "through":  # the stem's notes were transcribed from what the held part leaves
        return []
    if not layer_notes or not notes:
        return []
    quarters = int(grid.get("beats_per_bar", 4)) * 4 / int(grid.get("beat_unit", 4))
    steps = int(round(quarters * 4))
    origin = float(grid.get("phase", 0.0)) * float(grid["bpm"]) / 60

    def place(n):  # (bar from 1, 16th of the bar), at the nearest 16th
        k = int(round((n["start_time"] - origin) * 4))
        return k // steps + 1, k % steps
    n_bars = len(found.get("levels_db") or []) or max(place(n)[0] for n in notes)
    with_layer = {b for a, z in found["bars"] for b in range(a, z + 2)}
    quiet = [b for b in range(1, n_bars + 1) if b not in with_layer]
    starts: dict[tuple[int, int], set] = {}
    for n in notes:
        bar, s = place(n)
        if bar in quiet:
            starts.setdefault((n["pitch"], s), set()).add(bar)

    def under(n):
        a, z = n["start_time"], n["start_time"] + n["duration"]
        return sum(max(0.0, min(z, q["start_time"] + q["duration"]) - max(a, q["start_time"]))
                   for q in layer_notes if q["pitch"] == n["pitch"])
    out = []
    for i, n in enumerate(notes):
        if n["duration"] <= 0 or under(n) < UNDER_SHARE * n["duration"]:
            continue
        own = len(starts.get((n["pitch"], place(n)[1]), ())) / len(quiet) if quiet else 0.0
        if own < KEEP_SHARE:
            out.append(i)
    return out


def hint(found: dict) -> str:
    """The layer's sound in a line (describe()'s), for whoever picks its
    instrument."""
    sound = found.get("sound") or {}
    own = list(found.get("harmonics") or [])
    if found.get("mode") == "through":
        parts = [f"held through the song, home MIDI {found['home']}"]
        if found.get("side_mid_db") is not None:
            parts.append(f"side over mid {found['side_mid_db']:+.0f} dB")
        if found.get("cover") is not None:
            parts.append(f"the stem's transcription held {found['cover']:.0%} of it")
        return "; ".join(parts)
    parts = [f"held, home MIDI {found['home']}"]
    if own:
        run_ = own == list(range(own[0], own[-1] + 1)) and len(own) > 1
        parts.append(f"harmonics {own[0]}-{own[-1]}" if run_ else f"harmonics {', '.join(map(str, own))}")
        if 1 not in own:
            parts[-1] += " (little fundamental)"
    sides = [v for v in ((sound.get("side_mid_db") or {}).get(str(k)) for k in own) if v is not None]
    if sides:
        parts.append(f"side over mid {min(sides):+.0f} to {max(sides):+.0f} dB")
    vib = sound.get("vibrato") or {}
    if vib.get("rate_hz"):
        parts.append(f"vibrato {vib['rate_hz']:g} Hz, {vib['depth_cents']:g} cents")
    return "; ".join(parts)


def run(work: str | Path, stem: str = "other", out: str | Path | None = None, log=print) -> dict:
    """sustained_<stem>.json and midi/<stem>_sustained_raw.mid (the notes at
    the song's beats; plan's track is midi/<stem>_sustained.mid) in the work
    folder, and the layer into melodic.json's "sustained" where there is
    one (as the melodic step puts it there), for plan."""
    import mido
    work = Path(work)
    a = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    given = None
    layered = False
    if (work / "melodic.json").is_file():  # its transcribed notes: a layer held all song is looked for too
        info = json.loads((work / "melodic.json").read_text(encoding="utf-8")).get("stems", {}).get(stem) or {}
        # the melodic step read the stem as layers (pipeline._line): its notes are no longer the transcription, and
        # its held notes in melodic.json are what that step left of them; this run leaves both as they are
        layered = "layers" in info
        given = None if layered else info.get("notes")
    res = layer(Path(a["source"]["stems"]) / f"{stem}.wav", a, notes=given,
                short_out=work / "held" / f"{stem}.wav" if given is not None else None)
    if (work / "melodic.json").is_file() and not layered:
        m = json.loads((work / "melodic.json").read_text(encoding="utf-8"))
        m.setdefault("sustained", {})[stem] = res
        (work / "melodic.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    path = Path(out) if out else work / f"sustained_{stem}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if res["notes"]:
        (work / "midi").mkdir(exist_ok=True)
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(a["grid"]["bpm"])))
        ev = sorted([(n["start_time"], 1, n) for n in res["notes"]] + [(n["start_time"] + n["duration"], 0, n)
                                                                         for n in res["notes"]], key=lambda e: e[:2])
        now = 0
        for at, on, n in ev:
            tick = int(round(at * 480))
            kind = "note_on" if on else "note_off"
            tr.append(mido.Message(kind, note=n["pitch"], velocity=n["velocity"] if on else 0, time=tick - now))
            now = tick
        # not <stem>_sustained.mid: plan writes that one (write_midi, moved with --align-bar1); this is the
        # layer as found, at the song's beats
        mid.save(work / "midi" / f"{stem}_sustained_raw.mid")
    if not res["bars"]:
        res.pop("sound", None)
    if layered:
        log(f"{stem}: the melodic step read this stem as layers (a line, plucks): melodic.json is left as that "
            f"step wrote it, and what follows is the layer read on its own, without the stem's notes")
    log(f"{stem}: sustained layer in bars {', '.join(f'{a_}-{b}' for a_, b in res['bars']) or 'none'}"
        f" ({len(res['notes'])} notes) -> {path}")
    return res
