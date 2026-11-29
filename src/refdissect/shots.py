"""Each drum sound on its own: the one-shot a pad plays (plan --own-sounds).

A template (detect.discover) is the hits' average over MAX_MS of the mono
stem, made to find and match the sound: what plays with it every time stays
in it. On İÇERİYE the hat plays under every snare, so the snare template
held the hat (its hat band explained -2.7 dB by the hat, r 0.73), and a pad
playing it played snare and hat.

one_shots() takes every hit analyze found (events: where, how loud) and
reads each sound's one-shot from the stem, in its channels: at every hit of
a sound, the stem less every other hit nearby (its sound's current one-shot
at its gain and place), brought to the template's level (1 / its gain); the
median of those. Sounds are read in turn, those of more hits first, each
pass using what the others' last pass read (Gauss-Seidel: read all at once
from the passes before, the sounds trade what they share and never settle),
over PASSES passes. Where a sound plays alone the median is plain; where it
always plays with another (the snare on the hat), that other's own one-shot
is what is taken out. The one-shot ends where its own sound has decayed
(decay_end), not after a fixed length.

İÇERİYE: the snare one-shot's hat band explained by the hat one-shot went
from -2.7 dB (r 0.73; the template) to -19.0 dB (r 0.11, as far as the
perc, which never plays with the hat: -19.8 dB); the snare one-shot is 100
ms long instead of 350 ms, and the hat after it (300 ms on) gone.
"""

from __future__ import annotations

import numpy as np

from .audio import PRE, SR, band, samples

WINDOW_MS = 700  # how much of the stem after a hit one-shot is read from, before decay_end cuts it
SEARCH = 4  # samples: each hit's place is refined this far against its template (event times are 0.1 ms)
PASSES = 6  # Gauss-Seidel passes: on İÇERİYE the one-shots change 5-7 % from pass 1 to 2, 0.3-0.5 % from 4 to 6
MIN_GAIN = 0.05  # a hit this quiet against its template is not read (its stem / gain is mostly the others)
DECAY_DB = 50.0  # a one-shot ends this far under its peak
FLOOR_DB = 6.0  # ... or this close to the floor it decays to
RISE_DB = 6.0  # ... or where its envelope rises this much from its lowest point: another sound starts
PEAK_MS = 50.0  # a one-shot's peak is looked for this far into it (later is another sound)
BURSTS_MS = 40.0  # a clap's bursts rise again within this of its peak: no other sound (decay_end)
FADE_MS = 10.0  # a fade-out this long after the end
MIN_MS = 30.0  # never shorter
MAX_HITS = 128  # hits read per sound, drawn over the song (a 4-min 16th hat: 2,226 windows of 700 ms = 3.4 GB)


def placed_starts(x: np.ndarray, template: np.ndarray, band_name: str, times: np.ndarray,
                  search: int = SEARCH) -> np.ndarray:
    """Window starts (samples, PRE before each hit time t in s) moved within
    +-search samples to where the template's first 40 ms fit the stem best in
    its band: event times are rounded to 0.1 ms (4 samples), and 2 samples
    turn a 10 kHz hat a half cycle."""
    y = band(x, band_name).astype(np.float64)
    t = band(template, band_name).astype(np.float64)[:samples(40)]
    out = np.round(np.asarray(times, float) * SR).astype(int) - PRE
    for i, s0 in enumerate(out):
        lo, hi = max(0, s0 - search), min(len(y) - len(t), s0 + search)
        if hi < lo:
            continue
        seg = np.lib.stride_tricks.sliding_window_view(y[lo:hi + len(t)], len(t))
        out[i] = lo + int(np.argmax(seg @ t))
    return out


def decay_end(shot: np.ndarray, decay_db: float = DECAY_DB, rise_db: float = RISE_DB) -> int:
    """Where a one-shot's own sound is over (samples), shot (channels, n)
    with the sound starting at its start: after its peak in the first
    PEAK_MS, the first place its envelope (10 ms RMS, 5 ms hop, all
    channels) is decay_db under that peak or within FLOOR_DB of the floor
    it decays to (the 5th percentile after the peak: a hat 26 dB over the
    stem's noise never falls 50 dB), or, from BURSTS_MS after the
    peak on, its lowest point before the envelope rises rise_db from there
    (another sound the median kept: İÇERİYE's perc is followed by the next
    bar's downbeat 150 ms later, as loud as it). The window's end if
    neither."""
    m = np.atleast_2d(shot).astype(np.float64)
    w, hop = samples(10), samples(5)
    p = (m ** 2).sum(axis=0)
    if len(p) < w:
        return len(p)
    c = np.cumsum(np.r_[0.0, p])
    starts = np.arange(0, len(p) - w + 1, hop)
    e = 10 * np.log10((c[starts + w] - c[starts]) / w + 1e-20)
    k = int(np.argmax(e[:max(1, int(np.searchsorted(starts, samples(PEAK_MS))))]))
    low = k
    floor = np.percentile(e[k:], 5) + FLOOR_DB
    for i in range(k + 1, len(e)):
        if e[i] <= max(e[k] - decay_db, floor):
            return int(starts[i] + w)
        if e[i] < e[low]:
            low = i
        elif e[i] >= e[low] + rise_db and starts[i] - starts[k] >= samples(BURSTS_MS):
            return int(starts[low] + w)
    return len(p)


def cut(shot: np.ndarray) -> tuple[np.ndarray, int]:
    """shot (channels, n) faded out over FADE_MS from its decay_end (never
    before MIN_MS) and silent after; and where it is silent from."""
    end = max(samples(MIN_MS), decay_end(shot))
    fade = max(0, min(samples(FADE_MS), shot.shape[1] - end))
    out = shot.copy()
    out[:, end:end + fade] *= np.linspace(1.0, 0.0, fade, endpoint=False)
    out[:, end + fade:] = 0.0
    return out, min(shot.shape[1], end + fade)


def one_shots(x: np.ndarray, templates: list, events: dict[str, list[dict]], skip=(), held: dict | None = None,
              window_ms: float = WINDOW_MS, passes: int = PASSES,
              max_hits: int = MAX_HITS) -> dict[str, tuple[np.ndarray, dict]]:
    """{name: (one-shot, info)} for each template not in skip (echoes and
    views of another template: their hits are that one's). x: the drum stem,
    (channels, n) or mono; the one-shots are (n, channels), or mono for a
    mono stem, the sound's start where the template has it (PRE after the
    hit time, attack_s in). held: layers.explain's purified, {name: {other:
    {c, lag_ms}}}: the other sound name's template holds, at that level and
    lag; at each of its hits where the other has no hit of its own (one
    under a loud snare is not always found), that other is taken out there
    at c times the hit's gain. info: hits read (at most max_hits, drawn
    at random over the song with a fixed seed), length_s, and with_others:
    how many of the hits read had another sound within 15 ms (co-hits, held ones
    too). A template with no hit to read is left out."""
    mono_in = x.ndim == 1
    L = samples(window_ms)
    xm = np.atleast_2d(x).mean(axis=0)
    x = np.pad(np.atleast_2d(x), ((0, 0), (0, L)))  # a hit near the end reads silence after it
    n_ch, n = x.shape
    tps = [tp for tp in templates if tp.name not in set(skip)]
    hits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tp in tps:
        evs = [e for e in events.get(tp.name, []) if not e.get("semitones") and e["gain"] >= MIN_GAIN]
        if evs:
            st = placed_starts(xm, tp.audio, tp.band, np.array([e["t"] for e in evs]))
            hits[tp.name] = (st, np.array([e["gain"] for e in evs], float))
    names = sorted(hits, key=lambda k: -len(hits[k][0]))
    every = sorted((int(s), k, g) for k in names for s, g in zip(*hits[k]))
    near = samples(15)
    for k, under in (held or {}).items():
        for h, v in under.items():
            if k not in hits or h not in hits:
                continue
            lag = samples(v["lag_ms"])
            theirs = np.sort(hits[h][0])
            for s, g in zip(*hits[k]):
                i = np.searchsorted(theirs, s + lag)
                if not any(abs(int(theirs[j]) - s - lag) <= near for j in (i - 1, i) if 0 <= j < len(theirs)):
                    every.append((int(s + lag), h, v["c"] * g))
    every.sort()
    at = np.array([s for s, _, _ in every], dtype=int)
    shots: dict[str, np.ndarray] = {}
    ends: dict[str, int] = {}
    read: dict[str, list] = {}
    for k in names:
        read[k] = [(s, g) for s, g in zip(*hits[k]) if s >= 0]
        if len(read[k]) > max_hits:
            # a fixed-seed random draw over the song: memory and time stay bounded on a long one. Evenly
            # spaced, the step could be a whole bar (2,033 16ths: every 16th) and every hit read was the
            # downbeat's, another sound
            keep = np.sort(np.random.default_rng(0).choice(len(read[k]), max_hits, replace=False))
            read[k] = [read[k][i] for i in keep]
    for _ in range(passes):
        for k in names:
            read_ = read[k]
            rows = np.empty((len(read_), n_ch, L), np.float32)
            for r, (s, g) in enumerate(read_):
                seg = x[:, s:s + L].astype(np.float64)
                lo, hi = np.searchsorted(at, s - L + 1), np.searchsorted(at, s + L)
                for s2, k2, g2 in every[lo:hi]:
                    if (k2 == k and abs(s2 - s) <= near) or k2 not in shots:
                        continue
                    d = int(s2 - s)
                    a, b = max(0, d), min(L, d + ends[k2])  # a shot is silent past its end
                    if b > a:
                        seg[:, a:b] -= g2 * shots[k2][:, a - d:b - d]
                rows[r] = seg / g
            if len(read_):
                # cut where it has decayed before the others take it out: past that a median holds the hits
                # that always follow (the next 8th hat), and an uncut shot took them out of every sound
                # after it, twice where its own hits come that often
                shots[k], ends[k] = cut(np.median(rows, axis=0).astype(np.float64))
    out = {}
    for k, shot in shots.items():
        y = shot[:, :ends[k]]
        st = [s for s, _ in read[k]]
        others = np.array([s for s, k2, _ in every if k2 != k], dtype=int)
        with_others = int(sum(len(others) and np.min(np.abs(others - s)) <= near for s in st))
        info = {"hits": len(st), "with_others": with_others,
                "length_s": round(y.shape[1] / SR, 4), "channels": n_ch}
        out[k] = (y[0].astype(np.float32) if mono_in else y.T.astype(np.float32), info)
    return out
