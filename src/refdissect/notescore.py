"""Notes scored against a reference reading of a real song, note by note.

The checks a rebuild had (chroma per bar, the held share, an onset
correlation) cannot tell a right note from a wrong one of the same key:
MUAMMA's rebuilt strings read 0.91-0.98 on chroma per bar while the listener
heard wrong notes. This scores notes on a grid of 16ths against a reference
(`truth`): the bars of the song whose notes are known, because they were read
where the layer plays without the voice and repeat elsewhere.

A truth file:

    {"grid": {"bpm": 150.001, "phase": 0.0371},
     "patterns": {"A": {"required": [{"pitch": 61, "on": 2, "off": 4}, ...],
                        "dontcare": [{"pitch": 68, "on": 4, "off": 5}, ...]}, ...},
     "bars": {"A": [1, 5, 17], ...},
     "background": [49, 56, 61, 68, 73, 80]}

- `required`: a note that has to be there, in 16ths from its bar's start
  (`on` may be a fraction: the onset; the cells are the whole 16ths inside).
- `dontcare`: cells that are neither asked for nor counted wrong (a glide
  between two notes, a tail, a passage nobody could read).
- `background`: pitches that are neither asked for nor counted wrong anywhere
  (a drone whose voicing is not known). They are counted, as `background`.
  A pattern may carry its own list, used in its bars instead.

Scores (`score`):

- `recall`: of the required cells (pitch x 16th), the share a note of that
  pitch holds;
- `precision`: required cells held / (required cells held + wrong cells);
- `wrong`: the wrong cells by kind: `harmonic` (a partial 2-6 of a required
  note sounding then), `sub` (an octave, a twelfth or two octaves under one),
  `low` (under every required and background pitch), `other`;
- `onset`: precision, recall and F1 of note starts (same pitch, within
  `tol` 16ths of a required note's onset; a required note is matched once);
- `pieces`: the notes of its pitch a held required note is cut into, at the mean.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PARTIALS = (12, 19, 24, 28, 31)  # partials 2-6 over a fundamental, in semitones
SUBS = (12, 19, 24)


def from_beats(notes: list[dict], bpm: float) -> list[dict]:
    """[{pitch, start_time, duration}] in beats from the audio's start (melodic.json's sustained notes, a plan's)
    -> [{pitch, t, end}] in seconds."""
    b = 60.0 / bpm
    return [{"pitch": int(n["pitch"]), "t": n["start_time"] * b, "end": (n["start_time"] + n["duration"]) * b}
            for n in notes]


def from_basicpitch(notes: list[dict]) -> list[dict]:
    """A Basic Pitch worker's notes ({midi, start_s, end_s}) -> [{pitch, t, end}]."""
    return [{"pitch": int(n["midi"]), "t": n["start_s"], "end": n["end_s"]} for n in notes]


def _step(grid: dict) -> float:
    return 60.0 / float(grid["bpm"]) / 4


def cells(notes: list[dict], grid: dict, bar: int, steps: int = 16) -> dict[tuple[int, int], int]:
    """{(pitch, 16th of the bar): the number of notes holding it}: a note holds a 16th it sounds half of."""
    step = _step(grid)
    t0 = float(grid.get("phase", 0.0)) + (bar - 1) * steps * step
    out: dict[tuple[int, int], int] = {}
    for n in notes:
        a, z = (n["t"] - t0) / step, (n["end"] - t0) / step
        if z <= 0 or a >= steps:
            continue
        for i in range(max(0, math.floor(a)), min(steps, math.ceil(z))):
            if min(z, i + 1) - max(a, i) >= 0.5:
                out[(int(n["pitch"]), i)] = out.get((int(n["pitch"]), i), 0) + 1
    return out


def _span(n: dict) -> range:
    return range(math.ceil(n["on"] - 1e-9), math.floor(n["off"] + 1e-9))


def score(notes: list[dict], truth: dict, tol: float = 1.0, steps: int = 16) -> dict:
    """notes: [{pitch, t, end}] in seconds of the song. See the module's docstring."""
    grid, step = truth["grid"], _step(truth["grid"])
    everywhere = set(truth.get("background", ()))
    lowest = min([n["pitch"] for p in truth["patterns"].values() for n in p["required"]]
                 + [q for p in truth["patterns"].values() for q in p.get("background", everywhere)], default=0)
    hit = asked = 0
    wrong = {"harmonic": 0, "sub": 0, "low": 0, "other": 0}
    back = 0
    on_hit = on_asked = on_given = 0
    matched: set[int] = set()  # the notes (by index) whose start a required note took, over all bars
    owned: list[tuple[int, int, float, set, set]] = []  # per bar: its starts, for the count after the matching
    pieces: list[int] = []
    per_bar = {}
    for name, bars in truth["bars"].items():
        pat = truth["patterns"][name]
        background = set(pat.get("background", everywhere))
        req = {(n["pitch"], i) for n in pat["required"] for i in _span(n)}
        free = {(n["pitch"], i) for n in pat.get("dontcare", ()) for i in _span(n)}
        sounding: dict[int, set[int]] = {}
        for p, i in req:
            sounding.setdefault(i, set()).add(p)
        for bar in bars:
            got = cells(notes, grid, bar, steps)
            h = sum(1 for c in req if c in got)
            w = 0
            for (p, i) in got:
                if (p, i) in req or (p, i) in free:
                    continue
                if p in background:
                    back += 1
                    continue
                near = sounding.get(i, set()) | sounding.get(i - 1, set()) | sounding.get(i + 1, set())
                kind = ("harmonic" if any(p - q in PARTIALS for q in near) else
                        "sub" if any(q - p in SUBS for q in near) else "low" if p < lowest else "other")
                wrong[kind] += 1
                w += 1
            hit, asked = hit + h, asked + len(req)
            per_bar[bar] = {"recall": round(h / len(req), 3) if req else None, "wrong": w}
            # onsets
            t0 = float(grid.get("phase", 0.0)) + (bar - 1) * steps * step
            starts = [(j, int(n["pitch"]), (n["t"] - t0) / step) for j, n in enumerate(notes)
                      if -tol <= (n["t"] - t0) / step < steps + tol]
            for n in pat["required"]:
                on_asked += 1
                best = min(((abs(a - n["on"]), j) for j, p, a in starts
                            if p == n["pitch"] and j not in matched and abs(a - n["on"]) <= tol), default=None)
                if best:
                    matched.add(best[1])
                    on_hit += 1
                if n["off"] - n["on"] >= 4:
                    a0, z0 = t0 + n["on"] * step, t0 + n["off"] * step
                    k = sum(1 for m in notes if int(m["pitch"]) == n["pitch"] and m["t"] < z0 and m["end"] > a0)
                    if k:
                        pieces.append(k)
            # the bar's own starts: those nearest its 16ths (half a 16th before its line to half before the next)
            owned += [(j, p, a, background, free) for j, p, a in starts if -0.5 <= a < steps - 0.5]
    # a start that matched nothing counts against precision, once, in its own bar, but for one in a don't-care
    # cell or of a background pitch; matched over all bars first, so a start a required note of the next bar took
    # is not also counted here
    on_given = len(matched) + sum(
        1 for j, p, a, background, free in owned if j not in matched and p not in background
        and (p, min(steps - 1, max(0, math.floor(a + 0.5)))) not in free)
    w_all = sum(wrong.values())
    pr = on_hit / on_given if on_given else 0.0
    rc = on_hit / on_asked if on_asked else 0.0
    return {"bars": sum(len(b) for b in truth["bars"].values()),
            "recall": round(hit / asked, 3) if asked else None,
            "precision": round(hit / (hit + w_all), 3) if hit + w_all else None,
            "required_cells": asked, "held_cells": hit, "wrong_cells": w_all, "wrong": wrong,
            "background_cells": back,
            "onset": {"precision": round(pr, 3), "recall": round(rc, 3),
                      "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0,
                      "matched": on_hit, "asked": on_asked, "given": on_given},
            "pieces": round(sum(pieces) / len(pieces), 2) if pieces else None,
            "per_bar": per_bar}


def load_truth(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def line(name: str, s: dict) -> str:
    w = s["wrong"]
    prec = "-" if s["precision"] is None else f"{s['precision']:.2f}"  # no cell held, none wrong
    return (f"{name}: recall {s['recall']:.2f}, precision {prec} "
            f"({s['held_cells']}/{s['required_cells']} cells, {s['wrong_cells']} wrong: harmonic {w['harmonic']}, "
            f"sub {w['sub']}, low {w['low']}, other {w['other']}; background {s['background_cells']}); "
            f"onset F1 {s['onset']['f1']:.2f} (P {s['onset']['precision']:.2f}, R {s['onset']['recall']:.2f}); "
            f"pieces {s['pieces']}")
