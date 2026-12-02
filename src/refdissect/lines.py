"""A line over a held layer, read from the bars that repeat it.

A stem that holds a layer all song (sustained.through) is several parts in
one file: MUAMMA's `other` is a drone on C# and G#, a lead of one voice in a
4-bar loop (G#4 | A4 D#4 | G#4 | A4 F#4, in 24 of its 107 bars), an arpeggio
in 7 bars and more. Split by how long a sound holds (held.py) and transcribed
note by note, the lead landed on both tracks: scored against the lead and the
arpeggio as the listener confirmed them (notescore.py, 31 bars), the held and
the short notes together held 0.63 of the cells at precision 0.72 with 112
wrong cells, a held note cut into 2.2 pieces, onset F1 0.22. Basic Pitch's
own notes, at any of 48 settings of level and thresholds, reached onset F1
0.37 at most.

What is read here instead, from Basic Pitch's note posterior alone:

- the posterior per 16th (`per_step`);
- the pitches that sound in most bars (`static`): the drone's, left to the
  held layer's track;
- the bars that play the same thing (`classes`): those whose posterior over
  the other pitches is alike. Its notes are too thin to tell (as notes,
  melodic.song_period found no loop: 0.106); the posterior per 16th is not;
- each bar's posterior replaced by the median over its class (`consensus`):
  what one bar hides (a vocal, the drums, the separation's holes) the others
  show;
- one line over the rest (`decode`): a pitch or a rest per 16th, the path
  with the most posterior, each change of pitch costing a little.

MUAMMA, the lead's 24 bars: 0.80 of the cells at precision 0.99, every held
note in one piece, onset F1 0.66 (without the class median 0.77 / 0.92 /
0.58).

Two more readings, from what the listener said of the first:

- a line is kept only where its class is heard in a bar without the vocal
  (`clear_bars`, `read`): the verses read notes there that are, to the
  listener, the echo of other sounds;
- the stem's own notes are the plucks its bars repeat (`plucks`, from the
  onset posterior), not Basic Pitch's notes of what the held part leaves:
  the arpeggio, two of whose three pitches are the drone's.

And two from how a song is arranged: a part plays in bars in a row
(`in_runs`: what was read in a bar alone, all of it under the vocal, is
left out), and a note that swells in is written from where its pitch starts
to sound in its bar (`read`).

With these, the held notes kept where their pitch holds 0.15 of the song or
more, and the fragments of the line taken out of the other tracks
(`fragments`, `not_held`), the plan's three tracks over all 31 bars: 0.89
of the cells at precision 0.96, 15 wrong cells, onset F1 0.76, a held note
in 1.06 pieces (before: 0.59 / 0.68, 127 wrong, 0.21, 2.09); the lead 0.90
at 1.00, the arpeggio 0.83 at 0.82 (0.10 before; its wrong cells are a C5
read with each C#5: taking the weaker of two onsets a semitone apart took
the C#5 as often, 0.67). In 4 bars of a verse where the listener hears no
note over the drone, the notes and the line hold none (29 before).

Measured on one song, whose reference the thresholds below were set by. A
first version classed the bars by the stem's spectrum (CQT peaks per 16th,
average linkage at 0.6): the same lead at 0.6, half of it lost at 0.5 (bars
with the lead voting with bars without). By the posterior the lead reads
the same from 0.4 to 0.6.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .basicpitch import MIDI_OFFSET, block_times
from .grid import Grid

AGREE = 0.5  # bars whose posterior is this alike (cosine, average linkage) play the same thing
FLOOR = 0.1  # posterior under this is no evidence of a note (Basic Pitch's floor between notes)
MIN_BARS = 3  # a class votes with this many bars
ON = 0.2  # a pitch sounds in a 16th at this posterior
STATIC_SHARE = 0.5  # a pitch that sounds in over this share of the bars where anything does is held all song
CHANGE = 0.2  # what a change of pitch (or to and from a rest) costs the line, in posterior
MIN_STEPS = 2  # a note of the line lasts this many 16ths
HELD_SHARE = 0.15  # a held note's pitch holds this share of the song's 16ths, or it is not the held layer's
MIN_RUN = 3  # a part plays in this many bars in a row at least
CLEAR_DB = 15.0  # a bar where the vocal stem lies this far under where it sings has no vocal
SILENT_DB = -60.0  # a vocal stem under this where it is loudest never sings
FLOOR_DB = -80.0  # a bar's level is not read under this (a bar past the audio's end)
PLUCK = 0.5  # a pluck: the class's onset posterior peaks at this or more (MUAMMA's arpeggio: lost at 0.55)
PLUCK_STEPS = 2  # how long a pluck's note is written (its length is not read)
PLUCK_OWN = 0.25  # a class plucks when this share of its plucks is at pitches the held layer does not hold
PLUCK_AGREE, PLUCK_FLOOR = 0.4, 0.2  # the classes of the onsets (classes' agree and floor)
PLUCK_RANGE = (48, 96)
JOIN_BEATS = 0.5  # held notes of one pitch this close (two 16ths) are one
# a note this far over one of the line's is its fragment: a semitone either way (a glide), or a partial 2-6
FRAGMENT = (-1, 0, 1, 12, 19, 24, 28, 31)


def classes(P: np.ndarray, columns: list[int], spb: int, agree: float = AGREE, floor: float = FLOOR) -> list[int]:
    """Each bar's class: the bars whose posterior over `columns` (16th x
    pitch, in order, what lies under `floor` taken as nothing) is alike, by
    average linkage on its cosine. A bar that reads nothing there is a class
    of its own. MUAMMA: from 0.4 to 0.6 the lead reads the same (0.80 of its
    cells at precision 0.98-0.99); at 0.3 bars of the lead vote with bars
    without it (0.72 / 0.90)."""
    n_bars = len(P) // spb
    if n_bars < 1 or not columns:
        return [-(b + 1) for b in range(n_bars)]
    F = np.clip(P[:n_bars * spb][:, columns] - floor, 0, None).reshape(n_bars, -1).astype(np.float64)
    norm = np.linalg.norm(F, axis=1)
    lab = -np.arange(1, n_bars + 1)  # alone, until it is clustered
    some = np.flatnonzero(norm > 1e-6)
    if len(some) >= 2:
        F = F[some] / norm[some, None]
        lab[some] = fcluster(linkage(F, "average", metric="cosine"), 1 - agree, "distance")
    return [int(v) for v in lab]


def per_step(note_pg: np.ndarray, grid: Grid, n_bars: int, time_scale: float = 1.0) -> np.ndarray:
    """Basic Pitch's note posterior (frames x 88, as the worker saves it) as
    its mean per 16th: (n_bars * steps_per_bar, 88). time_scale: the
    worker's, where it moved the stem onto A440."""
    times = block_times(note_pg.shape[0]) * time_scale
    n = n_bars * grid.steps_per_bar
    out = np.zeros((n, note_pg.shape[1]), dtype=np.float32)
    edges = np.searchsorted(times, grid.phase + np.arange(n + 1) * grid.step)
    for i in range(n):
        if edges[i + 1] > edges[i]:
            out[i] = note_pg[edges[i]:edges[i + 1]].mean(axis=0)
    return out


def consensus(P: np.ndarray, labels: list[int], spb: int,
              min_bars: int = MIN_BARS) -> tuple[np.ndarray, list[list[int]]]:
    """Each bar's posterior replaced by the median over the bars of its
    class, in the classes of min_bars or more; and those classes (bars from
    1). A bar of a smaller class keeps its own."""
    out = P.copy()
    used = []
    for c in sorted(set(labels)):
        bars = [b for b, v in enumerate(labels) if v == c]
        if len(bars) < min_bars:
            continue
        med = np.median([P[b * spb:(b + 1) * spb] for b in bars], axis=0)
        for b in bars:
            out[b * spb:(b + 1) * spb] = med
        used.append([b + 1 for b in bars])
    return out, sorted(used)


def static(P: np.ndarray, spb: int, on: float = ON, share: float = STATIC_SHARE) -> dict[int, float]:
    """The pitches (MIDI) held all song: those that sound (2 16ths or more)
    in over `share` of the bars where anything sounds, with that share.
    MUAMMA: C#3 G#3 C#4 C#5 G#5 in 0.58-0.81 of the bars, the next (E5, G#4
    and C#6) in 0.40-0.42. Counted in bars, not 16ths: a line that holds one
    pitch for a bar of its two-bar loop is in half the bars, and not over."""
    n_bars = len(P) // spb
    if n_bars < 1:
        return {}
    sounds = (P[:n_bars * spb] > on).reshape(n_bars, spb, -1)
    bars = sounds.any(axis=(1, 2))
    if not bars.any():
        return {}
    s = (sounds.sum(axis=1) >= 2)[bars].mean(axis=0)
    return {int(i) + MIDI_OFFSET: round(float(v), 3) for i, v in enumerate(s) if v > share}


def decode(P: np.ndarray, columns: list[int], rest: float = ON, change: float = CHANGE) -> list[int | None]:
    """One line through P: per 16th one of `columns` or a rest (None), the
    path with the most posterior (a rest counts `rest`), a change costing
    `change`."""
    if not len(P) or not columns:
        return [None] * len(P)
    X = np.concatenate([P[:, columns], np.full((len(P), 1), rest)], axis=1).astype(np.float64)
    n, k = X.shape
    best = X[0].copy()
    back = np.zeros((n, k), int)
    for i in range(1, n):
        j = int(best.argmax())
        move = best[j] - change
        back[i] = np.where(best >= move, np.arange(k), j)
        best = np.maximum(best, move) + X[i]
    path = [int(best.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    return [columns[j] if j < k - 1 else None for j in reversed(path)]


def clear_bars(vocal: np.ndarray, sr: int, grid: Grid, n_bars: int, under_db: float = CLEAR_DB) -> set[int] | None:
    """The bars (from 1) where the vocal stem (mono) does not sing: their
    level under_db or more under that of the bars where it does. None where
    it never sings, and where it sings in every bar (nothing to tell by).
    MUAMMA: it sings at -14 to -26 dB in bars 8-98 and lies at -32 to -53 in
    1-7 and 99-107. Known limit: a vocal whose verses lie 16-20 dB or more
    under its chorus, in most of the bars, with few bars without it (verses
    at -30 dB in 34 bars of 40, a chorus at -12 in 4): the verses read as
    bars without it, and a line read under them is kept."""
    y = np.asarray(vocal, dtype=np.float64)
    level = np.full(n_bars, -120.0)
    for b in range(n_bars):
        a, z = (max(0, int((grid.phase + k * grid.bar) * sr)) for k in (b, b + 1))
        if z > a and a < len(y):
            level[b] = 10 * np.log10(np.mean(y[a:z] ** 2) + 1e-12)
    level = np.maximum(level, FLOOR_DB)
    top = float(level.max(initial=FLOOR_DB))
    if top < SILENT_DB:
        return None
    # where it sings: the bars in the upper half (dB) between its quietest tenth and its loudest bar, at their
    # median. Not the loudest bar's level (a chorus 16 dB over the verses made every verse a bar without it) nor
    # a percentile of all bars (the bleed's level, under a vocal that sings in a tenth of them)
    sings = float(np.median(level[level >= (np.percentile(level, 10) + top) / 2]))
    # none: it sings in every bar, and no bar can tell its echo from the stem's own
    return {b + 1 for b in range(n_bars) if level[b] <= sings - under_db} or None


def _own(labels: list[int], clear: set[int] | None, min_bars: int = MIN_BARS) -> set[int]:
    """The bars (from 1) whose class is heard without the vocal: every bar
    of a class of min_bars or more with a bar in `clear`, and the clear bars
    themselves. All of them when clear is None (no vocal stem)."""
    if clear is None:
        return set(range(1, len(labels) + 1))
    out = set(clear)
    for c in set(labels):
        bars = {b + 1 for b, v in enumerate(labels) if v == c}
        if len(bars) >= min_bars and bars & clear:
            out |= bars
    return out


def in_runs(bars, min_run: int = MIN_RUN) -> set[int]:
    """Those of `bars` that lie in a run of min_run bars in a row or more: a
    part plays for a stretch of the song. MUAMMA: the lead's bars come in
    runs of 6 and the arpeggio's in one of 7; what else was read (a line in
    bars 24, 40, 44, 50, 53, 97 and 106, plucks in 13, 15, 54 and 94) stood
    alone, under the vocal, where the listener hears no part."""
    keep: set[int] = set()
    run: list[int] = []
    for b in [*sorted(set(bars)), None]:
        if run and b is not None and b == run[-1] + 1:
            run.append(b)
            continue
        if len(run) >= min_run:
            keep |= set(run)
        run = [b] if b is not None else []
    return keep


def read(note_pg: np.ndarray, grid: Grid, n_bars: int, time_scale: float = 1.0,
         clear: set[int] | None = None) -> dict:
    """The line in a stem's note posterior (the worker's, with its
    time_scale) over n_bars bars: {notes: [{t, end, pitch, amplitude (its
    mean posterior), onset, bend}] in seconds, static: {pitch: share},
    classes: the classes of bars that voted, bars: the bars (from 1) the
    line plays in, withheld: the bars whose notes were not kept}. A note
    is kept in the bars that come in runs (in_runs). One held over bar
    lines plays in each of its bars, and is kept whole where one of them is
    (so a single note of three bars is a run by itself).

    clear: the bars (from 1) where no vocal sings. With it a note is kept
    only in a bar whose class has such a bar (or that is one): what is read
    only under the vocal may be its echo in this stem. MUAMMA: an E5 held
    for half a bar in 8 bars of the verse, as strong in the posterior (0.25,
    the lead's 0.34), in level and at its onset as the lead's notes, is to
    the listener "the echo of other sounds"; its class has no bar without
    the vocal, the lead's three have (bars 1-6, 99-104)."""
    spb = grid.steps_per_bar
    if n_bars < 1:
        return {"notes": [], "static": {}, "classes": [], "bars": [], "withheld": []}
    P = per_step(note_pg, grid, n_bars, time_scale)
    held = static(P, spb)
    # the line lies over the held layer: no pitch of it, none under its lowest (MUAMMA: the 808's bleed read there)
    floor = min(held, default=0)
    columns = [c for c in range(P.shape[1]) if c + MIDI_OFFSET not in held and c + MIDI_OFFSET > floor]
    labels = classes(P, columns, spb)
    M, used = consensus(P, labels, spb)
    own = _own(labels, clear)
    path = decode(M, columns)
    spans = []
    i = 0
    while i < len(path):
        if path[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < len(path) and path[j + 1] == path[i]:
            j += 1
        if j - i + 1 >= MIN_STEPS:
            spans.append([i, j, path[i]])
        i = j + 1
    # a note that swells in starts under what a rest counts: it reaches back through the rest before it, within
    # its bar, while its pitch is the strongest there (MUAMMA's G#4, from the bar's start to the listener and
    # read from its 6th 16th: the lead's cells held 0.84 -> 0.90)
    for k, (i, _, c) in enumerate(spans):
        first = max(spans[k - 1][1] + 1 if k else 0, i // spb * spb)
        while i > first and M[i - 1, c] > FLOOR and M[i - 1, c] >= M[i - 1, columns].max():
            i -= 1
        spans[k][0] = i
    # a note plays in every bar it sounds in (one held over a bar line in both), and is kept where one of them is
    over = [set(range(i // spb + 1, j // spb + 2)) for i, j, _ in spans]
    played = set().union(*over) if over else set()
    kept = in_runs(played & own)
    notes, bars = [], set()
    for (i, j, c), in_bars in zip(spans, over):
        if not in_bars & kept:
            continue
        bars |= in_bars
        t = max(0.0, grid.phase + i * grid.step)  # a first bar line before the audio's start (a negative phase)
        notes.append({"t": round(t, 4), "end": round(grid.phase + (j + 1) * grid.step, 4), "pitch": c + MIDI_OFFSET,
                      "amplitude": round(float(M[i:j + 1, c].mean()), 4), "onset": 0.0, "bend": []})
    return {"notes": notes, "static": held, "classes": used, "bars": sorted(bars), "withheld": sorted(played - bars)}


def onsets_per_step(onset_pg: np.ndarray, grid: Grid, n_bars: int, time_scale: float = 1.0) -> np.ndarray:
    """Basic Pitch's onset posterior as its maximum around each 16th's line
    (half a 16th either way): (n_bars * steps_per_bar, 88). The mean over
    the 16th after the line, as per_step's, read MUAMMA's arpeggio a 16th
    early in places (0.42 of its cells for 0.83)."""
    times = block_times(onset_pg.shape[0]) * time_scale
    n = n_bars * grid.steps_per_bar
    out = np.zeros((n, onset_pg.shape[1]), dtype=np.float32)
    edges = np.searchsorted(times, grid.phase + (np.arange(n + 1) - 0.5) * grid.step)
    for i in range(n):
        if edges[i + 1] > edges[i]:
            out[i] = onset_pg[edges[i]:edges[i + 1]].max(axis=0)
    return out


def plucks(onset_pg: np.ndarray, grid: Grid, n_bars: int, held: dict[int, float] | set[int],
           time_scale: float = 1.0) -> dict:
    """The plucks over a held layer, from the bars that repeat them: the
    onset posterior per 16th (onsets_per_step), the bars classed by it, each
    class's median, and a note of PLUCK_STEPS where it peaks at PLUCK or
    more. Only in a class of MIN_BARS bars or more (a pluck read in one bar
    alone is not written: precision 0.41 so, 0.83 from the class), and only
    where PLUCK_OWN of the class's plucks are at pitches the held layer
    (`held`) does not hold: its own pitches pulse with the drums' ducking
    and read as onsets (MUAMMA's verses: C#5 and G#5 on three 16ths of every
    bar, to the listener not there), and a class with nothing else is that.
    And only in the bars that come in runs (in_runs).
    Returns {notes: [{t, end, pitch, amplitude, onset, bend}], classes: the
    classes that pluck (bars from 1)}.

    MUAMMA's arpeggio (bars 82-88, C#4 G#4 C#5 in 8ths, confirmed by ear):
    0.83 of its cells at precision 0.82, onset F1 0.83; the notes Basic
    Pitch decodes held 0.10. The threshold is close: at 0.55 it reads a
    third of it. And the classes are of the whole onset map: a pulse as
    strong as the plucks in every bar would put the bars with the plucks
    and those without in one class, and its median would lose them."""
    spb = grid.steps_per_bar
    if n_bars < 1:
        return {"notes": [], "classes": []}
    O = onsets_per_step(onset_pg, grid, n_bars, time_scale)
    columns = list(range(PLUCK_RANGE[0] - MIDI_OFFSET, PLUCK_RANGE[1] - MIDI_OFFSET + 1))
    labels = classes(O, columns, spb, PLUCK_AGREE, PLUCK_FLOOR)
    notes, used = [], []
    for c in sorted(set(labels)):
        bars = [b for b, v in enumerate(labels) if v == c]
        if len(bars) < MIN_BARS:
            continue
        med = np.median([O[b * spb:(b + 1) * spb] for b in bars], axis=0)
        found = [(i, m) for m in columns for i in range(spb)
                 if med[i, m] > PLUCK and med[i, m] >= med[i - 1 if i else 0, m]
                 and (i + 1 >= spb or med[i, m] > med[i + 1, m])]
        if not found or np.mean([m + MIDI_OFFSET not in held for _, m in found]) < PLUCK_OWN:
            continue
        used.append(([b + 1 for b in bars], found, med))
    runs = in_runs([b for bars, _, _ in used for b in bars])  # the classes together: a 2-bar figure is two
    kept = []
    for bars, found, med in used:
        bars = [b for b in bars if b in runs]
        if not bars:
            continue
        kept.append(bars)
        for b in bars:
            for i, m in found:
                at = grid.phase + ((b - 1) * spb + i) * grid.step
                t = max(0.0, at)  # a first bar line before the audio's start
                notes.append({"t": round(t, 4), "end": round(at + PLUCK_STEPS * grid.step, 4), "pitch": m + MIDI_OFFSET,
                              "amplitude": round(float(med[i, m]), 4), "onset": round(float(med[i, m]), 4),
                              "bend": []})
    return {"notes": sorted(notes, key=lambda n: (n["t"], n["pitch"])), "classes": sorted(kept)}


def fragments(notes: list[dict], line: list[dict], relations=FRAGMENT, keep=()) -> list[int]:
    """The indices of `notes` that are the line's again: for half their
    length or more a note of the line sounds a `relations` interval under
    them (the same pitch, a semitone off, a partial). Both in beats
    (start_time, duration). keep: pitches that are never the line's (the
    held layer's own: a drone's G#5 an octave over the line's G#4 is the
    drone, and taken out it left the drone a hole in every bar of the
    line)."""
    out = []
    for i, n in enumerate(notes):
        if n["pitch"] in keep:
            continue
        a, z = n["start_time"], n["start_time"] + n["duration"]
        over = sum(max(0.0, min(z, m["start_time"] + m["duration"]) - max(a, m["start_time"]))
                   for m in line if n["pitch"] - m["pitch"] in relations)
        if over >= 0.5 * (z - a):
            out.append(i)
    return out


def not_held(notes: list[dict], n_steps: int, share: float = HELD_SHARE, step_beats: float = 0.25) -> list[int]:
    """The indices of the held notes whose pitch holds under `share` of the
    song's 16ths: not the layer held all song (MUAMMA: C#3 G#3 C#4 G#4 C#5
    G#5 hold 0.21-0.45; C#6, D#5, E5 and 20 more 0.09 and under, 86 wrong
    cells in the bars whose notes are known)."""
    held: dict[int, float] = {}
    for n in notes:
        held[n["pitch"]] = held.get(n["pitch"], 0.0) + n["duration"] / step_beats
    return [i for i, n in enumerate(notes) if held[n["pitch"]] < share * max(1, n_steps)]


def joined(notes: list[dict], gap_beats: float = JOIN_BEATS) -> list[dict]:
    """Held notes (beats: start_time, duration) of one pitch joined where
    the gap between them is gap_beats or less: a tone held all song is cut
    where it dips (MUAMMA's 405 held notes: 344 so). Not scored: the drone's
    notes are not in the reference."""
    out: list[dict] = []
    last: dict[int, dict] = {}
    for n in sorted(notes, key=lambda n: n["start_time"]):
        p = last.get(n["pitch"])
        if p is not None and n["start_time"] - (p["start_time"] + p["duration"]) <= gap_beats + 1e-6:
            end = max(p["start_time"] + p["duration"], n["start_time"] + n["duration"])
            p["duration"] = round(end - p["start_time"], 4)
            p["velocity"] = max(p.get("velocity", 0), n.get("velocity", 0))
            continue
        last[n["pitch"]] = m = dict(n)
        out.append(m)
    return out
