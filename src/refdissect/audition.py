"""The notes read from a stem, for the ear: the stem on the left, the notes
as a plain tone on the right.

Whether a note is right is the listener's to say: MUAMMA's lead, read off
the stem's spectrum by hand, had a wrong note at the start of two bars of
four (the drone's C#4 taken for the lead's) and its changes a 16th or two
off; the listener heard it in one pass, and picked the right one of two
corrected readings in the next. What they confirmed is the reference
notescore.py scores against.

`write` makes, for a run of bars, `<name>_overlay.wav` (stereo: the stem
left, the notes right, for headphones) and `<name>_then.wav` (the stem, a
beep, the notes). The stem is high-passed (HIGHPASS_HZ): the bass that
bleeds into it is not what is asked about. The tone is a plain one (partials
1, 3 and 5), not the stem's sound: what is asked is the pitch and the place
of each note.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .grid import Grid

HIGHPASS_HZ = 180.0
LAYERS = ("line", "sustained", "notes")  # melodic.json's, of a stem


def tone(notes: list[dict], sr: int, n: int) -> np.ndarray:
    """notes ([{pitch, t, end}], seconds from the start of the n samples) as
    a plain tone, 12 ms fades."""
    out = np.zeros(n)
    fade = int(0.012 * sr)
    for note in notes:
        a, z = max(0, int(note["t"] * sr)), min(n, int(note["end"] * sr))
        if z - a <= 2 * fade:
            continue
        t = np.arange(z - a) / sr
        hz = 440.0 * 2 ** ((note["pitch"] - 69) / 12)
        s = sum(np.sin(2 * np.pi * hz * h * t) / h ** 1.5 for h in (1, 3, 5))
        s[:fade] *= np.linspace(0, 1, fade)
        s[-fade:] *= np.linspace(1, 0, fade)
        out[a:z] += s
    return out


def write(stem: str | Path, notes: list[dict], grid: Grid, bars: tuple[int, int], out: str | Path,
          name: str) -> dict:
    """The two files for bars (first, last; from 1) of the stem and of notes
    ([{pitch, t, end}] in seconds of the song). Returns their paths and the
    notes heard."""
    info = sf.info(str(stem))
    sr = info.samplerate
    if bars[0] < 1 or bars[1] < bars[0]:
        raise ValueError(f"bars {bars[0]}-{bars[1]}: first-last, from 1")
    t0, t1 = grid.phase + (bars[0] - 1) * grid.bar, grid.phase + bars[1] * grid.bar
    if t0 * sr >= info.frames:
        raise ValueError(f"bar {bars[0]} starts at {t0:.1f} s, after the end of {stem} ({info.frames / sr:.1f} s)")
    a, n = int(round(t0 * sr)), int(round((t1 - t0) * sr))
    x, _ = sf.read(str(stem), start=max(0, a), frames=n + min(0, a), always_2d=True)
    # the whole span, silence where the audio has none (a first bar line before its start, bars past its end): the
    # notes are placed from t0
    x = np.concatenate([np.zeros(max(0, -a)), x.mean(axis=1), np.zeros(max(0, n - max(0, -a) - len(x)))])
    x = sosfiltfilt(butter(4, HIGHPASS_HZ, "hp", fs=sr, output="sos"), x)
    x = 0.7 * x / (np.abs(x).max() + 1e-9)
    heard = [{"pitch": n["pitch"], "t": max(0.0, n["t"] - t0), "end": min(t1, n["end"]) - t0}
             for n in notes if n["end"] > t0 and n["t"] < t1]
    y = tone(heard, sr, len(x))
    y = 0.35 * y / (np.abs(y).max() + 1e-9)
    k = np.arange(int(0.15 * sr)) / sr
    gap = np.zeros(int(0.3 * sr))
    beep = np.concatenate([gap, 0.2 * np.sin(2 * np.pi * 1000 * k), gap])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"overlay": out / f"{name}_overlay.wav", "then": out / f"{name}_then.wav"}
    sf.write(paths["overlay"], np.stack([x, y], axis=1), sr)
    sf.write(paths["then"], np.concatenate([x, beep, y]), sr)
    return {"overlay": str(paths["overlay"]), "then": str(paths["then"]), "notes": len(heard)}


def layer_notes(melodic: dict, stem: str, layers=LAYERS) -> list[dict]:
    """The notes melodic.json holds for a stem ([{pitch, t, end}], seconds):
    its "line", its held layer ("sustained") and its own (its loop's where
    it plays one), those of `layers`."""
    unknown = [name for name in layers if name not in LAYERS]
    if unknown or not layers:
        raise ValueError(f"no layer {', '.join(unknown) or 'given'}: of {', '.join(LAYERS)}")
    beat = 60.0 / float(melodic["grid"]["bpm"])
    info = melodic.get("stems", {}).get(stem) or {}
    rows = {"line": (info.get("line") or {}).get("notes") or [],
            "sustained": ((melodic.get("sustained") or {}).get(stem) or {}).get("notes") or [],
            "notes": (info.get("loop") or {}).get("notes") or info.get("notes") or []}
    return [{"pitch": int(n["pitch"]), "t": n["start_time"] * beat, "end": (n["start_time"] + n["duration"]) * beat}
            for layer in layers for n in rows[layer]]


def run(work: str | Path, stem: str, bars: tuple[int, int], layers=LAYERS, out: str | Path | None = None,
        log=print) -> dict:
    """The files for a stem's notes of a work folder (melodic.json) in bars."""
    work = Path(work)
    if not (work / "melodic.json").is_file():
        raise ValueError(f"no melodic.json in {work}: run `refdissect melodic` on it first")
    melodic = json.loads((work / "melodic.json").read_text())
    g = melodic["grid"]
    grid = Grid(g["bpm"], g["phase"], g.get("beats_per_bar", 4), g.get("beat_unit", 4))
    path = Path(melodic["source"]["stems"]) / f"{stem}.wav"
    name = f"{stem}_{'+'.join(layers)}_bars{bars[0]}-{bars[1]}"
    made = write(path, layer_notes(melodic, stem, layers), grid, bars, out or work / "audition", name)
    log(f"audition: {stem} bars {bars[0]}-{bars[1]}, {made['notes']} notes of {', '.join(layers)}: "
        f"{made['overlay']} (the stem left, the notes right), {made['then']} (the stem, a beep, the notes)")
    return made
