"""An 808 voice fitted to a reference: sine + pitch drop + envelope + drive.

    f(t)   = f_end + (f_start - f_end) * exp(-t / glide)
    amp(t) = (1 - exp(-t / attack)) * exp(-t / decay)
    y(t)   = tanh(drive * (amp(t) * sin(phase + 2*pi*integral f) + asym)) - tanh(drive * asym)

Everything a producer would set on Operator/Simpler plus Saturator. The fit
(differential evolution, about half a minute to a minute and a half) scores a candidate the
way the comparison does: waveform match in the 808 band, plus harmonics
(the grit) and the loudness envelope. Scored on the waveform alone, the fit
gets the highest correlation and loses the distortion entirely (harmonics
25 dB off on PIRAMIT): you get what you measure.

One exponential falls too fast: the suite's 808s hold 100 cents or so over
their settled pitch until 150-200 ms, where the fitted drop (bass_low-1:
25.9 semitones, 19 ms) has long settled. tracked_shot() makes the one-shot
with the template's own periods instead: the fitted voice's envelope, drive
and attack, its pitch crossing zero where the template's does
(periods(), from bass808's pitch curve) until the drop has settled, laid
out as the template is (it attacks where the template does after its
onset, so the periods play where the template's do).
"""

from __future__ import annotations

import functools
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import differential_evolution, least_squares

from .audio import PRE, SR, attack_time, band, samples
from .cache import keep, kept, key
from .describe import envelope_db, harmonics, mel_distance
from .xcorr import ncc

NAMES = ("f_end_hz", "f_start_hz", "glide_ms", "decay_s", "attack_ms", "drive", "asym", "phase", "skew", "grit")
BOUNDS = [(25, 60), (25, 120), (2, 200), (0.1, 6), (0.3, 200), (0.1, 8), (-0.6, 0.6), (0, 2 * np.pi)]
# the grittier voice (fit's grit=True): the drive's asymmetry (the positive half driven by drive * (1 + skew),
# the negative by drive * (1 - skew)) and the weight of the upper-harmonic term (harmonics UPPER, the 6th at
# grit of the fundamental, each further one at grit * 6 / n: Operator's partials), and how much more the
# fit's loss weighs harmonics 6-12 (UPPER_WEIGHT, on top of the 0.1 every harmonic has). Fitted on top of the
# plain fit, searching again only GRIT_FREE: the pitch and the drop stay the plain fit's
GRIT_BOUNDS = [(-0.8, 0.8), (0.0, 0.1)]
UPPER, UPPER_WEIGHT = range(6, 13), 0.1
GRIT_FREE = ("drive", "asym", "skew", "grit")
# tracked_shot(): the template's periods are followed until its drop has settled, SETTLED_CENTS or less from
# its settled pitch for SETTLED_S (the suite's 808s stay within 5 cents of it from 0.14-0.98 s on:
# scenarios.pitch_curve), then the pitch eases there over EASE_S; the crossings the reader takes off the voice
# are moved onto the template's in up to ROUNDS rounds, and within STEADY_S of them a round is final; a voice
# whose crossings stay more than WORST_S off them is not kept (one_shot's then)
SETTLED_CENTS, SETTLED_S, EASE_S, ROUNDS, STEADY_S, WORST_S = 5.0, 0.1, 0.05, 3, 5e-5, 5e-4
# an 808's own drop only falls: where the template's curve reads RISE_CENTS or more over its lowest point
# since, its periods up to the first crossing past which it never does again (and one more: the rise peaks
# inside it) are pooled into periods that never shorten (_pooled), so the cycles and every crossing past the
# rise stay the template's. Of the suite's 96 templates 12 rise that much, by 106-456 cents at 50-80 ms,
# where a kick plays (11 of them are one 808's on htdemucs, whose truth falls from 995 to 67 cents over
# 0-80 ms); 9 others rise 54-88 cents, among them a 58-cent hold at 140-170 ms that a 50-cent line would
# take out (that run's plan |cents| 1.9 -> 15.1). On the 12 (the plan's rendered 808 against the truth's
# 808 stem, notes of two periods or more: mean frequency over their read window), followed as they rise
# the one-shots read a median 5.3 cents from the truth, with the fitted drop played up to the rise 6.1,
# pooled 2.1; their waveform NCC against the template 0.9020, 0.8465, 0.9025 (median)
RISE_CENTS = 100.0
# the one-shot is laid out as the template is: it starts at the template's onset and attacks
# (audio.attack_time, 808 band) where the template attacks after it (bass808.json attack_ms less PRE: -4.5 to
# +47 ms on the suite's runs, where the fitted voices attack 0-13 ms after their own start). A voice that
# attacks late starts up to EARLIEST_S before the one-shot (its head left out, the one-shot faded in over
# FADE_IN_S); one that attacks early plays at QUIET of its level until a rise of RISE_S puts the attack there
# (the stems' 808 sits at 13-35 % of its peak before a late attack); either within ATTACK_TOL of the closest
# attack the search finds. QUIET holds a late attack only while the quiet head stays under 30 % of the level
# after the rise, where audio.attack_time puts an attack: a voice that decays fast and is barely driven has
# fallen so far by then that its head passes that first, and nothing falls back (pitch_track attack_ms records
# where it landed). Synthetic, a template attacking 45.6 ms in: a voice of decay_s 0.1 and drive 0.1 or 0.5
# attacks 5.7 or 4.5 ms early, of drive 4.0 0.3 ms; the suite's fitted voices (drive 1.50 or more, decay_s
# 0.16 or more) put its latest attack, 46.7 ms in, 0.5 ms early
FADE_IN_S, EARLIEST_S, QUIET, RISE_S, ATTACK_TOL = 5e-4, 0.05, 0.2, 0.002, 2.5e-4
# the fit's loss on two threads where REFDISSECT_THREADS (match's, library.THREADS) is over 1: a second one
# makes the voice's attack and decay while this one makes its phase, then its harmonics and loudness envelope
# while this one filters it and correlates it with the reference. numpy's and scipy's transforms, filters and
# array functions let the other thread run, and each number is computed as on one thread: the same losses, so
# the same fit. On v1-1, one process: a candidate 1.80 -> 1.08 ms (1.77 on one thread, made in place: _sound),
# the fit 44.1 -> 26.7 s
SECOND = max(1, int(os.environ.get("REFDISSECT_THREADS", "4"))) > 1
_local = threading.local()  # .second: set in the second thread itself


def _mark_second() -> None:
    _local.second = True


@functools.cache
def _second() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(1, thread_name_prefix="refdissect-fit", initializer=_mark_second)


def _two() -> bool:
    """Whether to hand work to the second thread: SECOND, and not called
    from that thread (it would wait on itself; then all of it runs here)."""
    return SECOND and not getattr(_local, "second", False)


def _made(x):
    """An array, or what a Future of one gives once it is done."""
    return x if isinstance(x, np.ndarray) else x.result()


@dataclass
class Params:
    f_end_hz: float
    f_start_hz: float
    glide_ms: float
    decay_s: float
    attack_ms: float
    drive: float
    asym: float
    phase: float
    skew: float = 0.0
    grit: float = 0.0

    @classmethod
    def of(cls, v) -> Params:
        return cls(*[float(x) for x in v])

    @property
    def gritty(self) -> bool:
        return bool(self.skew or self.grit)

    def to_dict(self) -> dict:
        """Rounded; skew and grit only where the voice has them (the plain voice's eight numbers as before)."""
        d = {k: round(v, 4) for k, v in asdict(self).items()}
        return d if self.gritty else {k: v for k, v in d.items() if k not in ("skew", "grit")}

    @property
    def glide_semitones(self) -> float:
        return float(12 * np.log2(self.f_start_hz / self.f_end_hz))


@functools.lru_cache(maxsize=8)
def _times(n: int) -> np.ndarray:
    """The sample times of n samples (s), made once per length (read-only):
    the fit's every candidate is as long."""
    t = np.arange(n) / SR
    t.setflags(write=False)
    return t


@functools.lru_cache(maxsize=8)
def _before(n: int) -> np.ndarray:
    """-_times(n), negated once (read-only): the exponents' numerators."""
    t = -_times(n)
    t.setflags(write=False)
    return t


def _drop_hz(p: Params, t: np.ndarray, ratio: float = 1.0, neg: np.ndarray | None = None) -> np.ndarray:
    """The fitted pitch (Hz) at times t, moved by ratio (neg: -t, if at hand)."""
    # in place, and no product by a ratio of 1: the same numbers, fewer passes (the fit's every candidate)
    f = np.exp((-t if neg is None else neg) / (p.glide_ms / 1000))
    f *= p.f_start_hz - p.f_end_hz
    f += p.f_end_hz
    if ratio != 1.0:
        f *= ratio
    return f


def _envelope(p: Params, neg: np.ndarray) -> np.ndarray:
    """The voice's envelope at times -neg: its attack, then its decay."""
    amp = np.exp(neg / (p.attack_ms / 1000))
    np.subtract(1, amp, out=amp)
    amp *= np.exp(neg / p.decay_s)
    return amp


def _shaped(p: Params, amp, osc):
    """The drive on amp x osc, less its value at silence (_sound's)."""
    if not p.gritty:
        return np.tanh(p.drive * (amp * osc + p.asym)) - np.tanh(p.drive * p.asym)

    def shape(u):
        return np.tanh(p.drive * u * (1 + p.skew * np.sign(u)))
    return shape(amp * osc + p.asym) - shape(p.asym)


def _dc(p: Params, amp: np.ndarray, points: int = 257, phases: int = 512) -> np.ndarray:
    """The DC the drive adds at envelope amp: the shaped oscillator's mean
    over a cycle at `points` levels, interpolated. Zero at
    silence; the drive's asymmetry (asym, skew) makes it, as a Saturator's
    does, and its offset at silence held through the loud part. İÇERİYE's
    one-shot (drive 7.76, asym -0.022) averaged 0.103 over whole periods in
    30-300 ms without it, 0.0025 with it. The fit scores candidates without
    it (its NCC is read in the 808 band, which leaves DC out): the same
    Params, the same fit."""
    theta = 2 * np.pi * np.arange(phases) / phases
    osc = np.sin(theta)
    if p.grit:
        osc = osc + p.grit * sum(6 / n * np.sin(n * theta) for n in UPPER)
    top = float(np.max(amp)) if len(amp) else 0.0
    levels = np.linspace(0.0, top or 1.0, points)
    means = _shaped(p, levels[:, None], osc[None, :]).mean(axis=1)
    return np.interp(amp, levels, means)


def _sound(p: Params, t: np.ndarray, phi: np.ndarray, neg: np.ndarray | None = None, amp=None,
           dc_free: bool = False) -> np.ndarray:
    """The voice at phase phi (radians) at times t: its envelope and drive,
    peak-normalized (neg: -t; amp: its envelope made already, or a Future
    of it, waited for once the oscillator is made). dc_free: less the DC
    the drive adds at each level of the envelope (_dc; the one-shots, not
    the fit's candidates)."""
    if amp is None:
        amp = _envelope(p, -t if neg is None else neg)
    if not p.gritty:
        y = np.sin(phi)
        y *= _made(amp)
        y += p.asym
        y *= p.drive
        np.tanh(y, out=y)
        y -= np.tanh(p.drive * p.asym)
    else:  # the upper harmonics added to the oscillator, then the drive, asymmetric
        osc = np.sin(phi)
        if p.grit:
            osc = osc + p.grit * sum(6 / n * np.sin(n * phi) for n in UPPER)
        y = _shaped(p, _made(amp), osc)
    if dc_free:
        y -= _dc(p, _made(amp))
    y /= np.max(np.abs(y)) or 1.0
    return y.astype(np.float32)


def voice(p: Params, seconds: float, pitch_hz: float | None = None, dc_free: bool = False) -> np.ndarray:
    """The voice, peak-normalized; pitch_hz moves the whole pitch curve (the
    drop keeps its size in semitones); dc_free: _sound's."""
    n = int(seconds * SR)
    t, neg = _times(n), _before(n)
    # the envelope on the second thread while this one makes the phase (_two)
    amp = _second().submit(_envelope, p, neg) if _two() else None
    phi = np.cumsum(_drop_hz(p, t, (pitch_hz / p.f_end_hz) if pitch_hz else 1.0, neg))
    phi *= 2 * np.pi
    phi /= SR
    phi += p.phase
    return _sound(p, t, phi, neg, amp, dc_free)


def laid_out(p: Params, length: int) -> np.ndarray:
    """The voice positioned like a template (onset PRE in), exactly length
    samples (int(seconds * SR) can lose one to rounding)."""
    y = np.r_[np.zeros(PRE, np.float32), voice(p, (length - PRE + 1) / SR)][:length]
    return np.pad(y, (0, length - len(y)))


def compare(reference: np.ndarray, x: np.ndarray, f1: float) -> dict:
    """How close x is to the reference, measure by measure (lower dB is closer)."""
    target = band(reference, "808")
    h_ref, h = harmonics(reference, f1), harmonics(x, f1)
    e_ref = np.maximum(envelope_db(reference, 25), -40)
    n = min(len(reference), len(x))
    return {"ncc": round(abs(ncc(target, band(x, "808"), samples(8))[0]), 3),
            "harmonics_2_5_db": round(float(np.mean(np.abs(h[:4] - h_ref[:4]))), 1),
            "harmonics_6_12_db": round(float(np.mean(np.abs(h[4:] - h_ref[4:]))), 1),
            "envelope_db": round(float(np.mean(np.abs(np.maximum(envelope_db(x[:n], 25), -40) - e_ref[:n]))), 1),
            "mel_db": mel_distance(band(reference, "808"), band(x, "808"))}


def _read_back(path: Path | None, log) -> tuple[Params, dict] | None:
    """The fit kept at path (cache.kept), with info cached naming its file."""
    found = kept(path, log, "synth808")
    try:
        return Params.of(found["x"]), {"loss": found["loss"], "seconds": found["seconds"], "cached": path.name}
    except (KeyError, TypeError, ValueError):  # nothing kept (None), or not a fit
        return None


def _scorer(reference: np.ndarray, f1: float):
    """loss(p, upper) for candidates against the reference: 1 - their
    waveform match in the 808 band, plus 0.1 x their harmonics' and their
    envelope's mean distance from it (in 20 dB), plus `upper` x that of
    harmonics 6-12 alone; None for a waveform match alone."""
    target = band(reference, "808")
    h_ref = harmonics(reference, f1)
    e_ref = np.maximum(envelope_db(reference, 25), -40)
    n = len(reference)
    # ncc(target, ·) with the target's spectrum and norm computed once
    size = 1 << int(np.ceil(np.log2(2 * len(target))))
    spectrum, t_norm, lag = np.fft.rfft(target, size), float(np.linalg.norm(target)) or 1.0, samples(8)

    def wave_match(c):
        corr = np.fft.irfft(spectrum * np.conj(np.fft.rfft(c, size)), size)
        v = np.r_[corr[: lag + 1], corr[-lag:]] / (t_norm * (float(np.linalg.norm(c)) or 1.0))
        return float(np.max(np.abs(v)))

    def rest(y: np.ndarray, f1: float) -> tuple[np.ndarray, float]:
        """The harmonics' distances from the reference's, and the envelope's term."""
        off = np.abs(harmonics(y, f1) - h_ref)
        return off, np.mean(np.abs(np.maximum(envelope_db(y, 25), -40) - e_ref)) / 20

    def loss(p: Params, upper: float | None = 0.0) -> float:
        if p.f_start_hz < p.f_end_hz:
            return 2.0
        y = laid_out(p, n)
        if upper is None:
            return 1 - wave_match(band(y, "808"))
        # the harmonics and the envelope on the second thread while this one filters and correlates (_two)
        other = _second().submit(rest, y, p.f_end_hz) if _two() else None
        wave = 1 - wave_match(band(y, "808"))
        off, env = other.result() if other else rest(y, p.f_end_hz)
        harm = np.mean(off) / 20
        if upper:
            return wave + 0.1 * harm + upper * np.mean(off[4:]) / 20 + 0.1 * env
        return wave + 0.1 * harm + 0.1 * env
    return loss


def fit(reference: np.ndarray, f1: float, waveform_only: bool = False, seed: int = 1,
        maxiter: int = 150, popsize: int = 20, cache: str | Path | None = None, log=print,
        grit: bool = False) -> tuple[Params, dict]:
    """Params whose voice matches the reference template (an averaged 808
    note laid out with its onset PRE in), and how long the search took.
    With a cache folder, a fit is kept there under the template's samples,
    f1, the settings, the versions and the code synth808 reaches (cache.key) and
    read back by a fit that has the same ones (info's cached names the file;
    seconds is the search's). The search is seeded, so it would find the
    same Params again: 50-140 s a suite beat, and a few ms read back. log
    gets what the cache says (code changed on disk: not read back or kept).
    grit: the grittier voice, fitted on top of this one (gritted)."""
    if grit:
        return gritted(reference, f1, *fit(reference, f1, waveform_only, seed, maxiter, popsize, cache, log),
                       seed=seed, maxiter=maxiter, popsize=popsize, cache=cache, log=log)
    settings = {"f1": float(f1), "waveform_only": waveform_only, "seed": seed, "maxiter": maxiter, "popsize": popsize}
    path = Path(cache) / f"fit-808-{key((reference,), settings, 'synth808')}.json" if cache else None
    if found := _read_back(path, log):
        return found
    score = _scorer(reference, f1)

    def loss(v):
        return score(Params.of(v), None if waveform_only else 0.0)

    bounds = list(BOUNDS)
    bounds[0] = (f1 * 0.9, f1 * 1.1)
    started = time.time()
    r = differential_evolution(loss, bounds, popsize=popsize, maxiter=maxiter, tol=1e-7, seed=seed,
                               polish=True)
    p = Params.of(r.x)
    info = {"loss": round(float(r.fun), 4), "seconds": round(time.time() - started, 1)}
    keep(path, {"x": [float(v) for v in r.x], **info}, log, "synth808")
    return p, info


def gritted(reference: np.ndarray, f1: float, plain: Params, plain_info: dict, seed: int = 1, maxiter: int = 150,
            popsize: int = 20, cache: str | Path | None = None, log=print) -> tuple[Params, dict]:
    """The grittier voice on top of a plain fit: its GRIT_FREE numbers
    searched again with skew and grit (GRIT_BOUNDS), every other one (the
    pitch, the drop, the phase) kept, scored with harmonics 6-12 weighed
    UPPER_WEIGHT more; kept and read back as fit's are. info: the search's
    loss, both searches' seconds, and the plain fit's loss and Params."""
    names = list(NAMES)
    free = [names.index(k) for k in GRIT_FREE]
    base = np.array([getattr(plain, k) for k in names])
    settings = {"f1": float(f1), "seed": seed, "maxiter": maxiter, "popsize": popsize, "grit": True,
                "plain": [float(v) for v in base]}
    path = Path(cache) / f"fit-808-grit-{key((reference,), settings, 'synth808')}.json" if cache else None
    if found := _read_back(path, log):
        return found[0], {**found[1], "plain": plain.to_dict(), "plain_loss": plain_info["loss"]}
    score = _scorer(reference, f1)

    def loss(v):
        x = base.copy()
        x[free] = v
        return score(Params.of(x), UPPER_WEIGHT)

    bounds = [(BOUNDS + GRIT_BOUNDS)[i] for i in free]
    started = time.time()
    r = differential_evolution(loss, bounds, popsize=popsize, maxiter=maxiter, tol=1e-7, seed=seed,
                               polish=True)
    x = base.copy()
    x[free] = r.x
    info = {"loss": round(float(r.fun), 4), "seconds": round(time.time() - started + plain_info["seconds"], 1)}
    keep(path, {"x": [float(v) for v in x], **info}, log, "synth808")
    return Params.of(x), {**info, "plain": plain.to_dict(), "plain_loss": plain_info["loss"]}


def _finished(y: np.ndarray, fade_ms: float) -> np.ndarray:
    """A voice as a sample for Simpler: -1 dBFS, faded out at the end."""
    fade = samples(fade_ms)
    y[-fade:] *= np.linspace(1, 0, fade)
    return (y * 10 ** (-1 / 20) / (np.max(np.abs(y)) or 1.0)).astype(np.float32)


def one_shot(p: Params, pitch_hz: float, seconds: float = 3.0, fade_ms: float = 10) -> np.ndarray:
    """A sample for Simpler: the voice at pitch_hz, -1 dBFS, faded out at the end."""
    return _finished(voice(p, seconds, pitch_hz, dc_free=True), fade_ms)


# ── The template's own periods ──

def _slope_cents(z: np.ndarray, t: np.ndarray, hz: float) -> np.ndarray:
    """What scenarios.pitch_track reads at times t off crossings z (the
    slope of a PCHIP through them, one period each, held outside them),
    in cents re hz."""
    slope = PchipInterpolator(z, np.arange(len(z), dtype=float)).derivative()
    return 1200 * np.log2(np.maximum(slope(np.clip(t, z[0], z[-1])), 1e-9) / hz)


def _guess(t: np.ndarray, c: np.ndarray, hz: float, extra: int) -> np.ndarray:
    """Crossings from the curve integrated between its plateaus (the first
    ends at the first crossing, the last starts at the last), as many
    periods as that holds, `extra` more or fewer, evenly in cycles."""
    moved = np.flatnonzero(np.abs(c - c[0]) > 0.05)
    first = (t[moved[0] - 1] + t[moved[0]]) / 2 if len(moved) else t[0]
    moved = np.flatnonzero(np.abs(c - c[-1]) > 0.05)
    last = (t[moved[-1]] + t[moved[-1] + 1]) / 2 if len(moved) else t[-1]
    fine = np.arange(first, last + 1e-4, 1e-4)
    cycles = np.r_[0.0, np.cumsum(hz * 2 ** (np.interp(fine[:-1], t, c) / 1200)) * 1e-4]
    n = max(2, int(round(cycles[-1])) + extra)
    return np.interp(np.arange(n + 1) * cycles[-1] / n, cycles, fine)


def periods(curve, hz: float) -> tuple[np.ndarray, float] | None:
    """The upward zero crossings (s) a pitch curve was read off, found back
    from the curve ([s, cents re hz], as bass808.json keeps the template's:
    every 10 ms of scenarios.pitch_curve), and how far (rms cents) their
    reading lies from it: the curve integrated between its plateaus
    (_guess: as many periods as it holds, one more or one fewer), then
    moved by least squares until _slope_cents reads the curve. On the
    suite's 96 template curves (both models) the crossings found read them
    within 0.03 cents (rms); off the 10 ms points of a tone whose crossings
    are known they land within 0.04 ms of them. None without three."""
    c = np.asarray(curve, dtype=float)
    if c.ndim != 2 or len(c) < 4:
        return None
    t, v = c[:, 0], c[:, 1]

    def crossings(x):  # the first crossing, then the periods' logs (each 4-200 ms long)
        return x[0] + np.r_[0.0, np.cumsum(np.exp(x[1:]))]
    best = None
    for extra in (0, -1, 1):
        z = _guess(t, v, hz, extra)
        if len(z) < 3:
            continue
        lo = np.r_[z[0] - 0.01, np.full(len(z) - 1, np.log(0.004))]
        hi = np.r_[z[0] + 0.01, np.full(len(z) - 1, np.log(0.2))]
        x0 = np.clip(np.r_[z[0], np.log(np.diff(z))], lo + 1e-9, hi - 1e-9)
        fit_ = least_squares(lambda x: _slope_cents(crossings(x), t, hz) - v, x0, bounds=(lo, hi), xtol=1e-12,
                             ftol=1e-12, x_scale="jac")
        rms = float(np.sqrt(np.mean(fit_.fun ** 2)))
        if best is None or rms < best[1]:
            best = (crossings(fit_.x), rms)
    return best


def _settled_at(z: np.ndarray, curve, level: float = 0.0) -> int:
    """The last of the crossings z the one-shot follows: the first one past
    the point of the curve from which it stays within SETTLED_CENTS of the
    settled pitch (level, cents re the curve's: the one-shot's own where it
    is not the template's) for SETTLED_S; on a curve that never does, the
    last one before it first reads more than SETTLED_CENTS under that pitch
    after coming that close (at a point, or between two for good: the
    suite's one template whose settled pitch was read on its unsettled tail
    falls from +12 to -50 cents re the one-shot's in 10 ms, and on to
    -211); else the last one. An 808's own drop ends at its settled pitch:
    past that, a template holds its ripple and, near its end, the next note
    coming in (one reads -109 cents over its last 50 ms, one -78 from 230 ms
    on, one drops an octave at 1.1 s)."""
    c = np.asarray(curve, dtype=float)
    t, v = c[:, 0], c[:, 1] - level
    near = np.abs(v) <= SETTLED_CENTS
    reached = np.flatnonzero(near & (t > z[0]))
    for i in reached:
        if t[-1] >= t[i] + SETTLED_S and near[(t >= t[i]) & (t <= t[i] + SETTLED_S)].all():
            return int(min(len(z) - 1, max(2, np.searchsorted(z, t[i], side="right"))))
    if not len(reached):  # through the band between two points, never back over it
        down = np.flatnonzero((v[:-1] > SETTLED_CENTS) & (v[1:] < -SETTLED_CENTS) & (t[1:] > z[0])) + 1
        reached = [i for i in down if np.all(v[i:] <= SETTLED_CENTS)][:1]
    under = np.flatnonzero((t >= t[reached[0]]) & (v < -SETTLED_CENTS)) if len(reached) else []
    if not len(under):
        return len(z) - 1
    k = int(np.searchsorted(z, t[under[0]], side="left")) - 1
    while k > 2 and np.interp(z[k], t, v) < -SETTLED_CENTS:  # read under it already there: the ease would rise
        k -= 1
    return int(min(len(z) - 1, max(2, k)))


def _falls_from(z: np.ndarray, curve, last: int) -> int:
    """The first of the crossings z from which the curve, up to z[last],
    never reads RISE_CENTS over its lowest point since (0: it only falls)."""
    c = np.asarray(curve, dtype=float)
    for s in range(last - 1):
        span = (c[:, 0] > z[s]) & (c[:, 0] <= z[last])
        v = np.r_[np.interp(z[s], c[:, 0], c[:, 1]), c[span, 1]]
        if np.max(v - np.minimum.accumulate(v)) <= RISE_CENTS:
            return s
    return last - 1


def _pooled(z: np.ndarray, upto: int) -> np.ndarray:
    """z with its periods up to z[upto] pooled into ones that never shorten:
    each run of them that does is replaced by its mean (pool adjacent
    violators: their least-squares non-decreasing fit), so z[0], z[upto] and
    the cycles between stay the template's. The pitch through them (a PCHIP
    of the crossings, as the voice and the reader take it) still dips where
    a pooled period follows a much shorter one: on 3 of the suite's 12
    rises it reads 166-172 cents back up from that dip (the 12 templates
    rise 104-448 cents there, median 260; the truth's own 808 22-30)."""
    blocks: list[list[float]] = []  # [sum, count] of each run pooled
    for d in np.diff(z[:upto + 1]):
        blocks.append([float(d), 1])
        while len(blocks) > 1 and blocks[-2][0] * blocks[-1][1] > blocks[-1][0] * blocks[-2][1]:
            s, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
    if not blocks:
        return z
    steps = np.concatenate([np.full(int(n), s / n) for s, n in blocks])
    return np.r_[z[0] + np.r_[0.0, np.cumsum(steps)], z[upto + 1:]]


def _drop_cycles(p: Params, seconds: float, ratio: float) -> float:
    """The cycles the fitted drop, moved by ratio, turns through over its
    first `seconds` (0 for none)."""
    if seconds <= 0:
        return 0.0
    g = p.glide_ms / 1000
    return ratio * (p.f_end_hz * seconds + (p.f_start_hz - p.f_end_hz) * g * (1 - np.exp(-seconds / g)))


def _cycles(p: Params, t: np.ndarray, pitch_hz: float, z: np.ndarray, last: int, m: int | None,
            start: float = 0.0, blend: float = 0.5) -> tuple[np.ndarray, int, float] | None:
    """(cycles at times t, m, scale): the fitted drop at pitch_hz from the
    voice's start (`start` s, at or before the one-shot's) up to z[0],
    blended into the first period's slope over its last `blend` period and
    scaled so that it starts at the fit's phase and m cycles end there (by
    default the whole number nearest the drop's own), then a PCHIP through
    z[:last + 1] (a cycle each), then the slope there eased to pitch_hz over
    EASE_S. The scale moves the drop's pitch with it, so the pitch steps by
    1200 * log2(1 / scale) cents at z[0]. None where the one-shot turns no
    cycle up to z[0] (the cycles of a head started before it do not count:
    with them, the phase had stood still up to z[0])."""
    pchip = PchipInterpolator(z, np.arange(len(z), dtype=float))
    slope = pchip.derivative()
    d0, i0 = float(slope(z[0])), int(np.ceil(z[0] * SR))
    w = np.clip((t[:i0] - z[0]) * d0 / blend + 1, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    ratio = pitch_hz / p.f_end_hz
    f = (1 - w) * _drop_hz(p, t[:i0] - start, ratio) + w * d0
    so_far = _drop_cycles(p, -start, ratio) + np.r_[0.0, np.cumsum(f[:-1])] / SR
    reach = so_far[-1] + f[-1] * (z[0] - t[i0 - 1])  # cycles from the voice's start to z[0]
    if not reach > so_far[0]:  # so_far[0]: the head's, before the one-shot's start
        return None
    a = p.phase / (2 * np.pi)
    m = int(round(a + reach)) if m is None else m
    scale = (m - a) / reach
    u = np.empty(len(t))
    u[:i0] = a + so_far * scale
    inside = (t >= z[0]) & (t <= z[last])
    u[inside] = m + pchip(t[inside])
    after = t > z[last]
    if after.any():
        ta = t[after]
        g = pitch_hz * 2 ** (np.log2(float(slope(z[last])) / pitch_hz) * np.exp(-(ta - z[last]) / EASE_S))
        u[after] = m + last + g[0] * (ta[0] - z[last]) + np.r_[0.0, np.cumsum(g[:-1])] / SR
    return u, m, scale


def _voiced(p: Params, t: np.ndarray, u: np.ndarray, start: float = 0.0, quiet: float = 0.0) -> np.ndarray:
    """The voice at cycles u, its envelope from its start (_cycles'; before
    the one-shot's, which then fades in over FADE_IN_S), at QUIET of its
    level until RISE_S before `quiet` (s; 0: from the start)."""
    y = _sound(p, np.maximum(t - start, 0.0), 2 * np.pi * u, dc_free=True)
    if start < 0:
        n = int(round(FADE_IN_S * SR))
        y[:n] *= np.sin(np.linspace(0.0, np.pi / 2, n)) ** 2
    if quiet > 0:
        w = np.clip((t - quiet) / RISE_S + 1, 0.0, 1.0)
        y *= (QUIET + (1 - QUIET) * w * w * (3 - 2 * w)).astype(np.float32)
    return y


def _read_off(y: np.ndarray, z: np.ndarray, pitch_hz: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(how far the reader's crossings of y nearest z land off them, s; the
    index of the one nearest z[0]: how many the reader takes before it),
    as scenarios.tuning takes them; None where it finds under two."""
    from .scenarios import crossings, native_f0
    read = crossings(y, native_f0(y) or pitch_hz)
    if len(read) < 2:
        return None
    i = np.clip(np.searchsorted(read, z), 1, len(read) - 1)
    i -= np.abs(read[i - 1] - z) < np.abs(read[i] - z)
    return read[i] - z, i


def _along(p: Params, t: np.ndarray, pitch_hz: float, z: np.ndarray, last: int, m: int,
           onset: tuple[float, float] = (0.0, 0.0)) -> dict | None:
    """The voice whose crossings, as scenarios.tuning reads them, land on
    z[:last + 1]: in each round the crossings it is made through move by
    how far the reader's nearest ones land off them (the low-pass, and the
    DC the drive's asymmetry added before _dc took it out, moved them
    0.2-0.7 ms), those past z[last]
    with the last (the ease then starts from the slope the reader reads
    there), the closest kept. j: how many crossings the reader takes before
    z[0] (on the template, one: the attack's, which it leaves out)."""
    made, best = z.copy(), None
    for _ in range(ROUNDS + 1):
        got = _cycles(p, t, pitch_hz, made, last, m, onset[0])
        if got is None:
            break
        u, m, scale = got
        y = _voiced(p, t, u, *onset)
        if (read := _read_off(y, z[:last + 1], pitch_hz)) is None:
            break
        off, i = read
        worst = float(np.max(np.abs(off)))
        if best is None or worst < best["worst_s"]:
            best = {"y": y, "j": int(i[0]), "worst_s": worst, "scale": scale, "made": made.copy(), "m": m}
        made[:last + 1] -= off
        made[last + 1:] -= off[-1]
        if worst <= STEADY_S or np.any(np.diff(made) < 0.002):
            break
    return best


def _onset(p: Params, t: np.ndarray, pitch_hz: float, z: np.ndarray, last: int, attack_s: float,
           m: int | None = None) -> tuple[float, float]:
    """(start, quiet) for _voiced so that the one-shot attacks attack_s in:
    a voice that attacks later starts before the one-shot, every
    millisecond up to EARLIEST_S before it, then every 0.1 ms around the
    closest (the attack moves 0.7-1 ms a millisecond, in steps where it
    passes a half cycle); one that attacks earlier stays quiet until there.
    Of the starts (quiets) within ATTACK_TOL of the closest attack, the one
    nearest 0. The voice is made over its first 300 ms, or up to z[0] where
    that lies later (_cycles makes the drop up to there)."""
    n = min(len(t), max(samples(300), int(np.ceil(z[0] * SR)) + 1))

    def attack_at(start: float, quiet: float) -> float:
        got = _cycles(p, t[:n], pitch_hz, z, last, m, start)
        return np.inf if got is None else attack_time(_voiced(p, t[:n], got[0], start, quiet), "808")
    own = attack_at(0.0, 0.0)
    if abs(own - attack_s) <= ATTACK_TOL:
        return 0.0, 0.0
    late = own > attack_s
    best = 0.0
    for step, span in ((1e-3, None), (1e-4, 1e-3)):
        if span is None:
            grid = -np.arange(0.0, EARLIEST_S + 1e-9, step) if late else np.arange(0.0, attack_s + 2 * RISE_S, step)
        else:
            grid = best + np.arange(-span, span + 1e-9, step)
            grid = grid[(grid >= -EARLIEST_S) & (grid <= 0)] if late else grid[grid >= 0]
        grid = np.r_[grid, best]
        off = np.abs(np.array([attack_at(g, 0.0) if late else attack_at(0.0, g) for g in grid]) - attack_s)
        near = grid[off <= off.min() + ATTACK_TOL]
        best = float(near[np.argmin(np.abs(near))])
    return (best, 0.0) if late else (0.0, best)


def tracked_shot(p: Params, pitch_hz: float, curve, curve_hz: float, attack_s: float | None = None,
                 seconds: float = 3.0, fade_ms: float = 10) -> tuple[np.ndarray, dict] | None:
    """A sample for Simpler (one_shot's level and fade) whose pitch follows
    the template's own periods, and what synth808.json records of it: the
    fitted voice's envelope, drive and attack, crossing zero where the
    template does (periods() of its pitch curve, cents re curve_hz) from
    its second crossing until its drop has settled (_settled_at), then
    eased to pitch_hz; across a rise the periods are pooled (_pooled).
    Before the first crossing, the fitted drop, started at the fit's phase
    and scaled to end a whole cycle there: of the two counts nearest its
    own, those whose crossings the rounds put within WORST_S (_along), one
    within STEADY_S first, then the one scaled least (0.58-2.1 on the
    suite's runs, median 1.04); its pitch steps by that scale at the first
    crossing (_cycles). None where the curve holds under three crossings or
    has settled by its second, or where the rounds leave a crossing more
    than WORST_S off at both counts (one_shot's voice then; on the suite's
    runs the worst is 0.31 ms).

    With attack_s (the template's attack after its onset), the one-shot is
    laid out as the template is: it starts at the onset and attacks there
    (_onset; on the suite's runs within 0.27 ms, median). plan_808 puts a
    note's attack on the analysis' t_attack: the one-shot's own attack
    (0-13 ms in) had placed its copied periods up to 37 ms late or 15 ms
    early (bass_low-1: 7 ms late, its notes under 120 ms 38 cents over the
    analysis' as estimate_from_plan reads them, a median 0.6 now). The
    plan's notes now start a median 0.27 ms from the analysis' onsets (1.7
    and 2.5 ms before, htdemucs and htdemucs_ft), more than 2 ms only where
    the template attacks before its onset (6 of 96 runs, up to 4.9 ms).

    scenarios.tuning reads the result as the analysis reads the template:
    from 50 ms to the end of the periods followed (0.15-0.62 s; past the
    pooled ones), within 0.13-0.18 cents (median per one-shot; 1.05 at
    most) where it takes one crossing before the first period, as on the
    template (32 one-shots on htdemucs, 26 on htdemucs_ft); where it takes
    none or two (the attack's low-passed start), up to 132 cents apart
    before 70 ms (a fast note is read later). About 0.3 s a one-shot (0.6
    at most)."""
    found = periods(curve, curve_hz)
    if found is None or found[0][0] < 0.005:
        return None
    z, rms = found
    level = 1200 * np.log2(pitch_hz / curve_hz)
    level = level if abs(level) > 2 else 0.0  # within fit_808's 2 cents the one-shot settles where the curve does
    c = np.asarray(curve, dtype=float)
    if abs(float(np.interp(z[0], c[:, 0], c[:, 1])) - level) <= SETTLED_CENTS:
        return None  # no drop left to follow: _guess put z[0] where the flat curve first moves
    last = _settled_at(z, curve, level)
    first = _falls_from(z, curve, last)
    z = _pooled(z, min(first + 1, last)) if first else z
    t = _times(int(seconds * SR))

    def onset(m: int | None, at: np.ndarray = z) -> tuple[float, float]:
        return (0.0, 0.0) if attack_s is None else _onset(p, t, pitch_hz, at, last, attack_s, m)
    got = _cycles(p, t, pitch_hz, z, last, None, onset(None)[0])
    if got is None:
        return None
    a = p.phase / (2 * np.pi)
    natural = a + (got[1] - a) / got[2]
    tries = []
    for m in (int(np.floor(natural)), int(np.floor(natural)) + 1):
        # a count whose crossings stay more than WORST_S off is never kept: picked first for its scale, it had
        # left none where the other count was within it
        if m > a and (r := _along(p, t, pitch_hz, z, last, m, at := onset(m))) and r["worst_s"] <= WORST_S:
            apart = 0.0 if attack_s is None else abs(attack_time(r["y"], "808") - attack_s)
            tries.append(dict(r, onset=at, apart=apart))
    if not tries:
        return None
    # the grittier voice's upper harmonics pass the reader's low-pass in the attack: there a count the reader
    # takes as it takes the template (one crossing before the first period) comes first (gr-i1: 4 of the 808
    # lane's 12 one-shots read apart with the plain rule, bass_low-2's line then 35 cents sharp)
    pick = min(tries, key=lambda r: (p.gritty and r["j"] != 1, r["worst_s"] > STEADY_S, abs(np.log(r["scale"]))))
    if pick["apart"] > 4 * ATTACK_TOL:
        # the rounds moved the crossings the attack ends on: its start found again on them, and the rounds
        # run again from there; kept where the crossings stay in place and the attack lands closer
        at = onset(pick["m"], pick["made"])
        again = _along(p, t, pitch_hz, z, last, pick["m"], at)
        if again and again["worst_s"] <= max(STEADY_S, pick["worst_s"]):
            apart = abs(attack_time(again["y"], "808") - attack_s)
            if apart < pick["apart"]:
                pick = dict(again, onset=at, apart=apart)
    y = _finished(pick["y"], fade_ms)
    info = {"periods": len(z), "pooled": min(first + 1, last) if first else 0, "followed": last + 1,
            "until_s": round(float(z[last]), 4), "settled": last + 1 < len(z), "curve_rms_cents": round(rms, 3),
            "attack_scale": round(float(pick["scale"]), 3), "read_as_template": pick["j"] == 1,
            "worst_ms": round(1000 * pick["worst_s"], 3), "start_ms": round(1000 * pick["onset"][0], 2),
            "quiet_ms": round(1000 * pick["onset"][1], 2), "attack_ms": round(1000 * attack_time(y, "808"), 2)}
    return y, info
