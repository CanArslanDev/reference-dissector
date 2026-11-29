"""Melodic notes and chords on inputs whose answer is known: synthetic tones,
hand-made posteriorgrams and fake worker output (no model)."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from refdissect import melodic as M
from refdissect.audio import SR
from refdissect.basicpitch import block_times
from refdissect.grid import Grid


def tone(midi: float, seconds: float, gain: float = 0.5) -> np.ndarray:
    """A plucked harmonic tone (four partials, 2 ms attack, exponential decay)."""
    t = np.arange(int(seconds * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    x = sum(np.sin(2 * np.pi * k * f * t) / k for k in range(1, 5))
    return (gain * x * np.minimum(1, t / 0.002) * np.exp(-t / 0.25)).astype(np.float32)


def render(notes: list[tuple[float, int, float]], seconds: float) -> np.ndarray:
    x = np.zeros(int(seconds * SR), np.float32)
    for t, midi, gain in notes:
        y = tone(midi, 0.4, gain)
        a = int(t * SR)
        x[a:a + len(y)] += y[: len(x) - a]
    return x


def test_floor_above_808():
    """The top of the range the 808 sounds in 95 % of its time: two octave-up
    slips (pitch-tracking errors, 0.2 s) leave it where it was, and its
    floor a semitone above. The highest pitch heard twice moved to 45."""
    pitches = [28, 28, 31, 31, 33, 28, 31, 33] * 3
    line = [{"t": 2.0 * k, "end": 2.0 * k + 1.5, "pitch": p} for k, p in enumerate(pitches)]
    slips = [{"t": 3.0, "end": 3.2, "pitch": 45}, {"t": 9.0, "end": 9.2, "pitch": 45}]
    hz, top = M.floor_above_808(line + slips)
    assert top == 33 and hz == pytest.approx(440 * 2 ** ((34 - 69) / 12), abs=0.01)
    assert M.floor_above_808(line) == (hz, top)
    assert M.floor_above_808([]) == (None, None)


def test_seconds_to_beats_on_a_known_grid():
    g = Grid(120.0, 0.5)  # a beat is 0.5 s, the first beat at 0.5 s
    assert M.to_beats(1.5, g) == (3.0, 0.0)  # from the start of the audio, like the drum notes
    late = 0.5 + 3 * 0.125 + 0.004  # 4 ms after the fourth 16th
    beats, moved = M.to_beats(late, g, snap_ms=10)
    assert beats == pytest.approx(1.75) and moved == pytest.approx(-4.0)
    assert M.to_beats(late, g, snap_ms=3) == (pytest.approx(2 * late), 0.0)
    assert M.to_beats(0.5 + 0.25 + 0.01, g, snap_ms=20, per_beat=2)[0] == pytest.approx(1.5)


def test_levels_follow_the_notes_and_give_velocities():
    gains = [0.05, 0.1, 0.2, 0.4, 0.8]
    x = render([(0.5 + 0.6 * k, 64, g) for k, g in enumerate(gains)], 4.0)
    notes = [{"t": 0.5 + 0.6 * k, "pitch": 64} for k in range(len(gains))]
    levels = M.note_levels(x, notes)
    assert np.all(np.diff(levels) > 0)
    assert np.diff(levels) == pytest.approx([6.02] * 4, abs=1.0)  # each note twice as loud
    v = M.velocities(list(10 ** (levels / 20)))
    assert v == sorted(v) and v[-1] == 127


def test_stem_notes_from_fake_worker_output():
    g = Grid(120.0, 0.25)
    raw = [{"start_s": 0.25, "end_s": 0.6, "midi": 60, "amplitude": 0.4, "onset": 0.9, "bend": [0, 0, 1]},
           {"start_s": 0.75, "end_s": 1.1, "midi": 67, "amplitude": 0.7, "onset": 0.8, "bend": [0, 0, 0]}]
    x = render([(0.25, 60, 0.2), (0.75, 67, 0.6)], 2.0)
    notes, report = M.stem_notes(raw, x, g, tuning=0.12)
    assert report == [] and [n["pitch"] for n in notes] == [60, 67]
    first, second = notes
    assert first["cents"] == 12 and first["start_time"] == 0.5 and second["start_time"] == 1.5
    assert first["duration"] == pytest.approx(0.7) and first["bend"] == [0, 0, 1] and "bend" not in second
    assert second["velocity"] > first["velocity"]  # from the measured level, not Basic Pitch's amplitude


# ── Loop voting ──────────────────────────────────────────────────────────────

PATTERN = ((0.0, 60), (0.5, 64), (1.0, 67), (1.5, 72))  # one bar of 2 s at 120 BPM


def note(t, pitch, onset=0.8):
    return {"t": t, "end": t + 0.3, "pitch": pitch, "amplitude": 0.5, "onset": onset, "bend": []}


def toy_loop():
    """A 1-bar loop played four times: bar 3 misses its third note, bar 2 has
    a weak extra note (bleed), bar 4 a clearly attacked one (a variation)."""
    notes = [note(2.0 * b + o, p) for b in range(4) for o, p in PATTERN if not (b == 2 and p == 67)]
    notes += [note(2.0 + 0.75, 61, onset=0.62), note(6.0 + 0.25, 70, onset=0.9)]
    return Grid(120.0, 0.0), notes, [{"name": "A", "start_bar": 1, "end_bar": 4}]


def test_loop_groups_find_the_period_and_nothing_where_bars_differ():
    g, notes, sections = toy_loop()
    by_bar = M.bar_notes(notes, g)
    groups = M.loop_groups(sections, lambda a, b: M.note_similarity(by_bar.get(a, []), by_bar.get(b, []), a, b, g))
    assert [(x["period_bars"], x["positions"]) for x in groups] == [(1, [[0, 1, 2, 3]])]
    rng = np.random.default_rng(0)
    random_bars = [note(2.0 * b + o, int(rng.integers(48, 84))) for b in range(4) for o, _ in PATTERN]
    by_bar = M.bar_notes(random_bars, g)
    assert M.loop_groups(sections, lambda a, b: M.note_similarity(by_bar.get(a, []), by_bar.get(b, []), a, b, g)) == []


def test_vote_restores_the_majority_and_drops_only_on_request():
    g, notes, sections = toy_loop()
    by_bar = M.bar_notes(notes, g)
    groups = M.loop_groups(sections, lambda a, b: M.note_similarity(by_bar.get(a, []), by_bar.get(b, []), a, b, g))
    voted, report = M.vote(notes, g, groups)
    restored = [n for n in voted if n.get("voted") == "restored"]
    assert [(n["t"], n["pitch"]) for n in restored] == [(5.0, 67)]
    assert len(voted) == len(notes) + 1 and report[0]["restored"] == 1 and report[0]["dropped"] == 0
    strict, report = M.vote(notes, g, groups, drop_below=0.7)
    assert report[0]["dropped"] == 1 and not any(n["pitch"] == 61 for n in strict)
    assert any(n["pitch"] == 70 for n in strict)  # the clearly attacked variation stays


def test_stem_notes_vote_and_drop_on_request():
    g, notes, sections = toy_loop()
    raw = [{"start_s": n["t"], "end_s": n["end"], "midi": n["pitch"], "amplitude": 0.5, "onset": n["onset"],
            "bend": []} for n in notes]
    x = np.zeros(9 * SR, np.float32)
    kept, report = M.stem_notes(raw, x, g, sections=sections)
    assert report[0]["restored"] == 1 and report[0]["dropped"] == 0 and len(kept) == len(raw) + 1
    assert next(n for n in kept if n.get("voted") == "restored")["start_time"] == 10.0  # beat 10, bar 3
    dropped, report = M.stem_notes(raw, x, g, sections=sections, drop_below=0.7)
    assert report[0]["dropped"] == 1 and len(dropped) == len(raw)
    assert M.stem_notes(raw, x, g, sections=sections, voting=False)[1] == []


def test_vote_puts_back_only_where_the_stem_sounds():
    """A 1-bar loop played four times, then a silent bar (a drop-out). The
    transcription missed a note in bar 2 that the audio has: it comes back.
    Nothing goes into the silent bar; without the level check all four notes
    did, at velocity 35."""
    g = Grid(120.0, 0.0)
    played = [(2.0 * b + o, p) for b in range(4) for o, p in PATTERN]
    x = render([(t, p, 0.3) for t, p in played], 11.0)
    heard = [note(t, p) for t, p in played if (t, p) != (3.0, 67)]
    raw = [{"start_s": n["t"], "end_s": n["end"], "midi": n["pitch"], "amplitude": n["amplitude"],
            "onset": n["onset"], "bend": []} for n in heard]
    sections = [{"name": "A", "start_bar": 1, "end_bar": 5}]
    notes, report = M.stem_notes(raw, x, g, sections=sections)
    assert [(n["t"], n["pitch"]) for n in notes if n.get("voted")] == [(3.0, 67)]
    assert report[0]["restored"] == 1 and report[0]["too_quiet"] == 4
    loose, _ = M.vote(heard, g, M.note_loops(heard, g, sections))  # no level: the silent bar is filled
    assert sum(n.get("voted") == "restored" for n in loose) == 5


def test_a_section_that_returns_off_its_loop_phase():
    """A 2-bar loop (bars alternate P and Q) runs through the song; the drums
    name bars 1-4 and 8-11 A and bars 5-7 B, so the second A starts on a Q
    bar. Its bars are lined up with the first A's by the loop, not by where
    the section starts, and a Q note missed in bar 10 comes back as Q's."""
    g = Grid(120.0, 0.0)
    P, Q = ((0.0, 60), (1.0, 64)), ((0.0, 62), (1.0, 65))
    notes = [note(2.0 * b + o, p) for b in range(11) for o, p in (P if b % 2 == 0 else Q) if (b, p) != (9, 65)]
    sections = [{"name": "A", "start_bar": 1, "end_bar": 4}, {"name": "B", "start_bar": 5, "end_bar": 7},
                {"name": "A", "start_bar": 8, "end_bar": 11}]
    (a,) = M.note_loops(notes, g, sections)
    assert a["section"] == "A" and a["period_bars"] == 2 and a["runs"] == [[1, 4], [8, 11]]
    assert a["positions"] == [[0, 2, 8, 10], [1, 3, 7, 9]]  # by start: [[0, 2, 7, 9], [1, 3, 8, 10]]
    voted, _ = M.vote(notes, g, [a])
    assert [(n["t"], n["pitch"]) for n in voted if n.get("voted")] == [(19.0, 65)]


def test_same_named_sections_with_other_music_vote_apart():
    """The drums name bars 1-8, 9-16 and 17-24 all A, but bars 9-16 play
    another melody: the two melodies are voted apart, and none of the first
    one's notes goes into bars 9-16 (pooled, all 32 did, at velocity 35)."""
    g = Grid(120.0, 0.0)
    other = ((0.0, 57), (0.75, 62), (1.25, 65))
    notes = [note(2.0 * b + o, p) for b in range(24) for o, p in (other if 8 <= b < 16 else PATTERN)]
    sections = [{"name": "A", "start_bar": a, "end_bar": a + 7} for a in (1, 9, 17)]
    groups = M.note_loops(notes, g, sections)
    assert sorted(x["runs"] for x in groups) == [[[1, 8], [17, 24]], [[9, 16]]]
    voted, report = M.vote(notes, g, groups)
    assert len(voted) == len(notes) and sum(r["restored"] for r in report) == 0


def test_build_counts_bars_in_the_grids_meter():
    """A 6/8 analysis (bars of six 8ths, 1.5 s at 120 BPM) with a 2-bar loop
    (bars alternate P and Q) played four times, one Q note missed: the loop
    is 2 bars of 6/8 and the note comes back in its bar. In quarter notes (the
    meter's beat_unit dropped) a bar of six held a P and a Q bar, the loop
    came out 1 bar long over 8 such bars (4 after the audio) and nothing came
    back."""
    P, Q = ((0.0, 60), (0.5, 64)), ((0.0, 62), (0.75, 65))
    played = [(1.5 * b + o, p) for b in range(8) for o, p in (P if b % 2 == 0 else Q) if (b, p) != (5, 65)]
    raw = [{"start_s": t, "end_s": t + 0.3, "midi": p, "amplitude": 0.5, "onset": 0.8, "bend": []} for t, p in played]
    analysis = {"grid": {"bpm": 120.0, "phase": 0.0, "beats_per_bar": 6, "beat_unit": 8},
                "sections": [{"name": "A", "start_bar": 1, "end_bar": 8}], "notes_808": [],
                "source": {"duration_s": 12.0}, "tuning": {"consensus": 0.0}}
    out = M.build(analysis, {"other": {"notes": {"melodic": raw}}}, {"other": np.zeros(12 * SR, np.float32)}, {})
    (report,) = out["stems"]["other"]["voting"]
    assert out["grid"]["beat_unit"] == 8 and report["period_bars"] == 2 and report["restored"] == 1
    assert [(n["t"], n["pitch"]) for n in out["stems"]["other"]["notes"] if n.get("voted")] == [(8.25, 65)]


def test_vote_keeps_a_same_pitch_roll_apart():
    g = Grid(120.0, 0.0)
    notes = [note(2.0 * b + o, 60) for b in range(4) for o in (0.0, 0.0625)]  # two 32nds at 120 BPM
    voted, report = M.vote(notes, g, [{"section": "A", "period_bars": 1, "similarity": 1.0,
                                       "positions": [[0, 1, 2, 3]]}])
    assert len(voted) == 8 and report[0]["restored"] == 0


def test_no_note_before_the_audio_starts(tmp_path):
    """The first beat 4 ms in, downbeats played 8 ms early and the first one
    missed: restored, it would sit at -4 ms; snapped, a note at 3 ms would go
    to the 16th line at -20 ms. Both stay at or after 0 and the MIDI file is
    written (a negative time made mido raise)."""
    from refdissect.live import write_midi
    g = Grid(120.0, 0.004)
    raw = [{"start_s": g.phase + 2.0 * b + o, "end_s": g.phase + 2.0 * b + o + 0.3, "midi": p, "amplitude": 0.5,
            "onset": 0.8, "bend": []} for b in range(4) for o, p in ((-0.008, 60), (0.5, 64), (1.0, 67))
           if not (b == 0 and p == 60)]
    notes, report = M.stem_notes(raw, np.zeros(9 * SR, np.float32), g,
                                 sections=[{"name": "A", "start_bar": 1, "end_bar": 4}])
    assert report[0]["restored"] == 1 and notes[0]["t"] == 0.0 and notes[0]["start_time"] == 0.0
    late = Grid(120.0, 0.105)  # 16th lines at -0.02, 0.105, 0.23 ...
    assert M.to_beats(0.003, late, snap_ms=25) == (pytest.approx(0.006), 0.0)
    plan = {"tempo": 120.0, "tracks": {"drums": {"notes": []}, "808": {"notes": []},
                                       "melodic": {"other": {"notes": [{k: n[k] for k in ("pitch", "start_time",
                                                                                          "duration", "velocity")}
                                                                       for n in notes]}}}}
    assert (tmp_path / "other.mid") in write_midi(plan, tmp_path)


# ── Chords ───────────────────────────────────────────────────────────────────

def posteriorgram(spans: list[tuple[float, float, tuple[int, ...]]], seconds: float) -> np.ndarray:
    """A note posteriorgram (frames on Basic Pitch's block times) with these
    pitches sounding (posterior 0.9) over these spans."""
    n = int(seconds * 86.6) + 2
    t = block_times(n)
    pg = np.zeros((n, 88), np.float32)
    for a, b, pitches in spans:
        for p in pitches:
            pg[(t >= a) & (t < b), p - 21] = 0.9
    return pg


CHART = [  # (start, end, chord tones, 808 note or None, expected label); 120 BPM, a bar is 2 s
    (0.0, 2.0, (60, 64, 67), 24, "C:maj"),
    (2.0, 3.0, (60, 64, 67), 28, "C:maj/3"),         # the 808 on E: first inversion
    (3.0, 4.0, (53, 57, 60, 64), 29, "F:maj7"),       # a change on beat 3
    (4.0, 4.75, (55, 60, 62), 31, "G:sus4"),
    (4.75, 6.0, (55, 59, 62, 65), 35, "G:7/3"),       # a change on the "and" of 2, the 808 on B
    (6.0, 8.0, (52, 55, 60), None, "C:maj/3"),        # no 808: the lowest chord tone (E3) names the bass
]


def test_chords_with_inversions_and_changes_inside_the_bar():
    pg = posteriorgram([(a, b, tones) for a, b, tones, _, _ in CHART], 9.0)
    n808 = [{"t": a, "end": b, "pitch": p} for a, b, _, p, _ in CHART if p is not None]
    out = M.chords([pg], Grid(120.0, 0.0), 9.0, n808, lowest_midi=36)
    got = [(s["start"], s["label"], s["bass_from"]) for s in out["segments"]]
    want = [(a, label, "808" if p is not None else "melodic") for a, _, _, p, label in CHART] + [(8.0, "N", None)]
    assert got == want
    assert out["segments"][3]["start_time"] == 8.0  # beats


@pytest.mark.parametrize("tones, n808, label", [
    ((57, 60, 64, 67), None, "A:min7"),     # A3 C4 E4 G4: the same tones as C:maj6
    ((59, 62, 65, 69), None, "B:hdim7"),    # B3 D4 F4 A4: as D:min6
    ((57, 59, 64), None, "A:sus2"),         # A3 B3 E4: as E:sus4; the lowest tone decides
    ((64, 67, 70, 73), None, "E:dim7"),     # every dim7 has four roots
    ((57, 60, 64, 67), 31, "A:min7/b7"),    # the 808 on G, a tone of both A:min7 and C:maj6
    ((60, 64, 67, 69), 36, "C:maj6"),       # the 808 on C: the bass outweighs the prior
])
def test_chords_whose_tones_tie(tones, n808, label):
    """Same pitch-class set, different chord: the bass decides (the 808, or
    without it the lowest melodic tone), and left tied min7 and hdim7 win
    over maj6 and min6. These read C:maj6/6, D:min6/6, E:sus4/4, C#:dim7/b3
    and C:maj6/5 when the lower root index (C first) broke the tie."""
    pg = posteriorgram([(0.0, 2.0, tones)], 2.0)
    bass = [{"t": 0.0, "end": 2.0, "pitch": n808}] if n808 else []
    assert M.chords([pg], Grid(120.0, 0.0), 2.0, bass, lowest_midi=40)["segments"][0]["label"] == label


def test_chords_follow_the_workers_time_scale():
    """A stem taken off +45 cents ran 2.6 % slower in the model: its frames
    are put back by the time scale, so the change sits at 8.0 s, not at the
    8th after it (the model's 8.21 s)."""
    scale = 2 ** (-0.45 / 12)
    pg = posteriorgram([(0.0, 8.0 / scale, (57, 60, 64)), (8.0 / scale, 10.5 / scale, (53, 57, 60))], 10.5 / scale)
    out = M.chords([pg], Grid(120.0, 0.0), 10.0, [], lowest_midi=36, time_scales=[scale])
    assert [(s["start"], s["label"]) for s in out["segments"]] == [(0.0, "A:min"), (8.0, "F:maj")]
    late = M.chords([pg], Grid(120.0, 0.0), 10.0, [], lowest_midi=36)
    assert [s["start"] for s in late["segments"]] == [0.0, 8.25]


def test_viterbi_change_penalty_smooths_a_one_span_blip():
    scores = np.zeros((9, 3))
    scores[:, 0] = 1.0
    scores[4, 1] = 1.1
    assert M.viterbi(scores, 0.15).tolist() == [0] * 9
    assert M.viterbi(scores, 0.01).tolist()[4] == 1


def test_chord_vote_across_loop_repeats():
    """One repeat of a 1-bar loop played eight times has its C buried under an
    F (bleed): averaged with the other seven, it reads A minor like them. The
    repeats are found from the notes (note_loops)."""
    spans = [(2.0 * b, 2.0 * b + 2.0, (57, 60, 64) if b != 5 else (57, 64, 65)) for b in range(8)]
    pg = posteriorgram(spans, 16.0)
    n808 = [{"t": 2.0 * b, "end": 2.0 * b + 2.0, "pitch": 33} for b in range(8)]
    g = Grid(120.0, 0.0)
    played = [note(a + 0.5 * k, p) for a, _, tones in spans for k, p in enumerate(tones)]
    groups = M.note_loops(played, g, [{"name": "A", "start_bar": 1, "end_bar": 8}])
    alone = M.chords([pg], g, 16.0, n808, lowest_midi=36)
    voted = M.chords([pg], g, 16.0, n808, lowest_midi=36, groups=groups)
    assert [s["label"] for s in alone["segments"]] == ["A:min", "F:maj7/3", "A:min"]
    assert [s["label"] for s in voted["segments"]] == ["A:min"] and voted["loops"][0]["period_bars"] == 1


def test_a_progression_that_never_repeats_keeps_its_chords():
    """Eight bars in one section, a different chord in each. All are in A
    minor, so their pitch classes are alike: the old vote's cosine (0.43 at
    a period of 2 bars) took that for a loop and read F:maj7 and C:maj7 in
    turn. Their notes do not repeat, so nothing is voted now and every bar
    keeps its chord."""
    prog = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62), (50, 53, 57), (52, 55, 59), (53, 57, 60, 64),
            (52, 56, 59)]
    labels = ["A:min", "F:maj", "C:maj", "G:maj", "D:min", "E:min", "F:maj7", "E:maj"]
    pg = posteriorgram([(2.0 * b, 2.0 * b + 2.0, tones) for b, tones in enumerate(prog)], 16.0)
    played = [note(2.0 * b + 0.5 * k, p) for b, tones in enumerate(prog) for k, p in enumerate(tones)]
    g = Grid(120.0, 0.0)
    groups = M.note_loops(played, g, [{"name": "A", "start_bar": 1, "end_bar": 8}])
    out = M.chords([pg], g, 16.0, [], lowest_midi=36, groups=groups)
    assert groups == [] and [s["label"] for s in out["segments"]] == labels


def test_harte_labels():
    assert M.harte(9, "min7", 7) == "A:min7/b7"
    assert M.harte(0, "maj", 0) == "C:maj" and M.harte(0, "maj(9)", None) == "C:maj(9)"
    assert M.harte(7, "7", 11) == "G:7/3"


# ── The step and the plan, with the worker faked ─────────────────────────────

def fake_transcribe(audio, out_dir, presets, files=None):
    """What the worker writes, for one bar of a C major arpeggio per stem."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"stems": {}, "model": "basic-pitch 0.4.0", "backend": "FAKE", "python": "3.11",
              "settings": {"presets": presets, "files": files or {}}}
    for path in audio:
        name = Path(path).stem
        notes = [{"start_s": 0.5 + 0.5 * k, "end_s": 0.9 + 0.5 * k, "start_frame": 0, "end_frame": 1, "midi": m,
                  "amplitude": 0.5, "onset": 0.9, "bend": [0]} for k, m in enumerate((60, 64, 67))]
        (out_dir / f"{name}.json").write_text(json.dumps({"stem": name, "notes": {"melodic": notes, "chord": notes}}))
        np.savez_compressed(out_dir / f"{name}.npz", note=posteriorgram([(0.0, 3.0, (60, 64, 67))], 3.0))
        result["stems"][name] = {"notes": str(out_dir / f"{name}.json"), "posteriorgram": str(out_dir / f"{name}.npz")}
    return result


def test_melodic_step_and_the_plan(monkeypatch, tmp_path):
    from refdissect import basicpitch, pipeline
    from refdissect.live import build_spec
    stems = tmp_path / "stems"
    stems.mkdir()
    x = render([(0.5, 60, 0.3), (1.0, 64, 0.3), (1.5, 67, 0.3)], 3.0)
    for name in ("piano", "vocals"):
        sf.write(stems / f"{name}.wav", x, SR)
    sf.write(stems / "other.wav", render([(0.5, 60.2, 0.3), (1.0, 64.2, 0.3), (1.5, 67.2, 0.3)], 3.0), SR)
    for name in ("drums", "bass"):
        sf.write(stems / f"{name}.wav", np.zeros_like(x), SR)
    analysis = {"source": {"stems": str(stems), "duration_s": 3.0}, "grid": {"bpm": 120.0, "phase": 0.5},
                "tuning": {"per_stem": {"other": -0.03}, "consensus": 0.0}, "templates": {}, "events": {},
                "notes_808": [{"t": 0.5, "end": 2.5, "pitch": 36, "peak": 1.0}] * 2, "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    monkeypatch.setattr(basicpitch, "transcribe", fake_transcribe)
    logs = []
    out = pipeline.melodic(tmp_path, log=logs.append)
    files = out["source"]["settings"]["files"]
    assert files["other"]["min_hz"] == pytest.approx(69.3, abs=0.01)  # above the 808's C2
    assert files["vocals"]["min_hz"] is None  # no 808 floor on a vocal
    # the tuning the worker takes out is measured on the stem, not taken from a stale analysis.json (-3 cents)
    assert files["other"]["tuning"] == pytest.approx(0.2, abs=0.01) and abs(files["piano"]["tuning"]) < 0.01
    assert any("other -3" in line for line in logs)
    assert set(out["stems"]) == {"other", "piano", "vocals"} and out["stems"]["other"]["tuning_cents"] == 20
    assert [n["start_time"] for n in out["stems"]["other"]["notes"]] == [1.0, 2.0, 3.0]
    assert [c["label"] for c in out["chords"]["segments"]] == ["C:maj"]  # the 808 (C2) is the bass
    plan = pipeline.plan(tmp_path, log=lambda *a: None)
    track = plan["tracks"]["melodic"]["other"]
    assert len(track["notes"]) == 3 and track["cents"] == 20
    spec = {t["name"]: t for t in build_spec(plan)}
    assert spec["other (notes)"]["mute"] is True and spec["other (notes)"]["clips"][0]["notes"] == track["notes"]
    assert (tmp_path / "midi" / "other.mid").is_file()


# ── One loop through the song (consensus) ────────────────────────────────────

LOOP_P = ((0.0, 60), (0.0, 64), (0.5, 67), (1.0, 72), (1.5, 67))  # bars 1, 3, 5, ... (2 s at 120 BPM)
LOOP_Q = ((0.0, 57), (0.0, 60), (0.5, 64), (1.0, 69), (1.25, 64))  # bars 2, 4, 6, ...
VARIATION = ((0.0, 62), (0.0, 65), (0.5, 69), (1.0, 74))
DRUM_BARS = range(3, 13)  # 0-based: the drums play in 10 of the 16 bars
LEAD = ((0.375, 74), (0.875, 77), (1.375, 81), (1.875, 79))  # a line over the loop, off its notes


def loop_song(bars=16, variation=None, noise=False, seed=0, shift_from=None, lead=(), lead_gain=0.3):
    """İÇERİYE's piano in small: a 2-bar loop all song (LOOP_P, LOOP_Q), the
    drums (noise, in their own stem) in DRUM_BARS, where the transcription
    hears only the first two notes of each bar (masked); `variation`, a bar
    (0-based) that plays VARIATION instead, heard in full. With noise, every
    bar's notes up to 12 ms off and one wrong note a bar on a random 16th.
    From bar shift_from (0-based) on, the loop starts again (that bar plays
    LOOP_P whatever its number). In the bars of `lead`, LEAD plays over the
    loop, heard in full. Returns (analysis, the worker's notes, other.wav, drums.wav)."""
    rng = np.random.default_rng(seed)
    played, heard, line = [], [], []
    for b in range(bars):
        k = b - shift_from if shift_from is not None and b >= shift_from else b
        figure = VARIATION if b == variation else (LOOP_P if k % 2 == 0 else LOOP_Q)
        if b in lead:
            line += [(2.0 * b + o, p) for o, p in LEAD]
            heard += [(2.0 * b + o, p) for o, p in LEAD]
        played += [(2.0 * b + o, p) for o, p in figure]
        for i, (o, p) in enumerate(figure):
            if i < 2 or b not in DRUM_BARS or b == variation:
                heard.append((2.0 * b + o + (rng.uniform(-0.012, 0.012) if noise else 0.0), p))
        if noise:
            heard.append((2.0 * b + 0.125 * int(rng.integers(16)), int(rng.integers(48, 85))))
    x = render([(t, p, 0.3) for t, p in played] + [(t, p, lead_gain) for t, p in line], 2.0 * bars)
    drums = np.zeros_like(x)
    for b in DRUM_BARS:
        drums[int(2.0 * b * SR):int(2.0 * (b + 1) * SR)] = 0.3 * rng.standard_normal(2 * SR)
    raw = [{"start_s": max(0.0, t), "end_s": t + 0.3, "midi": p, "amplitude": 0.5, "onset": 0.8, "bend": []}
           for t, p in sorted(heard)]
    analysis = {"grid": {"bpm": 120.0, "phase": 0.0, "beats_per_bar": 4, "beat_unit": 4}, "sections": [],
                "notes_808": [], "source": {"duration_s": 2.0 * bars}, "tuning": {"consensus": 0.0}}
    return analysis, raw, x, drums


def _by_bar(notes):
    """(16th, pitch) per bar (0-based) of notes in seconds (120 BPM, bar 1 at 0 s)."""
    out = {}
    for n in notes:
        b = int((n["t"] + 0.05) // 2.0)
        out.setdefault(b, set()).add((round((n["t"] - 2.0 * b) / 0.125), n["pitch"]))
    return out


def _figure(figure):
    return {(round(o / 0.125), p) for o, p in figure}


def _loop(analysis, raw, x, drums):
    return M.build(analysis, {"other": {"notes": {"melodic": raw}}}, {"other": x}, {}, masker=drums)


def test_a_loop_masked_by_the_drums_is_played_whole():
    """The drums hide three of each bar's five notes in 10 of 16 bars; the
    bars without them vote, and every bar gets the loop's five. Voted over
    all bars, the masked notes (heard in 6 of 16) were lost: without a drum
    stem nothing is filled; per section (melodic.vote) nothing is put back
    where no repeat heard them."""
    analysis, raw, x, drums = loop_song()
    out = _loop(analysis, raw, x, drums)
    loop = out["stems"]["other"]["loop"]
    assert loop["period_bars"] == 2 and loop["repeats"] == [[1, 3, 15], [2, 14, 16]]
    assert loop["filled"] == list(range(1, 17)) and loop["kept"] == []
    by_bar = _by_bar(loop["notes"])
    assert all(by_bar[b] == _figure(LOOP_P if b % 2 == 0 else LOOP_Q) for b in range(16))
    assert len(out["stems"]["other"]["notes"]) == len(raw)  # melodic.json keeps the transcription
    blind, why = M.consensus([{"t": n["start_s"], "end": n["end_s"], "pitch": n["midi"], "amplitude": 0.5,
                             "onset": 0.8, "bend": []} for n in raw], Grid(120.0, 0.0), x)
    assert blind is None and why["why_none"] == "no drum stem to tell the unmasked bars by"  # all would vote


def test_the_loop_leaves_out_a_bars_own_transcription_errors():
    """Notes up to 12 ms off and a wrong note on a random 16th in every bar:
    the loop holds each bar's figure alone, each note at its median place."""
    loop = _loop(*loop_song(noise=True))["stems"]["other"]["loop"]
    by_bar = _by_bar(loop["notes"])
    assert all(by_bar[b] == _figure(LOOP_P if b % 2 == 0 else LOOP_Q) for b in range(16))
    assert all(abs(p["offset"] - 0.125 * p["step"]) <= 0.012 for k in loop["pattern"] for p in k)


def test_a_variation_bar_keeps_its_own_notes():
    """Bar 10 plays another figure (under the drums): it does not sound like
    the loop (chroma), so it keeps the notes heard there; the rest play the loop."""
    loop = _loop(*loop_song(variation=9))["stems"]["other"]["loop"]
    assert loop["kept"] == [10] and loop["match"]["10"] < 0.85 <= min(v for b, v in loop["match"].items() if b != "10")
    by_bar = _by_bar(loop["notes"])
    assert by_bar[9] == _figure(VARIATION) and by_bar[11] == _figure(LOOP_Q)


def test_a_section_that_comes_back_on_the_loops_second_bar():
    """18 bars; from bar 10 the loop starts again (bar 10 plays LOOP_P), so
    every bar from it plays the other figure than its number says; under the
    drums each is heard thinned. Each bar is placed by its sound and gets
    its own figure; by bar number the shifted bars got the other one's, and
    the unmasked bars at the end voted for the wrong figure."""
    loop = _loop(*loop_song(bars=18, shift_from=9))["stems"]["other"]["loop"]
    assert loop["period_bars"] == 2 and loop["off_phase"] == list(range(10, 19)) and loop["kept"] == []
    assert loop["repeats"] == [[1, 3, 14, 16, 18], [2, 15, 17]]
    by_bar = _by_bar(loop["notes"])
    assert all(by_bar[b] == _figure(LOOP_P if (b if b < 9 else b - 9) % 2 == 0 else LOOP_Q) for b in range(18))


def test_a_lead_over_the_loop_stays():
    """A four-note line over the loop in bars 5-8 (under the drums) is kept
    in those bars with the loop's notes; the per-bar errors (one wrong note
    a bar, not in the audio) still go. As loud as the loop, the line takes
    those bars under the chroma check (0.81-0.84): they keep all they were
    heard with, the line too, but not the loop's notes the drums hid."""
    loop = _loop(*loop_song(lead=range(4, 8), lead_gain=0.15, noise=True))["stems"]["other"]["loop"]
    assert loop["filled"] == list(range(1, 17)) and loop["lead"] == {str(b): 4 for b in range(5, 9)}
    by_bar = _by_bar(loop["notes"])
    for b in range(16):
        figure = _figure(LOOP_P if b % 2 == 0 else LOOP_Q)
        assert by_bar[b] == (figure | _figure(LEAD) if 4 <= b < 8 else figure)
    loud = _loop(*loop_song(lead=range(4, 8), noise=True))["stems"]["other"]["loop"]
    assert loud["kept"] == [5, 6, 7, 8] and all(_figure(LEAD) <= _by_bar(loud["notes"])[b] for b in range(4, 8))


def figure_song(figures, drum_bars=(), seed=0):
    """A song of these figures, one a bar (2 s at 120 BPM); in drum_bars the
    drums (noise, own stem) hide all but each figure's first two notes.
    Returns the stem's "loop" (melodic.build)."""
    rng = np.random.default_rng(seed)
    played = [(2.0 * b + o, p) for b, f in enumerate(figures) for o, p in f]
    heard = [(2.0 * b + o, p) for b, f in enumerate(figures) for i, (o, p) in enumerate(f)
             if i < 2 or b not in drum_bars]
    x = render([(t, p, 0.3) for t, p in played], 2.0 * len(figures))
    drums = np.zeros_like(x)
    for b in drum_bars:
        drums[int(2.0 * b * SR):int(2.0 * (b + 1) * SR)] = 0.3 * rng.standard_normal(2 * SR)
    raw = [{"start_s": t, "end_s": t + 0.3, "midi": p, "amplitude": 0.5, "onset": 0.8, "bend": []}
           for t, p in sorted(heard)]
    analysis = {"grid": {"bpm": 120.0, "phase": 0.0, "beats_per_bar": 4, "beat_unit": 4}, "sections": [],
                "notes_808": [], "source": {"duration_s": 2.0 * len(figures)}, "tuning": {"consensus": 0.0}}
    return _loop(analysis, raw, x, drums)["stems"]["other"]["loop"]


def _moved(figure, semitones):
    return tuple((o, p + semitones) for o, p in figure)


def test_a_figure_over_chords_that_change_every_8_bars_is_not_a_2_bar_loop():
    """The 2-bar figure, a major third lower in bars 9-16 and 25-32, drums in
    the second half of every 8 bars (or none). Read as a 2-bar loop, the
    figure's notes in half the repeats each, both chords went into every
    filled bar: 24 of 32 bars wrong (16 without drums). Its period is 16
    bars now, with too few repeats to vote: nothing is filled."""
    figures = [_moved(LOOP_P if b % 2 == 0 else LOOP_Q, 0 if (b // 8) % 2 == 0 else -4) for b in range(32)]
    for drums in ([b for b in range(32) if b % 8 >= 4], []):
        loop = figure_song(figures, drums)
        assert loop["period_bars"] == 16 and loop["notes"] == []


def test_stabs_under_a_melody_that_never_repeats_are_not_a_loop():
    """Am stabs on beats 1 and 3 under a melody in A minor that never repeats,
    drums in half the bars: the stabs repeat every bar (period 1), but only
    a bar or two sound like each other; voted over 2 repeats, bar 17 got 6
    wrong notes. Too few bars play one loop: left as transcribed."""
    rng = np.random.default_rng(5)
    scale = [57, 59, 60, 62, 64, 65, 67, 69, 71, 72]
    stabs = ((0.0, 57), (0.0, 60), (0.0, 64), (1.0, 57), (1.0, 60), (1.0, 64))
    figures = [stabs + tuple(sorted((0.25 * k + 0.125, int(rng.choice(scale)))
                                    for k in rng.choice(8, 4, replace=False))) for _ in range(32)]
    loop = figure_song(figures, [b for b in range(32) if b % 8 >= 4])
    assert loop["notes"] == [] and "why_none" in loop


def test_drums_in_every_bar_leave_the_loop_as_transcribed():
    """The loop under drums in all 16 bars: no bar is unmasked, and voted
    over masked ones the pattern kept only the two notes each bar let
    through (İÇERİYE so: 563 notes for 786). Nothing is filled."""
    loop = figure_song([LOOP_P if b % 2 == 0 else LOOP_Q for b in range(16)], range(16))
    assert loop["notes"] == [] and loop["filled"] == []


def test_a_kept_bar_keeps_the_notes_melodic_json_has():
    """A bar the loop does not fill keeps the stem's notes as melodic.json
    has them (voted per section, notes put back), not the raw transcription."""
    analysis, raw, x, drums = loop_song(variation=9)
    g = Grid(120.0, 0.0)
    kept, _ = M.stem_notes(raw, x, g)
    kept.append({**kept[-1], "t": 19.5, "end": 19.8, "pitch": 90, "voted": "restored"})  # put back in bar 10
    loop = M.stem_loop(raw, x, g, masker=drums, kept=kept)
    assert loop["kept"] == [10] and (12, 90) in _by_bar(loop["notes"])[9]


def test_a_melody_that_does_not_repeat_is_left_as_heard(tmp_path):
    """Another pitch on every 16th of every bar: no period, no loop notes,
    and plan plays the transcription; given loop notes, plan plays those."""
    from test_live_plan import _fixture

    from refdissect.live import make_plan
    rng = np.random.default_rng(3)
    played = [(0.25 * k, int(rng.integers(55, 80))) for k in range(64)]
    raw = [{"start_s": t, "end_s": t + 0.2, "midi": p, "amplitude": 0.5, "onset": 0.8, "bend": []} for t, p in played]
    analysis = {"grid": {"bpm": 120.0, "phase": 0.0, "beats_per_bar": 4, "beat_unit": 4}, "sections": [],
                "notes_808": [], "source": {"duration_s": 16.0}, "tuning": {"consensus": 0.0}}
    out = M.build(analysis, {"other": {"notes": {"melodic": raw}}},
                  {"other": render([(t, p, 0.3) for t, p in played], 16.0)}, {})
    assert out["stems"]["other"]["loop"]["period_bars"] is None and out["stems"]["other"]["loop"]["notes"] == []
    a, matches, synth = _fixture(tmp_path)
    keys = ("pitch", "start_time", "duration", "velocity")
    as_heard = make_plan(a, matches, synth, tmp_path, melodic=out)["tracks"]["melodic"]["other"]["notes"]
    assert [n["start_time"] for n in as_heard] == [n["start_time"] for n in out["stems"]["other"]["notes"]]
    out["stems"]["other"]["loop"]["notes"] = [{k: n[k] for k in keys} for n in out["stems"]["other"]["notes"][:3]]
    assert len(make_plan(a, matches, synth, tmp_path, melodic=out)["tracks"]["melodic"]["other"]["notes"]) == 3
