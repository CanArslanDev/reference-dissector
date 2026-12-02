"""lines.py: the one voice over a layer held all song, read from the bars that repeat it (MUAMMA's lead)."""

import numpy as np

from refdissect import lines
from refdissect.basicpitch import MIDI_OFFSET, block_times
from refdissect.grid import Grid

GRID = Grid(150.0, 0.0)
SPB = 16
DRONE = (49, 56, 61)  # C#3 G#3 C#4, all song
LOOP = ([(68, 0, 16)], [(69, 0, 8), (63, 8, 16)])  # G#4 | A4 D#4: (pitch, from 16th, to 16th) per bar of the loop


def _posterior(bars=8, hide=(), seed=0):
    """A posterior per 16th of a drone and the 2-bar loop over it; in the
    bars of `hide` the line is lost and a wrong pitch read instead."""
    rng = np.random.default_rng(seed)
    P = rng.uniform(0.0, 0.08, (bars * SPB, 88))
    for m in DRONE:
        P[:, m - MIDI_OFFSET] = 0.6
    for b in range(bars):
        for m, a, z in LOOP[b % 2]:
            P[b * SPB + a:b * SPB + z, (71 if b in hide else m) - MIDI_OFFSET] = 0.5
    return P


def _cells(notes, grid=GRID):
    return {(n["pitch"], i) for n in notes
            for i in range(int(round(n["t"] / grid.step)), int(round(n["end"] / grid.step)))}


def test_the_pitches_held_all_song_are_the_drones():
    assert sorted(lines.static(_posterior(), SPB)) == list(DRONE)


def test_a_bar_takes_the_median_of_the_bars_of_its_class():
    """Bar 3 reads another pitch; with the 3 other bars that play its bar of
    the loop it reads what they do. A class of 2 bars keeps its own."""
    P = _posterior(hide={2})
    M, used = lines.consensus(P, [0, 1] * 4, SPB)
    assert used == [[1, 3, 5, 7], [2, 4, 6, 8]]
    assert M[2 * SPB + 4, 68 - MIDI_OFFSET] == 0.5 and M[2 * SPB + 4, 71 - MIDI_OFFSET] < 0.1
    M, used = lines.consensus(P, [0, 1, 2, 3, 0, 1, 0, 1], SPB)
    assert used == [[1, 5, 7], [2, 6, 8]] and M[2 * SPB + 4, 71 - MIDI_OFFSET] == 0.5


def test_one_line_is_decoded_in_whole_notes():
    """A 16th where the posterior drops does not cut the note, and a single
    16th of another pitch does not take the line."""
    P = _posterior(bars=2)
    P[5, 68 - MIDI_OFFSET] = 0.05
    P[20, 75 - MIDI_OFFSET] = 0.55
    columns = [c for c in range(88) if c + MIDI_OFFSET not in DRONE]
    path = lines.decode(P, columns)
    want = [68] * 16 + [69] * 8 + [63] * 8
    assert [c + MIDI_OFFSET if c is not None else None for c in path] == want
    P[:, :] = 0.05
    assert lines.decode(P, columns) == [None] * 32


def test_per_step_is_the_mean_posterior_of_each_16th():
    frames = 2000
    times = block_times(frames)
    pg = np.zeros((frames, 88), np.float32)
    pg[(times >= 0.2) & (times < 0.4), 40] = 1.0  # 16ths 2 and 3 at 150 BPM
    P = lines.per_step(pg, GRID, 2)
    assert P.shape == (32, 88) and P[2, 40] > 0.9 and P[3, 40] > 0.9 and P[1, 40] < 0.1 and P[4, 40] < 0.1


def test_bars_that_play_the_same_thing_are_one_class():
    """By the posterior over the pitches that are not the drone's; a bar
    that reads nothing there is alone."""
    P = _posterior()
    P[7 * SPB:, :] = 0.02
    columns = [c for c in range(88) if c + MIDI_OFFSET not in DRONE]
    labels = lines.classes(P, columns, SPB)
    assert labels[0] == labels[2] == labels[4] == labels[6] and labels[1] == labels[3] == labels[5]
    assert len(set(labels)) == 3 and labels[7] not in labels[:7]


def test_the_line_is_read_from_the_bars_that_repeat_it():
    """Bar 3 reads the line's pitch for half the bar and a wrong one for the
    rest: read alone it would play that; with the bars that play its bar of
    the loop it plays the loop. The drone's pitches stay out of the line."""
    frames = int(8 * GRID.bar * 22050 / 256) + 200
    times = block_times(frames)
    P = _posterior()
    P[2 * SPB + 8:3 * SPB, 68 - MIDI_OFFSET] = 0.05
    P[2 * SPB + 8:3 * SPB, 71 - MIDI_OFFSET] = 0.5
    pg = P[np.clip((times / GRID.step).astype(int), 0, len(P) - 1)].astype(np.float32)
    got = lines.read(pg, GRID, 8)
    assert sorted(got["static"]) == list(DRONE) and got["bars"] == list(range(1, 9))
    assert got["classes"] == [[1, 3, 5, 7], [2, 4, 6, 8]]
    want = {(m, b * SPB + i) for b in range(8) for m, a, z in LOOP[b % 2] for i in range(a, z)}
    cells = _cells(got["notes"])
    assert len(cells & want) >= 0.95 * len(want) and len(cells - want) <= 0.05 * len(want)
    assert len(got["notes"]) == 12  # a note each, none cut
    alone = lines.decode(P, [c for c in range(88) if c + MIDI_OFFSET not in DRONE])
    assert alone[2 * SPB + 12] == 71 - MIDI_OFFSET


def test_fragments_of_the_line_and_notes_not_held_all_song():
    line = [{"pitch": 68, "start_time": 0.0, "duration": 4.0}]
    notes = [{"pitch": 68, "start_time": 1.0, "duration": 0.5},   # the line again
             {"pitch": 87, "start_time": 2.0, "duration": 0.5},   # its third partial
             {"pitch": 67, "start_time": 0.0, "duration": 0.25},  # a glide into it
             {"pitch": 73, "start_time": 1.0, "duration": 0.5},   # another note
             {"pitch": 68, "start_time": 3.75, "duration": 2.0}]  # mostly after the line
    assert lines.fragments(notes, line) == [0, 1, 2]
    held = [{"pitch": 61, "start_time": 0.0, "duration": 30.0}, {"pitch": 76, "start_time": 4.0, "duration": 2.0}]
    assert lines.not_held(held, 160) == [1]  # 8 of 160 16ths: not the layer held all song


def test_the_melodic_step_gives_the_line_over_a_held_layer_a_track_of_its_own(monkeypatch, tmp_path):
    """MUAMMA in small (test_held's song: a pad all song, G#4 and A4 over it
    by bar): the line is read from the posterior, bar by bar a note; its
    pieces leave the stem's notes and the held ones, and plan plays it on
    "<stem>_line"."""
    import json
    from pathlib import Path

    import soundfile as sf
    from test_held import BAR, BPM, PAD, UPPER, _song
    from test_held import GRID as SONG_GRID
    from test_held import SR as SONG_SR
    from test_melodic import posteriorgram

    from refdissect import basicpitch, pipeline

    def fake(audio, out_dir, presets, files=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = {"stems": {}, "model": "basic-pitch 0.4.0", "backend": "FAKE", "python": "3.11",
                  "settings": {"presets": presets, "files": files or {}}}
        beat = 60 / BPM
        for path in audio:
            name = Path(path).stem
            if name == "other" and Path(path).parent.name == "held":  # a pluck, and the line in pieces
                spans = [(0.4, 0.1, 78)] + [(b * BAR + 0.2 + k * 0.4, 0.2, UPPER[b % 2]) for b in range(8)
                                            for k in range(3)]
            elif name == "other":
                spans = [(b * beat, 0.14, m) for b in range(32) for m in PAD]
            else:
                spans = [(1.0, 0.5, 68)]
            notes = [{"start_s": a, "end_s": a + d, "start_frame": 0, "end_frame": 1, "midi": m, "amplitude": 0.5,
                      "onset": 0.9, "bend": [0]} for a, d, m in sorted(spans)]
            (out_dir / f"{name}.json").write_text(json.dumps({"stem": name,
                                                              "notes": {"melodic": notes, "chord": notes}}))
            pg = posteriorgram([(0.0, 8 * BAR, PAD)] + [(b * BAR, (b + 1) * BAR, (UPPER[b % 2],)) for b in range(8)],
                               8 * BAR)
            # the worker's onset posterior too, with no pluck in it: the stem's notes stay as transcribed
            np.savez_compressed(out_dir / f"{name}.npz", note=pg, onset=np.zeros_like(pg))
            result["stems"][name] = {"notes": str(out_dir / f"{name}.json"),
                                     "posteriorgram": str(out_dir / f"{name}.npz")}
        return result

    stems = tmp_path / "stems"
    stems.mkdir()
    x = _song()
    sf.write(stems / "other.wav", x, SONG_SR, subtype="FLOAT")
    for name in ("drums", "bass", "vocals"):
        sf.write(stems / f"{name}.wav", np.zeros_like(x), SONG_SR)
    analysis = {"source": {"stems": str(stems), "duration_s": 8 * BAR}, "grid": SONG_GRID,
                "bars": [{"bar": b} for b in range(1, 9)], "tuning": {"per_stem": {}, "consensus": 0.0},
                "templates": {}, "events": {}, "notes_808": [], "sections": []}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    monkeypatch.setattr(basicpitch, "transcribe", fake)
    logs = []
    out = pipeline.melodic(tmp_path, log=logs.append)
    other = out["stems"]["other"]
    line = other["line"]
    assert [n["pitch"] for n in line["notes"]] == [UPPER[b % 2] for b in range(8)]
    assert all(abs(n["duration"] - 4.0) < 0.01 for n in line["notes"]) and line["bars"] == list(range(1, 9))
    assert sorted(int(p) for p in line["static"]) == list(PAD)
    # the pluck stays (an octave over the line it would be its partial)
    assert line["left_out"]["notes"] == 24 and [n["pitch"] for n in other["notes"]] == [78]
    assert "from" not in other or other["from"] != "plucks"
    assert other["layers"]["left_out"] == line["left_out"]
    assert any("no plucks that its bars repeat: its notes stay as transcribed" in text for text in logs)
    held = out["sustained"]["other"]["notes"]
    assert held and not {n["pitch"] for n in held} & set(UPPER.values())
    assert any("a line over its held layer: 8 notes in bars 1-8" in text for text in logs)
    plan = pipeline.plan(tmp_path, log=logs.append, lang="tr")
    tracks = plan["tracks"]["melodic"]
    assert list(tracks) == ["other", "other_line", "other_sustained", "vocals"]
    assert tracks["other_line"]["layer"] == "line" and len(tracks["other_line"]["notes"]) == 8


def test_a_line_read_only_under_the_vocal_is_not_kept():
    """Bars 5-8 play another line (E5) and the vocal sings in bars 3-8: the
    loop is heard in bars 1-2 without it and kept everywhere; E5 is heard
    only under it (its echo, as far as this stem tells) and is not."""
    sr = 8000
    vocal = np.zeros(int(8 * GRID.bar * sr))
    vocal[int(2 * GRID.bar * sr):] = 0.1 * np.sin(np.arange(len(vocal) - int(2 * GRID.bar * sr)) * 0.3)
    assert lines.clear_bars(vocal, sr, GRID, 8) == {1, 2}
    assert lines.clear_bars(np.zeros(len(vocal)), sr, GRID, 8) is None  # it never sings: nothing to tell by
    P = _posterior(bars=12)
    for b in (8, 9, 10, 11):
        P[b * SPB:(b + 1) * SPB, [m - MIDI_OFFSET for m in (63, 68, 69)]] = 0.03
        P[b * SPB + 4:b * SPB + 12, 76 - MIDI_OFFSET] = 0.5
    frames = int(12 * GRID.bar * 22050 / 256) + 200
    pg = P[np.clip((block_times(frames) / GRID.step).astype(int), 0, len(P) - 1)].astype(np.float32)
    everywhere = lines.read(pg, GRID, 12)
    assert everywhere["bars"] == list(range(1, 13)) and everywhere["withheld"] == []
    kept = lines.read(pg, GRID, 12, clear={1, 2})
    assert kept["bars"] == list(range(1, 9)) and kept["withheld"] == [9, 10, 11, 12]
    assert {n["pitch"] for n in kept["notes"]} == {63, 68, 69}


def _onsets(bars, plucked, pulse=(), seed=0):
    """An onset posterior (frames x 88): per bar of `bars`, onsets of
    (pitch, 16th) of `plucked[bar]`; `pulse`: (pitch, 16th) in every bar."""
    rng = np.random.default_rng(seed)
    O = rng.uniform(0.0, 0.15, (bars * SPB, 88))
    for b in range(bars):
        for m, i in [*plucked.get(b, ()), *pulse]:
            O[b * SPB + i, m - MIDI_OFFSET] = 0.7
    frames = int(bars * GRID.bar * 22050 / 256) + 200
    # a frame belongs to the 16th whose line is nearest
    return O[np.clip(np.round(block_times(frames) / GRID.step).astype(int), 0, len(O) - 1)].astype(np.float32)


def test_plucks_are_read_from_the_bars_that_repeat_them():
    """Bars 5-8 play an arpeggio C#4 G#4 C#5 (two of its pitches the
    drone's) and are a class: it is written there. A pluck in one bar alone
    is not written, and bars that only pulse on the drone's pitches (the
    kick ducking it) pluck nothing."""
    arp = [(61, 2), (68, 4), (73, 6), (61, 10), (68, 12), (73, 14)]
    held = {49, 56, 61, 73}
    got = lines.plucks(_onsets(8, {4: arp, 5: arp, 6: arp, 7: arp, 1: [(75, 3)]}), GRID, 8, held)
    assert got["classes"] == [[5, 6, 7, 8]]
    starts = {(n["pitch"], int(round(n["t"] / GRID.step))) for n in got["notes"]}
    assert starts == {(m, b * SPB + i) for b in range(4, 8) for m, i in arp}
    assert all(abs(n["end"] - n["t"] - 2 * GRID.step) < 1e-3 for n in got["notes"])
    only_pulse = lines.plucks(_onsets(8, {}, pulse=[(61, 0), (56, 8)]), GRID, 8, held)
    assert only_pulse == {"notes": [], "classes": []}


def test_a_part_plays_in_bars_in_a_row():
    assert lines.in_runs([1, 2, 3, 7, 10, 11, 20, 21, 22, 23]) == {1, 2, 3, 20, 21, 22, 23}
    arp = [(61, 2), (68, 4), (73, 6)]
    # two bars of plucks here and two there: no stretch of the song, nothing written
    got = lines.plucks(_onsets(12, {1: arp, 2: arp, 8: arp, 9: arp}), GRID, 12, {49, 56, 61, 73})
    assert got == {"notes": [], "classes": []}
    # a 2-bar figure is two classes; together their bars are a run
    other = [(63, 2), (70, 4), (75, 6)]
    got = lines.plucks(_onsets(12, {b: (arp if b % 2 else other) for b in range(4, 10)}), GRID, 12, {49, 56, 61, 73})
    assert got["classes"] == [[5, 7, 9], [6, 8, 10]] and len(got["notes"]) == 18


def test_a_note_that_swells_in_reaches_back_to_where_its_pitch_sounds():
    """G#4 at 0.15 for the first 6 16ths of its bars (under what a rest
    counts), then 0.5: decoded from the 7th, written from the bar's start,
    and not into the bar before (which plays A4 and D#4 to its end)."""
    P = _posterior()
    for b in (0, 2, 4, 6):
        P[b * SPB:b * SPB + 6, 68 - MIDI_OFFSET] = 0.15
    frames = int(8 * GRID.bar * 22050 / 256) + 200
    pg = P[np.clip((block_times(frames) / GRID.step).astype(int), 0, len(P) - 1)].astype(np.float32)
    columns = [c for c in range(88) if c + MIDI_OFFSET not in DRONE]
    assert lines.decode(P, columns)[:6] == [None] * 6
    got = lines.read(pg, GRID, 8)
    starts = {int(round(n["t"] / GRID.step)) for n in got["notes"] if n["pitch"] == 68}
    assert starts == {0, 2 * SPB, 4 * SPB, 6 * SPB}


def test_held_notes_of_a_pitch_are_joined_over_a_short_gap():
    notes = [{"pitch": 61, "start_time": 0.0, "duration": 2.0, "velocity": 80},
             {"pitch": 61, "start_time": 2.5, "duration": 1.5, "velocity": 100},   # half a beat on: the same note
             {"pitch": 61, "start_time": 5.0, "duration": 1.0, "velocity": 90},    # a beat on: another
             {"pitch": 56, "start_time": 2.0, "duration": 1.0, "velocity": 70}]
    got = lines.joined(notes)
    assert [(n["pitch"], n["start_time"], n["duration"]) for n in got] == [(61, 0.0, 4.0), (56, 2.0, 1.0),
                                                                             (61, 5.0, 1.0)]
    assert got[0]["velocity"] == 100 and notes[0]["duration"] == 2.0  # the notes given are left as they were


def test_a_note_held_over_a_bar_line_plays_in_both_bars():
    """A lead of 2-bar notes in bars 1-8: each starts in every second bar,
    and counted by its first bar alone the line was in no run of bars and
    left out whole."""
    P = np.random.default_rng(0).uniform(0.0, 0.08, (12 * SPB, 88))
    for m in DRONE:
        P[:, m - MIDI_OFFSET] = 0.6
    for k, m in enumerate((76, 75, 76, 75)):
        P[2 * k * SPB:(2 * k + 2) * SPB, m - MIDI_OFFSET] = 0.5
    frames = int(12 * GRID.bar * 22050 / 256) + 200
    pg = P[np.clip((block_times(frames) / GRID.step).astype(int), 0, len(P) - 1)].astype(np.float32)
    got = lines.read(pg, GRID, 12)
    assert [(n["pitch"], round(n["t"] / GRID.bar), round(n["end"] / GRID.bar)) for n in got["notes"]] == [
        (76, 0, 2), (75, 2, 4), (76, 4, 6), (75, 6, 8)]
    assert got["bars"] == list(range(1, 9)) and got["withheld"] == []


def test_the_bars_without_the_vocal_whatever_share_of_the_song_it_sings_in():
    sr = 8000
    n = int(GRID.bar * sr)
    rng = np.random.default_rng(0)
    vocal = rng.normal(0, 0.005, 40 * n)  # bleed, 26 dB under the singing
    for b in (10, 11, 12):  # it sings in 3 bars of 40
        vocal[b * n:(b + 1) * n] += 0.1 * np.sin(np.arange(n) * 0.3)
    assert lines.clear_bars(vocal, sr, GRID, 40) == set(range(1, 41)) - {11, 12, 13}
    # verses 16 dB under a chorus are sung bars too (measured from the loudest bar they were bars without it)
    song = rng.normal(0, 0.0005, 40 * n)
    for b in range(8, 36):
        song[b * n:(b + 1) * n] += (0.1 if b >= 32 else 0.016) * np.sin(np.arange(n) * 0.3)
    assert lines.clear_bars(song, sr, GRID, 40) == set(range(1, 9)) | set(range(37, 41))
    everywhere = 0.1 * np.sin(np.arange(40 * n) * 0.3)
    assert lines.clear_bars(everywhere, sr, GRID, 40) is None  # no bar to tell by: every line is kept
    assert lines._own([1, 1, 1, 2], None) == {1, 2, 3, 4}


def test_no_note_starts_before_the_audio():
    """A first bar line 30 ms before the audio's start: a note on it starts
    at 0 s (a negative time, and plan's MIDI file could not be written)."""
    grid = Grid(150.0, -0.03)
    frames = int(8 * grid.bar * 22050 / 256) + 200
    step = np.clip(np.floor((block_times(frames) - grid.phase) / grid.step).astype(int), 0, 8 * SPB - 1)
    got = lines.read(_posterior()[step].astype(np.float32), grid, 8)
    assert got["notes"][0]["t"] == 0.0 and got["notes"][0]["end"] > 1.5 and got["bars"][0] == 1
    arp = [(68, 0), (61, 2), (68, 4), (73, 6)]
    near = np.clip(np.round((block_times(frames) - grid.phase) / grid.step).astype(int), 0, 8 * SPB - 1)
    O = np.zeros((8 * SPB, 88), np.float32)
    for b in range(8):
        for m, i in arp:
            O[b * SPB + i, m - MIDI_OFFSET] = 0.7
    plucked = lines.plucks(O[near], grid, 8, {49, 56, 61, 73})["notes"]
    assert plucked and min(n["t"] for n in plucked) == 0.0 and all(n["end"] > n["t"] for n in plucked)


def test_the_held_layers_own_pitches_are_not_the_lines_partials():
    line = [{"pitch": 68, "start_time": 0.0, "duration": 4.0}]
    held = [{"pitch": 80, "start_time": 0.0, "duration": 1.0},   # the drone's G#5, an octave over the line
            {"pitch": 68, "start_time": 1.0, "duration": 1.0}]   # the line itself, read as held
    assert lines.fragments(held, line) == [0, 1] and lines.fragments(held, line, keep={80: 0.8}) == [1]


def test_nothing_is_read_in_no_bars():
    empty = np.zeros((0, 88), np.float32)
    assert lines.read(empty, GRID, 0)["notes"] == [] and lines.plucks(empty, GRID, 0, set())["notes"] == []
    assert lines.classes(empty, [1, 2], SPB) == [] and lines.static(empty, SPB) == {}


def _layered(onsets, loop=False):
    """A stem's part of melodic.json after the transcription, and its
    sustained layer, for pipeline._line: the drone's notes and a G#5 over
    it in pieces, the stem's transcribed notes, the posterior of the drone
    and the 2-bar loop."""
    from refdissect.audio import SR as PIPE_SR
    from refdissect.pipeline import _line
    beats = 8 * 4
    info = {"notes": [{"pitch": 78, "start_time": 1.0, "duration": 0.25, "t": 0.4, "end": 0.5, "velocity": 90},
                      {"pitch": 68, "start_time": 0.5, "duration": 0.5, "t": 0.2, "end": 0.4, "velocity": 90}]}
    if loop:
        info["loop"] = {"notes": [dict(info["notes"][0])], "period_bars": 1, "similarity": 0.9}
    held = {"notes": [{"pitch": m, "start_time": 0.0, "duration": float(beats), "velocity": 100} for m in DRONE]
            + [{"pitch": 80, "start_time": float(b), "duration": 0.75, "velocity": 90} for b in range(beats)]
            + [{"pitch": 68, "start_time": 0.0, "duration": 4.0, "velocity": 90}]}
    frames = int(8 * GRID.bar * 22050 / 256) + 200
    P = _posterior()
    P[:, 80 - MIDI_OFFSET] = 0.6  # the drone holds G#5 too
    pg = P[np.clip((block_times(frames) / GRID.step).astype(int), 0, len(P) - 1)].astype(np.float32)
    analysis = {"grid": {"bpm": 150.0, "phase": 0.0}}
    logs = []
    x = np.zeros(int(8 * GRID.bar * PIPE_SR), np.float32)
    _line({"stems": {"other": info}}, {"other": held}, "other", analysis, x, 1.0, pg, 0.0, None, logs.append,
          onsets=onsets)
    return info, held, logs


def test_the_plucks_take_the_transcribed_notes_place_only_where_some_are_read():
    arp = [(61, 2), (68, 4), (73, 6), (61, 10), (63, 12), (73, 14)]
    info, held, logs = _layered(_onsets(8, {b: arp for b in range(8)}), loop=True)
    assert info["from"] == "plucks" and info["notes_transcribed"] == 2 and info["plucks"]["classes"]
    assert info["loop"]["notes"] == [] and any("its notes are the plucks" in text for text in logs)
    # 6 plucks a bar. The line's own are its fragments: the G#4 in every bar (the line's pitch, or a semitone
    # under its A4) and the D#4 in the bars where the line plays D#4 then; the rest are the stem's notes
    by_bar = {b: sorted(n["pitch"] for n in info["notes"] if int(n["start_time"] // 4) == b) for b in range(8)}
    assert all(by_bar[b] == ([61, 61, 63, 73, 73] if b % 2 == 0 else [61, 61, 73, 73]) for b in range(8))
    assert info["layers"]["left_out"]["notes"] == 12
    none, _, logs = _layered(np.zeros((1400, 88), np.float32))
    assert "from" not in none and [n["pitch"] for n in none["notes"]] == [78]  # 68 is the line's
    assert any("its notes stay as transcribed" in text for text in logs)
    without, _, _ = _layered(None)
    assert "from" not in without and [n["pitch"] for n in without["notes"]] == [78]


def test_the_drone_keeps_its_notes_under_the_line():
    """The drone's G#5 in pieces, an octave over the line's G#4: the pieces
    stay (as the line's partials they left it a hole in every bar of the
    line) and are joined; the G#4 read as held is the line's and goes."""
    info, held, _ = _layered(None)
    by = {}
    for n in held["notes"]:
        by.setdefault(n["pitch"], []).append((n["start_time"], n["duration"]))
    assert 68 not in by and by[80] == [(0.0, 31.75)] and all(by[m] == [(0.0, 32.0)] for m in DRONE)
    assert info["layers"]["left_out"] == {"notes": 1, "held": 1} and "80" in info["layers"]["static"]


def test_the_sustained_command_leaves_a_stem_read_as_layers_as_the_melodic_step_wrote_it(monkeypatch, tmp_path):
    """refdissect sustained after melodic put the held notes the line's
    reading had taken out back into melodic.json, and looked for the layer
    with the plucks as the stem's transcription. It reads the layer on its
    own now, says so, and leaves melodic.json alone; a stem not read as
    layers is written as before."""
    import json

    from refdissect import sustained
    seen = []

    def layer(path, analysis, notes=None, short_out=None, **_):
        seen.append((notes, short_out))
        return {"notes": [{"pitch": 61, "start_time": 0.0, "duration": 8.0, "velocity": 100}], "bars": [[1, 2]]}

    monkeypatch.setattr(sustained, "layer", layer)
    (tmp_path / "analysis.json").write_text(json.dumps({"source": {"stems": str(tmp_path)}, "grid": {"bpm": 150.0}}))
    kept = {"notes": [{"pitch": 49, "start_time": 0.0, "duration": 32.0, "velocity": 90}], "mode": "through"}
    plucks = [{"pitch": 68, "start_time": 1.0, "duration": 0.5}]
    melodic = {"stems": {"other": {"notes": plucks, "from": "plucks", "layers": {"left_out": {}}},
                         "piano": {"notes": plucks}},
               "sustained": {"other": kept}}
    (tmp_path / "melodic.json").write_text(json.dumps(melodic))
    logs = []
    sustained.run(tmp_path, "other", log=logs.append)
    assert seen[-1] == (None, None) and json.loads((tmp_path / "melodic.json").read_text()) == melodic
    assert any("melodic.json is left as that step wrote it" in text for text in logs)
    sustained.run(tmp_path, "piano", log=logs.append)
    assert seen[-1][0] == plucks and seen[-1][1] is not None
    assert json.loads((tmp_path / "melodic.json").read_text())["sustained"]["piano"]["bars"] == [[1, 2]]
