import inspect
import json
import re
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from refdissect.audio import PRE, SR, attack_time
from refdissect.live import make_plan, no_overlaps, recurring, velocities, write_midi


def test_no_overlaps_and_velocities():
    notes = [{"pitch": 38, "start_time": 0.0, "duration": 1.0, "velocity": 100},
             {"pitch": 38, "start_time": 0.5, "duration": 1.0, "velocity": 100},
             {"pitch": 42, "start_time": 0.25, "duration": 1.0, "velocity": 90}]
    out = no_overlaps(notes, 1.0)
    first = next(n for n in out if n["pitch"] == 38 and n["start_time"] == 0.0)
    assert first["duration"] < 0.5
    assert velocities([0.5, 1.0, 1.0]) == [64, 127, 127]
    # under Live 12.4.6's law at "Vol < Vel" 35 %: half the gain is 6.02 dB down, 43 steps of 0.14 dB; the
    # floor (35/127 of the 90th percentile) is 11.2 dB down
    assert velocities([0.5, 1.0, 1.0], vol_vel=0.35) == [84, 127, 127]
    assert velocities([0.01, 1.0], vol_vel=0.35) == [47, 127]


def _fixture(tmp_path):
    snare = tmp_path / "snare.wav"
    sf.write(snare, np.random.default_rng(0).standard_normal(SR // 4) * 0.5, SR)
    for stem in ("drums", "bass", "other"):
        sf.write(tmp_path / f"{stem}.wav", np.random.default_rng(1).standard_normal(SR * 4) * 0.1, SR)
    shot = tmp_path / "808 (synth).wav"
    sf.write(shot, np.sin(2 * np.pi * 33.2 * np.arange(SR) / SR) * 0.9, SR)
    analysis = {
        "grid": {"bpm": 120.0}, "source": {"duration_s": 4.0},
        "templates": {"sound_1": {"detected_hits": 20, "clean": 1.0},
                      "sound_2": {"detected_hits": 20, "clean": 1.0}},
        "events": {"sound_1": [{"t": 0.5 * k, "gain": 1.0} for k in range(8)],
                   "sound_2": [{"t": 0.25 + 0.5 * k, "gain": 0.5} for k in range(8)]},
        "notes_808": [{"t": 0.0, "end": 1.0, "pitch": 24, "peak": 1.0}],
        "sections": [{"name": "A", "start_bar": 1, "end_bar": 2}]}
    top = [{"path": str(snare), "ncc": 0.97, "semitones": -1.0}, {"path": str(snare), "ncc": 0.5, "semitones": 0.0}]
    matches = {"sound_1": {"role": "snare", "top": top, "verdict": "same sample", "same_as": None},
               "sound_2": {"role": "snare", "top": top, "verdict": "same sound as sound_1", "same_as": "sound_1"}}
    synth = {"root_midi": 24, "file_name": shot.name, "file": str(shot)}
    return analysis, matches, synth


def test_plan(tmp_path):
    analysis, matches, synth = _fixture(tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path)
    pads = plan["tracks"]["drums"]["pads"]
    assert list(pads) == ["38"] and pads["38"]["transpose"] == -1
    notes = plan["tracks"]["drums"]["notes"]
    assert len(notes) == 16 and {n["pitch"] for n in notes} == {38}  # same_as shares the pad
    # 0.25 s at 120 BPM, 1 ms early: the snare a semitone down (0.265 s) still plays then, and Live starts it 1 ms late
    assert notes[0]["start_time"] == 0.0 and notes[1]["start_time"] == 0.498
    assert plan["tracks"]["808"]["transpose"] == 36  # MIDI 24 plays the sample's own pitch
    assert plan["stems"]["drums"]["mute"] and not plan["stems"]["other"]["mute"]
    assert plan["locators"] == [["A (1)", 0.0]]
    assert "drums_track_db" in plan["levels"] and "808_track_db" in plan["levels"]


def test_drum_notes_go_where_their_hits_attack(tmp_path):
    """A template whose hits start 19 ms before its window says (attack_s
    under PRE: detect.starts_before) has its notes there: at t_attack, or
    at t plus that lead when a hit carries only t."""
    analysis, matches, synth = _fixture(tmp_path)
    analysis["templates"]["sound_1"]["attack_s"] = PRE / SR - 0.019
    analysis["events"]["sound_1"] = [{"t": 0.1 + 0.5 * k, "gain": 1.0} for k in range(8)]
    first = min(n["start_time"] for n in make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["notes"])
    assert first == pytest.approx((0.1 - 0.019) * 2, abs=1e-4)  # beats at 120 BPM
    analysis["events"]["sound_1"][0]["t_attack"] = 0.09
    first = min(n["start_time"] for n in make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["notes"])
    assert first == pytest.approx(0.18, abs=1e-4)


def test_a_pads_sample_attacks_where_its_hit_did(tmp_path):
    """A note starts as long before its hit's t_attack as the pad's sample
    takes to attack as Simpler plays it (pad_lead), so the plan, timed as
    Live plays it (evaluate.estimate_from_plan), attacks where the analysis
    heard each hit; a sample with 6 ms in front of its attack played every
    hit that much late."""
    from refdissect import evaluate
    analysis, matches, synth = _fixture(tmp_path)
    late = tmp_path / "late.wav"
    sf.write(late, np.r_[np.zeros(int(0.006 * SR)), np.random.default_rng(2).standard_normal(SR // 4) * 0.5], SR)
    matches["sound_1"]["top"] = [{"path": str(late), "ncc": 0.97, "semitones": -1.0}]
    del matches["sound_2"]
    hits = [0.1 + 0.5 * k for k in range(8)]
    analysis["events"]["sound_1"] = [{"t": t, "t_attack": t, "gain": 1.0} for t in hits]
    est = evaluate.estimate_from_plan(make_plan(analysis, matches, synth, tmp_path), root=tmp_path)
    played = sorted(e["t_attack"] for e in est["drums"])
    assert np.max(np.abs(np.array(played) - hits)) < 1e-4


def test_a_hit_live_starts_late_is_planned_1_ms_early(tmp_path):
    """Live starts a hit that comes while its pad's hit before still plays
    1 ms late (render.pad_hits): its note goes 1 ms earlier, so that the
    plan, played as Live plays it, attacks where the analysis heard every
    hit; one that comes after the file before has ended keeps its place."""
    from refdissect import evaluate
    analysis, matches, synth = _fixture(tmp_path)
    del matches["sound_2"]
    hits = [0.1, 0.3, 0.5, 1.2, 1.4]  # the snare a semitone down lasts 0.265 s
    analysis["events"]["sound_1"] = [{"t": t, "t_attack": t, "gain": 1.0} for t in hits]
    plan = make_plan(analysis, matches, synth, tmp_path)
    starts = np.array([n["start_time"] for n in plan["tracks"]["drums"]["notes"]]) / 2  # s at 120 BPM
    assert np.diff(starts) == pytest.approx([0.199, 0.2, 0.701, 0.199], abs=1e-4)
    est = evaluate.estimate_from_plan(plan, root=tmp_path)["drums"]
    assert [e["flags"] for e in est] == [[], ["retrigger"], ["retrigger"], [], ["retrigger"]]
    assert np.max(np.abs(np.array([e["t_attack"] for e in est]) - hits)) < 1e-4


def test_the_drum_fader_hears_the_pads_as_live_plays_them(tmp_path):
    """The drum track whose RMS sets the drum fader (_unity_drums) plays a
    pad's hits on one voice, as Live does and render_plan renders it: the
    snare a semitone down (0.265 s) hit every 0.2 s, each hit cutting the
    one before, plays 1.05 dB under its hits summed."""
    from refdissect.audio import rms_db
    from refdissect.live import _unity_drums
    from refdissect.render import render_plan
    analysis, matches, synth = _fixture(tmp_path)
    del matches["sound_2"]
    analysis["events"]["sound_1"] = [{"t": 0.2 * k, "t_attack": 0.2 * k, "gain": 1.0} for k in range(15)]
    plan = make_plan(analysis, matches, synth, tmp_path)
    m = render_plan(plan, tmp_path / "live", faders=False, n_samples=4 * SR)
    live = sf.read(tmp_path / "live" / m["drums"], dtype="float32")[0]
    assert np.allclose(_unity_drums(plan, 4 * SR), live, atol=1e-6)
    m = render_plan(plan, tmp_path / "sum", faders=False, n_samples=4 * SR, mono=False)
    summed = sf.read(tmp_path / "sum" / m["drums"], dtype="float32")[0]
    assert rms_db(summed) - rms_db(live) == pytest.approx(1.05, abs=0.02)


@pytest.mark.parametrize("named", ["sound_1", "sound_3"])
def test_a_sound_is_as_clean_as_the_templates_merged_into_it(tmp_path, named):
    """layers.explain merged a clean template into a less clean one of the
    same sound (layers-2: the low-band snare, 16 matched-filter peaks at NCC
    0.9 or more, into the snare-band one, clean 0.44): the sound gets its
    pad whichever of the two carries the hits."""
    analysis, matches, synth = _fixture(tmp_path)
    other = "sound_3" if named == "sound_1" else "sound_1"
    analysis["templates"] = {named: {"detected_hits": 16, "clean": 0.44},
                             other: {"detected_hits": 0, "clean": 0.0,
                                     "peak_ncc_histogram_0.3_to_1.0": [5, 1, 0, 0, 0, 0, 16]}}
    analysis["events"] = {named: [{"t": 0.5 * k, "gain": 1.0} for k in range(8)], other: []}
    analysis["layers"] = {"merged": {other: {"into": named, "offset_ms": -0.25}}}
    matches = {named: matches["sound_1"], other: {**matches["sound_1"], "verdict": f"same sound as {named}",
                                                  "same_as": named}}
    plan = make_plan(analysis, matches, synth, tmp_path)
    assert [p["template"] for p in plan["tracks"]["drums"]["pads"].values()] == [named]
    assert len(plan["tracks"]["drums"]["notes"]) == 8


def _bars(tmp_path, times, info, match):
    """A 16-bar beat (120 BPM, a bar is 2 s) with one template, its hits
    at `times`, and its match."""
    analysis, matches, synth = _fixture(tmp_path)
    analysis["source"]["duration_s"] = 32.0
    analysis["grid"].update(phase=0.0, beats_per_bar=4, beat_unit=4)
    analysis["templates"] = {"sound_1": {"detected_hits": len(times), "clean": 1.0, **info}}
    analysis["events"] = {"sound_1": [{"t": t, "t_attack": t, "gain": 1.0} for t in times]}
    top = [{**matches["sound_1"]["top"][0], "ncc": match.get("ncc", 0.97)}]
    return analysis, {"sound_1": {**matches["sound_1"], "top": top, **match}}, synth


def test_a_sound_heard_once_every_other_bar_gets_a_pad(tmp_path):
    """An open hat on beat 4 of every other bar: 8 hits in 16 bars, under
    the 12 a pad needed (the suite's open hats: plan F1@20 0.043, against
    0.979 in the analysis), but as many as discover() asks of its rarest
    sounds, and every one of them recurs."""
    hits = [4.0 * k + 1.75 for k in range(8)]
    plan = make_plan(*_bars(tmp_path, hits, {"found": "grid"}, {"role": "hat", "verdict": "same sample"}), tmp_path)
    assert [p["template"] for p in plan["tracks"]["drums"]["pads"].values()] == ["sound_1"]
    assert len(plan["tracks"]["drums"]["notes"]) == 8


def test_hits_that_never_recur_are_no_drum_sound(tmp_path):
    """A melodic loop at its own tempo leaves transients in the drum stem
    that discover()'s residual pass groups into a clean template, close to
    a library kick. Its hits sit at a new place of the bar every time; the
    same hits on one place of the bar keep it."""
    loop = [1.37 * k + 0.11 for k in range(16)]
    info, match = {"found": "residual"}, {"role": "kick", "verdict": "same family", "ncc": 0.9}
    assert recurring(loop, 2.0) < 0.2
    assert not make_plan(*_bars(tmp_path, loop, info, match), tmp_path)["tracks"]["drums"]["pads"]
    steady = [2.0 * k + 0.5 for k in range(16)]
    assert recurring(steady, 2.0) == 1.0
    assert make_plan(*_bars(tmp_path, steady, info, match), tmp_path)["tracks"]["drums"]["pads"]


def _ramp(tmp_path, times, info, match, bars: int = 32, rise: float = 0.03):
    """A beat whose tempo rises `rise` over its `bars` bars from 120 BPM (its
    last bar 59 ms shorter than its first) on the constant grid through its
    beats, as fit_grid keeps it, with one template whose hits are the
    quarter-note lines at `times` (indices); and those lines."""
    lines = np.r_[0.0, np.cumsum(0.5 * (1 - rise * np.arange(4 * bars) / (4 * bars)))]
    analysis, matches, synth = _bars(tmp_path, lines[times].tolist(), info, match)
    analysis["source"]["duration_s"] = float(lines[-1])
    analysis["grid"]["bpm"] = 60 / float(np.polyfit(np.arange(len(lines)), lines, 1)[0])
    return (analysis, matches, synth), lines


def test_a_sound_found_on_the_beat_needs_no_recurrence(tmp_path):
    """Recurrence is measured on the grid's constant tempo, so it tests the
    tempo too: on a tempo rising 3 % the kick on every bar line stops
    recurring (lag-1 bars up to 30 ms off), and with every template held
    to it the suite's drums fell 0.866 -> 0.507 (plan F1@20). A sound
    discover() found on the places of the beat needs none."""
    (analysis, matches, synth), lines = _ramp(tmp_path, slice(0, -1, 4), {"found": "grid"},
                                              {"role": "kick", "verdict": "same sample", "ncc": 0.97})
    assert recurring(lines[:-1:4], 240 / analysis["grid"]["bpm"]) < 0.3
    plan = make_plan(analysis, matches, synth, tmp_path)
    assert [p["template"] for p in plan["tracks"]["drums"]["pads"].values()] == ["sound_1"]
    assert len(plan["tracks"]["drums"]["notes"]) == 32


def test_a_residual_sound_recurs_on_the_grids_tempo_map(tmp_path):
    """Where the beats drift from the constant grid, fit_grid keeps them as
    tempo_map; a residual template's hits recur on it (bar_clock): on the
    suite with every time warped by a 3 % rise, plan drums F1@20 0.855
    without the map, 0.867 with it (0.866 unwarped)."""
    (analysis, matches, synth), lines = _ramp(tmp_path, slice(3, -1, 8), {"found": "residual"},  # beat 4, odd bars
                                              {"role": "hat", "verdict": "same sample", "ncc": 0.97})
    assert not make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["pads"]
    analysis["grid"]["tempo_map"] = lines.tolist()
    assert len(make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["notes"]) == 16


def test_a_residual_sound_recurs_at_its_own_tempo_after_a_tempo_change(tmp_path):
    """Two tempi: the grid follows the longer part (grid.tempo_change), and
    a sound of the other part recurs at that part's tempo. Two suite beats
    joined (v1-2 then tempo95-2, B's templates all residual): B's sounds
    plan F1@20 0 -> 0.982 (mean)."""
    hits = [16.0 + 0.4 + 240 / 142 * k for k in range(8)]  # 8 bars at 142 BPM after 8 at 120
    analysis, matches, synth = _bars(tmp_path, hits, {"found": "residual"},
                                     {"role": "snare", "verdict": "same sample", "ncc": 0.97})
    analysis["source"]["duration_s"] = 16.0 + 8 * 240 / 142
    assert recurring(hits, 2.0) == 0.0
    assert not make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["pads"]
    analysis["grid"]["tempo_change"] = {"until": 16.0, "from": 16.0, "ratio": round(142 / 120, 3),
                                        "grid_follows": "first", "span_s": [0.0, 16.0]}
    assert len(make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["notes"]) == 8


def test_a_residual_template_is_no_backbone(tmp_path):
    """A kick or snare far from anything in the library plays as the
    backbone only when discover() found it on the places of the beat; one
    of its residual pass (found where no template of its band plays) needs
    a close match, as any other sound does."""
    hits = [2.0 * k + 0.5 for k in range(16)]
    match = {"role": "kick", "verdict": "no close match", "ncc": 0.7}
    assert make_plan(*_bars(tmp_path, hits, {"found": "grid"}, match), tmp_path)["tracks"]["drums"]["pads"]
    assert not make_plan(*_bars(tmp_path, hits, {"found": "residual"}, match), tmp_path)["tracks"]["drums"]["pads"]
    close = {**match, "ncc": 0.9, "verdict": "same family"}
    assert make_plan(*_bars(tmp_path, hits, {"found": "residual"}, close), tmp_path)["tracks"]["drums"]["pads"]


def test_a_pad_plays_each_moment_once(tmp_path):
    """Two templates of one sound (same_as: the same file, found in two
    bands) share a pad; where both found the same strike, the pad plays it
    once. On 5 of the suite's seed-2 beats a snare-band template of the
    kick-and-hat moments played the hat's file a second time on 6-15 of
    them."""
    analysis, matches, synth = _fixture(tmp_path)
    analysis["events"]["sound_2"] += [{"t": 0.5 * k + 0.002, "gain": 0.5} for k in (0, 2, 4, 6)]
    notes = make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["notes"]
    assert len(notes) == 16 and {n["pitch"] for n in notes} == {38}


def test_the_backbone_plays_its_kicks_once(tmp_path):
    """swing66-2: a snare-band template of 10 of the kick's moments, closer
    to a library kick (NCC 0.895) than the kick itself (0.713, played as
    the backbone), took pad 36 and played those kicks a second time. The
    backbone is planned first and plays each kick once; a template of only
    its kicks gets no pad."""
    analysis, matches, synth = _bars(tmp_path, [1.0 * k + 0.25 for k in range(32)], {"found": "grid"},
                                     {"role": "kick", "verdict": "no close match", "ncc": 0.713})
    analysis["templates"]["sound_2"] = {"detected_hits": 10, "clean": 0.8, "found": "grid"}
    analysis["events"]["sound_2"] = [{"t": t + 0.001, "t_attack": t + 0.001, "gain": 1.0}
                                     for t in [2.0 * k + 0.25 for k in range(10)]]
    matches["sound_2"] = {**matches["sound_1"], "top": [{**matches["sound_1"]["top"][0], "ncc": 0.895}]}
    plan = make_plan(analysis, matches, synth, tmp_path)
    assert [p["template"] for p in plan["tracks"]["drums"]["pads"].values()] == ["sound_1"]
    assert len(plan["tracks"]["drums"]["notes"]) == 32


def test_pitched_copies_get_transposed_pads(tmp_path):
    """Hits of a pitched copy (detect: semitones) play on pads of their own,
    the sound's sample transposed that much further, the plain ones on the
    sound's pad; and the plan scores them as sounds of their own."""
    from refdissect import evaluate
    analysis, matches, synth = _fixture(tmp_path)
    analysis["events"]["sound_1"] += [{"t": 0.2 + 0.5 * k, "gain": 1.0, "semitones": 1 + k % 2} for k in range(6)]
    analysis["events"]["sound_2"].append({"t": 3.9, "gain": 0.5, "semitones": 1})  # its twin's copy: the same pad
    plan = make_plan(analysis, matches, synth, tmp_path)
    pads = plan["tracks"]["drums"]["pads"]
    assert pads["38"]["transpose"] == -1 and (pads["54"]["transpose"], pads["55"]["transpose"]) == (0, 1)
    assert len(pads) == 3
    notes = plan["tracks"]["drums"]["notes"]
    assert sum(n["pitch"] == 54 for n in notes) == 4 and sum(n["pitch"] == 55 for n in notes) == 3
    est = evaluate.estimate_from_plan(plan, root=tmp_path)
    assert {s: v["semitones"] for s, v in est["sounds"].items() if s != "808"} == {"38": -1, "54": 0, "55": 1}


def test_the_same_file_at_another_pitch_plays_on_a_pad_of_its_own(tmp_path):
    """A template found twice (same_as) as the same file 3 semitones lower
    (producer-2's hat at -3, found as a template of its own) plays on a pad
    of that file transposed so far, and its pitched copies from there; at
    the twin's pitch it shared the twin's pad and played 3 semitones high."""
    analysis, matches, synth = _fixture(tmp_path)
    matches["sound_2"]["top"] = [{**matches["sound_1"]["top"][0], "semitones": -4.0}]
    analysis["events"]["sound_2"].append({"t": 3.9, "gain": 0.5, "semitones": 2})
    plan = make_plan(analysis, matches, synth, tmp_path)
    pads = plan["tracks"]["drums"]["pads"]
    assert pads["38"]["transpose"] == -1 and (pads["54"]["transpose"], pads["55"]["transpose"]) == (-4, -2)
    notes = plan["tracks"]["drums"]["notes"]
    assert [sum(n["pitch"] == p for n in notes) for p in (38, 54, 55)] == [8, 8, 1]


def test_locators_on_the_bar_lines(tmp_path):
    """Bar 1 starts at the grid's phase (here 1 s = 2 beats), bars of 3 beats in 3/4."""
    analysis, matches, synth = _fixture(tmp_path)
    analysis["grid"].update(phase=1.0, beats_per_bar=3, beat_unit=4)
    analysis["sections"] = [{"name": "A", "start_bar": 1, "end_bar": 2}, {"name": "B", "start_bar": 3, "end_bar": 4}]
    plan = make_plan(analysis, matches, synth, tmp_path)
    assert plan["locators"] == [["A (1)", 2.0], ["B (3)", 8.0]]


def test_a_3_4_plan_lasts_whole_bars_of_it_and_is_built_in_it(tmp_path):
    """The plan carries the grid's meter and lasts whole bars of it, and
    estimate_from_plan times it in that meter; its blueprint sets Live's
    time signature to it (build_from_blueprint sets it before the locators:
    test_live_build_blueprint)."""
    from refdissect import evaluate
    from refdissect.blueprint import make_blueprint
    analysis, matches, synth = _fixture(tmp_path)
    analysis["grid"].update(beats_per_bar=3, beat_unit=4)
    analysis["sections"] = [{"name": "A", "start_bar": 1, "end_bar": 4}, {"name": "B", "start_bar": 4, "end_bar": 5}]
    plan = make_plan(analysis, matches, synth, tmp_path)
    assert (plan["beats_per_bar"], plan["beat_unit"], plan["length_beats"]) == (3, 4, 9.0)  # 8 beats, 3 bars
    time = evaluate.estimate_from_plan(plan, root=tmp_path)["time"]
    assert time["beats_per_bar"] == 3 and time["downbeats_s"][:3] == [0.0, 1.5, 3.0]
    assert plan["locators"] == [["A (1)", 0.0], ["B (4)", 9.0]]
    assert make_blueprint(plan, "Song", made="refdissect test", log=lambda _: None)["time_signature"] == "3/4"


def test_midi_files(tmp_path):
    analysis, matches, synth = _fixture(tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path)
    written = write_midi(plan, tmp_path / "midi")
    mid = mido.MidiFile(str(written[0]))
    ons = [m for m in mid.tracks[0] if m.type == "note_on"]
    assert len(ons) == 16
    tempo = next(m.tempo for m in mid.tracks[0] if m.type == "set_tempo")
    assert round(mido.tempo2bpm(tempo)) == 120


def test_build_spec_for_build_tracks(tmp_path):
    from refdissect.live import build_spec
    analysis, matches, synth = _fixture(tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path)
    spec = {t["name"]: t for t in build_spec(plan)}
    t808, drums = spec["808 (synth)"], spec["Drums (library)"]
    # the one-shot is named after the song and its content, so plans for different songs do not collide
    assert t808["instrument"] == {"sample": plan["tracks"]["808"]["sample"], "warping": False}
    assert re.fullmatch(r".+ 808 \(synth\) [0-9a-f]{8}\.wav", t808["instrument"]["sample"])
    assert t808["settings"]["Transpose"] == 36.0 and t808["clips"][0]["notes"]
    pad = drums["instrument"]["drum_rack"]["38"]
    assert re.fullmatch(r"snare [0-9a-f]{8}\.wav", pad["sample"]) and pad["settings"]["Transpose"] == -1.0
    assert len(drums["clips"][0]["notes"]) == 16
    ref = spec["REF drums"]
    assert ref["kind"] == "audio" and ref["mute"] and ref["audio_clips"][0]["warping"] is False
    assert not spec["REF other"]["mute"]


def test_build_spec_sends_the_808s_detune_and_glide(tmp_path):
    """The 808 Simpler gets the plan's Transpose and Detune and, with Glide
    on, Glide Mode and Glide Time: what render_plan and estimate_from_plan
    assume it plays. voices is a device property build_tracks cannot set:
    it rides along for build."""
    from refdissect.live import build_spec
    analysis, matches, synth = _fixture(tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path)
    plan["tracks"]["808"]["detune_cents"] = -12
    t808 = {t["name"]: t for t in build_spec(plan)}["808 (synth)"]
    assert {k: t808["settings"][k] for k in ("Volume", "Transpose", "Detune", "Vol < Vel")} == {
        "Volume": "0.0 dB", "Transpose": 36.0, "Detune": -12.0, "Vol < Vel": 0.35}
    assert "Glide Mode" not in t808["settings"] and t808["voices"] is None
    plan["tracks"]["808"].update(voices=1, glide_mode="Glide", glide_time_ms=60.7)
    t808 = {t["name"]: t for t in build_spec(plan)}["808 (synth)"]
    assert (t808["settings"]["Glide Mode"], t808["settings"]["Glide Time"], t808["voices"]) == ("Glide", "60.7 ms", 1)


def test_live_defaults_that_change_the_sound_are_turned_off(tmp_path):
    """Simpler's Snap, on by default, ends a sample 10-30 ms before its file
    does, and the 808 Simpler's filter, on at 22 kHz and following the key,
    delayed its low notes by up to 0.46 ms and cut their upper harmonics in
    the live check: Snap goes off on every pad and on the 808, and the
    808's filter off, so Live plays the files as render.py does."""
    from refdissect.live import build_spec
    analysis, matches, synth = _fixture(tmp_path)
    spec = {t["name"]: t for t in build_spec(make_plan(analysis, matches, synth, tmp_path))}
    assert (spec["808 (synth)"]["settings"]["Snap"], spec["808 (synth)"]["settings"]["F On"]) == ("Off", "Off")
    assert [p["settings"]["Snap"] for p in spec["Drums (library)"]["instrument"]["drum_rack"].values()] == ["Off"]


def test_an_808_note_live_restarts_late_is_planned_1_ms_early(tmp_path):
    """Live starts an 808 note 1 ms late where the voice of the note before
    at its pitch is still in its release (render.late_808): the plan starts
    it 1 ms early, so that played as Live plays it each note attacks where
    the analysis heard it. The build sends the release
    render.py plays: Live's default Ve Release, 50 ms."""
    from refdissect import evaluate
    from refdissect.live import build_spec
    analysis, matches, synth = _fixture(tmp_path)
    analysis["notes_808"] = [{"t": 0.1, "t_attack": 0.1, "end": 0.5, "pitch": 24, "peak": 1.0},
                             {"t": 0.5, "t_attack": 0.5, "end": 1.0, "pitch": 24, "peak": 1.0},
                             {"t": 1.0, "t_attack": 1.0, "end": 1.5, "pitch": 26, "peak": 1.0}]
    plan = make_plan(analysis, matches, synth, tmp_path)
    est = evaluate.estimate_from_plan(plan, root=tmp_path)["bass808"]
    assert [n["flags"] for n in est] == [[], ["retrigger"], []]
    assert np.max(np.abs(np.array([n["t_attack"] for n in est]) - [0.1, 0.5, 1.0])) < 1e-4
    assert {t["name"]: t for t in build_spec(plan)}["808 (synth)"]["settings"]["Ve Release"] == "50.0 ms"


def test_the_808_one_shot_is_named_by_its_content(tmp_path):
    """Live keeps playing a sample loaded through the browser under its name
    after the file changes on disk, so the one-shot's name carries its
    content's digest: fitted again, it gets another name. The blueprint
    copies it into the User Library under that name, and refuses a one-shot
    that changed after the plan named it (so does live-build, which writes
    the blueprint first)."""
    from refdissect.blueprint import make_blueprint
    from refdissect.live import one_shot_digest
    analysis, matches, synth = _fixture(tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path)
    first = plan["tracks"]["808"]["sample"]
    assert first.endswith(f" 808 (synth) {one_shot_digest(synth['file'])}.wav")
    copy = make_blueprint(plan, "Song", made="refdissect test", log=lambda _: None)["files"]["808"]
    assert (copy["name"], copy["source"], copy["sha1"]) == (first, synth["file"], one_shot_digest(synth["file"]))
    sf.write(synth["file"], np.sin(2 * np.pi * 36.7 * np.arange(SR) / SR) * 0.9, SR)  # fit-808 ran again
    assert make_plan(analysis, matches, synth, tmp_path)["tracks"]["808"]["sample"] != first
    with pytest.raises(RuntimeError, match="plan again"):
        make_blueprint(plan, "Song", made="refdissect test", log=lambda _: None)


def test_each_pad_loads_its_own_file_by_its_content(tmp_path):
    """Live's browser loads a pad by file name, and it holds other files of
    a pad's name (the live check: an 808 on v1orig-3's open-hat pad): each
    pad's file goes into the User Library under its name and its content's
    digest, the spec names that copy, and the blueprint copies the pad's
    file under it (build_from_blueprint then loads it by path and reads back
    the file every Simpler holds: test_live_build_blueprint; a pad that
    holds another is reported, test_blueprint)."""
    from refdissect.blueprint import make_blueprint
    from refdissect.live import build_spec, one_shot_digest
    analysis, matches, synth = _fixture(tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path)
    snare = plan["tracks"]["drums"]["pads"]["38"]["path"]
    pad = {t["name"]: t for t in build_spec(plan)}["Drums (library)"]["instrument"]["drum_rack"]["38"]
    assert pad["sample"] == f"snare {one_shot_digest(snare)}.wav"
    copy = make_blueprint(plan, "Song", made="refdissect test", log=lambda _: None)["files"]["pad-38"]
    assert (copy["name"], copy["source"], copy["sha1"]) == (pad["sample"], snare, one_shot_digest(snare))


def test_the_plan_plays_its_hits_gains_under_lives_velocity_law(tmp_path):
    """Every Simpler is sent "Vol < Vel" 0.35, and the velocities follow
    Live 12.4.6's law there: hits at 1, 0.5 and 0.3 of the 90th
    percentile's gain play 0, -6.02 and -10.46 dB from it (within half a
    velocity step, 0.07 dB). The faders are worked out under the same law,
    so the render puts the drum track on its stem's RMS less the headroom
    (a drum stem of the pad's own hits at those gains), and the 808 the
    headroom under the bass stem at its note's attack (level_808)."""
    from refdissect.audio import rms_db, transpose
    from refdissect.live import build_spec, level_808
    from refdissect.render import render_plan
    analysis, matches, synth = _fixture(tmp_path)
    gains = [1.0, 0.5, 0.3, 1.0, 1.0, 0.5, 0.3, 1.0]
    analysis["events"] = {"sound_1": [{"t": 0.5 * k, "gain": g} for k, g in enumerate(gains)], "sound_2": []}
    played = transpose(sf.read(tmp_path / "snare.wav", dtype="float32")[0], -1)
    stem = np.zeros(4 * SR, np.float32)
    for k, g in enumerate(gains):
        stem[int(0.5 * k * SR):int(0.5 * k * SR) + len(played)] += 0.2 * g * played
    sf.write(tmp_path / "drums.wav", stem, SR, subtype="FLOAT")
    plan = make_plan(analysis, matches, synth, tmp_path)
    spec = {t["name"]: t for t in build_spec(plan)}
    assert spec["808 (synth)"]["settings"]["Vol < Vel"] == 0.35
    assert {p["settings"]["Vol < Vel"] for p in spec["Drums (library)"]["instrument"]["drum_rack"].values()} == {0.35}
    m = render_plan(plan, tmp_path / "r", n_samples=4 * SR)
    drums = sf.read(tmp_path / "r" / m["drums"], dtype="float32")[0]
    peaks = [np.abs(drums[int(0.5 * k * SR):int((0.5 * k + 0.25) * SR)]).max() for k in range(len(gains))]
    assert 20 * np.log10(np.array(peaks) / max(peaks)) == pytest.approx(20 * np.log10(gains), abs=0.07)
    stem = sf.read(tmp_path / "drums.wav", dtype="float32")[0]
    assert rms_db(drums) == pytest.approx(rms_db(stem) - plan["levels"]["headroom_db"], abs=0.06)
    bass = sf.read(tmp_path / "bass.wav", dtype="float32")[0]
    t808 = sf.read(tmp_path / "r" / m["tracks"]["808"], dtype="float32")[0]
    track808 = plan["tracks"]["808"]
    shot = sf.read(track808["sample_path"], dtype="float32")[0]
    assert level_808(track808, shot, t808, bass, plan["tempo"] / 60) == pytest.approx(
        plan["levels"]["headroom_db"], abs=0.06)


def test_the_808_fader_matches_the_stem_where_the_score_reads_the_808(tmp_path, monkeypatch):
    """The bass stem holds the 808's four notes 6.02 dB under the one-shot
    at unity, each ending after 0.2 s where the plan holds it 0.45 s (the
    song's notes shorter than the plan's). Matched by whole-track RMS, the
    fader put the 808 3.5 dB under the stem at each note's attack, where
    evaluate.level_scores reads it. The fader matches the 808 band over
    LEVEL_MS from each note's attack, as estimate_from_plan times it
    (attacks_808): -6.02 dB less the headroom. A kick is still read under
    the 808 at the RMS-matched level (pad_levels' `under`)."""
    from refdissect import live
    from refdissect.audio import rms_db
    from refdissect.evaluate import estimate_from_plan
    from refdissect.render import render_808
    plan = _kit(tmp_path, kick_in_bass=0.0, under=0.5)
    t808, bps, head = plan["tracks"]["808"], plan["tempo"] / 60, 4.0  # make_plan's headroom_db, before fit_ceiling
    shot = sf.read(t808["sample_path"], dtype="float32")[0]
    short = {**t808, "notes": [{**n, "duration": 0.2 * bps} for n in t808["notes"]]}
    bass = 0.5 * render_808(short, shot, 4 * SR, bps, None, True, 1.0, "live")
    sf.write(tmp_path / "bass.wav", bass, SR, subtype="FLOAT")
    heard = {}

    def pad_levels(plan, drums, low=None, under=None, **kw):
        heard["under"] = under
        return {}

    monkeypatch.setattr(live, "pad_levels", pad_levels)
    levels = live.estimate_levels(plan, {"source": {"duration_s": 4.0}}, head)
    ours = render_808(t808, shot, 4 * SR, bps, None, True, 1.0, "live")
    assert levels["808_track_db"] == round(20 * np.log10(0.5) - head, 1) == -10.0
    assert rms_db(bass) - rms_db(ours) - head == pytest.approx(-13.53, abs=0.01)  # the RMS match
    assert rms_db(heard["under"]) == pytest.approx(rms_db(bass), abs=0.05)
    est = sorted(e["t_attack"] for e in estimate_from_plan(plan)["bass808"])
    assert live.attacks_808(t808, shot, bps) == pytest.approx(est, abs=1e-5)


def _kit(tmp_path, kick_in_bass: float = 0.6, under: float = 0.0, copy_gain: float | None = None,
         extra: dict | None = None, hat_only: bool = False, duck_db: float = 0.0, click: float = 0.0,
         stem_gain: float = 1.0, sounding: list | None = None, hat_file_gain: float = 1.0, kick_file_gain: float = 1.0,
         scale_files: bool = True):
    """A kick (120 Hz) and a hat file at one peak level, and stems that hold
    the hat 20 dB under the kick: of the kick's amplitude (0.5) the drum
    stem holds 1 - kick_in_bass and the bass stem the rest, as htdemucs
    hands part of a kick to the bass stem. With `under`, the bass stem also
    holds the plan's own 808, at that gain, under every kick, duck_db
    quieter over the kick's first 100 ms (a sidechain); with copy_gain, the
    last hat is 3 semitones up (a pitched copy), held at that gain. extra:
    more sounds, {name: (role, file, events)}; hat_only: the analysis found
    the hat alone (the stems still hold the kick); click: a click of noise
    over the kick's body, at that gain (a bright kick); stem_gain: the
    stems that much louder; sounding: more audio in the drum stem,
    [(samples, time (s), gain)]; hat_file_gain: the hat's file that much
    louder than the stems hold it (over 1.11, over full scale), and
    kick_file_gain the kick's (over 1.14);
    scale_files: make_plan's."""
    from refdissect.audio import attack_time, transpose
    from refdissect.render import render_808
    t = np.arange(int(0.3 * SR)) / SR
    kick = 0.9 * np.sin(2 * np.pi * 120 * t) * np.exp(-t / 0.08)
    if click:
        kick = kick + click * np.random.default_rng(5).standard_normal(len(t)) * np.exp(-t / 0.004)
        kick *= 0.9 / np.max(np.abs(kick))
    hat = np.random.default_rng(2).standard_normal(len(t)) * np.exp(-t / 0.03)
    hat *= 0.9 / np.max(np.abs(hat))
    sf.write(tmp_path / "kick.wav", kick_file_gain * kick, SR, subtype="FLOAT")
    sf.write(tmp_path / "hat.wav", hat_file_gain * hat, SR, subtype="FLOAT")
    drums, bass = np.zeros(4 * SR), np.zeros(4 * SR)
    for k in range(4):
        drums[k * SR:k * SR + len(t)] += 0.5 * (1 - kick_in_bass) * kick
        bass[k * SR:k * SR + len(t)] += 0.5 * kick_in_bass * kick
        x = 0.05 * hat if copy_gain is None or k < 3 else copy_gain * transpose(hat.astype(np.float32), 3)
        drums[k * SR + SR // 2:k * SR + SR // 2 + len(x)] += x
    for x, at, gain in sounding or []:
        a = int(at * SR)
        drums[a:a + len(x)] += gain * x[:len(drums) - a]
    a_kick, a_hat = attack_time(kick, "kick"), attack_time(hat, "hat")
    events = {"sound_1": [{"t": float(k), "t_attack": k + a_kick, "gain": 1.0} for k in range(4)],
              "sound_2": [{"t": k + 0.5, "t_attack": k + 0.5 + a_hat, "gain": 1.0} for k in range(4)]}
    if copy_gain is not None:
        events["sound_2"][3] |= {"semitones": 3, "t_attack": 3.5 + attack_time(transpose(hat, 3), "hat")}
    file = {"sound_1": ("kick", "kick.wav"), "sound_2": ("hat", "hat.wav")}
    for name, (role, path, hits) in (extra or {}).items():
        events[name], file[name] = hits, (role, path)
    if hat_only:
        del events["sound_1"]
    analysis = {"grid": {"bpm": 120.0}, "source": {"duration_s": 4.0}, "events": events,
                "notes_808": [{"t": float(k), "end": k + 0.45, "pitch": 24, "peak": 1.0} for k in range(4)] if under
                else [], "templates": {k: {"detected_hits": 20, "clean": 1.0} for k in events}}
    matches = {k: {"role": file[k][0], "verdict": "same sample", "same_as": None,
                   "top": [{"path": str(tmp_path / file[k][1]), "ncc": 0.97, "semitones": 0.0}]} for k in events}
    synth = None
    if under:
        shot = tmp_path / "808 (synth).wav"
        sf.write(shot, np.sin(2 * np.pi * 33.2 * np.arange(SR) / SR) * 0.9, SR)
        synth = {"root_midi": 24, "file_name": shot.name, "file": str(shot)}
        sf.write(tmp_path / "bass.wav", bass, SR, subtype="FLOAT")
        t808 = make_plan(analysis, matches, synth, tmp_path, min_hits=1)["tracks"]["808"]
        duck = np.ones(4 * SR)
        for k in range(4):
            duck[k * SR:k * SR + SR // 10] = 10 ** (-duck_db / 20)
        bass = bass + under * duck * render_808(t808, sf.read(shot, dtype="float32")[0], 4 * SR, 2.0, 0, True, 1.0,
                                                "live")
    sf.write(tmp_path / "drums.wav", stem_gain * drums, SR, subtype="FLOAT")
    sf.write(tmp_path / "bass.wav", stem_gain * bass, SR, subtype="FLOAT")
    return make_plan(analysis, matches, synth, tmp_path, min_hits=1, scale_files=scale_files)


def test_a_file_over_full_scale_plays_a_copy_scaled_to_it(tmp_path):
    """The hat's file at +17.15 dBFS (the library's loudest entry peaks at
    +19.4): the plan gives its pad file_db -17.2, the scale that brings it
    to full scale (in the Volume's 0.1 dB steps), and plays it that much
    lower, its Volume 17.2 dB higher: the plan sounds as without the scale,
    the hat 20 dB under the kick as the stems hold it, but no pad carries
    peaks over full scale ahead of the drum fader. With the kick's file
    over full scale too, the loudest pad (+10.9 dBFS), what its Volume
    cannot take, over 0 dB, the drum fader takes, every other pad's Volume
    as much lower. The blueprint copies each file scaled so, named with the
    gain (build_from_blueprint writes the copy, a float WAV at full scale:
    test_live_build_blueprint)."""
    from refdissect.blueprint import make_blueprint
    from refdissect.live import build_spec, file_db, pad_sample
    from refdissect.render import render_plan
    for k in "abcd":
        (tmp_path / k).mkdir()
    unscaled = _kit(tmp_path / "a", hat_file_gain=8.0, scale_files=False)
    hot = _kit(tmp_path / "b", hat_file_gain=8.0)  # the hat's file at 0.9 x 8: +17.15 dBFS
    both_off = _kit(tmp_path / "c", hat_file_gain=8.0, kick_file_gain=4.0, scale_files=False)
    both = _kit(tmp_path / "d", hat_file_gain=8.0, kick_file_gain=4.0)  # the kick's at 0.88 x 4: +10.9 dBFS
    pads, hats = hot["tracks"]["drums"]["pads"], tmp_path / "b" / "hat.wav"
    assert file_db(hats) == pads["42"]["file_db"] == -17.2 and file_db(tmp_path / "b" / "kick.wav") == 0.0
    assert "file_db" not in pads["36"] and "file_db" not in unscaled["tracks"]["drums"]["pads"]["42"]
    off = unscaled["tracks"]["drums"]["pads"]
    assert pads["42"]["volume_db"] == round(off["42"]["volume_db"] + 17.2, 1)
    assert pads["36"]["volume_db"] == off["36"]["volume_db"] and hot["levels"] == unscaled["levels"]
    kick, top = both["tracks"]["drums"]["pads"]["36"], both_off["tracks"]["drums"]["pads"]
    assert top["36"]["volume_db"] == 0.0 and kick["file_db"] == file_db(tmp_path / "d" / "kick.wav") == -11.0
    assert kick["volume_db"] == 0.0
    assert both["levels"]["drums_track_db"] == round(both_off["levels"]["drums_track_db"] + 11.0, 1)
    for a, b in ((unscaled, hot), (both_off, both)):  # each pad's fader + Volume + file_db as before
        for k, p in b["tracks"]["drums"]["pads"].items():
            q = a["tracks"]["drums"]["pads"][k]
            assert b["levels"]["drums_track_db"] + p["volume_db"] + p.get("file_db", 0.0) == pytest.approx(
                a["levels"]["drums_track_db"] + q["volume_db"], abs=1e-9)
    renders = [sf.read(tmp_path / k / "r" / render_plan(p, tmp_path / k / "r", n_samples=4 * SR)["drums"])[0]
               for k, p in zip("abcd", (unscaled, hot, both_off, both))]
    for a, b in ((0, 1), (2, 3)):
        assert np.max(np.abs(renders[b] - renders[a])) < 1e-5 * np.max(np.abs(renders[a]))
    files = make_blueprint(hot, "Song", made="refdissect test", log=lambda _: None)["files"]
    assert files["pad-42"]["name"] == pad_sample(hats, pads["42"]["file_db"]) and files["pad-42"]["gain_db"] == -17.2
    assert files["pad-42"]["name"].endswith(" -17.20dB.wav") and files["pad-42"]["source"] == str(hats)
    assert files["pad-36"]["name"] == pad_sample(tmp_path / "b" / "kick.wav") and "gain_db" not in files["pad-36"]
    rack = {t["name"]: t for t in build_spec(hot)}["Drums (library)"]["instrument"]["drum_rack"]
    assert rack["42"]["sample"] == files["pad-42"]["name"] and rack["36"]["sample"] == files["pad-36"]["name"]


def _volume(spec_pad: dict) -> float:
    return spec_pad["settings"]["Volume"]


def test_each_pad_plays_where_the_stems_hold_its_sound(tmp_path):
    """Two files at one peak level, the stems holding the hat 20 dB under
    the kick and 60 % of the kick in the bass stem: the hat's pad plays 20
    dB under the kick's, and the build sends each pad's Volume. Every pad
    at its file's level, the suite's open hats sat 11.6 dB over a perfect
    kit (htdemucs); read on the drum stem alone, this kick would have been
    8 dB short (the hat 12 dB under it)."""
    from refdissect.live import build_spec
    plan = _kit(tmp_path)
    pads = plan["tracks"]["drums"]["pads"]
    assert pads["36"]["volume_db"] == 0.0 and pads["42"]["volume_db"] == pytest.approx(-20.0, abs=0.2)
    rack = {t["name"]: t for t in build_spec(plan)}["Drums (library)"]["instrument"]["drum_rack"]
    assert rack["36"]["settings"]["Volume"] == 0.0
    assert _volume(rack["42"]) == pads["42"]["volume_db"] and max(_volume(p) for p in rack.values()) <= 0.0


def test_no_pad_plays_over_0_db(tmp_path):
    """A pad's volume_db over 0 dB (a plan edited by hand) is built and
    played at 0 dB: the build keeps every Simpler at or under 0 dB, and the
    renders and estimates of the plan play what it builds."""
    from refdissect.live import build_spec
    from refdissect.render import render_plan
    plan = _kit(tmp_path, kick_in_bass=0.0)
    m = render_plan(plan, tmp_path / "a", n_samples=4 * SR)
    plan["tracks"]["drums"]["pads"]["36"]["volume_db"] = 3.0
    rack = {t["name"]: t for t in build_spec(plan)}["Drums (library)"]["instrument"]["drum_rack"]
    assert rack["36"]["settings"]["Volume"] == 0.0
    m3 = render_plan(plan, tmp_path / "b", n_samples=4 * SR)
    kick, kick3 = (sf.read(tmp_path / d / x["tracks"]["36"], dtype="float32")[0] for d, x in (("a", m), ("b", m3)))
    assert np.array_equal(kick, kick3)


def test_the_pads_make_up_what_the_drum_fader_cannot(tmp_path):
    """Stems 28 dB louder than the other kits': the drum fader would need
    +10.1 dB (-17.9 dB in those), and Live's stops at +6 dB, where every
    pad played 4.1 dB under its level. The pads under 0 dB make it up: the
    hat plays where it should (+6 - 15.9 = +10.1 - 20 dB), the kick, at
    0 dB already, 4.1 dB under."""
    plan = _kit(tmp_path, kick_in_bass=0.0, stem_gain=25.0)
    pads = plan["tracks"]["drums"]["pads"]
    cut = plan["levels"]["headroom_db"] - 4.0  # fit_ceiling's, every fader alike: the mix of such stems is loud
    assert plan["levels"]["drums_track_db"] == pytest.approx(6.0 - cut, abs=1e-9)
    assert pads["36"]["volume_db"] == 0.0 and pads["42"]["volume_db"] == pytest.approx(-15.9, abs=0.2)


def test_a_perfect_kit_plays_at_the_stems_level(tmp_path):
    """Stems made of the pads' own files at their own balance: the render
    holds each pad's hits and the whole drum track the headroom under the
    drum stem, the perfect kit evaluate.level_scores scores against."""
    from refdissect.audio import band, rms_db
    from refdissect.render import render_plan
    plan = _kit(tmp_path, kick_in_bass=0.0)
    m = render_plan(plan, tmp_path / "r", n_samples=4 * SR)
    drums = sf.read(tmp_path / "r" / m["drums"], dtype="float32")[0]
    stem = sf.read(tmp_path / "drums.wav", dtype="float32")[0]
    head = plan["levels"]["headroom_db"]
    assert rms_db(drums) == pytest.approx(rms_db(stem) - head, abs=0.1)
    hats = [slice(k * SR + SR // 2, k * SR + SR // 2 + SR // 20) for k in range(4)]
    ours, theirs = (sum(float(np.sum(np.square(band(x, "hat")[h], dtype=np.float64))) for h in hats)
                    for x in (drums, stem))
    assert 10 * np.log10(ours / theirs) == pytest.approx(-head, abs=0.2)


def test_the_drum_fader_stops_where_the_loudest_pad_meets_its_stem(tmp_path):
    """A stem that holds a sound no pad plays (here the kick: the analysis
    found the hat alone) has more RMS than the plan can match: matched by
    RMS, the hat played 17 dB over the stem, 21 dB over the headroom under
    it. The fader stops where the loudest pad plays as loud as the stem
    holds its sound, the headroom under it (tempo160-1, with no kick pad:
    13.4 -> 5.1 dB from a perfect kit)."""
    from refdissect.audio import band
    from refdissect.render import render_plan
    plan = _kit(tmp_path, kick_in_bass=0.0, hat_only=True)
    assert list(plan["tracks"]["drums"]["pads"]) == ["42"]
    m = render_plan(plan, tmp_path / "r", n_samples=4 * SR)
    drums = sf.read(tmp_path / "r" / m["drums"], dtype="float32")[0]
    stem = sf.read(tmp_path / "drums.wav", dtype="float32")[0]
    hats = [slice(k * SR + SR // 2, k * SR + SR // 2 + SR // 20) for k in range(4)]
    ours, theirs = (sum(float(np.sum(np.square(band(x, "hat")[h], dtype=np.float64))) for h in hats)
                    for x in (drums, stem))
    assert 10 * np.log10(ours / theirs) == pytest.approx(-plan["levels"]["headroom_db"], abs=0.2)


def test_the_808_under_a_kick_is_not_the_kicks(tmp_path):
    """The bass stem holds the plan's own 808 under every kick (here 1.9 dB
    under the kick over the kick's first 50 ms, in the kick band; the
    suite's 808s sit 1.3 dB over its kicks there, median): read on drums +
    bass, the kick takes its own energy, not the 808's too, which put it
    2.0 dB high here (and the hat that much lower)."""
    from refdissect.live import pad_levels
    from refdissect.render import render_808
    plan = _kit(tmp_path, kick_in_bass=0.0, under=0.15)
    assert plan["tracks"]["drums"]["pads"]["42"]["volume_db"] == pytest.approx(-20.0, abs=0.3)
    drums, bass = (sf.read(tmp_path / f"{s}.wav", dtype="float32")[0] for s in ("drums", "bass"))
    held = 0.15 * render_808(plan["tracks"]["808"], sf.read(tmp_path / "808 (synth).wav", dtype="float32")[0],
                             4 * SR, 2.0, 0, True, 1.0, "live")
    alone, under = pad_levels(plan, drums, drums + bass), pad_levels(plan, drums, drums + bass, held)
    assert alone["36"] - under["36"] > 1.5 and under["36"] - under["42"] == pytest.approx(20.0, abs=0.3)


def test_a_kick_under_a_ducked_808_is_read_on_the_drum_stem(tmp_path):
    """The bass stem holds the 808 louder than the kick but 6 dB quieter
    over each kick's first 100 ms (a sidechain), the plan's 808 track does
    not: taken off drums + bass, it leaves nothing of the kick, which went
    without a level, both pads at 0 dB under a fader set by the hat. The
    drum stem alone holds the least of a kick there is: the kick is read
    there, and the hat 20 dB under it."""
    plan = _kit(tmp_path, kick_in_bass=0.0, under=0.6, duck_db=6.0)
    pads = plan["tracks"]["drums"]["pads"]
    assert pads["36"]["volume_db"] == 0.0 and pads["42"]["volume_db"] == pytest.approx(-20.0, abs=0.3)


def test_a_bright_kick_on_a_kick_pad_is_read_as_a_kick(tmp_path):
    """A kick file with a click over its body holds 77 % of its energy
    under 200 Hz, under LOW_SHARE (as 69 of the 683 kick files of the
    library measured do): read as any other sound, on the drum stem alone,
    which holds 40 % of it here, it played 8 dB short, the hat 12 dB under
    it. On a kick's pad it is a kick from KICK_SHARE on."""
    from refdissect.live import KICK_SHARE, LOW_SHARE, low_share
    plan = _kit(tmp_path, click=1.5)
    assert KICK_SHARE < low_share(sf.read(tmp_path / "kick.wav", dtype="float32")[0]) < LOW_SHARE
    pads = plan["tracks"]["drums"]["pads"]
    assert pads["36"]["volume_db"] == 0.0 and pads["42"]["volume_db"] == pytest.approx(-20.0, abs=0.3)


def test_a_sound_heard_mostly_with_a_louder_one_is_read_where_it_is_alone(tmp_path):
    """An open hat at the hat's level, alone on 3 of its hits and found on
    4 more where a snare plays 20 dB louder: over all its hits the median
    is one of the snare's, and the open hat read 18 dB over where the
    stems hold it, 1.6 dB under the kick (v1orig-2, htdemucs: an extra open
    hat, 9 of whose 17 hits sat on the snare and the hat, read 22.8 dB over
    its other 8; it played 23.3 dB over a perfect kit, and as the loudest
    pad it put the hat's Volume at -36.3 dB and the drum fader at +5.6
    dB). Its hits clear of every other sound agree and read more than
    CLEAR_GAP_DB under: it is read on those, with the hat."""
    from refdissect.audio import attack_time
    t = np.arange(int(0.3 * SR)) / SR
    noise = np.random.default_rng(7).standard_normal((2, len(t)))
    ohat, snare = noise[0] * np.exp(-t / 0.1), noise[1] * np.exp(-t / 0.05)
    ohat, snare = 0.9 * ohat / np.max(np.abs(ohat)), 0.9 * snare / np.max(np.abs(snare))
    sf.write(tmp_path / "ohat.wav", ohat, SR, subtype="FLOAT")
    sf.write(tmp_path / "snare.wav", snare, SR, subtype="FLOAT")
    a_ohat, a_snare = attack_time(ohat, "hat"), attack_time(snare, "snare")
    alone, shared = [k + 0.25 for k in range(3)], [k + 0.75 for k in range(4)]
    extra = {"sound_3": ("hat", "ohat.wav", [{"t": t0, "t_attack": t0 + a_ohat, "gain": 1.0} for t0 in alone + shared]),
             "sound_4": ("snare", "snare.wav", [{"t": t0, "t_attack": t0 + a_snare, "gain": 1.0} for t0 in shared])}
    held = [(ohat, t0, 0.05) for t0 in alone] + [(snare, t0, 0.5) for t0 in shared]
    plan = _kit(tmp_path, extra=extra, sounding=held)
    pads = plan["tracks"]["drums"]["pads"]
    ohat_pad = next(k for k, p in pads.items() if p["path"].endswith("ohat.wav"))
    assert pads[ohat_pad]["volume_db"] == pytest.approx(pads["42"]["volume_db"], abs=0.3)
    assert pads["42"]["volume_db"] == pytest.approx(-20.0, abs=0.3)


def test_a_sounds_pitched_copy_shares_its_level_and_a_silent_file_has_none(tmp_path):
    """A copy's few hits sit where the stem may hold anything (here its one
    hit, 3 semitones up, 12 dB over the hat's others); it takes its sound's
    level, read over all of the sound's hits (rolls-1, htdemucs_ft: a copy
    read alone sat 22.9 dB over a perfect kit). A file that peaks under
    -60 dBFS gets no level and keeps 0 dB."""
    sf.write(tmp_path / "fx.wav", np.full(SR // 4, 1e-22), SR, subtype="FLOAT")
    extra = {"sound_3": ("perc", "fx.wav", [{"t": k + 0.75, "t_attack": k + 0.75, "gain": 1.0} for k in range(4)])}
    plan = _kit(tmp_path, copy_gain=0.2, extra=extra)
    pads = plan["tracks"]["drums"]["pads"]
    copy = next(k for k, p in pads.items() if p.get("semitones") == 3)
    assert pads[copy]["volume_db"] == pads["42"]["volume_db"] == pytest.approx(-20.0, abs=0.2)
    silent = next(k for k, p in pads.items() if p["path"].endswith("fx.wav"))
    assert pads[silent]["volume_db"] == 0.0 and pads["36"]["volume_db"] == 0.0


def test_a_match_between_semitones_is_played_with_detune(tmp_path):
    """A snare found 0.70 semitones down (match v2: transpose -1, +30 cents)
    gets Transpose -1 and Detune +30 on its pad and in the build, and the
    plan plays it at -0.70; a match from before match v2 (whole semitones
    only) plays with Detune 0."""
    from refdissect import evaluate
    from refdissect.live import build_spec
    analysis, matches, synth = _fixture(tmp_path)
    for m in matches.values():
        m["top"][0] = {**m["top"][0], "semitones": -0.7, "transpose": -1, "cents": 30.0, "detune_cents": 30.0}
    plan = make_plan(analysis, matches, synth, tmp_path)
    pad = plan["tracks"]["drums"]["pads"]["38"]
    assert (pad["transpose"], pad["detune_cents"]) == (-1, 30)
    rack = {t["name"]: t for t in build_spec(plan)}["Drums (library)"]["instrument"]["drum_rack"]
    assert (rack["38"]["settings"]["Transpose"], rack["38"]["settings"]["Detune"]) == (-1.0, 30.0)
    est = evaluate.estimate_from_plan(plan, root=tmp_path)
    assert est["sounds"]["38"]["semitones"] + est["sounds"]["38"]["cents"] / 100 == pytest.approx(-0.7)
    old = make_plan(*_fixture(tmp_path), tmp_path)["tracks"]["drums"]["pads"]["38"]
    assert (old["transpose"], old["detune_cents"]) == (-1, 0)


def test_melodic_tracks_in_the_plan(tmp_path):
    """melodic.json adds one muted MIDI track per stem; the drums and the 808
    are planned exactly as without it."""
    from refdissect.live import MELODIC_INSTRUMENT, build_spec
    analysis, matches, synth = _fixture(tmp_path)
    melodic = {"stems": {"other": {"tuning_cents": 12, "notes": [
        {"pitch": 64, "start_time": 1.0, "duration": 2.0, "velocity": 90, "t": 0.5, "level_db": -20.0},
        {"pitch": 64, "start_time": 2.0, "duration": 1.0, "velocity": 80, "t": 1.0, "level_db": -21.0}]}}}
    plain = make_plan(analysis, matches, synth, tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path, melodic=melodic)
    assert "melodic" not in plain["tracks"]
    assert {k: plan["tracks"][k] for k in ("drums", "808")} == {k: plain["tracks"][k] for k in ("drums", "808")}
    track = plan["tracks"]["melodic"]["other"]
    assert track["instrument"] == MELODIC_INSTRUMENT and track["cents"] == 12
    assert [n["duration"] for n in track["notes"]] == [0.995, 1.0]  # ends before the next note of its pitch
    spec = {t["name"]: t for t in build_spec(plan)}
    assert spec["other (notes)"]["mute"] is True and spec["other (notes)"]["instrument"] == MELODIC_INSTRUMENT
    assert spec["other (notes)"]["clips"][0]["notes"] == track["notes"]
    written = write_midi(plan, tmp_path / "midi")
    assert [w.name for w in written] == ["drums.mid", "808.mid", "other.mid"]
    ons = [m for m in mido.MidiFile(str(written[2])).tracks[0] if m.type == "note_on"]
    assert [m.note for m in ons] == [64, 64] and ons[0].channel == 0


def _long_plan(tmp_path, meter=(4, 4)) -> dict:
    """A plan of 8 bars at 120 BPM (2 beats a second) with its stems on
    disk: a 24-bit and a float one, 16 s each."""
    rng = np.random.default_rng(3)
    for stem, subtype in (("drums", "PCM_24"), ("other", "FLOAT")):
        sf.write(tmp_path / f"{stem}.wav", rng.uniform(-0.5, 0.5, (16 * SR, 2)), SR, subtype=subtype)
    note = {"pitch": 36, "duration": 1.0, "velocity": 100}
    return {"tempo": 120.0, "beats_per_bar": meter[0], "beat_unit": meter[1], "length_beats": 32.0,
            "tracks": {"drums": {"pads": {"36": {"path": str(tmp_path / "kick.wav"), "transpose": 0}},
                                 "notes": [{**note, "start_time": t} for t in (0.0, 3.99, 4.0, 7.5, 15.9)]},
                       "808": {"sample": "x 808 (synth) 0.wav", "transpose": 36,
                               "notes": [{**note, "pitch": 24, "start_time": 3.5, "duration": 2.0},
                                         {**note, "pitch": 24, "start_time": 4.25}]},
                       "melodic": {"other": {"instrument": "Drift", "notes": [{**note, "start_time": 8.0}]}}},
            "stems": {s: {"path": str(tmp_path / f"{s}.wav"), "mute": s == "drums"} for s in ("drums", "other")},
            "locators": [["A (1)", 0.0], ["B (2)", 4.0], ["C (5)", 16.0]],
            "levels": {"headroom_db": 4.0, "drums_track_db": -18.5, "808_track_db": -17.6, "stems_track_db": -4.0}}


def test_an_excerpt_starts_its_bars_at_0_with_its_stems_cut_alike(tmp_path):
    from refdissect.live import excerpt
    plan = _long_plan(tmp_path)
    before = json.dumps(plan)
    ex = excerpt(plan, (2, 4), tmp_path / "ex")
    assert json.dumps(plan) == before  # the plan itself is left as it was
    # bars 2-4: beats 4 to 16, 2 to 8 s; a note from before bar 2 is left out, one past bar 4 ends with it
    assert [(n["start_time"], n["duration"]) for n in ex["tracks"]["drums"]["notes"]] == [
        (0.0, 1.0), (3.5, 1.0), (pytest.approx(11.9), pytest.approx(0.1))]
    assert [n["start_time"] for n in ex["tracks"]["808"]["notes"]] == [0.25]
    assert [n["start_time"] for n in ex["tracks"]["melodic"]["other"]["notes"]] == [4.0]
    assert ex["length_beats"] == 12.0 and ex["locators"] == [["B (2)", 0.0]]
    assert ex["excerpt"] == {"bars": [2, 4], "beats": [4.0, 16.0], "seconds": [2.0, 8.0]}
    for stem in ("drums", "other"):
        src, cut = sf.SoundFile(tmp_path / f"{stem}.wav"), sf.SoundFile(ex["stems"][stem]["path"])
        assert Path(cut.name).parent == tmp_path / "ex" and (cut.subtype, cut.samplerate) == (src.subtype, SR)
        whole = sf.read(src.name, dtype="float64")[0]
        assert np.array_equal(sf.read(cut.name, dtype="float64")[0], whole[2 * SR:8 * SR])  # sample for sample
    # the 808, its one-shot, the pads and the levels are the plan's
    assert {k: v for k, v in ex["tracks"]["808"].items() if k != "notes"} == \
        {k: v for k, v in plan["tracks"]["808"].items() if k != "notes"}
    assert ex["tracks"]["drums"]["pads"] == plan["tracks"]["drums"]["pads"] and ex["levels"] == plan["levels"]


def test_an_excerpt_counts_bars_of_the_plans_meter_and_checks_them(tmp_path):
    from refdissect.live import excerpt
    plan = _long_plan(tmp_path, meter=(3, 4))
    ex = excerpt(plan, (2, 2), tmp_path / "ex")
    assert ex["excerpt"]["beats"] == [3.0, 6.0] and [n["start_time"] for n in ex["tracks"]["drums"]["notes"]] == \
        [pytest.approx(0.99), 1.0]
    for bars in ((0, 2), (3, 2), (2, 12)):
        with pytest.raises(ValueError, match="not in the plan"):
            excerpt(plan, bars, tmp_path / "ex")
    with pytest.raises(ValueError, match="stems_out"):
        excerpt(plan, (1, 2))


def test_build_spec_and_live_build_take_bars(tmp_path, monkeypatch):
    """build_spec(plan, bars) is the excerpt's spec, clips as long as it;
    live-build --bars and --stems-out go to blueprint.build, which has
    build_from_blueprint build the excerpt (test_live_build_blueprint). The
    build before it, --direct, and its --user-library are gone."""
    from refdissect import blueprint
    from refdissect.cli import main
    from refdissect.live import build_spec, excerpt
    plan = _long_plan(tmp_path)
    spec = {t["name"]: t for t in build_spec(plan, (2, 4), tmp_path / "ex")}
    assert spec == {t["name"]: t for t in build_spec(excerpt(plan, (2, 4), tmp_path / "ex"))}
    assert spec["Drums (library)"]["clips"][0]["length"] == 12.0
    assert spec["REF drums"]["audio_clips"][0]["file"] == str(tmp_path / "ex" / "drums.wav")
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "kick.wav").write_bytes((tmp_path / "drums.wav").read_bytes())
    (work / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    calls = []

    async def build(work, bars=None, stems_out=None, log=print, lang=None):
        calls.append((work, bars, stems_out, lang))

    monkeypatch.setattr(blueprint, "build", build)
    assert main(["live-build", str(work), "--bars", "2-4"]) == 0
    assert main(["live-build", str(work / "plan.json"), "--bars", "3", "--stems-out", "cuts"]) == 0
    assert main(["live-build", str(work), "--lang", "tr"]) == 0
    assert calls == [(work, (2, 4), None, None), (work / "plan.json", (3, 3), "cuts", None), (work, None, None, "tr")]
    for gone in (["--direct"], ["--user-library", str(tmp_path / "lib")]):
        with pytest.raises(SystemExit):
            main(["live-build", str(work), *gone])


def _hats(tmp_path, choked: bool):
    """An open hat (0.6 s of decaying noise) at 0.5 s of each of 4 seconds,
    a closed hat (30 ms) at 0 s and 0.6 s, both "hat" matches, the open
    hat's file an open hat in the library; the drum stem holds the open hat
    cut where the closed hat after it starts (choked) or ringing on."""
    rng = np.random.default_rng(7)
    n = int(0.6 * SR)
    open_hat = (rng.uniform(-0.5, 0.5, n) * np.exp(-np.arange(n) / (0.3 * SR))).astype(np.float32)
    closed = rng.uniform(-0.5, 0.5, int(0.03 * SR)).astype(np.float32)
    sf.write(tmp_path / "oh.wav", open_hat, SR, subtype="FLOAT")
    sf.write(tmp_path / "ch.wav", closed, SR, subtype="FLOAT")
    drums = np.zeros(4 * SR, np.float32)
    for k in range(4):
        for t in (k, k + 0.6):
            drums[int(t * SR):int(t * SR) + len(closed)] += closed
        a = int((k + 0.5) * SR)
        x = (open_hat[:int(0.1 * SR)] if choked else open_hat)[:len(drums) - a]
        drums[a:a + len(x)] += x
    for stem, y in (("drums", drums), ("bass", np.zeros(4 * SR)), ("other", np.zeros(4 * SR))):
        sf.write(tmp_path / f"{stem}.wav", y, SR, subtype="FLOAT")
    a_open, a_closed = attack_time(open_hat, "hat"), attack_time(closed, "hat")
    events = {"sound_1": [{"t": t, "t_attack": t + a_closed, "gain": 1.0} for k in range(4) for t in (k, k + 0.6)],
              "sound_2": [{"t": k + 0.5, "t_attack": k + 0.5 + a_open, "gain": 1.0} for k in range(4)]}
    analysis = {"grid": {"bpm": 120.0}, "source": {"duration_s": 4.0}, "events": events, "notes_808": [],
                "templates": {k: {"detected_hits": 20, "clean": 1.0} for k in events}}
    matches = {"sound_1": {"role": "hat", "verdict": "same sample", "same_as": None,
                           "top": [{"path": str(tmp_path / "ch.wav"), "ncc": 0.97, "semitones": 0.0, "role": "hat"}]},
               "sound_2": {"role": "hat", "verdict": "same sample", "same_as": None,
                           "top": [{"path": str(tmp_path / "oh.wav"), "ncc": 0.97, "semitones": 0.0,
                                    "role": "open_hat"}]}}
    return analysis, matches


def test_hats_the_stem_shows_choked_go_in_one_choke_group(tmp_path):
    """Where the drum stem holds each open hat cut by the closed hat after
    it, the plan puts the hat pads in one choke group (choked_hats) and the
    build spec carries it (build_from_blueprint sets it and reads it back:
    test_live_build_blueprint), so Live cuts the open hat where render_plan
    does; where the stem lets the open hat ring, no group. Off by default
    (chokes): make_plan without it plans none."""
    from refdissect.live import CHOKE_GROUP, build_spec
    from refdissect.render import render_plan
    analysis, matches = _hats(tmp_path, choked=True)
    plan = make_plan(analysis, matches, None, tmp_path, min_hits=1, chokes=True)
    pads = plan["tracks"]["drums"]["pads"]
    assert {p["choke_group"] for p in pads.values()} == {CHOKE_GROUP} and len(pads) == 2
    assert plan["tracks"]["drums"]["chokes"] == {"hits": 4, "cut": 4, "choked": True}
    rack = {t["name"]: t for t in build_spec(plan)}["Drums (library)"]["instrument"]["drum_rack"]
    assert {p["choke_group"] for p in rack.values()} == {CHOKE_GROUP}
    opened = next(k for k, p in pads.items() if p["path"].endswith("oh.wav"))
    m = render_plan(plan, tmp_path / "r", n_samples=4 * SR)
    x = sf.read(tmp_path / "r" / m["tracks"][opened], dtype="float32")[0]
    assert np.abs(x[int(0.602 * SR):int(0.98 * SR)]).max() == 0.0  # cut at the closed hat (0.6 s, 1 ms fade)
    assert "choke_group" not in str(make_plan(analysis, matches, None, tmp_path, min_hits=1)["tracks"]
                                    ["drums"]["pads"])
    analysis, matches = _hats(tmp_path, choked=False)
    plan = make_plan(analysis, matches, None, tmp_path, min_hits=1, chokes=True)
    assert plan["tracks"]["drums"]["chokes"] == {"hits": 4, "cut": 0, "choked": False}
    assert not any(p.get("choke_group") for p in plan["tracks"]["drums"]["pads"].values())
    assert all("choke_group" not in p for p in {t["name"]: t for t in build_spec(plan)}["Drums (library)"]
               ["instrument"]["drum_rack"].values())


def test_a_pads_volume_goes_as_a_number(tmp_path):
    """Sent as display text ("-20.0 dB"), Live 12.4.6 held a pad's Volume a
    display step under it (0.05 dB from -10 dB down): the spec sends it as a
    number. build_from_blueprint reads back each pad's value and sends the
    text where it did not hold (test_live_build_blueprint; such a pad
    reported, test_blueprint)."""
    from refdissect.live import build_spec
    plan = _kit(tmp_path)
    pads = plan["tracks"]["drums"]["pads"]
    rack = {t["name"]: t for t in build_spec(plan)}["Drums (library)"]["instrument"]["drum_rack"]
    assert {k: p["settings"]["Volume"] for k, p in rack.items()} == {k: p["volume_db"] for k, p in pads.items()}
    assert all(isinstance(p["settings"]["Volume"], float) for p in rack.values())


def test_live_sr_reaches_the_plan_and_every_level_reading(tmp_path, monkeypatch):
    """plan --live-sr: the command passes the rate to pipeline.plan, the plan
    carries it, and estimate_levels reads every pad through Simpler's
    resampler at it (pad_shot), in the unity drum track, in pad_levels and
    in the planned mix fit_ceiling measures;
    without it, pad_levels reads ideally and the unity track never asks."""
    from refdissect import live, pipeline
    from refdissect.cli import main

    passed = []
    monkeypatch.setattr(pipeline, "plan", lambda work, **k: passed.append(k))
    main(["plan", str(tmp_path), "--live-sr", "48000"])
    main(["plan", str(tmp_path)])
    assert [k.get("live_sr") for k in passed] == [48000, None]
    monkeypatch.undo()

    import sys

    calls = []
    shot = live.pad_shot

    def spy(path, start_s, semitones, live_sr=None):
        calls.append((sys._getframe(1).f_code.co_name, live_sr))
        return shot(path, start_s, semitones, live_sr)

    monkeypatch.setattr(live, "pad_shot", spy)
    analysis, matches, synth = _fixture(tmp_path)
    plan = make_plan(analysis, matches, synth, tmp_path, live_sr=48000)
    assert plan["live_sr"] == 48000
    assert ({name for name, _ in calls} == {"_unity_drums", "pad_levels", "planned_mix"}
            and {sr for _, sr in calls} == {48000})
    calls.clear()
    assert "live_sr" not in make_plan(analysis, matches, synth, tmp_path)
    assert {name for name, _ in calls} == {"pad_levels", "planned_mix"} and {sr for _, sr in calls} == {None}


def test_choke_groups_are_on_by_default_and_off_with_no_chokes(tmp_path, monkeypatch):
    """plan and suite run plan choke groups by default (since Live 12.4.16
    played a plan with one as render.py does, docs/07): pipeline.plan gets
    chokes=True unless --no-chokes, and suite run hands each beat's plan step
    {"chokes": False} only when it is turned off (cli._plan_kwargs: options
    that differ from plan's defaults)."""
    from refdissect import pipeline, suite
    from refdissect.cli import main

    assert inspect.signature(pipeline.plan).parameters["chokes"].default is True
    passed = []
    monkeypatch.setattr(pipeline, "plan", lambda work, **k: passed.append(k))
    main(["plan", str(tmp_path)])
    main(["plan", str(tmp_path), "--no-chokes"])
    assert [k["chokes"] for k in passed] == [True, False]
    options = []

    def run(*args, **kwargs):
        options.append(args[8])
        return {"beats": 0, "failed": [], "overall": {"analysis": {}, "plan": {}}}

    monkeypatch.setattr(suite, "run", run)
    base = ["suite", "run", str(tmp_path), "--library", "lib.npz", "--tag", "t"]
    main(base)
    main(base + ["--no-chokes"])
    assert "plan" not in options[0] and options[1]["plan"] == {"chokes": False}


def test_own_sounds_play_what_the_library_lacks(tmp_path):
    """plan --own-sounds: İÇERİYE's snare and perc had nothing close in the
    library (NCC 0.72, 0.49) and the plan played the hats alone. With
    own_sounds such a sound plays its template, on a pad outside the hat
    pads a choke group could cut; without it, it is left out as before."""
    hits = [2.0 * k + 0.5 for k in range(16)]
    own = tmp_path / "sound_1.wav"
    sf.write(own, np.random.default_rng(2).standard_normal(SR // 4) * 0.3, SR)
    for role, pad in (("hat", "43"), ("snare", "38")):
        args = _bars(tmp_path, hits, {"found": "residual"}, {"role": role, "verdict": "no close match", "ncc": 0.6})
        assert not make_plan(*args, tmp_path)["tracks"]["drums"]["pads"]
        plan = make_plan(*args, tmp_path, own_sounds={"sound_1": str(own)})
        pads = plan["tracks"]["drums"]["pads"]
        assert list(pads) == [pad] and pads[pad]["path"] == str(own) and pads[pad]["transpose"] == 0
        assert pads[pad]["verdict"].startswith("own sound")
        assert len(plan["tracks"]["drums"]["notes"]) == 16


def test_a_backbone_snare_without_a_close_match_plays_its_own_sound(tmp_path):
    """İÇERİYE's snare, once heard as a snare (detect.heard_role), is the
    backbone: without --own-sounds it plays its closest file (a perc at NCC
    0.72) on the snare pad; with it, its own template, on the same pad."""
    hits = [2.0 * k + 0.5 for k in range(16)]
    own = tmp_path / "sound_1.wav"
    sf.write(own, np.random.default_rng(2).standard_normal(SR // 4) * 0.3, SR)
    args = _bars(tmp_path, hits, {"found": "grid"}, {"role": "snare", "verdict": "no close match", "ncc": 0.72})
    pads = make_plan(*args, tmp_path)["tracks"]["drums"]["pads"]
    assert list(pads) == ["38"] and pads["38"]["path"] == args[1]["sound_1"]["top"][0]["path"]
    pads = make_plan(*args, tmp_path, own_sounds={"sound_1": str(own)})["tracks"]["drums"]["pads"]
    assert list(pads) == ["38"] and pads["38"]["path"] == str(own) and pads["38"]["verdict"].startswith("own sound")


def test_a_clap_layer_plays_on_a_snare_pad(tmp_path):
    """A clap (detect.clap_layers: a layer on the backbone snare's hits) is
    of the snare's family: with its own sound it takes the next snare pad,
    40, not a perc pad, and plays its hits though the snare plays them too.
    The pad keeps the role clap, as the analysis reports it, so the plan's
    estimate scores it as one. A snare there is the backbone's sound seen
    again and plays nothing."""
    hits = [2.0 * k + 0.5 for k in range(16)]
    analysis, matches, synth = _bars(tmp_path, hits, {"found": "grid"}, {"role": "snare", "verdict": "same sample"})
    analysis["templates"]["sound_2"] = {"detected_hits": 8, "clean": 1.0, "found": "grid"}
    analysis["events"]["sound_2"] = [{"t": t, "t_attack": t, "gain": 0.5} for t in hits[::2]]
    matches["sound_2"] = {**matches["sound_1"], "role": "clap", "verdict": "no close match", "same_as": None,
                          "top": [{**matches["sound_1"]["top"][0], "path": "/lib/far.wav", "ncc": 0.6}]}
    own = tmp_path / "sound_2.wav"
    sf.write(own, np.random.default_rng(3).standard_normal(SR // 4) * 0.3, SR)
    drums = make_plan(analysis, matches, synth, tmp_path, own_sounds={"sound_2": str(own)})["tracks"]["drums"]
    assert {k: p["template"] for k, p in drums["pads"].items()} == {"38": "sound_1", "40": "sound_2"}
    assert drums["pads"]["40"]["role"] == "clap" and sum(n["pitch"] == 40 for n in drums["notes"]) == 8
    from refdissect.evaluate import estimate_from_plan
    plan = make_plan(analysis, matches, synth, tmp_path, own_sounds={"sound_2": str(own)})
    assert estimate_from_plan(plan)["sounds"]["40"]["role"] == "clap"
    matches["sound_2"]["role"] = "snare"
    drums = make_plan(analysis, matches, synth, tmp_path, own_sounds={"sound_2": str(own)})["tracks"]["drums"]
    assert {k: p["template"] for k, p in drums["pads"].items()} == {"38": "sound_1"}


def test_an_echo_is_no_own_sound_but_a_co_hit_is(tmp_path):
    """İÇERİYE's low-band echo of the backbeat (NCC 0.22, an echo to
    layers.explain) had every hit where the hat and snare pads already
    played: as an own sound it took the loudest pad and played the backbeat
    a third time. The snare co-hits with the hat as well, on every hit, and
    plays."""
    hits = [2.0 * k + 0.5 for k in range(16)]
    analysis, matches, synth = _bars(tmp_path, hits, {"found": "grid"}, {"role": "snare", "verdict": "same sample"})
    analysis["templates"]["sound_2"] = {"detected_hits": 16, "clean": 1.0, "found": "grid"}
    analysis["events"]["sound_2"] = [{"t": t + 0.002, "t_attack": t + 0.002, "gain": 0.1} for t in hits]
    matches["sound_2"] = {**matches["sound_1"], "role": "hat", "verdict": "no close match", "same_as": None,
                          "top": [{**matches["sound_1"]["top"][0], "ncc": 0.22}]}
    own = tmp_path / "sound_2.wav"
    sf.write(own, np.random.default_rng(3).standard_normal(SR // 4) * 0.3, SR)
    plan = make_plan(analysis, matches, synth, tmp_path, own_sounds={"sound_2": str(own)})
    assert [p["template"] for p in plan["tracks"]["drums"]["pads"].values()] == ["sound_1", "sound_2"]
    analysis["layers"] = {"echo": {"sound_2": 0.964}}
    plan = make_plan(analysis, matches, synth, tmp_path, own_sounds={"sound_2": str(own)})
    assert [p["template"] for p in plan["tracks"]["drums"]["pads"].values()] == ["sound_1"]


def test_a_sound_left_out_is_listed_and_logged(tmp_path):
    """İÇERİYE's default plan logged "262 drum notes on 1 pads" and nothing
    of the snare (74 hits, NCC 0.72) and perc (18, 0.49) it left out for
    want of a close match. The plan lists such a sound under
    drums.left_out, `plan` logs it with its hits and points to
    --own-sounds; with own sounds nothing is left out, and a plan that
    leaves nothing out has no left_out (it is what it was)."""
    from refdissect import pipeline

    hits = [2.0 * k + 0.5 for k in range(16)]
    args = _bars(tmp_path, hits, {"found": "residual"}, {"role": "hat", "verdict": "no close match", "ncc": 0.6})
    plan = make_plan(*args, tmp_path)
    assert not plan["tracks"]["drums"]["pads"] and not plan["tracks"]["drums"]["notes"]
    assert plan["tracks"]["drums"]["left_out"] == [{"template": "sound_1", "hits": 16, "role": "hat", "ncc": 0.6,
                                                    "closest": Path(args[1]["sound_1"]["top"][0]["path"]).name,
                                                    "reason": "no close match"}]
    own = tmp_path / "sound_1.wav"
    sf.write(own, np.random.default_rng(2).standard_normal(SR // 4) * 0.3, SR)
    assert "left_out" not in make_plan(*args, tmp_path, own_sounds={"sound_1": str(own)})["tracks"]["drums"]
    close = _bars(tmp_path, hits, {"found": "residual"}, {"role": "hat", "verdict": "same sample", "ncc": 0.9})
    assert "left_out" not in make_plan(*close, tmp_path)["tracks"]["drums"]
    work = tmp_path / "work"
    work.mkdir()
    for name, obj in (("analysis", args[0]), ("matches", args[1])):
        (work / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")
    logged = []
    pipeline.plan(work, stems_dir=tmp_path, log=logged.append)
    assert logged[1] == ("  left out, nothing in the library close: sound_1 (16 hits, hat?, NCC 0.60); "
                         "plan --own-sounds plays such a sound from its own template")


def test_an_echo_heard_as_a_snare_is_no_backbone(tmp_path):
    """İÇERİYE's low-band echo of the backbeat (NCC 0.22, an echo to
    layers.explain) is a snare to detect.heard_role, so it is the backbone,
    which plays its closest file even if far: with one of its hits 0.3 s
    off the snare's it took pad 40 with HG smoking.wav and played the snare
    a second time. An echo plays nothing, with or without own sounds, and
    is not listed as left out."""
    hits = [2.0 * k + 0.5 for k in range(16)]
    analysis, matches, synth = _bars(tmp_path, hits, {"found": "grid"}, {"role": "snare", "verdict": "same sample"})
    echo = [t + 0.002 for t in hits]
    echo[5] += 0.3
    analysis["templates"]["sound_2"] = {"detected_hits": 16, "clean": 1.0, "found": "grid"}
    analysis["events"]["sound_2"] = [{"t": t, "t_attack": t, "gain": 0.2} for t in echo]
    matches["sound_2"] = {**matches["sound_1"], "role": "snare", "verdict": "no close match", "same_as": None,
                          "top": [{**matches["sound_1"]["top"][0], "path": "/lib/HG smoking.wav", "ncc": 0.22}]}
    analysis["layers"] = {"echo": {"sound_2": 0.964}}
    own = tmp_path / "sound_2.wav"
    sf.write(own, np.random.default_rng(3).standard_normal(SR // 4) * 0.3, SR)
    for kwargs in ({}, {"own_sounds": {"sound_2": str(own)}}):
        drums = make_plan(analysis, matches, synth, tmp_path, **kwargs)["tracks"]["drums"]
        assert {k: p["template"] for k, p in drums["pads"].items()} == {"38": "sound_1"}
        assert "left_out" not in drums
    # matched closely it plays: layers calls melodic-1's kick (NCC 0.95) an echo too
    matches["sound_2"]["top"] = [{**matches["sound_2"]["top"][0], "ncc": 0.95}]
    pads = make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]["pads"]
    assert {k: p["template"] for k, p in pads.items()} == {"38": "sound_1", "40": "sound_2"}


def test_a_sound_whose_pads_are_full_is_listed(tmp_path):
    """Six snares, each heard on its own moments and matched closely: the
    snare has five pads, so the sixth (the fewest hits, the last in order)
    is left out, listed with reason "pads full", and `plan` logs it
    without the --own-sounds hint, which gives it no pad either."""
    from refdissect import pipeline

    analysis, matches, synth = _bars(tmp_path, [2.0 * k + 0.5 for k in range(16)], {"found": "grid"},
                                     {"role": "snare", "verdict": "same sample"})
    for i in range(2, 7):
        name = f"sound_{i}"
        times = [2.0 * k + 0.5 + 0.25 * (i - 1) for k in range(16 - i)]
        analysis["templates"][name] = {"detected_hits": len(times), "clean": 1.0, "found": "grid"}
        analysis["events"][name] = [{"t": t, "t_attack": t, "gain": 1.0} for t in times]
        matches[name] = {**matches["sound_1"], "same_as": None}
    drums = make_plan(analysis, matches, synth, tmp_path)["tracks"]["drums"]
    assert sorted(p["template"] for p in drums["pads"].values()) == [f"sound_{i}" for i in range(1, 6)]
    assert [(x["template"], x["reason"]) for x in drums["left_out"]] == [("sound_6", "pads full")]
    work = tmp_path / "work"
    work.mkdir()
    for name, obj in (("analysis", analysis), ("matches", matches)):
        (work / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")
    logged = []
    pipeline.plan(work, stems_dir=tmp_path, log=logged.append)
    assert logged[1] == "  left out, its role's pads all taken: sound_6 (10 hits, snare?, NCC 0.97)"


def _mix_true_peak(plan, tmp_path, n):
    """The planned mix measured apart from fit_ceiling: render_plan's drum and
    808 tracks (at their faders) and the stem the plan does not replace
    (other) at stems_track_db, its true peak 4x oversampled (dBTP)."""
    from scipy.signal import resample_poly

    from refdissect.render import render_plan
    m = render_plan(plan, tmp_path / "mix", n_samples=n)
    mix = sf.read(tmp_path / "mix" / m["drums"], dtype="float64")[0][:n]
    mix = mix + sf.read(tmp_path / "mix" / m["tracks"]["808"], dtype="float64")[0][:n]
    mix = mix + 10 ** (plan["levels"]["stems_track_db"] / 20) * sf.read(tmp_path / "other.wav")[0][:n]
    return 20 * np.log10(np.abs(resample_poly(mix, 4, 1)).max())


def test_the_planned_mix_keeps_its_headroom_under_the_ceiling(tmp_path):
    """Item 15 (İÇERİYE): each track headroom_db under the stem it replaces
    is not enough when the stems come from a limited master (near 0 dBFS)
    and our parts are not limited: İÇERİYE's plan summed with the stems it
    does not replace peaked +0.85 dBTP. Every fader goes as much lower as
    keeps that mix under -6 dBTP, the balance between the tracks kept, the
    cut added to headroom_db; a mix already under it is not raised."""
    from refdissect.live import MIX_CEILING_DB
    analysis, matches, synth = _fixture(tmp_path)
    n = 4 * SR
    rng = np.random.default_rng(2)
    for stem in ("drums", "bass", "other"):  # a master's stems: each peaks near full scale
        sf.write(tmp_path / f"{stem}.wav", np.clip(rng.standard_normal(n) * 0.3, -0.99, 0.99), SR, subtype="FLOAT")
    free = make_plan(analysis, matches, synth, tmp_path, ceiling_db=None)
    plan = make_plan(analysis, matches, synth, tmp_path)
    assert _mix_true_peak(free, tmp_path, n) > MIX_CEILING_DB  # 4 dB under each stem: over the ceiling
    lv, lv0 = plan["levels"], free["levels"]
    cut = lv["headroom_db"] - lv0["headroom_db"]
    assert cut > 0
    for key in ("drums_track_db", "808_track_db", "stems_track_db"):
        assert lv[key] == pytest.approx(lv0[key] - cut, abs=1e-9)  # the balance kept
    assert _mix_true_peak(plan, tmp_path, n) == pytest.approx(lv["mix_true_peak_db"], abs=0.02)
    assert MIX_CEILING_DB - 0.1 <= lv["mix_true_peak_db"] <= MIX_CEILING_DB
    for stem in ("drums", "bass", "other"):  # quiet stems: nothing to cut, the plan as before
        sf.write(tmp_path / f"{stem}.wav", rng.standard_normal(n) * 0.003, SR, subtype="FLOAT")
    quiet = make_plan(analysis, matches, synth, tmp_path)
    assert quiet["levels"]["headroom_db"] == 4.0 and quiet["levels"]["mix_true_peak_db"] < MIX_CEILING_DB


def test_the_planned_mix_plays_a_stereo_pad_in_its_own_channels(tmp_path):
    """A stereo one-shot (shots.one_shots' templates) can peak higher in one
    channel than in its mono mix (İÇERİYE's sound_5 3.66 dB in R): Live
    plays it in stereo, so the ceiling reads each channel. Here the left
    channel is 2.5x the mono mix (8 dB) and the right -0.5x; their mean is
    render_plan's drum track, which stays as it was."""
    from refdissect.live import MIX_CEILING_DB, planned_mix, true_peak_db
    from refdissect.render import render_plan
    analysis, matches, synth = _fixture(tmp_path)
    a = np.random.default_rng(0).standard_normal(SR // 4) * 0.3
    sf.write(tmp_path / "snare.wav", np.stack([a, -0.2 * a], 1), SR, subtype="FLOAT")
    plan = make_plan(analysis, matches, synth, tmp_path, ceiling_db=None)
    plan["stems"], plan["tracks"]["808"] = {}, {"notes": []}  # the drums alone
    n = 4 * SR
    mix = planned_mix(plan, n)
    m = render_plan(plan, tmp_path / "r", n_samples=n)
    mono = sf.read(tmp_path / "r" / m["drums"], dtype="float64")[0][:n]
    assert mix.mean(axis=1) == pytest.approx(mono, abs=1e-5)  # render_plan's drum track, unchanged
    assert mix[:, 0] == pytest.approx(2.5 * mono, abs=1e-5) and mix[:, 1] == pytest.approx(-0.5 * mono, abs=1e-5)
    assert true_peak_db(mix) == pytest.approx(true_peak_db(mono) + 20 * np.log10(2.5), abs=0.01)
    fitted = make_plan(analysis, matches, synth, tmp_path)  # stems and 808 back: the left channel still counts
    assert true_peak_db(planned_mix(fitted, n)) <= MIX_CEILING_DB + 1e-9
