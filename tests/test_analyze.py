"""analyze() with the beat tracker off, failing and mocked. Without it the
grid, the hits and everything after them are what fit_grid gave before."""

import json
import subprocess

import numpy as np
import pytest
import soundfile as sf
from conftest import drum_beat, switch, tracked

from refdissect import beats, pipeline
from refdissect.audio import SR, read
from refdissect.detect import detect, discover
from refdissect.grid import fit_grid


@pytest.fixture(scope="module")
def stems(kit, tmp_path_factory):
    truth = drum_beat(kit, 137, 12)
    d = tmp_path_factory.mktemp("stems")
    sf.write(d / "drums.wav", truth["audio"], SR, subtype="FLOAT")
    sf.write(d / "bass.wav", np.zeros_like(truth["audio"]), SR, subtype="FLOAT")
    drums = read(d / "drums.wav")
    old, info = fit_grid(drums, (100.0, 180.0))
    return {"dir": d, "truth": truth, "old": old, "old_info": info, "old_events": detect(drums, discover(drums, old))}


def assert_as_before(a, stems):
    old = stems["old"]
    assert (a["grid"]["bpm"], a["grid"]["phase"], a["grid"]["beats_per_bar"]) == (old.bpm, old.phase, 4)
    assert a["grid"]["score"] == stems["old_info"]["score"] and a["grid"]["tracker"] is None
    assert a["events"] == stems["old_events"]


@pytest.mark.slow
def test_without_the_tracker_analyze_is_as_before(stems, tmp_path, monkeypatch):
    monkeypatch.setattr(beats, "track", lambda *a, **kw: pytest.fail("the tracker ran"))
    assert_as_before(pipeline.analyze(stems["dir"], tmp_path, log=lambda *_: None, tracker=False), stems)


@pytest.mark.slow
def test_a_failing_tracker_falls_back_to_before(stems, tmp_path, monkeypatch):
    monkeypatch.setattr(beats.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, "", "RuntimeError: no network"))
    logs = []
    assert_as_before(pipeline.analyze(stems["dir"], tmp_path, log=logs.append), stems)
    assert any("unavailable" in line for line in logs)


@pytest.mark.slow
def test_tracker_beats_without_a_line_fall_back_to_before(stems, tmp_path, monkeypatch):
    monkeypatch.setattr(beats, "track", lambda paths, **kw: {"beats": [1.0, 2.0], "downbeats": [1.0]})
    logs = []
    assert_as_before(pipeline.analyze(stems["dir"], tmp_path, log=logs.append), stems)
    assert "  no line through the tracker's 2 beats: the grid is fit_grid's" in logs


@pytest.mark.slow
def test_an_unsure_bar_line_is_logged(stems, tmp_path, monkeypatch):
    tracker = tracked(stems["truth"])
    tracker["downbeats"] = [d + 0.44 * (i % 3 == 1) for i, d in enumerate(tracker["downbeats"])]
    monkeypatch.setattr(beats, "track", lambda paths, **kw: tracker)
    logs = []
    a = pipeline.analyze(stems["dir"], tmp_path, log=logs.append)
    assert a["grid"]["downbeat"]["ambiguous"]
    assert any(line.startswith("  the first bar line is unsure (the tracker's bars disagree") for line in logs)


@pytest.mark.slow
def test_a_tempo_change_is_logged(kit, tmp_path, monkeypatch):
    truth = switch(kit, 136, 160, 6)
    d = tmp_path / "stems"
    d.mkdir()
    sf.write(d / "drums.wav", truth["audio"], SR, subtype="FLOAT")
    sf.write(d / "bass.wav", np.zeros_like(truth["audio"]), SR, subtype="FLOAT")
    monkeypatch.setattr(beats, "track", lambda paths, **kw: tracked(truth))
    logs = []
    a = pipeline.analyze(d, tmp_path / "work", log=logs.append)
    assert a["grid"]["tempo_change"]["grid_follows"] == "first" and abs(a["grid"]["bpm"] - 136) < 0.05
    assert any(line.startswith("  the tempo changes by x1.17") and "follows the first part" in line for line in logs)


@pytest.mark.slow
def test_with_the_tracker_phase_is_the_first_bar_line(stems, tmp_path, monkeypatch):
    truth = stems["truth"]
    monkeypatch.setattr(beats, "track", lambda paths, **kw: tracked(truth))
    a = pipeline.analyze(stems["dir"], tmp_path, log=lambda *_: None)
    grid = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))["grid"]
    assert abs(grid["phase"] - truth["downbeats"][0]) < 0.002
    assert (grid["beats_per_bar"], grid["beat_unit"]) == (4, 4) and grid["phase_correction_ms"] < -4
    assert grid["tracker"]["name"] == "beat_this" and len(grid["alternatives"]) == 5
    assert grid["drift_ms"] < 10 and grid["tempo_map"] is None
    assert set(grid["swing"]) == {"ratio_16", "ratio_8", "evidence"}
    # discover() groups onsets by their place in the beat, so a phase on the attacks finds the same hits
    assert {k: len(v) for k, v in a["events"].items()} == {k: len(v) for k, v in stems["old_events"].items()}


def test_the_808_reader_is_read_back_while_its_stems_and_code_are_the_same(tmp_path, monkeypatch):
    """pipeline._transcribe keeps bass808.transcribe's result by the two
    stems' samples and the code bass808 reaches, and reads it back with its log
    lines, through JSON either way, saying where from (a read-back left no
    trace in the log); other stems, or no cache, read again."""
    from refdissect import pipeline

    calls = []

    def reader(bass, drums, log=None):
        calls.append(1)
        log("  808 template from drums onsets: 9 notes")
        return {"template": {"hz": np.float64(32.7), "root_midi": 24}, "notes": [{"t": np.float32(0.5), "pitch": 24}]}
    monkeypatch.setattr(pipeline.bass808, "transcribe", reader)
    bass, drums = np.ones(100, np.float32), np.zeros(100, np.float32)
    first, again = [], []
    out, read_back = pipeline._transcribe(bass, drums, tmp_path, first.append)
    path = next(tmp_path.glob("808-*.json"))
    assert read_back is None and pipeline._transcribe(bass, drums, tmp_path, again.append) == (out, str(path))
    assert again == [f"808 reader: read back from {path}; its log when it ran:", *first] and len(calls) == 1
    assert out["notes"][0]["t"] == 0.5 and isinstance(out["template"]["hz"], float)
    pipeline._transcribe(bass * 2, drums, tmp_path, lambda m: None)
    pipeline._transcribe(bass, drums, None, lambda m: None)
    assert len(calls) == 3


def test_the_808_reader_with_slides_is_kept_apart(tmp_path, monkeypatch):
    """With slides, the reader is asked for them and its result is kept
    under a key of its own: a result without them is not read back."""
    from refdissect import pipeline

    asked = []

    def reader(bass, drums, log=None, slides=False):
        asked.append(slides)
        return {"template": None, "notes": [{"t": 0.5, "flags": ["legato"] if slides else []}]}
    monkeypatch.setattr(pipeline.bass808, "transcribe", reader)
    bass, drums = np.ones(100, np.float32), np.zeros(100, np.float32)
    plain, _ = pipeline._transcribe(bass, drums, tmp_path, lambda m: None)
    slid, read_back = pipeline._transcribe(bass, drums, tmp_path, lambda m: None, slides=True)
    assert asked == [False, True] and read_back is None and slid["notes"][0]["flags"] == ["legato"]
    assert pipeline._transcribe(bass, drums, tmp_path, lambda m: None, slides=True)[1] is not None
    assert len(list(tmp_path.glob("808-*.json"))) == 2 and plain["notes"][0]["flags"] == []


@pytest.mark.slow
def test_analyze_keeps_nothing_unless_given_a_folder_and_names_a_read_back(stems, tmp_path, monkeypatch):
    """By default analyze keeps nothing: a script that patches a module and
    runs it must not read back what the unpatched code found (the cache sees
    the files, not the code in memory). Given a folder, a run that reads the
    808 reader's result back says so in source.cached, and is otherwise the
    run that kept it."""
    monkeypatch.setattr(beats, "track", lambda *a, **kw: pytest.fail("the tracker ran"))
    played = tmp_path / "stems"  # with a bass stem that plays: a silent one is not read at all (silent_bass)
    played.mkdir()
    drums = read(stems["dir"] / "drums.wav")
    sf.write(played / "drums.wav", drums, SR, subtype="FLOAT")
    sf.write(played / "bass.wav", 0.2 * np.sin(2 * np.pi * 55 * np.arange(len(drums)) / SR), SR, subtype="FLOAT")
    stems = {"dir": played}
    plain = pipeline.analyze(stems["dir"], tmp_path / "plain", log=lambda *_: None, tracker=False)
    assert "silent_bass" not in plain["source"]
    assert sorted(p.name for p in (tmp_path / "plain").iterdir()) == ["analysis.json", "bass808.json", "templates"]
    kept = tmp_path / "kept"
    first, again = (pipeline.analyze(stems["dir"], tmp_path / w, log=lambda *_: None, tracker=False, cache=kept)
                    for w in ("first", "again"))
    assert "cached" not in plain["source"] and "cached" not in first["source"]
    assert again["source"].pop("cached") == {"808_reader": str(next(kept.glob("808-*.json")))}
    assert again == first == plain


def test_a_bass_stem_far_under_the_others_holds_no_bass_line(tmp_path):
    rng = np.random.default_rng(0)
    drums = (0.3 * rng.standard_normal(4 * SR)).astype(np.float32)
    tone = (0.2 * np.sin(2 * np.pi * 55 * np.arange(4 * SR) / SR)).astype(np.float32)
    sf.write(tmp_path / "other.wav", 0.5 * drums, SR, subtype="FLOAT")
    assert pipeline.silent_bass(tmp_path, tone, drums) is None  # 8 dB under the drums: a bass line
    assert pipeline.silent_bass(tmp_path, 0.1 * tone, drums) is None  # 28 dB under them
    quiet = pipeline.silent_bass(tmp_path, 0.003 * tone, drums)
    assert quiet["loudest"] == "drums" and 55 < quiet["under_db"] < 62
    assert pipeline.silent_bass(tmp_path, 0.003 * tone, np.zeros_like(drums))["loudest"] == "other"
    # in a few bars only, the bass is as loud as it plays there
    assert pipeline.silent_bass(tmp_path, np.r_[tone[:SR], np.zeros(3 * SR, np.float32)], drums) is None
    (tmp_path / "other.wav").unlink()
    assert pipeline.silent_bass(tmp_path, 0.003 * tone, np.zeros_like(drums)) is None  # nothing to be under


@pytest.mark.slow
def test_analyze_does_not_read_a_silent_bass_stem(stems, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.bass808, "transcribe", lambda *a, **kw: pytest.fail("the 808 reader ran"))
    logs = []
    a = pipeline.analyze(stems["dir"], tmp_path, log=logs.append, tracker=False)
    assert a["notes_808"] == [] and a["source"]["silent_bass"]["loudest"] == "drums" and a["loops"] == []
    assert json.loads((tmp_path / "bass808.json").read_text())["template"] is None
    assert any(line.startswith("808: none.") for line in logs)


def test_a_stem_far_from_the_tuning_consensus_is_named():
    """1 Değil 3: the other stem (a pad) read +0.243 semitones over a bass
    and vocals at A440; the median left it out without a word."""
    tunings = {"bass": -0.012, "other": 0.243, "vocals": -0.036}
    assert pipeline.off_consensus(tunings, -0.01) == {"other": 25.3}
    assert pipeline.off_consensus({"bass": 0.05, "other": -0.05}, 0.0) == {}
    assert pipeline.off_consensus({"a": 0.48, "b": -0.48, "c": 0.47}, 0.47) == {}  # 4 cents round the circle
    assert pipeline.off_consensus({"a": -0.4, "b": 0.3}, 0.3) == {"a": 30.0}


def test_a_template_that_finds_too_few_of_its_hits_is_dropped():
    """1 Değil 3: sound_5, 5 residual hits in its template, found 1 of them."""
    def tp(name, same=None):
        return pipeline.Template(name, "hat", "low", np.zeros(8, np.float32), 5, same_sound_as=same)

    hit = {"t": 1.0}
    templates = [tp("sound_1"), tp("sound_2"), tp("sound_3"), tp("sound_4", same="sound_3")]
    events = {"sound_1": [hit] * 40, "sound_2": [hit], "sound_3": [], "sound_4": [hit] * 3}
    assert [t.name for t in pipeline.drop_unfound(templates, events)] == ["sound_2"]  # sound_3 has a view
    merged = {"sound_2": {"into": "sound_1", "offset_ms": 0.0}}  # a merged template keeps no hits
    assert pipeline.drop_unfound(templates, events, merged) == []
    assert [t.name for t in pipeline.drop_unfound(templates, events, {"sound_5": {"into": "sound_2"}})] == []


def test_analyze_drops_a_template_that_finds_too_few_hits(stems, tmp_path, monkeypatch):
    """The drop runs in analyze() until nothing more goes, and explain runs again without it."""
    real = pipeline.discover
    calls = []

    def with_a_stray(drums, grid):
        out = real(drums, grid)
        stray = pipeline.Template("sound_99", "hat", "hat", np.zeros_like(out[0].audio), 5, found="residual")
        return out + [stray]

    def counted(drums, templates, *a, **kw):
        calls.append([t.name for t in templates])
        return real_explain(drums, templates, *a, **kw)

    real_explain = pipeline.explain
    monkeypatch.setattr(pipeline, "discover", with_a_stray)
    monkeypatch.setattr(pipeline, "explain", counted)
    logs = []
    a = pipeline.analyze(stems["dir"], tmp_path, log=logs.append, tracker=False)
    assert "sound_99" not in a["templates"] and any("sound_99 dropped" in m for m in logs)
    assert "sound_99" in calls[0] and "sound_99" not in calls[-1]
