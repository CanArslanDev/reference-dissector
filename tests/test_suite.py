"""The suite commands on a tiny synthetic suite: a fake inventory, 8-bar
beats (4 bars find no drum templates), a stub separator (the truth's group
stems handed back as Demucs' stems) and a stub Basic Pitch (the truth's
notes), so no sample library, Demucs or model download is needed; and the
export of the means, which must name no file."""

import functools
import hashlib
import json
import re
import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from refdissect import basicpitch, pipeline, suite, synth808
from refdissect.audio import SR, read
from refdissect.basicpitch import block_times
from refdissect.cli import main
from refdissect.library import Library, inventory
from refdissect.synth808 import Params, voice

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="the scenario beats need ffmpeg")
QUICK_FIT = {"maxiter": 2, "popsize": 4}  # the 808 fit's search, cut from 150 x 20 (about 50 s a beat) for tests


def _burst(seed, ms, lo, hi, decay_ms, tone_hz=0.0):
    rng = np.random.default_rng(seed)
    n = int(ms * SR / 1000)
    t = np.arange(n) / SR
    x = sosfilt(butter(4, [lo, hi], btype="band", fs=SR, output="sos"), rng.standard_normal(n))
    if tone_hz:
        x = x * 0.3 + np.sin(2 * np.pi * tone_hz * t) * np.max(np.abs(x))
    x *= np.exp(-t / (decay_ms / 1000))
    return (x / np.max(np.abs(x))).astype(np.float32)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """A fake inventory (the roles a v1 kit draws) and its two indexes."""
    folder = tmp_path_factory.mktemp("library")
    t = np.arange(9 * SR) / SR
    files = {"kicks/kick a.wav": _burst(1, 300, 30, 2000, 120, tone_hz=55.0),
             "snares/snare a.wav": _burst(2, 250, 200, 9000, 60),
             "claps/clap a.wav": _burst(7, 200, 600, 6000, 40),
             "hats/hat a.wav": _burst(3, 80, 6000, 16000, 15),
             "open hats/open hat a.wav": _burst(4, 600, 5000, 16000, 200),
             "808s/808 a.wav": voice(Params(41.2, 46.0, 15, 1.2, 2, 1.5, 0.05, 0.3), 1.6),
             "808s/808 b.wav": voice(Params(36.7, 44.0, 20, 1.0, 2, 1.2, 0.05, 0.3), 1.4),
             "loops/keys loop.wav": 0.3 * np.sin(2 * np.pi * 220 * t)[: int(8.5 * SR)],
             "vocals/vocal take.wav": 0.3 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))}
    for rel, x in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        sf.write(folder / rel, x, SR, subtype="PCM_24")
    rows = inventory([folder])
    out = tmp_path_factory.mktemp("work")
    (out / "inventory.json").write_text(json.dumps(rows))
    Library.build(rows).save(out / "library.npz")
    Library.build(rows, seconds=1.0, max_duration=6.0, roles={"808"}).save(out / "library_808.npz")
    return out


def stub_separator(calls):
    """separate_many as a perfect separator: each beat's truth groups as its stems."""
    def separate_many(jobs, model, device=None, seed=0, shifts=1, log=None):
        out = []
        for mix, stems in jobs:
            calls.append(stems.parent.name)
            stems.mkdir(parents=True, exist_ok=True)
            for group in ("drums", "bass", "other", "vocals"):
                x = read(mix.parent / "stems_truth" / f"{group}.flac")
                sf.write(stems / f"{group}.wav", np.stack([x, x], 1), SR, subtype="PCM_24")
            info = {"stems": {}, "model": model, "seed": seed, "shifts": shifts, "device": "stub",
                    "versions": {}, "audio": str(mix), "audio_sha256": suite._sha256(mix), "seconds": 0.0}
            (stems / "separation.json").write_text(json.dumps(info))
            out.append(info)
            if log:
                log(info)
        return out
    return separate_many


def truth_basic_pitch(audio, out_dir, presets, files=None):
    """basicpitch.transcribe as a perfect transcriber of the other stem (the
    beat's truth notes, and a posteriorgram where they sound) that also hears
    two notes in the vocals, which the truth has none for."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"stems": {}, "model": "basic-pitch 0.4.0", "backend": "FAKE", "python": "3.11",
              "settings": {"presets": presets, "files": files or {}}}
    for path in map(Path, audio):
        # the stem's beat folder (stems-htdemucs/other.wav), or the run's for its short part (runs/<tag>/held/)
        beat = next(p for p in path.parents if (p / "events.json").is_file())
        truth = json.loads((beat / "events.json").read_text())["notes"] if path.stem == "other" else [
            {"t": 1.0, "end": 1.5, "midi": 64}, {"t": 2.0, "end": 2.5, "midi": 67}]
        notes = [{"start_s": n["t"], "end_s": n["end"], "start_frame": 0, "end_frame": 1, "midi": n["midi"],
                  "amplitude": 0.5, "onset": 0.9, "bend": [0]} for n in truth]
        t = block_times(int(sf.info(path).duration * 86.2) + 1)
        pg = np.zeros((len(t), 88), np.float16)
        for n in truth:
            pg[(t >= n["t"]) & (t < n["end"]), n["midi"] - 21] = 0.9
        (out_dir / f"{path.stem}.json").write_text(json.dumps({"stem": path.stem, "notes": {"melodic": notes,
                                                                                          "chord": notes}}))
        np.savez_compressed(out_dir / f"{path.stem}.npz", note=pg)
        result["stems"][path.stem] = {"notes": str(out_dir / f"{path.stem}.json"),
                                      "posteriorgram": str(out_dir / f"{path.stem}.npz")}
    return result


@pytest.mark.slow
@needs_ffmpeg
def test_build_run_and_report(library, tmp_path, monkeypatch, capsys):
    root = tmp_path / "suite"
    args = ["suite", "build", str(library / "inventory.json"), "--out", str(root), "--scenarios",
            "v1,meter68,producer", "--seeds", "1", "--bars", "8", "--midi-dir", str(tmp_path / "no midi")]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "producer: no single-role hat pattern" in out and "2 beats" in out
    built = (root / "v1-1" / "events.json").stat().st_mtime_ns
    assert main(args) == 0 and (root / "v1-1" / "events.json").stat().st_mtime_ns == built  # kept, not rebuilt
    capsys.readouterr()
    assert [b.name for b in suite.beat_dirs(root)] == ["v1-1", "meter68-1"]
    assert [b.name for b in suite.beat_dirs(root, ["meter68"])] == ["meter68-1"]

    calls = []
    monkeypatch.setattr(suite, "separate_many", stub_separator(calls))
    monkeypatch.setattr(pipeline, "fit", functools.partial(synth808.fit, **QUICK_FIT))
    monkeypatch.setattr(basicpitch, "transcribe", truth_basic_pitch)
    lib = ["--library", str(library / "library.npz"), "--library-808", str(library / "library_808.npz")]
    # no beat tracker here (it would download beat_this): the grid is fit_grid's
    assert main(["suite", "run", str(root), *lib, "--tag", "a", "--jobs", "1", "--render", "--no-tracker"]) == 0
    assert sorted(calls) == ["meter68-1", "v1-1"]
    assert "2 beats scored under a (0 failed)" in capsys.readouterr().out
    rec = json.loads((root / "v1-1" / "runs" / "a" / "scores.json").read_text())
    assert rec["separation"]["seed"] == 0 and rec["separation"]["shifts"] == 1
    assert rec["options"] == {"analyze": {"bpm_range": [100.0, 180.0], "bpm": None, "meter": None, "tracker": False},
                              "match": {"detune": None, "kick_sources_on": False}}
    assert rec["analysis"]["estimate_from"] == "analysis" and rec["plan"]["estimate_from"] == "plan"
    assert rec["plan"]["levels"]["sounds"] and not (root / "v1-1" / "runs" / "a" / "render").exists()
    for step in ("analyze", "melodic", "match", "fit_808", "plan", "score_analysis", "render", "score_plan", "total"):
        assert rec["seconds"][step] >= 0, step
    assert set(rec["steps"].values()) == {"run"} and rec["reuse"] is None
    # a measurement keeps and reads back nothing unless asked (--cache): every step ran, its seconds are the code's
    assert rec["cache"] is False and rec["cached"] == [] and not (root / "v1-1" / "cache").exists()
    assert rec["plan_size"]["melodic_notes"] == {"other": 0, "vocals": 2}  # v1 plays no melodic notes
    # the stub's stems are the truth's groups, so a perfect kit would sit at the truth's level
    assert {g: v["kit_db"] for g, v in rec["plan"]["levels"]["kit"].items()} == {"drums": 0.0, "bass": 0.0}
    agg = json.loads((root / "scores-a.json").read_text())
    assert list(agg["scenarios"]) == ["v1", "meter68"] and agg["beats"] == 2 and agg["failed"] == []
    assert agg["scenarios"]["v1"]["plan"]["levels.kit.drums_db"] == 0.0
    assert len(agg["options"]) == 1 and len(agg["refdissect"]) == 1 and agg["refdissect"][0]["version"]
    for part in ("analysis", "plan"):
        assert 0 <= agg["scenarios"]["v1"][part]["strict_f1_20"] <= 1
    assert agg["scenarios"]["v1"]["plan"]["levels.balance_abs_db"] >= 0

    # the stems are kept per model, and two processes give the numbers one gives (the options travel
    # to them; the patched fit and Basic Pitch do not: melodic is left out, and these beats have no notes)
    options = {"analyze": {"bpm_range": (100.0, 180.0), "tracker": False}, "match": {"detune": None},
               "fit_808": QUICK_FIT}
    b = suite.run(root, library / "library.npz", library / "library_808.npz", "b", jobs=2, options=options,
                  steps=["analyze", "match", "fit-808", "plan", "score"])
    assert json.loads((root / "v1-1" / "runs" / "b" / "scores.json").read_text())["steps"]["melodic"] == "skipped"
    assert len(calls) == 2 and b["last_run"] == {"beats": 2, "jobs": 2, "wall_s": b["last_run"]["wall_s"]}
    for name in ("v1", "meter68"):
        assert b["scenarios"][name]["analysis"] == agg["scenarios"][name]["analysis"]
        assert b["scenarios"][name]["plan"]["strict_f1_20"] == agg["scenarios"][name]["plan"]["strict_f1_20"]
    assert "levels.balance_abs_db" not in b["scenarios"]["v1"]["plan"]  # no render, no levels

    assert main(["suite", "report", str(root), "--tags", "a,b", "--out", str(tmp_path / "r.md")]) == 0
    text = (tmp_path / "r.md").read_text()
    assert "| scenario | a | b | Δ |" in text and "| v1 |" in text and "| **overall** |" in text
    assert "+0.000" in text  # the same numbers under both tags


def test_steps_need_their_inputs_or_a_reuse():
    assert suite.check_steps() == suite.STEPS
    assert suite.check_steps(["score", "analyze", "plan"]) == ("analyze", "plan", "score")  # run in their order
    with pytest.raises(ValueError, match="need the outputs of plan"):
        suite.check_steps(["analyze", "score"])
    with pytest.raises(ValueError, match="need the outputs of analyze"):
        suite.check_steps(["melodic"])
    with pytest.raises(ValueError, match="Unknown steps: fit_808"):
        suite.check_steps(["fit_808"])
    assert suite.check_steps(["score"], reuse="base") == ("score",)


@pytest.mark.slow
@needs_ffmpeg
def test_melodic_scores_and_steps_reused(library, tmp_path, monkeypatch):
    """The melodic scenario with a perfect Basic Pitch: notes and chords
    scored at analysis level, the plan's notes at plan level, the vocals'
    notes extra; the 808 fitted on bass808's template notes (before bass808,
    none rang alone for 600 ms in these 8 bars). A run that reuses everything
    but plan and score scores the same. A reused run must have every output,
    which is checked before anything runs; in place, the kept outputs stay;
    a fit-808 that found nothing to fit is an answer the reuse carries.
    With cache on, a run reads back the 808 reader's result and the fit a
    run with it on kept, its record and the report say so, and its seconds
    leave those steps out."""
    root = tmp_path / "suite"
    main(["suite", "build", str(library / "inventory.json"), "--out", str(root), "--scenarios", "melodic",
          "--seeds", "1", "--bars", "8"])
    monkeypatch.setattr(suite, "separate_many", stub_separator([]))
    monkeypatch.setattr(basicpitch, "transcribe", truth_basic_pitch)
    lib, lib808 = library / "library.npz", library / "library_808.npz"
    options = {"analyze": {"tracker": False}, "fit_808": QUICK_FIT}
    suite.run(root, lib, lib808, "full", jobs=1, options=options, cache=True)
    beat = root / "melodic-1"
    rec = json.loads((beat / "runs" / "full" / "scores.json").read_text())
    assert rec["cache"] is True and rec["cached"] == [] and len(list((beat / "cache").glob("*.json"))) == 2
    m = rec["analysis"]["melodic"]
    assert {v["estimated_layer"] for v in m["layers"].values()} == {"other"} and m["extra"][0]["layer"] == "vocals"
    assert m["pooled"]["note_f1"] > 0.9 and rec["plan"]["melodic"]["pooled"]["note_f1"] > 0.9
    assert 0 <= rec["analysis"]["chords"]["majmin"] <= 1 and rec["plan"]["chords"] is None
    assert not rec["problems"] and rec["plan_size"]["808_one_shot"]

    re = suite.run(root, lib, lib808, "re", jobs=1, options=options, steps=["plan", "score"], reuse="full")
    work = beat / "runs" / "re"
    again = json.loads((work / "scores.json").read_text())
    assert again["steps"] == {"analyze": "reused", "melodic": "reused", "match": "reused", "fit-808": "reused",
                              "plan": "run", "score": "run"} and again["reuse"] == "full"
    assert "analyze" not in again["seconds"] and "fit_808" not in again["seconds"]
    assert again["analysis"] == rec["analysis"] and again["plan"] == rec["plan"]
    assert again["problems"] == rec["problems"] and re["reuse"] == ["full"]
    assert "melodic, match, fit-808 reused from full" in suite.report(root, ["full", "re"])

    back = suite.run(root, lib, lib808, "back", jobs=1, options=options, steps=["analyze", "fit-808", "plan", "score"],
                     reuse="full", cache=True)
    kept = json.loads((beat / "runs" / "back" / "scores.json").read_text())
    assert kept["cached"] == ["808_reader", "fit_808"] and kept["analysis"] == rec["analysis"]
    assert back["cached"] == {"808_reader": 1, "fit_808": 1} and back["cache"] == [True]
    assert {"analyze", "fit_808", "total"}.isdisjoint(back["scenarios"]["melodic"]["seconds"])
    assert "plan" in back["scenarios"]["melodic"]["seconds"]
    assert "; read back from cache/: the 808 reader on 1 beat, fit-808's fit on 1 beat" in suite.report(root, ["back"])
    log = (beat / "runs" / "back" / "log.txt").read_text()
    assert f"808 reader: read back from {next((beat / 'cache').glob('808-*.json'))}" in log
    assert "808: fit read back from" in log

    # in place: the kept outputs stay, the record is rewritten
    kept = (work / "analysis.json").stat().st_mtime_ns
    suite.run(root, lib, lib808, "re", jobs=1, steps=["score"], reuse="re")
    assert (work / "analysis.json").stat().st_mtime_ns == kept
    assert json.loads((work / "scores.json").read_text())["analysis"] == rec["analysis"]
    assert (work / "log.txt").read_text().count("steps: ") == 2

    # what is missing is named before anything runs; another model's run is refused
    (work / "melodic.json").unlink()
    with pytest.raises(ValueError, match=r"melodic-1: melodic.json \(melodic\)"):
        suite.run(root, lib, lib808, "x", jobs=1, steps=["score"], reuse="re")
    assert not (beat / "runs" / "x").exists()
    assert "analysed stems-htdemucs" in suite.reuse_problems(beat, "full", "htdemucs_ft", ("score",))[0]
    (beat / "runs" / "full" / "scores.json").write_text(json.dumps({"failed": "RuntimeError: no grid"}))
    assert suite.reuse_problems(beat, "full", "htdemucs", ("score",)) == ["runs/full failed (RuntimeError: no grid)"]
    problems = {"problems": {"fit_808": "No 808 note rings long enough on its own to fit"}}
    (beat / "runs" / "full" / "scores.json").write_text(json.dumps(problems))
    (beat / "runs" / "full" / "synth808.json").unlink()
    assert suite.reuse_problems(beat, "full", "htdemucs", ("plan", "score")) == []


def test_a_reused_step_that_reads_a_rerun_one_is_stale():
    """analyze run again, melodic and match reused: both read analysis.json
    (the chords' bass, the drum templates), so their outputs are stale; the
    run warns and the report names them."""
    assert suite.stale_steps(("analyze", "fit-808", "plan", "score"), "m1") == ["melodic", "match"]
    assert suite.stale_steps(("plan", "score"), "m1") == []
    assert suite.stale_steps(("analyze", "fit-808", "plan", "score"), None) == []
    agg = {"steps": [dict.fromkeys(suite.STEPS, "run") | {"melodic": "reused_stale", "match": "reused_stale"}],
           "reuse": ["m1"]}
    assert suite._reused(agg) == "; melodic, match reused from m1 (stale: melodic, match read outputs this run rewrote)"


def test_the_level_headlines_score_the_balance_within_each_stem_group():
    """levels.balance_abs_db is the median |balance_db| over every measured
    sound, levels.balance_in_group_abs_db the median |balance_in_group_db|
    over the sounds that have one: an 808 alone in its group has none and
    adds nothing, two 808s each count. A beat whose groups hold one sound
    each has no in-group headline; one without a render has no levels."""
    def sound(role, level, balance, in_group=None):
        return {"role": role, "n": 4, "level_db": level, "spread_p90_db": 0.1, "vs_kit_db": level + 5.0,
                "balance_db": balance, **({"balance_in_group_db": in_group} if in_group is not None else {})}

    def levels(sounds):
        return suite.headline({"summary": {"strict_f1_20": 1.0, "v1_f1": 1.0},
                               "levels": {"kit": {}, "sounds": sounds}})

    h = levels({"kick": sound("kick", -1.0, -0.5, -1.0), "snare": sound("snare", 0.0, 0.5, 0.0),
                "hat": sound("hat", 2.0, 2.5, 2.0), "sub": sound("808", -6.0, -5.5), "tom": None})
    assert h["levels.balance_abs_db"] == 1.5 and h["levels.balance_in_group_abs_db"] == 1.0
    assert h["levels.hat.balance_in_group_db"] == 2.0 and "levels.808.balance_in_group_db" not in h
    assert h["levels.808.balance_db"] == -5.5 and h["levels.vs_kit_abs_db"] == 4.5
    two = levels({"kick": sound("kick", -1.0, -0.25, -0.5), "snare": sound("snare", 0.0, 0.75, 0.5),
                  "sub": sound("808", -6.0, -5.25, -1.0), "sub2": sound("808", -4.0, -3.25, 1.0)})
    assert two["levels.balance_in_group_abs_db"] == 0.75 and two["levels.808.balance_in_group_db"] == 0.0
    one_each = levels({"kick": sound("kick", -1.0, 2.5), "sub": sound("808", -6.0, -2.5)})
    assert one_each["levels.balance_abs_db"] == 2.5 and "levels.balance_in_group_abs_db" not in one_each
    assert not any(k.startswith("levels.") for k in suite.headline({"summary": {"strict_f1_20": 1.0, "v1_f1": 1.0}}))
    assert ("plan", "levels.balance_in_group_abs_db") in {t[:2] for t in suite.TABLES}


def test_copied_outputs_point_into_their_new_folder(tmp_path):
    """The one-shot fit-808 writes is named by path in synth808.json and
    plan.json: copied, both name the copy; a folder whose name starts like
    the source's is left alone, and analyze's templates go without 808.npy."""
    src, dst = tmp_path / "runs" / "base", tmp_path / "runs" / "new"
    (src / "templates").mkdir(parents=True)
    dst.mkdir()
    for name in ("sound_1.npy", "808.npy"):
        (src / "templates" / name).write_bytes(b"x")
    (src / suite.ONE_SHOT).write_bytes(b"x")
    other = str(tmp_path / "runs" / "base-2" / suite.ONE_SHOT)
    (src / "synth808.json").write_text(json.dumps({"file": str(src / suite.ONE_SHOT), "other": other}))
    (src / "plan.json").write_text(json.dumps({"tracks": {"808": {"sample_path": str(src / suite.ONE_SHOT)}}}))
    for rel in ("templates", "synth808.json", "plan.json"):
        suite._copy(src, dst, rel)
    synth = json.loads((dst / "synth808.json").read_text())
    assert synth == {"file": str(dst / suite.ONE_SHOT), "other": other}
    assert json.loads((dst / "plan.json").read_text())["tracks"]["808"]["sample_path"] == synth["file"]
    assert sorted(p.name for p in (dst / "templates").iterdir()) == ["sound_1.npy"]


@needs_ffmpeg
def test_a_failed_beat_is_recorded_and_resume_runs_it_again(library, tmp_path, monkeypatch):
    """A beat that fails is recorded with its error in its scores.json and
    listed as failed; --resume runs it again, as it was never scored, and
    skips only a beat whose scores.json holds scores."""
    root = tmp_path / "suite"
    main(["suite", "build", str(library / "inventory.json"), "--out", str(root), "--scenarios", "v1",
          "--seeds", "1,2", "--bars", "4"])
    monkeypatch.setattr(suite, "separate_many", stub_separator([]))

    def broken(stems, work, **kw):
        raise RuntimeError("no grid")
    monkeypatch.setattr(suite.pipeline, "analyze", broken)
    s = suite.run(root, library / "library.npz", tag="x", jobs=1)
    assert s["beats"] == 0 and s["failed"] == ["v1-1", "v1-2"]
    assert "no grid" in json.loads((root / "v1-1" / "runs" / "x" / "scores.json").read_text())["failed"]
    s = suite.run(root, library / "library.npz", tag="x", jobs=1, resume=True)
    assert s["last_run"]["beats"] == 2 and s["failed"] == ["v1-1", "v1-2"]  # both ran again, and failed again
    (root / "v1-1" / "runs" / "x" / "scores.json").write_text(json.dumps({"beat": "v1-1", "analysis": {}}))
    assert [suite.scored(root / b, "x") for b in ("v1-1", "v1-2", "v1-3")] == [True, False, False]


# A user's home, put together here so that the repo holds no user path: the export must still catch one.
USERS = "/".join(("", "Users", ""))
HOME = USERS + "someone"


@pytest.mark.slow
def test_the_export_keeps_means_per_scenario_only(tmp_path):
    ns = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "export_results.py"), run_name="export")
    ns["suite_scores"].__globals__["ROOT"] = tmp_path
    agg = {"schema": "refdissect.suite/1", "tag": "t", "model": "htdemucs", "options": [{}], "render": [True],
           "refdissect": [{"version": "0.1.0"}], "beats": 2, "last_run": {"beats": 2},
           "separation": {"model": "htdemucs", "seed": 0, "shifts": 1, "devices": ["mps"], "versions": {},
                          "audio": HOME + "/beat/mix_mp3.wav"},
           "failed": ["v1-3"], "overall": {"scenarios": 1, "analysis": {"strict_f1_20": 0.5}},
           "scenarios": {"v1": {"beats": 2, "seeds": [1, 2], "analysis": {"strict_f1_20": 0.5}, "plan": {},
                                "seconds": {}, "records": [{"beat": "v1-1", "path": HOME + "/x.wav"}]}}}
    (tmp_path / "scores-t.json").write_text(json.dumps(agg))
    out = ns["suite_scores"](tmp_path, "t")
    text = (tmp_path / "results" / "calibration" / "suite-t.json").read_text()
    assert out["failed"] == 1 and USERS not in text and ".wav" not in text and "v1-3" not in text
    assert json.loads(text)["scenarios"]["v1"]["analysis"] == {"strict_f1_20": 0.5}
    # an option a later step adds may hold a path or a file name: only numbers, booleans, null and short
    # identifiers go out
    for bad in (HOME + "/model.npz", "/Volumes/Samples/Some Kit/", "~/Some Folder/work",
                "/private/tmp/x", "C:\\Users\\me", "some kit snare 1", "kick.m4a", "set.als", "rack.adg", "take.ogg"):
        agg["options"] = [{"analyze": {"templates": bad}}]
        (tmp_path / "scores-t.json").write_text(json.dumps(agg))
        with pytest.raises(ValueError, match="short identifier|local file"):
            ns["suite_scores"](tmp_path, "t")
    agg["options"] = [{"analyze": {"bpm_range": [100.0, 180.0], "model": "htdemucs_ft"}, "match": {"detune": None}}]
    agg["steps"] = [dict.fromkeys(suite.STEPS, "run") | {"fit-808": "reused", "melodic": "no_tonal_stem"}]
    agg["reuse"] = ["base-htdemucs"]
    (tmp_path / "scores-t.json").write_text(json.dumps(agg))
    out = ns["suite_scores"](tmp_path, "t")
    assert (out["options"], out["steps"], out["reuse"]) == (agg["options"], agg["steps"], agg["reuse"])
    for bad in ("/Volumes/Samples/kick", "~/Some Folder/x", "/Applications/Some App.app/x", "a.m4a"):
        assert ns["LOCAL"].search(json.dumps({"x": bad})), bad


def test_the_export_says_what_a_run_read_back(tmp_path):
    """A run with --cache records that it kept results and how many beats
    read each back, and its means leave those steps' seconds out. The
    export keeps both records (it dropped them: a published file's seconds
    lacked fit-808 with no word why), and they are numbers and short
    identifiers like the rest of the run's description."""
    ns = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "export_results.py"), run_name="export")
    ns["suite_scores"].__globals__["ROOT"] = tmp_path
    agg = {"schema": "refdissect.suite/1", "tag": "t", "model": "htdemucs", "options": [{}], "render": [True],
           "refdissect": [{"version": "0.1.0"}], "cache": [True], "cached": {"808_reader": 2, "fit_808": 1},
           "beats": 2, "last_run": {"beats": 2}, "separation": {"model": "htdemucs"}, "failed": [],
           "overall": {"scenarios": 1}, "scenarios": {"v1": {"beats": 2, "seeds": [1, 2], "analysis": {}, "plan": {},
                                                             "seconds": {"analyze": 8.1}}}}
    (tmp_path / "scores-t.json").write_text(json.dumps(agg))
    ns["suite_scores"](tmp_path, "t")
    out = json.loads((tmp_path / "results" / "calibration" / "suite-t.json").read_text())
    assert out["cache"] == [True] and out["cached"] == {"808_reader": 2, "fit_808": 1}
    agg["cached"] = {"cache/808-0a1b.json": 1}  # a file name with its folder is no short identifier
    (tmp_path / "scores-t.json").write_text(json.dumps(agg))
    with pytest.raises(ValueError, match="short identifier"):
        ns["suite_scores"](tmp_path, "t")


def test_public_names_are_keyed(tmp_path):
    """A personal library's file goes out as its role and an HMAC of its
    path under the export key: the same name on every export with one key,
    another under another key, never the plain SHA-1 a list of the
    library's files gives back. The closest 808, kept by its bare file
    name, is named by its path in the 808 index; Core Library files keep
    their names."""
    ns = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "export_results.py"), run_name="export")
    key = ns["export_key"](tmp_path)
    assert len(key) == 32 and (tmp_path / "work" / "export-key").is_file() and ns["export_key"](tmp_path) == key
    path = HOME + "/Ableton/User Library/Some Kit/snare 1.wav"
    name = ns["public_name"](path, "snare", key)
    assert re.fullmatch(r"user library snare #[0-9a-f]{8}", name)
    assert name == ns["public_name"](path, "snare", key) != ns["public_name"](path, "snare", b"another key")
    assert hashlib.sha1(path.encode()).hexdigest()[:6] not in name
    with pytest.raises(ValueError, match="export key"):
        ns["public_name"](path, "snare", b"")
    core = "/Applications/Ableton Live 12 Suite.app/Contents/App-Resources/Core Library/Samples/kick.wav"
    assert ns["public_name"](core, "kick", key) == "Core Library: kick.wav"
    index = tmp_path / "library_808.npz"
    np.savez(index, paths=np.array([HOME + "/Samples/808s/808 low.wav", HOME + "/Samples/808 b.wav"]))
    assert ns["library_path"](index, "808 low.wav") == HOME + "/Samples/808s/808 low.wav"
    assert ns["library_path"](index, "808 c.wav") == "808 c.wav"  # not in the index: the name itself
    assert ns["library_path"](tmp_path / "none.npz", "808 low.wav") == "808 low.wav"


def test_the_song_export_says_how_the_plan_plays(tmp_path):
    """A song's summary carries each pad's Volume and Detune beside the
    drum fader, the 808 track's Transpose, Detune and heard_cents, and how
    the one-shot the plan plays compares with the reference and follows
    the template's periods: scalars only, never its pitch curve. With pad
    levels the fader alone is not the drums' level: PIRAMIT's went -20.2
    -> -12.5 dB while its pads went to -12.1 to 0 dB. A plan written
    before pad levels plays every pad at 0 dB."""
    ns = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "export_results.py"), run_name="export")
    ns["song"].__globals__["ROOT"] = tmp_path
    w = tmp_path / "SONG" / "refdissect"
    w.mkdir(parents=True)
    kit = "/Volumes/Samples/Some Kit/hat 1.wav"
    core = "/Applications/Ableton Live 12 Suite.app/Contents/App-Resources/Core Library/Samples/kick.wav"
    analysis = {"templates": {"sound_1": {"band": "hat", "template_hits": 4, "detected_hits": 5, "clean": 0.9,
                                         "slots": {"0": 4}, "peak_ncc_histogram_0.3_to_1.0": [0, 0, 0, 0, 0, 1, 4],
                                         "describe": {}}},
                "grid": {"bpm": 140.0, "tempo_map": [[0.0, 0.0]]}, "tuning": {"consensus": 0.0},
                "source": {"duration_s": 8.0}, "sections": [], "notes_808": [{"pitch": 24, "slide": 0.0}]}
    matches = {"sound_1": {"role": "hat", "matched_in_band": "hat", "verdict": "same family", "same_as": None,
                           "margin": 0.02, "top": [{"path": kit, "role": "hat", "ncc": 0.95, "semitones": 0.0}],
                           "null_test_db": {"own": -15.0}}}
    synth = {"params": {"f_end_hz": 32.7}, "glide_semitones": 20.0, "pitch_hz": 32.7,
             "fit": {"loss": 0.1, "seconds": 40.0}, "compare": {"synth": {"ncc": 0.94}, "tracked": {"ncc": 0.88}},
             "pitch_track": {"periods": 49, "followed": 9, "until_s": 0.27, "settled": True,
                             "curve": [[0.0, 611.0], [0.01, 498.0]]}}
    plan = {"tempo": 140.0, "levels": {"headroom_db": 4.0, "drums_track_db": -12.5}, "locators": [["A (1)", 0.0]],
            "tracks": {"drums": {"notes": [{"pitch": 42}], "pads": {
                "42": {"role": "hat", "path": kit, "transpose": -2, "detune_cents": -1, "volume_db": -6.8,
                       "ncc": 0.95, "verdict": "same family"},
                "36": {"role": "kick", "path": core, "transpose": -3, "ncc": 0.85, "verdict": "no close match"}}},
                "808": {"notes": [{"pitch": 24}], "sample_path": "/Volumes/Work/SONG/808 (synth).wav",
                        "transpose": 36, "detune_cents": 1, "tuning_cents": 11.8, "heard_cents": 0.8}}}
    for name, data in (("analysis", analysis), ("matches", matches), ("synth808", synth), ("plan", plan)):
        (w / f"{name}.json").write_text(json.dumps(data))
    out = ns["song"](tmp_path, "SONG")
    text = (tmp_path / "results" / "song" / "summary.json").read_text()
    pads = out["plan"]["pads"]
    assert (pads["42"]["volume_db"], pads["42"]["detune_cents"]) == (-6.8, -1)
    assert (pads["36"]["volume_db"], pads["36"]["detune_cents"]) == (0.0, 0)  # written before pad levels
    assert out["plan"]["808"] == {"transpose": 36, "detune_cents": 1, "tuning_cents": 11.8, "heard_cents": 0.8}
    one_shot = out["808"]["synth"]["one_shot"]
    assert one_shot["vs_reference"] == {"ncc": 0.88} and out["808"]["synth"]["vs_reference"] == {"ncc": 0.94}
    assert one_shot["pitch_track"] == {"periods": 49, "followed": 9, "until_s": 0.27, "settled": True}
    assert "/Volumes/" not in text and "hat 1" not in text and "808 (synth)" not in text and "611" not in text


def _fake_suite(root: Path, names) -> None:
    for name in names:
        scenario, seed = name.rsplit("-", 1)
        (root / name).mkdir(parents=True)
        (root / name / "events.json").write_text(json.dumps({"scenario": scenario, "seed": int(seed)}))


def test_the_dev_subset_is_a_beat_of_each_family(tmp_path, monkeypatch):
    names = [f"{s}-{k}" for s in suite.ORDER for k in (1, 2)]
    _fake_suite(tmp_path, names)
    dev = suite.beat_dirs(tmp_path, subset="dev")
    assert [d.name for d in dev] == [n for n in names if n in suite.SUBSETS["dev"]]
    assert len(dev) == 11 and len({d.name.rsplit("-", 1)[0] for d in dev}) == 11
    assert [d.name for d in suite.beat_dirs(tmp_path, ["glides", "v1"], subset="dev")] == ["v1-1", "glides-1"]
    with pytest.raises(ValueError, match="Unknown subset"):
        suite.beat_dirs(tmp_path, subset="nope")
    got = {}

    def run(*args, **kwargs):
        got.update(kwargs)
        return {"overall": {"analysis": {}, "plan": {}}, "beats": 0, "failed": []}
    monkeypatch.setattr(suite, "run", run)
    assert main(["suite", "run", str(tmp_path), "--library", "x.npz", "--tag", "t", "--subset", "dev"]) == 0
    assert got["subset"] == "dev"


def test_clean_empties_the_runs_of_other_tags_but_keeps_their_records(tmp_path, capsys):
    _fake_suite(tmp_path, ["v1-1", "v1-2"])
    for beat in ("v1-1", "v1-2"):
        for tag in ("keep", "old"):
            work = tmp_path / beat / "runs" / tag
            (work / "templates").mkdir(parents=True)
            (work / "templates" / "sound_1.npy").write_bytes(b"0" * 1000)
            (work / "plan.json").write_text("{}")
            (work / "scores.json").write_text('{"beat": "x"}')
    going = tmp_path / "v1-2" / "runs" / "going"  # a run that has not written its record yet
    going.mkdir()
    (going / "plan.json").write_text("{}")
    (tmp_path / "scores-old.json").write_text("{}")
    (tmp_path / "v1-1" / "stems-htdemucs").mkdir()

    def files():
        return sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    before = files()
    assert main(["suite", "clean", str(tmp_path), "--keep", "keep"]) == 0  # a dry run
    assert files() == before and "would go" in capsys.readouterr().out
    with pytest.raises(ValueError, match="--keep"):
        suite.clean(tmp_path, [])
    with pytest.raises(ValueError, match="No tag kep"):  # a misspelt tag kept: refused, nothing goes
        suite.clean(tmp_path, ["kep"], delete=True)
    assert files() == before
    (tmp_path / "scores-gone.json").write_text("{}")  # a tag whose run folders were removed whole
    assert suite.clean(tmp_path, ["keep", "gone"])["old"]["beats"] == 2
    (tmp_path / "scores-gone.json").unlink()
    tags = suite.clean(tmp_path, ["keep"], delete=True)
    assert tags["old"] == {"beats": 2, "bytes": 2 * 1002, "no_record": []}
    assert tags["going"] == {"beats": 0, "bytes": 0, "no_record": ["v1-2"]}
    assert files() == sorted(f for f in before if "/runs/old/" not in f or f.endswith("scores.json"))
    assert suite.clean(tmp_path, ["keep"], delete=True)["old"]["bytes"] == 0


def test_a_run_writes_the_library_stores_before_its_jobs_start(tmp_path, monkeypatch):
    """The stores the jobs map are written once, in the run's own process,
    before any job: jobs that found one missing at once each wrote it (about
    620 MB each). Only the libraries the steps load."""
    from refdissect import library
    _fake_suite(tmp_path, ["v1-1", "v1-2"])
    for name in ("lib", "lib_808"):
        np.savez(tmp_path / f"{name}.npz", audio=np.ones((3, 8), np.float16), spectra=np.ones((3, 4), np.float32))
    np.savez(tmp_path / "lib_speckle.npz", **{band: np.ones((2, 5), np.float16) for band in library.SPECKLE})
    monkeypatch.setattr(suite, "separate_beats", lambda *a: 0)
    seen = []

    def job(args):
        seen.append(sorted(p.name for p in tmp_path.glob("*_mapped")))
        return {"beat": Path(args[0]).name, "failed": "stub"}
    monkeypatch.setattr(suite, "_run_job", job)
    suite.run(tmp_path, tmp_path / "lib.npz", tmp_path / "lib_808.npz", "t", jobs=1, log=lambda m: None)
    assert seen == [["lib_808_mapped", "lib_mapped", "lib_speckle_mapped"]] * 2
    for p in tmp_path.glob("*_mapped"):
        shutil.rmtree(p)
    seen.clear()
    suite.run(tmp_path, tmp_path / "lib.npz", tmp_path / "lib_808.npz", "t", jobs=1, steps=["analyze", "match"],
              log=lambda m: None)
    assert seen == [["lib_mapped", "lib_speckle_mapped"]] * 2
