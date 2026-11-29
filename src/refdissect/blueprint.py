"""A plan as a blueprint (version 1): one JSON document that ableton-live-mcp's
build_from_blueprint builds in an empty Live set, and live-build, which
writes one and has build_from_blueprint build it (build).

The blueprint holds what live-build has Live build, decided here without
Live: the tempo, the meter, the locators, the build_tracks spec
(live.build_spec) and the files to copy into the User Library under names of
their content (sample_808, pad_sample, scaled by a pad's file_db). Its
format is ableton-live-mcp's docs/blueprint-v1.md and its JSON Schema,
schemas/blueprint-v1.schema.json (a copy, with the commit it came from, in
tests/fixtures). The tracks are build_spec's, but for how a sampler names
its sample: "file", a key of files, in place of "sample" (the copy's name),
so the build copies and checks the file itself; and for what loading a file
by path leaves to Live's defaults (playback_mode, PAD_OFF).

    refdissect blueprint work/song                       (work/song/blueprint.json)
    refdissect live-build work/song [--bars A-B]         (the blueprint, built in Live)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

from . import __version__
from .live import NAMES_808, TRACK_NAMES, build_spec, meter_of, one_shot_digest, plan_lang, refused, stem_name
from .render import pad_settings, settings_808

FORMAT = "ableton-mcp-blueprint"
VERSION = 1
CHOKE_GROUPS = range(1, 17)  # a Drum Rack chain's choke group in Live: 1 to 16 (0 none)
VOICES = range(1, 33)  # a Simpler's voices
# build_from_blueprint loads a file by path (Live 12.4+): a Simpler made with insert_device, then replace_sample,
# where the build before it (live-build --direct, gone on 2026-11-16) dropped each file on its pad or track
# through Live's browser. What the browser left to Live's defaults the blueprint says itself: the playback mode
# render.py plays (a pad One-Shot, as Live loads a sample dropped on a Drum Rack pad; the 808 Classic:
# render.PAD, TRACK_808, a plan's own playback_mode first), and each pad's filter off (PAD_OFF), as the 808's is
# already (live.simpler_808): render.py plays every Simpler unfiltered. A pad made by path also starts with a
# 0.1 ms Fade In where the browser's starts at 0: in Live 12.4.16 (2026-11-14, a suite plan's bars 1-8, the two
# paths recorded) it was the only difference, 4 samples at 48 kHz at each kick's and hat's onset (the drum
# track's residual -68.4 dB; the 808's and the stems' recordings were equal sample for sample). render.py plays
# no fade in, so PAD_OFF sets it to 0
PAD_OFF = {"F On": "Off", "Fade In": 0.0}
# A locator goes on the last eighth of a beat at or before its section's first bar line, where the notes are (the
# plan's beats, the song's seconds). Live puts a new cue on the nearest line of the Arrangement's grid, and a cue's
# time cannot be set through the LOM: at the default zoom beat 0.0685 was refused (2026-10-11) and a 3/4 song's
# beat 9 went to 12 (2026-10-29); zoomed in, as build_from_blueprint does (30 zoom_view steps since
# ableton-live-mcp v2.4.1), beat 90.125 landed exactly (Live 12.4.16, 2026-11-16): an eighth of a beat is the
# finest grid measured. Rounded to the nearest whole beat, as the blueprint did until 2026-11-29, a locator came up
# to half a beat before its bar line: İÇERİYE's first bar line lies 0.2719 s in (0.453 beats at 100 BPM), and every
# locator sat 272 ms before its section's first notes. On the eighth below it sits 0.078 beats (47 ms) before
# them: a short pre-roll, at most an eighth of a beat, and never after the downbeat's notes (raised to the eighth
# above, 28 ms after them, playback from it would start past them). The plan keeps 3 decimals, so a beat within
# LOCATOR_SLACK under an eighth is on it: 3.9995 is 4.0, not 4.0 less 75 ms
LOCATOR_STEP = 0.125
LOCATOR_SLACK = 1e-3


def locator_beat(beat: float, step: float = LOCATOR_STEP, slack: float = LOCATOR_SLACK) -> float:
    """Where a section's locator goes: its first bar line (beat) lowered to
    the multiple of step (LOCATOR_STEP) at or before it, never raised by
    more than slack (a beat within slack beats under a multiple is on
    it)."""
    return float(math.floor((float(beat) + slack) / step) * step) + 0.0


def _installed_commit() -> str | None:
    """The commit an install names in its direct_url.json: a git install's
    commit_id, or an archive's (a URL ending .../<commit>.zip, as the jobs of
    ableton-live-mcp install it); None for any other install."""
    try:
        from importlib.metadata import distribution
        text = distribution("reference-dissector").read_text("direct_url.json")
        found = json.loads(text) if text else {}
    except Exception:
        return None
    commit = (found.get("vcs_info") or {}).get("commit_id")
    if not commit:
        name = str(found.get("url", "")).rstrip("/").rsplit("/", 1)[-1]
        stem = name[:-4] if name.endswith(".zip") else ""
        commit = stem if len(stem) >= 7 and all(c in "0123456789abcdef" for c in stem.lower()) else None
    return commit[:7] if commit else None


def made_by() -> str:
    """"refdissect <version> <commit>": the commit of the checkout the code
    runs from, where it is one (with "+" when its files differ from it),
    else the commit the install names (_installed_commit). git runs only in
    a checkout: on a Mac without the Command Line Tools /usr/bin/git may
    open the "install developer tools" dialog, in a detached job too."""
    root = Path(__file__).resolve().parent
    if not (Path(__file__).resolve().parents[2] / ".git").exists():
        commit = _installed_commit()
        return f"refdissect {__version__}{f' {commit}' if commit else ''}"
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                                text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "."], capture_output=True,
                               text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return f"refdissect {__version__}"
    return f"refdissect {__version__} {commit}{'+' if dirty else ''}"


def song_name(plan: dict, work: str | Path) -> str:
    """The song's name as the plan names the 808's one-shot (plan_808: the
    folder that holds the stems' folder), else the work folder's."""
    stem = next(iter((plan.get("stems") or {}).values()), None)
    folder = Path(stem["path"]).expanduser().absolute().parent.parent if stem else Path(work).expanduser().absolute()
    return folder.name


def check_files(plan: dict) -> None:
    """live-build's checks that need no Live: the 808's one-shot is the one
    the plan named (its digest in the name: fit-808 ran again after plan,
    and the plan's Transpose and Detune were made for the old one), and
    every pad's file can be read. RuntimeError otherwise."""
    t808 = plan["tracks"]["808"]
    if "sample_path" in t808 and one_shot_digest(t808["sample_path"]) not in t808["sample"]:
        raise RuntimeError(f"{t808['sample_path']} changed after the plan named it {t808['sample']!r}: "
                           "run refdissect plan again")
    pads = plan["tracks"]["drums"]["pads"]
    unread = [f"pad {note}: {pad['path']}" for note, pad in pads.items() if not Path(pad["path"]).is_file()]
    if unread:
        raise RuntimeError(f"Cannot read the files of {'; '.join(unread)}")


def _absolute(path: str | Path) -> str:
    return str(Path(path).expanduser().absolute())


def make_blueprint(plan: dict, name: str, made: str | None = None, log=print, lang: str | None = None) -> dict:
    """The plan as a blueprint: build_spec's tracks with each sampler's
    sample named by a key of files ("808", "pad-<note>"), whose entries copy
    the files under names of their content (sample_808, pad_sample; gain_db:
    a pad's file_db, where it is under 0), and each such sampler's
    playback_mode, with "F On" off and "Fade In" 0 on every pad (PAD_OFF). Every file gets
    its SHA-1's start, so the build refuses a file that changed after this.
    Locators on the last eighth of a beat at or before their section's
    first bar line (locator_beat: Live puts a cue on its Arrangement's
    grid, an eighth of a beat at the finest measured), the first of two in
    one place kept (Live keeps one cue there; the other logged), and one
    at the end or past it left out and logged (a blueprint's locators fall
    before its end). A plan without pads has no
    Drums track (an empty drum_rack is not a rack to build_tracks, and the
    schema refuses one). Checks are left out (all on). ValueError for what
    the blueprint cannot hold (a choke group past 16, voices outside 1-32).
    The tracks are named in lang (live.TRACK_NAMES; the plan's own, else
    English)."""
    check_files(plan)
    spec = build_spec(plan, lang=lang)
    t808, pads = plan["tracks"]["808"], plan["tracks"]["drums"]["pads"]
    files: dict = {}
    problems = []
    if not pads:
        spec = [t for t in spec if not (isinstance(t.get("instrument"), dict) and "drum_rack" in t["instrument"])]
    for track in spec:
        instrument = track.get("instrument")
        if track["name"] in NAMES_808:
            if "sample_path" in t808:
                files["808"] = {"source": _absolute(t808["sample_path"]), "name": t808["sample"],
                                "sha1": one_shot_digest(t808["sample_path"])}
                instrument.pop("sample")
                track["instrument"] = {"file": "808", **instrument,
                                       "playback_mode": settings_808(t808)["playback_mode"]}
            voices = track.pop("voices", None)
            if voices is not None:  # build_spec's None: the device's own
                if int(voices) not in VOICES:
                    problems.append(f"{track['name']}: {voices} voices (a Simpler has 1-32)")
                track["voices"] = int(voices)
        elif isinstance(instrument, dict) and "drum_rack" in instrument:
            for note, sampler in instrument["drum_rack"].items():
                pad = pads[note]
                gain = float(pad_settings(pad)["file_db"])
                key = f"pad-{note}"
                files[key] = {"source": _absolute(pad["path"]), "name": sampler.pop("sample"),
                              **({"gain_db": gain} if gain < 0 else {}), "sha1": one_shot_digest(pad["path"])}
                sampler["settings"] = {**sampler["settings"], **PAD_OFF}
                instrument["drum_rack"][note] = {"file": key, **sampler,
                                                 "playback_mode": pad_settings(pad)["playback_mode"]}
                if "choke_group" in sampler and sampler["choke_group"] not in CHOKE_GROUPS:
                    problems.append(f"pad {note}: choke group {sampler['choke_group']} (Live's are 1-16)")
        for clip in track.get("audio_clips") or []:
            clip["file"] = _absolute(clip["file"])
    length = float(plan["length_beats"])
    locators: list[dict] = []
    for n, b in plan["locators"]:
        loc = {"name": str(n), "beat": locator_beat(b)}
        first = next((x for x in locators if x["beat"] == loc["beat"]), None)
        if loc["beat"] >= length:
            log(f"locator {loc['name']!r} (beat {float(b):g}) left out: beat {loc['beat']:g} is at or past the "
                f"plan's end ({length:g})")
        elif first is None:
            locators.append(loc)
        else:
            log(f"locator {loc['name']!r} (beat {float(b):g}) left out: {first['name']!r} is at beat "
                f"{loc['beat']:g} already (Live keeps one cue in one place)")
    if problems:
        raise ValueError("The plan does not make a blueprint: " + "; ".join(problems))
    out = {"format": FORMAT, "version": VERSION, "name": name, "made_by": made or made_by(),
           "tempo": float(plan["tempo"]), "time_signature": meter_of(plan), "length_beats": length,
           "locators": locators, "files": files, "tracks": spec}
    # a held layer's sound (live.make_plan's hint and sound) has no place in a track (the schema refuses other
    # fields): it goes in meta, which the build ignores, by the track's name, for whoever picks its instrument
    # Its bars are the song's (from the grid's first bar line, as analysis.json counts them): with --align-bar1
    # the song's bar 1 lies on Live's bar lands_on_bar, and an excerpt starts elsewhere again; said, not moved
    lang = plan_lang(plan, lang)
    moved = plan.get("align_bar1") or {}
    counted = ("the song's bars, from its first bar line" + (f"; its bar 1 is Live's bar {moved['lands_on_bar']}"
                                                             if moved.get("moved_beats") else ""))
    hints = {TRACK_NAMES[lang][t["layer"]].format(stem=stem_name(t["stem"], lang)):
             {"hint": t["hint"], "bars": t.get("bars"), "bars_counted": counted, "sound": t.get("sound")}
             for t in plan["tracks"].get("melodic", {}).values() if t.get("hint") and t.get("layer")}
    if hints:
        out["meta"] = {"hints": hints}
    return out


def write(work: str | Path, out: str | Path | None = None, log=print, lang: str | None = None) -> Path:
    """WORK/plan.json (or a plan.json given as WORK) as a blueprint, written
    to out (default: blueprint.json beside the plan). meta records the
    plan's SHA-1, which the build ignores. lang: the tracks' names
    (make_blueprint)."""
    path = Path(work)
    plan_file = path / "plan.json" if path.is_dir() else path
    data = plan_file.read_bytes()
    plan = json.loads(data)
    folder = plan_file.parent
    blueprint = make_blueprint(plan, song_name(plan, folder), log=log, lang=lang)
    blueprint["meta"] = {"plan": plan_file.name, "plan_sha1": hashlib.sha1(data).hexdigest()[:12],
                         **blueprint.get("meta", {})}
    target = Path(out) if out else folder / "blueprint.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(blueprint, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pads = sum(1 for k in blueprint["files"] if k.startswith("pad-"))
    scaled = sum(1 for f in blueprint["files"].values() if "gain_db" in f)
    log(f"blueprint: {len(blueprint['tracks'])} tracks, {pads} pads ({scaled} scaled), "
        f"{'an 808 one-shot, ' if '808' in blueprint['files'] else ''}{len(blueprint['locators'])} locators, "
        f"{blueprint['time_signature']} at {blueprint['tempo']:g} BPM: {target}")
    return target


# ── live-build: the blueprint, built by build_from_blueprint (needs the [live] extra) ──

def _key(name: str) -> str:
    """build_from_blueprint's name of a sampler ("808 (synth)", "Drums
    (library) pad 36"; "808", "Davul pad 36" in Turkish) as live-build's
    report names it ("808", "36")."""
    return "808" if name in NAMES_808 else name.rsplit(" pad ", 1)[-1]


def as_live_build(found: dict, blueprint: dict, log=print) -> dict:
    """build_from_blueprint's report in the keys live-build reports (those
    of the build before build_from_blueprint, kept), each difference
    logged: tracks (its rows) and problems per track, locators (how many
    Live placed) and locators_moved, choke_groups per pad (plan, live,
    same), volumes_held and volumes_not_held (a pad that held its Volume
    only once sent again as text: text and held_by_text), samples_checked
    and wrong_samples ("plan": the copy in the User Library the Simpler is
    to hold), 808_voices, time_signature and tempo (Live's against the
    plan's), files (the copies), excerpt and ok, false where anything
    differs. The whole report is under build_from_blueprint."""
    checks = found.get("checks") or {}
    report: dict = {"tracks": found.get("tracks", [])}
    problems = {t["track"]: t["problems"] for t in report["tracks"] if t.get("problems")}
    if problems:
        report["problems"] = problems
    if "locators" in found:
        report["locators"] = found["locators"]
    for o in found.get("locators_moved") or []:
        where = "made none" if o.get("live") is None else f"put it at beat {o['live']:g}"
        log(f"Live {where} for locator {o['name']!r} at beat {o['asked']}"
            + ("" if o.get("live") is None else ": deleted" if o.get("deleted") else ": left there"))
    if found.get("locators_moved"):
        report["locators_moved"] = found["locators_moved"]
    pads = {str(note): pad for t in blueprint["tracks"] if isinstance(t.get("instrument"), dict)
            for note, pad in (t["instrument"].get("drum_rack") or {}).items()}
    groups = {note: int(p["choke_group"]) for note, p in pads.items() if p.get("choke_group")}
    if groups and "choke_groups" in checks:
        wrong = {_key(k): v for k, v in (checks["choke_groups"].get("wrong") or {}).items()}
        report["choke_groups"] = {
            note: ({"plan": wrong[note].get("want", g), "live": wrong[note].get("live"), "same": False,
                    **({"error": wrong[note]["error"]} if "error" in wrong[note] else {})}
                   if note in wrong else {"plan": g, "live": g, "same": True})
            for note, g in groups.items()}
        for note, c in report["choke_groups"].items():
            if not c["same"]:
                log(f"pad {note} is in choke group {c['live']}, not the plan's {c['plan']}"
                    + (f" ({c['error']})" if "error" in c else ""))
    volumes = checks.get("volumes") or {}
    report["volumes_held"] = volumes.get("held", 0)
    unheld = {}
    for name in volumes.get("held_by_text") or []:
        note = _key(name)
        unheld[note] = {"plan": (pads.get(note, {}).get("settings") or {}).get("Volume"), "text": True,
                        "held_by_text": True}
        log(f"pad {note} did not hold Volume {unheld[note]['plan']} dB sent as a number: sent as text, "
            "which it holds")
    for name, row in (volumes.get("not_held") or {}).items():
        note = _key(name)
        unheld[note] = {"plan": row.get("want"), **{k: row[k] for k in ("value", "display", "error", "then",
                                                                         "text_error") if k in row},
                        "text": "then" in row}
        log(f"pad {note} holds Volume {row.get('value')} ({row.get('display')}), not the plan's {row.get('want')} dB"
            + (": sent as text" if "then" in row else ""))
    if unheld:
        report["volumes_not_held"] = unheld
    samples = checks.get("samples") or {}
    report["samples_checked"] = samples.get("checked", 0)
    wrong = {_key(k): {"plan": v.get("want"), "live": v.get("live"), "same": False,
                       **({"error": v["error"]} if "error" in v else {})}
             for k, v in (samples.get("wrong") or {}).items()}
    if wrong:
        report["wrong_samples"] = wrong
        for key, h in wrong.items():
            log(f"{'the 808' if key == '808' else f'pad {key}'} holds {h['live']}, not the plan's {h['plan']}"
                + (f" ({h['error']})" if "error" in h else ""))
    voices = next((v for k, v in (checks.get("voices") or {}).items() if k in NAMES_808), None)
    if voices is not None:
        report["808_voices"] = voices
        if not voices.get("same"):
            log(f"the 808 has {voices.get('live')} voices, not the plan's {voices.get('want')}")
    tempo = checks.get("tempo")
    if tempo is not None:
        report["tempo"] = tempo
        if not tempo.get("same"):
            log(f"Live's tempo is {tempo.get('live')} BPM, not the plan's {tempo.get('want')}")
    signature = checks.get("time_signature")
    if signature is not None:
        report["time_signature"] = signature
        if not signature.get("same"):
            log(f"Live's time signature is {signature.get('live')}, not the plan's {signature.get('want')}")
    for key in ("files", "excerpt", "ok"):
        if key in found:
            report[key] = found[key]
    report["build_from_blueprint"] = found
    return report


def _server():
    """ableton-live-mcp's MCP server, imported with its full profile, where
    build_from_blueprint is (the profile is read once, as MCP_Server.server
    registers its tools; set after that import, it changes nothing)."""
    os.environ["ABLETON_MCP_PROFILE"] = "full"
    try:
        from MCP_Server.server import mcp
    except ImportError as e:
        raise RuntimeError("Building in Live needs ableton-live-mcp: "
                           "pip install 'reference-dissector[live]' (and Live with its Remote Script)") from e
    return mcp


async def build(work: str | Path, bars: tuple[int, int] | None = None, stems_out: str | Path | None = None,
                log=print, lang: str | None = None) -> dict:
    """live-build: WORK's plan as a blueprint (write: WORK/blueprint.json,
    or beside a plan.json given as WORK), built in the open, empty Live set
    by ableton-live-mcp's build_from_blueprint, called in-process over the
    server's own connection to Live (its full profile, set here before the
    server is imported). With bars (a, b), build_from_blueprint builds bars
    a to b from 0 and cuts the stems to them into excerpt-a-b/ beside the
    blueprint, named by their content; with stems_out too, the excerpt is
    made here by ableton-live-mcp's own blueprint.excerpt, its stems cut
    into stems_out, and built as it is. After it: the Arrangement's loop
    off, every track of the blueprint that Live left armed disarmed (the
    report's disarmed), and the 808's track selected (the playhead at 0
    and the Arrangement shown are build_from_blueprint's). The tracks are
    named in lang (the plan's own, else English). Returns its report in
    live-build's keys (as_live_build). A plan the blueprint cannot hold
    ends in write's ValueError; a connection Live refuses, and a build that
    stops, in a RuntimeError that says why (live.refused;
    build_from_blueprint names the tracks it left in the set)."""
    path = write(work, log=log, lang=lang)
    blueprint = json.loads(path.read_text(encoding="utf-8"))
    mcp = _server()

    async def call(tool_name, **args):
        try:  # a tool's error can come back as an exception (the SDK's ToolError) or as is_error
            r = await mcp.call_tool(tool_name, args)
        except Exception as e:
            raise RuntimeError(f"{tool_name}: {e}") from e
        text = "".join(getattr(c, "text", "") for c in r.content)
        if getattr(r, "is_error", False):
            raise RuntimeError(f"{tool_name}: {text}")
        return text

    args: dict = {"blueprint": str(path)}
    folder = None
    if bars:
        a, b = (int(v) for v in bars)
        if stems_out is not None:
            from MCP_Server import blueprint as bp
            folder = Path(stems_out).expanduser().absolute()
            args["blueprint"] = bp.excerpt(blueprint, (a, b), path.parent, folder)
        else:
            folder = path.parent / f"excerpt-{a}-{b}"
            args["bars"] = f"{a}-{b}"
    try:
        found = json.loads(await call("build_from_blueprint", **args))
    except Exception as e:
        text = str(e)
        if "Unknown tool" in text and "build_from_blueprint" in text:
            text += (" (ableton-live-mcp registers build_from_blueprint in its full profile: MCP_Server.server was "
                     "imported before ABLETON_MCP_PROFILE=full, or its version has no such tool)")
        raise RuntimeError(refused(RuntimeError(text))) from e
    excerpt = found.get("excerpt")
    if excerpt is None and isinstance(args["blueprint"], dict):  # made here (stems_out)
        excerpt = (args["blueprint"].get("meta") or {}).get("excerpt")
    if bars and excerpt:
        found.setdefault("excerpt", excerpt)
        log(f"excerpt: bars {excerpt['bars'][0]}-{excerpt['bars'][1]}, {excerpt['seconds'][0]:.2f}-"
            f"{excerpt['seconds'][1]:.2f} s of the plan, stems cut into {folder}")
    await call("set_song_properties", loop=False)
    overview = json.loads(await call("get_session_overview"))
    # Live 12.4.16 arms a MIDI track that a device lands on while it has none, and takes the arm from every
    # other track (exclusive arm): after every build_tracks of ableton-live-mcp 2.4.2 the last MIDI track built,
    # "vocals (notes)" (İÇERİYE, 2026-11-29; the suite's plans on 2026-11-18), was left armed. 2.5.0 puts the
    # arms back itself; here a track this build made that Live left armed is disarmed. Only those: the set may
    # hold empty tracks of the user's (build_from_blueprint accepts them), one perhaps armed and named as a
    # blueprint's track. build_tracks adds its tracks after the set's, so they are the last of its report's rows
    rows = [r["track"] for r in found.get("tracks") or []]
    made = overview["tracks"][len(overview["tracks"]) - len(rows):] if rows else []
    made = [t for t, name in zip(made, rows) if t["name"] == name]
    armed = [t for t in made if t.get("arm") is True]
    disarmed = []
    if armed:
        done = json.loads(await call("run_batch", stop_on_error=False, commands=[
            {"type": "lom_set", "params": {"path": f"live_set tracks {t['index']}", "property": "arm", "value": False}}
            for t in armed]))
        steps = done.get("results", []) if isinstance(done, dict) else []
        disarmed = [t["name"] for t, s in zip(armed, steps) if isinstance(s, dict) and s.get("status") != "error"]
        for t in armed:
            log(f"disarmed {t['name']!r}: Live armed it as its instrument landed" if t["name"] in disarmed
                else f"could not disarm {t['name']!r}, which Live armed as its instrument landed")
    first = next((t["index"] for t in made if t["name"] in NAMES_808), None)
    await call("select_in_live", view="arrangement", track=first or 0)
    report = as_live_build(found, blueprint, log)
    if disarmed:
        report["disarmed"] = disarmed
    log(json.dumps(report, ensure_ascii=False, default=str))
    return report
