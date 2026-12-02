"""refdissect: take a reference track apart and rebuild it in Ableton Live.

    refdissect inventory "<your User Library>" --out work/inventory.json
    refdissect index-library work/inventory.json --out work/library.npz      (and library_speckle.npz)
    refdissect index-library work/inventory.json --808 --out work/library_808.npz
    refdissect index-speckle work/library.npz       (the speckle index of a library indexed before it existed)
    refdissect separate song.mp3 --out work/song/stems
    refdissect analyze work/song/stems --work work/song
    refdissect melodic work/song                 (Basic Pitch in its own uv environment)
    refdissect match work/song --library work/library.npz
    refdissect fit-808 work/song --library-808 work/library_808.npz
    refdissect plan work/song
    refdissect plan work/song --align-bar1    (moved onto Live's bars where the first bar line is over 20 ms off 0 s)
    refdissect live-build work/song          (needs the [live] extra and Live 12.4+ running: build_from_blueprint)
    refdissect live-build work/song --bars 9-16       (bars 9 to 16 only, from 0: a short live check)
    refdissect blueprint work/song           (work/song/blueprint.json, for ableton-live-mcp's build_from_blueprint)
    refdissect calibrate work/inventory.json --library work/library.npz --out work/calibration

  calibration v2, a suite of beats with every answer kept (scenarios.py, suite.py):
    refdissect suite build work/inventory.json --out work/calibration-v2 --v1-truth calib-truth
    refdissect suite run work/calibration-v2 --library work/library.npz --library-808 work/library_808.npz \
        --tag base --render                                         (scores-<tag>.json: means per scenario)
    refdissect suite run work/calibration-v2 --library work/library.npz --library-808 work/library_808.npz \
        --tag new --steps analyze,match,plan,score --reuse base     (melodic and fit-808 copied from base)
    refdissect suite run ... --tag try --subset dev --cache         (11 beats, a family each: for iterations)
    refdissect suite report work/calibration-v2 --tags base,new --out report.md
    refdissect suite clean work/calibration-v2 --keep base,new      (a dry run; --yes empties the other tags' runs)

  comparing and choosing (docs/11):
    refdissect compare ref/stems rebuild/stems --out compare.json   (both separated by the same model)
    refdissect check-rebuild work/song --reference song.mp3     (the plan rendered, mastered like the song and
                                         separated by the same model: descriptors before/after, null tests)
    refdissect listening-round ref.wav a.wav b.wav --question "Chords?" --out round1
    refdissect melody-check work/song --stem other --bars 13-20      (the stem's notes on a plain tone, after the
                                         stem and against it; melody.mid to correct, then --notes corrected.mid)
    refdissect melody-check work/song --stem piano --audio layers/piano.wav --notes piano.mid --bars 13-20
                                         (one layer of the stem, from another separation of the same file)
    refdissect space stems/other.wav --spans 40-56 100-116           (width, and the band-pass between spans)
    refdissect sustained work/song --stem other      (a pad held under the piano: its bars, pitch per 16th, MIDI;
                                         or one held all song that the notes cut short (held.py);
                                         melodic runs it too, and plan builds it on a track of its own)
    refdissect audition work/song --stem other --bars 1-4 --layers line
                                         (the notes read from a stem, for the ear: the stem left, a plain tone right)
    refdissect timbre work/song --stem other --candidates a.wav b.wav
                                         (the stem's sound from the mix where it plays alone; renders ranked)
    refdissect timbre work/song --stem other --part held --render pad.wav strings.wav
                                         (a pad held all song: ranked against what holds still of the stem,
                                         each sample playing the held notes as long as they are)
    refdissect mix-gains stems/ --targets targets.json               (fader moves without re-recording)
    refdissect candidates work/song --out sketches --n 6 --seed 1 --section A
                                         (8-bar beats drawn from the plan's statistics, rendered, in one round)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .separate import DEFAULT_MODEL

USER_LIBRARY = Path.home() / "Music" / "Ableton" / "User Library"


def _inventory(a):
    from .library import inventory, summarize
    rows = inventory(a.folders)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} files -> {a.out}")
    for source, roles in summarize(rows).items():
        print(f"  {source}: " + ", ".join(f"{r} {c[0]}" for r, c in sorted(roles.items(), key=lambda kv: -kv[1][0])))


def _index(a):
    from .library import Library, load_rows
    rows = load_rows(a.inventory)
    if a.is_808:
        lib = Library.build(rows, seconds=1.0, max_duration=6.0, roles={"808"})
    else:
        lib = Library.build(rows, seconds=a.seconds)
    lib.save(a.out)
    print(f"{len(lib)} sounds -> {a.out}")
    if not a.is_808:
        _speckle_index(lib, a.out)


def _speckle_index(lib, library_path) -> None:
    from .library import speckle_path
    info = lib.build_speckle()
    lib.save_speckle(speckle_path(library_path))
    print(f"speckle index of {info['entries']} noisy sounds in {info['build_s']} s -> {speckle_path(library_path)}")


def _index_speckle(a):
    from .library import Library
    _speckle_index(Library.load(a.library), a.library)


def _separate(a):
    from .separate import separate
    print(json.dumps(separate(a.audio, a.out, a.model, a.device, a.seed, a.shifts), indent=1))


def _analyze_options(s) -> None:
    """analyze's options; `suite run` takes them too and passes them on unchanged."""
    s.add_argument("--bpm-range", nargs=2, type=float, default=[100.0, 180.0],
                   help="the octave to count the tempo in (trap: 100-180, the hats' grid); a wide range keeps the "
                        "beat tracker's")
    s.add_argument("--bpm", type=float, default=None, help="force the tempo (quarter notes per minute)")
    s.add_argument("--meter", default=None, help="N/D, e.g. 3/4 or 6/8 (default: the tracker's, 4/4 when unsure)")
    s.add_argument("--no-tracker", action="store_true", help="fit the grid without beat_this, as before")
    s.add_argument("--slides", action="store_true",
                   help="read the 808's slides as legato notes (bass808.glides; off by default: see docs/12)")


def _analyze_kwargs(a) -> dict:
    return {"bpm_range": tuple(a.bpm_range), "bpm": a.bpm, "meter": a.meter, "tracker": not a.no_tracker,
            **({"slides": True} if a.slides else {})}


def _match_options(s) -> None:
    s.add_argument("--detune", type=float, default=None, help="also try every sound shifted by this many semitones")
    s.add_argument("--kick-sources", action="store_true",
                   help="also read kick templates from drums + bass and the mix, the 808 taken out with fit-808's "
                        "one-shot (run fit-808 before match)")


def _match_kwargs(a) -> dict:
    return {"detune": a.detune, "kick_sources_on": a.kick_sources}


def _fit_options(s) -> None:
    s.add_argument("--grit", action="store_true",
                   help="fit the grittier 808 voice: asymmetric drive and an upper-harmonic term, harmonics 6-12 "
                        "weighed more (off by default: see docs/05)")


def _fit_kwargs(a) -> dict:
    return {"grit": True} if a.grit else {}


def _analyze(a):
    from .pipeline import analyze
    analyze(a.stems, a.work, **_analyze_kwargs(a), cache=not a.no_cache)


def _melodic(a):
    from .pipeline import melodic
    melodic(a.work, a.stems, a.min_hz, a.snap_ms, not a.no_vote, a.drop_below)


def _match(a):
    from .library import Library
    from .pipeline import match
    match(a.work, Library.load(a.library), **_match_kwargs(a))


def _fit(a):
    from .library import Library
    from .pipeline import fit_808
    fit_808(a.work, library_808=Library.load(a.library_808) if a.library_808 else None, cache=not a.no_cache,
            **_fit_kwargs(a))


def _plan_options(s) -> None:
    s.add_argument("--chokes", action=argparse.BooleanOptionalAction, default=True,
                   help="put the hat pads in one choke group where the drum stem shows the closed hats cutting the "
                        "open hats (live.choked_hats; on by default since Live played it as render.py does: "
                        "docs/07; --no-chokes leaves every pad out of a group)")
    s.add_argument("--live-sr", type=int, default=None, metavar="HZ",
                   help="the rate of the audio device Live plays at (48000 measured): the plan's levels, and "
                        "its renders, play each pad through Simpler's resampler at it (render.simpler_play), "
                        "which takes highs off; off by default (docs/07)")
    s.add_argument("--align-bar1", action="store_true",
                   help="move the plan later onto Live's bars where the grid's first bar line lies more than 20 ms "
                        "from 0 s: by a bar less that line (bar 1 holds the pickup), or by its distance where it "
                        "comes before 0 s; notes, the stems' clips, locators and the end alike (live.onto_live_bars; "
                        "off by default: docs/01)")
    s.add_argument("--own-sounds", action="store_true",
                   help="a sound nothing in the library matches closely plays its own one-shot (the sound alone, "
                        "read from its hits in the drum stem: templates/<name>.wav) instead of being left out (off "
                        "by default)")
    _lang_option(s, "the language the plan's tracks are named in when built (en: 808 (synth), Drums (library), "
                    "REF other, ...; tr: 808, Davul, Referans Diğer, ...); kept in plan.json for blueprint and "
                    "live-build (default en)")


# live.LANGS, without importing live (numpy, soundfile) to make the parser
LANGS = ("en", "tr")


def _lang_option(s, text: str, default: str | None = "en") -> None:
    s.add_argument("--lang", choices=LANGS, default=default, help=text)


def _plan_kwargs(a) -> dict:
    """plan's options as `suite run` passes them on: none unless they differ
    from plan's defaults (chokes on)."""
    out = {**({"chokes": False} if not a.chokes else {}), **({"live_sr": a.live_sr} if a.live_sr else {})}
    if a.align_bar1:
        out["align_bar1"] = True
    if getattr(a, "own_sounds", False):
        out["own_sounds"] = True
    if getattr(a, "lang", "en") != "en":
        out["lang"] = a.lang
    return {"plan": out} if out else {}


def _plan(a):
    from .pipeline import plan
    plan(a.work, chokes=a.chokes, live_sr=a.live_sr,
         align_bar1=a.align_bar1, own_sounds=a.own_sounds, lang=a.lang)


def _build(a):
    """The plan as a blueprint, built by ableton-live-mcp's build_from_blueprint
    (blueprint.build). A build Live refuses or that stops half way ends in its
    message on stderr, exit 1, with no traceback: the message says why, and
    which tracks a stopped build left in the set."""
    from .blueprint import build
    try:
        asyncio.run(build(Path(a.plan), bars=_bars(a.bars) if a.bars else None, stems_out=a.stems_out,
                          lang=a.lang))
    except (OSError, ValueError, RuntimeError) as e:
        print(f"live-build: {e}", file=sys.stderr)
        raise SystemExit(1) from e


def _blueprint(a):
    from .blueprint import write
    try:
        write(a.work, a.out, lang=a.lang)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"blueprint: {e}", file=sys.stderr)
        raise SystemExit(1) from e


def _bars(text: str) -> tuple[int, int]:
    a, _, b = text.partition("-")
    return int(a), int(b or a)


def _calibrate(a):
    from .calibrate import blind, build_beat, oracle
    from .library import Library, load_rows
    from .separate import separate
    rows = load_rows(a.inventory)
    lib = Library.load(a.library)
    lib808 = Library.load(a.library_808) if a.library_808 else None
    out = Path(a.out)
    results = {"oracle": [], "blind": []}
    for seed in range(1, a.beats + 1):
        beat = out / f"beat{seed}"
        if not (beat / "truth.json").is_file():
            truth = build_beat(rows, seed, beat)
            print(f"beat {seed}: " + ", ".join(f"{k} {Path(v).name}" for k, v in truth["sounds"].items()))
        if not (beat / "stems" / "drums.wav").is_file():
            separate(json.loads((beat / "truth.json").read_text())["mix"], beat / "stems")
        results["oracle"] += oracle(beat, lib, lib808)
        results["blind"].append(blind(beat, lib))
        right = sum(r["correct"] for r in results["oracle"] if r["beat"] == beat.name)
        print(f"  oracle: {right}/5 found; blind F1: " + ", ".join(
            f"{s} {v['f1']}" for s, v in results["blind"][-1]["transcription"].items()))
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"-> {out / 'results.json'}")


def _list(text: str | None, cast=str) -> list | None:
    return [cast(x.strip()) for x in text.split(",") if x.strip()] if text else None


def _say(msg) -> None:
    print(msg, flush=True)  # progress of a long run, also when it goes to a file


def _suite_build(a):
    from .library import load_rows
    from .suite import build
    beats = build(load_rows(a.inventory), a.out, _list(a.scenarios), _list(a.seeds, int), a.midi_dir, a.v1_truth,
                  a.bars, log=_say)
    print(f"{len(beats)} beats in {a.out}")


def _suite_run(a):
    from .suite import run
    s = run(a.dir, a.library, a.library_808, a.tag, a.model, _list(a.scenarios), a.jobs, a.render,
            {"analyze": _analyze_kwargs(a), "match": _match_kwargs(a), **_plan_kwargs(a),
             **({"fit_808": _fit_kwargs(a)} if a.grit else {})}, a.resume, _list(a.steps), a.reuse,
            cache=a.cache, subset=a.subset, keep_workers=a.keep_workers, log=_say)
    o = s["overall"]
    print(f"{s['beats']} beats scored under {a.tag} ({len(s['failed'])} failed); strict F1@20 over scenarios: "
          f"analysis {o['analysis'].get('strict_f1_20')}, plan {o['plan'].get('strict_f1_20')} "
          f"-> {Path(a.dir) / f'scores-{a.tag}.json'}")


def _suite_report(a):
    from .suite import report
    text = report(a.dir, _list(a.tags), a.out)
    print(f"-> {a.out}" if a.out else text)


def _suite_clean(a):
    from .suite import clean
    tags = clean(a.dir, _list(a.keep) or [], delete=a.yes)
    for tag, t in sorted(tags.items()):
        left = f"; left, no record: {', '.join(t['no_record'])}" if t["no_record"] else ""
        print(f"{tag}: {t['beats']} beats, {t['bytes'] / 1e6:.1f} MB{left}")
    total = sum(t["bytes"] for t in tags.values()) / 1e6
    print(f"{total:.1f} MB {'deleted' if a.yes else 'would go (a dry run: --yes deletes)'}; records and "
          "scores-<tag>.json kept")


def _spans(values):
    out = []
    for v in values or []:
        a, b = v.split("-")
        out.append((float(a), float(b)))
    return out


def _compare(a):
    from .symmetric import baseline, compare, load_stems, measure
    span = _spans([a.span])[0] if a.span else None
    ref, new = load_stems(a.reference, span), load_stems(a.rebuild, span)
    spread = baseline(ref, a.kick_gap)
    rows = compare(measure(ref, a.kick_gap), measure(new, a.kick_gap), spread)
    if a.out:
        Path(a.out).write_text(json.dumps({"rows": rows, "reference_spread": spread}, indent=1), encoding="utf-8")
    beyond = {k: v for k, v in rows.items() if v.get("beyond_spread")}
    for k, v in sorted(beyond.items(), key=lambda kv: -abs(kv[1]["diff"]))[:a.top]:
        print(f"{k:45s} reference {v['reference']:9.2f}  rebuild {v['rebuild']:9.2f}  diff {v['diff']:+8.2f}")
    for k, v in rows.items():
        if k.endswith("curve_distance_db"):
            print(f"{k:45s} {v['diff']:.2f} dB")
    print(f"{len(beyond)} of {len(rows)} measures differ by more than the reference's own halves do")


def _check_rebuild(a):
    from .rebuildcheck import check_rebuild, separation_settings
    from .separate import separate
    work = Path(a.work)
    plan_path = Path(a.plan) if a.plan else work / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    ref_stems = Path(a.reference_stems) if a.reference_stems else Path(plan["stems"]["drums"]["path"]).parent
    mix = Path(a.reference) if a.reference else None
    truth, truth_dir = None, None
    if a.truth:
        from .evaluate import load_events
        truth, truth_dir = load_events(a.truth), Path(a.truth).parent
        mix = mix or truth_dir / truth["audio"]["mix"]
    if mix is None:
        raise SystemExit("--reference (the song's mix) is needed without --truth")
    given = {k: v for k, v in {"model": a.model, "seed": a.seed, "shifts": a.shifts}.items() if v is not None}
    sep = {"model": DEFAULT_MODEL, **separation_settings(ref_stems), **given}
    out = Path(a.out) if a.out else work / "check"

    def run_demucs(audio, stems):
        separate(audio, stems, sep["model"], seed=sep.get("seed", 0), shifts=sep.get("shifts", 1))

    r = check_rebuild(plan, plan_path.parent, mix, ref_stems, out, None if a.no_separate else run_demucs,
                      a.mp3, a.kick_gap, truth, truth_dir, a.rebuild_stems)
    m = r["master"]
    print(f"master: {m['before']['lufs']} -> {m['after']['lufs']} LUFS (reference {m['reference']['lufs']}), "
          f"tilt {m.get('tilt_applied_db_per_octave', 0):+.2f} dB/oct, limiter at most {m.get('max_reduction_db')} dB")
    for part in ("before", "after"):
        if part in r:
            s = r[part]["summary"]
            nulls = ", ".join(f"{k} {v['spectral_null_db']}" for k, v in r[part]["stem_nulls"].items())
            print(f"{part}: {s['beyond_spread']} of {s['measures']} measures beyond the reference's spread; "
                  f"stem nulls (magnitude, dB): {nulls}")
    for k, v in (r.get("sounds") or {}).get("sounds", {}).items():
        print(f"  {k:10s} null {v['null_db']} dB, magnitude {v['spectral_null_db']} dB, "
              f"balance {v['balance_db']} dB  ({', '.join(v['pads']) or 'no pad'})")
    print(f"-> {out / 'check.json'}")


def _round(a):
    from .rounds import listening_round
    span_r = _spans([a.reference_span])[0] if a.reference_span else None
    span_c = _spans([a.candidate_span])[0] if a.candidate_span else None
    m = listening_round(a.reference, a.candidates, a.out, a.question, span_r, span_c, a.lufs)
    print(f"{len(m['files'])} files -> {a.out} (manifest.md says what each number is)")


def _melody_check(a):
    from .melodycheck import check
    m = check(a.work, a.stem, _bars(a.bars), a.out, a.notes, a.bars_per_file, a.lufs, a.audio)
    out = Path(m["midi"]).parent
    print(f"{len(m['notes'])} notes from {m['notes_from']} in bars {m['bars'][0]}-{m['bars'][1]} of {a.stem} "
          f"(per bar: {' '.join(str(n) for n in m['notes_per_bar'])}) -> {out}")
    d = m["against_reading"]
    if d:
        print(f"against the reading's {d['reading']} notes: {d['kept']} kept, {d['repitched']} repitched, "
              f"{d['moved']} moved, {d['removed']} removed, {d['added']} added "
              f"(the reading's precision {d['precision']}, recall {d['recall']})")
    print("listen to melody_AB*.wav and melody_overlay.wav; correct melody.mid and run again with --notes")


def _space(a):
    from .audio import native
    from .space import band_correlation, fit_bandpass, median_spectrum_db
    x, sr = native(a.audio)  # through ffmpeg for a song as given (.m4a)
    spans = _spans(a.spans) or [(0.0, len(x) / sr)]
    out = {"width": {}}
    for s0, s1 in spans:
        seg = x[int(s0 * sr):int(s1 * sr)]
        if seg.shape[1] >= 2:
            out["width"][f"{s0:g}-{s1:g}"] = band_correlation(seg, sr)
    if len(spans) >= 2:
        (a0, a1), (b0, b1) = spans[:2]
        f, da = median_spectrum_db(x[int(a0 * sr):int(a1 * sr)].mean(1), sr)
        _, db = median_spectrum_db(x[int(b0 * sr):int(b1 * sr)].mean(1), sr)
        out["second_vs_first"] = fit_bandpass(f, db - da, sr=sr)
    print(json.dumps(out, indent=1))


def _timbre(a):
    from .timbre import SPLIT_HZ as SPLIT
    from .timbre import rank, reference
    ref = reference(a.work, a.stem, _bars(a.bars) if a.bars else None, part=a.part)
    p = ref["profile"]
    which = "" if a.part == "all" else f" ({a.part} part)"
    print(f"{a.stem}{which}: read from the {ref['read_from']}, bars {ref['bars'][0]}-{ref['bars'][1]}: centroid "
          f"{p['centroid_hz']} Hz, roll-off {p['rolloff85_hz']} Hz, side/mid {p['side_mid_db']:+.1f} dB "
          f"(r {p['lr_r']}), contrast {p['dynamics_db']} dB")
    split = p.get("width_split", {})
    if split:
        print("  width: " + ", ".join(f"{k} {v['hz'][0] if k == 'above' else v['hz'][1]} Hz side/mid "
                                       f"{v['side_mid_db']:+.1f} dB (r {v['lr_r']:+.2f})" for k, v in split.items())
              + "; per band " + ", ".join(f"{b} Hz {w:+.1f}" for b, w in p["width_db"].items()))
    if ref.get("warning"):
        print(f"  warning: {ref['warning']}")
    files = list(a.candidates or [])
    if a.render:
        from .timbre import render
        made = render(a.work, a.stem, a.render, Path(a.work) / f"timbre_{a.stem}_{a.part}", tuple(ref["bars"]),
                      part=a.part)
        whose = {"all": "its own and its held layer's", "held": "its held layer's", "short": "its own"}[a.part]
        print(f"  rendered the plan's {a.stem} notes ({whose}), bars {ref['bars'][0]}-"
              f"{ref['bars'][1]}, on {len(made)} of {len(a.render)} samples -> "
              f"{Path(a.work) / f'timbre_{a.stem}_{a.part}'}")
        files += [str(f) for f in made]
    if "held_share" in p and p["held_share"] is not None:
        print(f"  holds {p['held_share']:.0%} of its sound still (over 0.8 s)")
    ref["candidates"] = rank(ref, files)
    if not files:
        print("  no --candidates or --render: render the reference's notes with each candidate sound and pass "
              "the files, or give the samples to --render")
    for i, c in enumerate(ref["candidates"], 1):
        print(f"  {i}. {Path(c['file']).name}: distance {c['distance']} (tone {c['tone_rms_db']} dB, "
              f"width {c['width_gap_db']:+.1f}"
              + "".join(f", {k} {SPLIT} Hz {g:+.1f}" for k, g in c.get("width_split_gap_db", {}).items())
              + f", contrast {c['dynamics_gap_db']:+.1f})")
        for line in c["advice"]:
            print(f"       {line}")
    out = Path(a.out) if a.out else Path(a.work) / (f"timbre_{a.stem}.json" if a.part == "all"
                                                    else f"timbre_{a.stem}_{a.part}.json")
    out.write_text(json.dumps(ref, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {out}")


def _sustained(a):
    from .sustained import run
    run(a.work, a.stem, a.out, log=_say)


def _audition(a):
    from .audition import run
    first, _, last = a.bars.partition("-")
    try:
        bars = (int(first), int(last or first))
    except ValueError:
        raise SystemExit(f"--bars {a.bars}: first-last, from 1 (1-4)") from None
    try:
        run(a.work, a.stem, bars, tuple(x for x in a.layers.split(",") if x), a.out, log=_say)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def _gains(a):
    from .mixsim import gains_to_targets
    from .symmetric import load_stems
    targets = json.loads(Path(a.targets).read_text(encoding="utf-8"))
    stems = load_stems(a.stems)
    spans = {k: _spans(v.get("spans")) for k, v in targets.items() if isinstance(v, dict) and v.get("spans")}
    levels = {k: (v["target_db"] if isinstance(v, dict) else float(v)) for k, v in targets.items()}
    from .audio import SR
    print(json.dumps(gains_to_targets(stems, levels, SR, spans, a.measure), indent=1))


def _candidates(a):
    from .candidates import run
    run(a.work, a.out, a.n, a.seed, a.bars, a.section, a.reference_bar, a.stems, a.question, a.max_copy,
        not a.no_duck, not a.no_compare, a.kick_gap, a.separate, a.lufs, log=_say, per_bar=not a.copy_mean_only)
    print(f"{a.n} candidates -> {a.out} (candidates.json; round/manifest.md says what each number is)")


def _suite_parser(sub) -> None:
    suite = sub.add_parser("suite", help="calibration v2: scenario beats with their truth, run and scored per tag")
    ss = suite.add_subparsers(dest="suite_command", required=True)
    s = ss.add_parser("build", help="the scenario beats (and the v1 rebuilds) with their truth")
    s.add_argument("inventory")
    s.add_argument("--out", required=True)
    s.add_argument("--scenarios", default=None, help="comma-separated (default: all; v1orig comes from --v1-truth)")
    s.add_argument("--seeds", default="1,2")
    s.add_argument("--midi-dir", default=str(USER_LIBRARY), help="producer MIDI patterns (without: no producer)")
    s.add_argument("--v1-truth", default=None, help="the v1 beats rebuilt with truth stems (beatN): v1orig-N")
    s.add_argument("--bars", type=int, default=None, help="shorter scenario beats (a multiple of 4), for tests")
    s.set_defaults(run=_suite_build)
    s = ss.add_parser("run", help="separate, analyze, match, fit-808, plan and score every beat under a tag")
    s.add_argument("dir")
    s.add_argument("--library", required=True)
    s.add_argument("--library-808", default=None)
    s.add_argument("--tag", required=True, help="names this run: runs/<tag>/ per beat, scores-<tag>.json")
    s.add_argument("--model", default=DEFAULT_MODEL, help="Demucs model; stems are kept per model")
    s.add_argument("--scenarios", default=None, help="comma-separated (default: every beat under dir)")
    s.add_argument("--subset", default=None, metavar="NAME",
                   help="a named set of beats for quick iterations (suite.SUBSETS; dev: 11 beats, a family each); "
                        "the final numbers stay on every beat")
    s.add_argument("--jobs", type=int, default=3, help="beats in parallel processes (each loads the library, 0.5 GB)")
    s.add_argument("--render", action="store_true", help="render each plan offline for the level scores (deleted)")
    s.add_argument("--resume", action="store_true",
                   help="skip the beats this tag has scored already (failed ones run again)")
    s.add_argument("--steps", default=None,
                   help="comma-separated, of analyze,melodic,match,fit-808,plan,score (default: all; melodic runs "
                        "where the stems hold a tonal one, score writes scores.json)")
    s.add_argument("--reuse", default=None, metavar="TAG",
                   help="copy the outputs of the steps not run from runs/TAG/ of each beat (TAG itself: in place); "
                        "fails before running when one is missing")
    s.add_argument("--keep-workers", action=argparse.BooleanOptionalAction, default=True,
                   help="keep beat_this's and Basic Pitch's workers running from one beat to the next in each job "
                        "(default on: about 2 s a beat less, about 0.9 GB more held per job)")
    s.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False,
                   help="keep the 808 reader's results and the fits in each beat's cache/ and read them back where "
                        "the stems or the template, the settings and the code of the step (its module and every module "
                        "it imports) are the same (default off: "
                        "every step runs, and its seconds are the code's)")
    _analyze_options(s)
    _match_options(s)
    _fit_options(s)
    _plan_options(s)
    s.set_defaults(run=_suite_run)
    s = ss.add_parser("report", help="markdown tables per scenario, with the deltas between tags")
    s.add_argument("dir")
    s.add_argument("--tags", required=True, help="comma-separated; deltas are last minus first")
    s.add_argument("--out", default=None)
    s.set_defaults(run=_suite_report)
    s = ss.add_parser("clean", help="empty the run folders of the tags not kept, but for their records (dry run)")
    s.add_argument("dir")
    s.add_argument("--keep", required=True, help="comma-separated tags whose run folders stay whole")
    s.add_argument("--yes", action="store_true", help="delete (default: a dry run that lists what would go)")
    s.set_defaults(run=_suite_clean)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="refdissect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("inventory", help="list a sample library with drum roles")
    s.add_argument("folders", nargs="+")
    s.add_argument("--out", required=True)
    s.set_defaults(run=_inventory)
    s = sub.add_parser("index-library", help="cache the one-shots for matching")
    s.add_argument("inventory")
    s.add_argument("--out", required=True)
    s.add_argument("--seconds", type=float, default=0.6)
    s.add_argument("--808", dest="is_808", action="store_true", help="808s only, 1 s each")
    s.set_defaults(run=_index)
    s = sub.add_parser("index-speckle", help="the speckle index (noisy sounds at any pitch) next to a library")
    s.add_argument("library", help="library.npz from index-library")
    s.set_defaults(run=_index_speckle)
    s = sub.add_parser("separate", help="stems with Demucs (in its own uv environment)")
    s.add_argument("audio")
    s.add_argument("--out", required=True)
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--device", default=None)
    s.add_argument("--seed", type=int, default=0, help="seeds Demucs' random shift: the same seed, the same stems")
    s.add_argument("--shifts", type=int, default=1)
    s.set_defaults(run=_separate)
    s = sub.add_parser("analyze", help="grid, tuning, drum templates and hits, 808 notes, sections")
    s.add_argument("stems")
    s.add_argument("--work", required=True)
    s.add_argument("--no-cache", action="store_true",
                   help="read the 808 again even where its results for these stems and code are kept (work/cache/)")
    _analyze_options(s)
    s.set_defaults(run=_analyze)
    s = sub.add_parser("melodic", help="notes per tonal stem and chords, with Basic Pitch (after analyze)")
    s.add_argument("work")
    s.add_argument("--stems", default=None, help="stems folder (default: the one analyze used)")
    s.add_argument("--min-hz", type=float, default=None,
                   help="lowest note frequency for every stem (default: just above the 808's usual range, "
                        "for other, piano and guitar)")
    s.add_argument("--snap-ms", type=float, default=None, help="snap onsets to the 16th grid within this many ms")
    s.add_argument("--no-vote", action="store_true", help="no voting across loop repeats")
    s.add_argument("--drop-below", type=float, default=None,
                   help="drop notes heard in fewer than half of a loop's repeats when their onset posterior is "
                        "under this (off by default: it cost F1 on synthetic loops)")
    s.set_defaults(run=_melodic)
    s = sub.add_parser("match", help="the library's closest sound for each template")
    s.add_argument("work")
    s.add_argument("--library", required=True)
    _match_options(s)
    s.set_defaults(run=_match)
    s = sub.add_parser("fit-808", help="synthesize the 808 and write a one-shot")
    s.add_argument("work")
    s.add_argument("--library-808", default=None)
    s.add_argument("--no-cache", action="store_true",
                   help="fit again even where a fit of this template, settings and code is kept (work/cache/)")
    _fit_options(s)
    s.set_defaults(run=_fit)
    s = sub.add_parser("plan", help="notes in beats, sounds and levels for Live; MIDI files")
    s.add_argument("work")
    _plan_options(s)
    s.set_defaults(run=_plan)
    s = sub.add_parser("live-build", help="build the plan in the open (empty) Live set: the plan as a blueprint "
                                          "(blueprint.json beside it), built by ableton-live-mcp's "
                                          "build_from_blueprint (docs/07)")
    s.add_argument("plan", help="plan.json or the work folder")
    s.add_argument("--bars", default=None, metavar="A-B",
                   help="build bars A to B only (Live's ruler, from 1), moved to start at 0, with the stems cut "
                        "to them: a short live check")
    s.add_argument("--stems-out", default=None,
                   help="where the excerpt's stems go (default: excerpt-A-B/ beside the plan)")
    _lang_option(s, "the language the tracks are named in (default: the plan's, plan --lang, else en)", None)
    s.set_defaults(run=_build)
    s = sub.add_parser("blueprint", help="the plan as a blueprint (v1) for ableton-live-mcp's build_from_blueprint")
    s.add_argument("work", help="the work folder (its plan.json) or a plan.json")
    s.add_argument("--out", default=None, help="where it goes (default: blueprint.json beside the plan)")
    _lang_option(s, "the language the tracks are named in (default: the plan's, plan --lang, else en)", None)
    s.set_defaults(run=_blueprint)
    s = sub.add_parser("calibrate", help="synthetic beats from known samples, scored")
    s.add_argument("inventory")
    s.add_argument("--library", required=True)
    s.add_argument("--library-808", default=None)
    s.add_argument("--beats", type=int, default=6)
    s.add_argument("--out", required=True)
    s.set_defaults(run=_calibrate)
    _suite_parser(sub)
    s = sub.add_parser("compare", help="measure a rebuild and its reference the same way (both separated)")
    s.add_argument("reference", help="the reference's stems folder")
    s.add_argument("rebuild", help="the rebuild's stems folder, from the same separation model")
    s.add_argument("--span", default=None, help="seconds a-b to compare (default: all)")
    s.add_argument("--out", default=None)
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--kick-gap", type=float, default=0.2,
                   help="seconds between kicks at least (raise it when other attacks bleed into the drums)")
    s.set_defaults(run=_compare)

    s = sub.add_parser("check-rebuild", help="render a plan, master it like the reference, separate it the same "
                                             "way; descriptors before/after and null tests")
    s.add_argument("work", help="the work folder (its plan.json; the plan's relative paths start there)")
    s.add_argument("--plan", default=None, help="another plan file (default: WORK/plan.json)")
    s.add_argument("--reference", default=None, help="the reference mix (default with --truth: the truth's mix)")
    s.add_argument("--reference-stems", default=None,
                   help="the reference's stems (default: the folder of the plan's drum stem)")
    s.add_argument("--truth", default=None, help="a suite beat's events.json: null tests per sound as well")
    s.add_argument("--out", default=None, help="default: WORK/check (keep it local: it holds the reference's stems)")
    s.add_argument("--mp3", type=int, default=None, metavar="KBPS",
                   help="an mp3 round trip after mastering, as the reference had (the suite's: 256)")
    s.add_argument("--model", default=None, help="Demucs model (default: the reference stems' separation.json)")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--shifts", type=int, default=None)
    s.add_argument("--rebuild-stems", default=None, help="stems of the master made already (no separation)")
    s.add_argument("--no-separate", action="store_true", help="no Demucs: descriptors before and nulls only")
    s.add_argument("--kick-gap", type=float, default=0.2)
    s.set_defaults(run=_check_rebuild)

    s = sub.add_parser("listening-round", help="numbered reference-beep-candidate files to choose by ear")
    s.add_argument("reference")
    s.add_argument("candidates", nargs="+")
    s.add_argument("--question", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--reference-span", default=None, help="seconds a-b")
    s.add_argument("--candidate-span", default=None, help="seconds a-b")
    s.add_argument("--lufs", type=float, default=-14.0)
    s.set_defaults(run=_round)

    s = sub.add_parser("melody-check", help="a stem's notes on a plain tone, after the stem and against it, "
                                            "to confirm by ear; reads a corrected MIDI back")
    s.add_argument("work", help="a work folder with analysis.json and melodic.json")
    s.add_argument("--stem", default="other")
    s.add_argument("--bars", required=True, help="a-b, from 1, both included")
    s.add_argument("--notes", default=None, help="a corrected file instead of melodic.json's notes: MIDI, or JSON "
                                                 "notes in beats; bar 1 of the file is the first bar asked for")
    s.add_argument("--audio", default=None, help="check against this file instead of the stem: one layer of it, on "
                                                 "the song's clock (--stem then names the layer; needs --notes: "
                                                 "melodic.json's notes are the stem's)")
    s.add_argument("--out", default=None, help="folder (default: WORK/melody-check)")
    s.add_argument("--bars-per-file", type=int, default=None, help="one A/B file per this many bars")
    s.add_argument("--lufs", type=float, default=-14.0)
    s.set_defaults(run=_melody_check)

    s = sub.add_parser("space", help="width per octave, and the band-pass between two spans")
    s.add_argument("audio", help="a stereo stem")
    s.add_argument("--spans", nargs="*", help="seconds a-b (two of them: the band-pass from the first to the second)")
    s.set_defaults(run=_space)

    s = sub.add_parser("timbre", help="a melodic stem's sound where it plays alone (from the mix), and candidate "
                                      "renders ranked against it")
    s.add_argument("work", help="analyze()'s work folder")
    s.add_argument("--stem", default="other")
    s.add_argument("--bars", default=None, help="a-b: read these bars instead of the longest solo run")
    s.add_argument("--candidates", nargs="*", help="renders of the reference's notes, one per candidate sound")
    s.add_argument("--out", default=None, help="default: WORK/timbre_<stem>.json")
    s.add_argument("--part", choices=("all", "held", "short"), default="all",
                   help="held: rank against what of the stem holds still (its held layer: a pad), with its held "
                        "notes; short: the rest, with the stem's own notes (default all)")
    s.add_argument("--render", nargs="*", default=None,
                   help="samples (one-shots) to play the plan's notes of the stem on, its held layer's too, over "
                        "the bars read: WORK/timbre_<stem>/<sample>.wav, ranked with the candidates")
    s.set_defaults(run=_timbre)

    s = sub.add_parser("sustained", help="a held layer (a pad) under another part of a tonal stem: the bars it "
                                         "holds, its pitch per 16th, notes and MIDI, and its sound")
    s.add_argument("work", help="analyze()'s work folder")
    s.add_argument("--stem", default="other")
    s.add_argument("--out", default=None, help="default: WORK/sustained_<stem>.json")
    s.set_defaults(run=_sustained)

    s = sub.add_parser("audition", help="a stem's notes for the ear: the stem left, the notes as a plain tone "
                                        "right (audition.py)")
    s.add_argument("work")
    s.add_argument("--stem", default="other")
    s.add_argument("--bars", required=True, help="first-last, from 1: 1-4")
    s.add_argument("--layers", default="line,sustained,notes", help="of line, sustained, notes (melodic.json's)")
    s.add_argument("--out", default=None, help="default: WORK/audition")
    s.set_defaults(run=_audition)

    s = sub.add_parser("mix-gains", help="the gain per recorded stem that reaches a target level")
    s.add_argument("stems", help="folder of recorded (post-fader) stems")
    s.add_argument("--targets", required=True, help='JSON: {"Kick": -12, "Pad": {"target_db": -20, "spans": ["8-24"]}}')
    s.add_argument("--measure", choices=["lufs", "rms"], default="lufs")
    s.set_defaults(run=_gains)

    s = sub.add_parser("candidates", help="new 8-bar beats drawn from a plan's statistics, rendered, compared and "
                                          "put in one listening round")
    s.add_argument("work", help="the work folder: plan.json (analysis.json's swing, melodic.json's chords)")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=4, help="how many candidates")
    s.add_argument("--seed", type=int, default=1, help="the same seed, the same candidates (each from (seed, number))")
    s.add_argument("--bars", type=int, default=8)
    s.add_argument("--section", default=None, help="statistics from this section's bars (its locators: A, B, ...)")
    s.add_argument("--reference-bar", type=int, default=None,
                   help="the reference's bars to hear and compare start here (from 0; default: the section's first)")
    s.add_argument("--stems", default=None, help="the reference's stems (default: the plan's)")
    s.add_argument("--question", default=None)
    s.add_argument("--max-copy", type=float, default=0.75,
                   help="draw again while a candidate's bars match the reference's this much (F1, its mean or "
                        "any one bar; docs/09)")
    s.add_argument("--copy-mean-only", action="store_true",
                   help="hold only the mean to --max-copy, not each bar (the rule before 2026-11)")
    s.add_argument("--no-duck", action="store_true", help="no ducking of the 808 and the chords under the kicks")
    s.add_argument("--no-compare", action="store_true", help="skip measuring the candidates against the reference")
    s.add_argument("--kick-gap", type=float, default=0.2, help="as compare's")
    s.add_argument("--separate", default=None, metavar="MODEL",
                   help="separate each candidate's mix with this Demucs model before comparing (default: its clean "
                        "stems)")
    s.add_argument("--lufs", type=float, default=-14.0, help="the round's loudness")
    s.set_defaults(run=_candidates)

    a = p.parse_args(argv)
    a.run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
