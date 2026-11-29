# 12 – Replica mode

Replica mode takes a trap or hip-hop reference apart and rebuilds it 1:1 in Ableton Live through [ableton-live-mcp](https://github.com/CanArslanDev/ableton-live-mcp):
- every drum hit, layered hits included;
- the 808's notes, with their cents and glides;
- the melodic layers and the chords;
- the sounds, and their levels.

Then it measures the rebuild against the reference.

**Where it stands.** Everything below was measured on the 48 synthetic beats of the calibration-v2 suite ([03](03-calibration.md)), on htdemucs stems unless a line says otherwise.
- The analysis (what the pipeline heard) is measured.
- The plan (what Live will play, rendered offline by `render.py`) is measured.
- The build in Live was checked twice on 2026-10-29 ([07](07-building-in-live.md#live-behaviour-measured-here)): eight m4 plans and PIRAMIT's, then four m5 plans and PIRAMIT's with the fixes the first check led to. On the second, Live played every drum hit within 0.04 ms and every 808 note within 0.11 ms of `render.py`, and its levels differed from `render.py`'s only by Simpler's top-end loss (hats up to 0.97 dB). That loss is Simpler's resampler, measured in Live 12.4.16 on 2026-11-16 and played by `render.py` with `plan --live-sr 48000`: every pad of those recordings within 0.045 dB. It is off by default, since on the suite it makes the balance within each stem group worse on both models. `refdissect live-build` itself could not run end to end then: Live served 8 clients both times, and the checks sent its calls through their own session. It now builds through ableton-live-mcp's `build_from_blueprint`, which ran end to end in Live 12.4.16 on 2026-11-14 and recorded what the old build (`live-build --direct`, removed on 2026-11-16) did, sample for sample ([07](07-building-in-live.md#verified-in-live)).

| means over 22 scenarios, analysis / plan | before (base-htdemucs) | m2g | m3 | m4 | now (m5) |
|---|---|---|---|---|---|
| drum hits and 808 onsets, strict F1@20 | 0.368 / 0.282 | 0.886 / 0.667 | 0.888 / 0.876 | 0.888 / 0.876 | 0.888 / 0.876 |
| drums, strict F1@20 | 0.397 / 0.283 | 0.880 / 0.612 | 0.883 / 0.868 | 0.883 / 0.868 | 0.883 / 0.868 |
| open hat, strict F1@20 | 0.326 / 0 | 0.979 / 0.043 | 0.980 / 0.981 | 0.980 / 0.981 | 0.980 / 0.981 |
| 808 notes, F1 (50 ms, 50 cents) | 0.278 / 0.229 | 0.936 / 0.926 | 0.936 / 0.921 | 0.936 / 0.934 | 0.936 / 0.934 |
| 808 pitch, median abs error | 55.3 / 69.8 cents | 6.0 / 7.7 cents | 6.0 / 8.3 cents | 6.0 / 4.5 cents | 6.0 / 4.4 cents |
| 808 written note right | – | 0.947 | 0.970 | 0.970 | 0.970 |
| meter right | 0.91 / 0.91 | 0.95 / 0.91 | 0.95 / 0.91 | 0.95 / 0.91 | 0.95 / 0.95 |
| plan levels: median distance from a perfect kit | 7.18 dB | 3.67 dB | 4.09 dB | 1.25 dB | 1.20 dB |
| plan levels: median balance | 4.15 dB | 2.25 dB | 3.03 dB | 0.55 dB | 0.51 dB |

m2g's plan levels are the same under Live 12.4.6's velocity law, which the plan follows since m2g-vel (3.67 dB, balance 2.24 dB). m3's were worse: every pad played its sample at 0 dB, and the sounds the pad gate adds play louder than the songs hold them. m4's pads each have a level of its own, read where the stems hold its sound, and its 808 one-shot follows its template's own periods. m5 plays each pad on one voice and the 808's release as Live does, starts each note Live starts late 1 ms early, and carries the grid's meter, which the build sets in Live. The second live check built four m5 plans and found Live playing them as `render.py` does, but for Simpler's top-end loss.

`base-htdemucs` is the code before replica mode (60f0832). `m2g` is the merged code (d576ff2), and `m2g-vel` its plans under Live's velocity law, the baseline of the fixes of 2026-10-29. `m3` is replica mode with five of those fixes (968542a), and `m4` with all seven (0374182, [below](#what-each-stage-measured)): m3 plus a level per drum pad and the 808 one-shot on its template's periods. `m5` is m4 with the fixes of the first live check merged (live/build, e08d786): one voice per pad, the 808's release and restart, the plan's meter, and pads loaded by their content. Their scores are `results/calibration/suite-base-htdemucs.json`, `suite-m2g.json`, `suite-m2g-vel.json`, `suite-m3.json`, `suite-m4.json` and `suite-m5.json`; `suite-m3-ft.json`, `suite-m4-ft.json` and `suite-m5-ft.json` hold m3, m4 and m5 on htdemucs_ft stems.

## Running it

### A song

```bash
W=~/refdissect     # a work folder outside the clone: it holds audio and transcriptions (docs/09)
uv sync --extra live

# the library, once; index-library also writes the speckle index (library_speckle.npz)
uv run refdissect inventory "<Core Library>/Samples" "<your User Library>" --out "$W/work/inventory.json"
uv run refdissect index-library "$W/work/inventory.json" --out "$W/work/library.npz"
uv run refdissect index-library "$W/work/inventory.json" --808 --out "$W/work/library_808.npz"
uv run refdissect index-speckle "$W/work/library.npz"    # only for a library indexed before the speckle index

# the song
uv run refdissect separate song.mp3 --out "$W/song/stems"
uv run refdissect analyze "$W/song/stems" --work "$W/song/refdissect"
uv run refdissect melodic "$W/song/refdissect"
uv run refdissect match "$W/song/refdissect" --library "$W/work/library.npz"
uv run refdissect fit-808 "$W/song/refdissect" --library-808 "$W/work/library_808.npz"
uv run refdissect plan "$W/song/refdissect"
uv run --extra live refdissect live-build "$W/song/refdissect"
```

- `analyze` takes `--bpm-range lo hi` (default 100–180: the octave the tempo is counted in), `--bpm` (forces the tempo), `--meter N/D` (3/4, 6/8; default: the tracker's, 4/4 when unsure) and `--no-tracker` (the comb alone, as before replica mode). `--slides` reads the 808's slides as legato notes (`bass808.glides`), off by default ([Known limits](#known-limits)); `suite run` passes it on.
- `analyze` and `fit-808` keep the 808 reader's result and the 808 fit in the work folder's `cache/` and read them back where nothing that decides them changed ([01](01-pipeline.md#808-notes-bass808transcribe)); `--no-cache` runs them again.
- `melodic` takes `--min-hz`, `--snap-ms`, `--no-vote` and `--drop-below`.
- `match` takes `--detune X` and `--kick-sources`. Kick sources are off by default: they need fit-808's one-shot, so `fit-808` must run first.
- Three models run in uv environments of their own and download on first use: Demucs (`separate`), beat_this (`analyze`, an 81 MB checkpoint) and Basic Pitch (`melodic`). Torch never loads into the main process. Demucs' environment pins torch 2.14.1: unpinned, it resolved torch 2.15.0, whose MPS stems are wrong (on 22 new beats the bass stem correlated −0.01 to 0.06 with the true bass stem, against 0.98 for the stored stems). With 2.14.1, glides-1 separates byte-identical to its stored stems.

### The suite

```bash
S="$W/work/calibration-v2"
uv run refdissect suite build "$W/work/inventory.json" --out "$S" --v1-truth "$V1_TRUTH"
uv run refdissect suite run "$S" --library "$W/work/library.npz" --library-808 "$W/work/library_808.npz" \
    --tag mine --jobs 2 --render
uv run refdissect suite run "$S" --library "$W/work/library.npz" --library-808 "$W/work/library_808.npz" \
    --tag mine-b --steps analyze,match,plan,score --reuse mine --jobs 2 --render
uv run refdissect suite report "$S" --tags mine,mine-b --out "$W/work/mine-b.md"
uv run python scripts/export_results.py --suite "$S" mine mine-b
```

**`suite build`** renders 21 scenarios at seeds 1 and 2 (`--scenarios`, `--seeds`) and converts the six v1 beats as `v1orig-1` to `v1orig-6`. `$V1_TRUTH` holds those beats rebuilt with truth stems: `beatN` folders with `truth.json`, `stems_truth/` and the mix files. No command in this repository makes them; without `--v1-truth` the suite has the 42 scenario beats. The `producer` scenario needs single-role producer MIDI patterns under `--midi-dir` (default: Ableton's User Library); without them it is left out. A beat already built is kept.

**`suite run`** runs every beat under a tag:
1. Demucs, once per beat and model, into `stems-<model>/` (seed 0, one shift). The stems are kept.
2. analyze, melodic, match, fit-808 and plan, into `runs/<tag>/`.
3. The scores of the analysis and of the plan.

Its options:
- `--model`: the Demucs model (default htdemucs).
- `--scenarios a,b`: a subset.
- `--jobs N`: beats in parallel processes. Each maps the library's arrays when match runs, and the jobs share one copy (below).
- `--subset dev`: 11 beats, one of each family, for iterations with `--cache` ([03](03-calibration.md#a-dev-subset)).
- `--render`: renders each plan offline for the level scores, then deletes the audio.
- `--resume`: skips the beats this tag has scored already; a beat that failed runs again.
- `--steps`: a subset of analyze, melodic, match, fit-808, plan and score. Without `--reuse`, a step whose input no step makes is refused before anything runs.
- `--reuse TAG`: copies the outputs of the steps not run from `runs/TAG/`, in place when TAG is the run's own tag. It refuses before running when a beat lacks those outputs, failed there, or analysed another model's stems.
  - A reused step that reads what a run step rewrites is marked `reused_stale`, and the warning and the report name it. melodic reads the 808 notes, match the drum templates, plan everything.
  - The 808 lane's runs reused m1's chords, built on the old 808 notes. Rebuilt on the new ones, majmin went 0.888 → 0.977 on the four melodic and full beats.
- `--cache`: keeps the 808 reader's results and the 808 fits in each beat's `cache/`, and reads them back where the stems (or the template), the settings and the code of the step are the same: the module that makes the result and every module of the package it imports, as `cache.reach` reads them from the source (an edit to `live.py`, `render.py`, the plan, the suite or the CLI leaves them as they are). Off by default: every step runs, so a measurement's seconds are the code's. A run with it records what it read back (`cached` in `scores.json`), leaves those steps' seconds, and then the total, out of its means, and its report's tag line names them. When every tag shared each beat's cache, a read-back timed the cache, not the code: fit-808 took 1.6 s read back and 68–70 s run on v1-1 and glides-1.
- `--no-keep-workers`: starts beat_this and Basic Pitch anew for each beat. By default each job keeps them running from one beat to the next (`served.py`): about 3 s a beat less, about 0.9 GB more held per job.
- `REFDISSECT_THREADS` (environment, default 4): the threads match runs its transforms, transposed candidates and speckle search on, in each job, and where it is over 1, a second thread for each fit-808 candidate's voice, harmonics and envelope; 1 runs all of it in the calling thread, as before, and so does a call from one of those threads. Every number is the same either way.
- analyze's and match's options pass on unchanged, and so does fit-808's `--grit` (the grittier 808 voice, [05](05-808-synthesis.md#a-grittier-voice), off by default).

**`suite clean DIR --keep a,b`** empties the run folders of the other tags but keeps each `scores.json`, so their beats can still be compared. It is a dry run unless `--yes`, and leaves alone a folder without a record yet, such as a run in progress. A kept tag the suite does not hold (no run folder, no `scores-<tag>.json`) is refused before anything goes.

**`suite report`** writes markdown tables of each headline number, per scenario and per drum role, for every tag, with the change from the first tag to the last.

**`scripts/export_results.py --suite`** publishes the means per scenario only, as `results/calibration/suite-<tag>.json`: no beat, file, path, note or event time.

**Time and memory** (m3a: the merged code at 6d1a206, before the pad-files round, which changes only match; every step run, no cache, 48 beats, 2 jobs, `--render`, on an Apple M4 with Live open, stems already separated; m2g in brackets, on a quiet machine):
- A beat took 112.6 s (141.9 s): analyze 34.4 s (38.7), match 28.0 s (49.1), fit-808 46.2 s (50.9), melodic 3.3 s (2.7); plan, render and scores under 1 s together. Means over scenarios; [03](03-calibration.md#time-and-memory) has the rest.
- The 48 beats took 2,704 s, 45 minutes (3,378 s), and 5,234 s of CPU.
- A job peaked at 1.73 GB, the process tree at 2.9 GB (1.71 and 3.3 GB).
- A tag's run folders take about 225 MB.
- Separation, once per model: 2.1 s a beat with htdemucs, 8.5 s with htdemucs_ft (MPS).
- With `--cache`, read back on 6 beats: analyze 8.1 s and fit-808 1.0 s a beat, against 35.6 and 44.7 s run fresh, with the same outputs.
- m4 and m4-ft ran fit-808, plan and score only, at 4 jobs, no cache: 57.4 s a beat over scenarios (fit-808 56.2 s), 695 and 698 s wall for the 48 beats.
- m5 and m5-ft ran plan and score only, at 4 jobs, no cache: 5.8 and 4.4 s a beat over scenarios, the render 4.0 and 2.6 s of it (0.5 s at m4; not investigated), 74 and 53 s wall for the 48 beats.
- `uv run pytest -q`: 356 passed, 3 skipped and 2 expected failures (the pinned B9 cases, [Known limits](#known-limits)) in 328 s in one process (8cf9461). No test needs the library, Demucs, Live or a model download.

**Time and memory now** (measured 2026-11-04/05 on the same M4, at 0c58ba9's code and at the dev-loop changes after it; no other heavy job running):
- **Steps, one job, 4 beats (v1, glides), no cache.** Analyze 31.4 s, melodic 3.1 s, match 26.5 s, fit-808 46.1 s, plan, render and scores 0.5 s together: 107.7 s a beat, 431.7 s wall, max RSS 1.92 GB.
- **The same beats, `--cache` read back.** Analyze 7.5 s and fit-808 1.4 s: 38.9 s a beat, 156.9 s wall. Every output file the same, the read-back record aside.
- **The dev subset, 2 jobs, `--render`.** 702.6 s at 0c58ba9, 673.5 s now, with no cache (one run each and the same CPU total: noise, not a speed-up); 260.1 s with `--cache` read back, 672.0 s to fill it ([03](03-calibration.md#a-dev-subset)).
- **The library is memory-mapped.** `Library.load` maps the audio, spectra and speckles from a store of `.npy` files beside each `.npz` (`library_mapped/`, `library_808_mapped/`, `library_speckle_mapped/`).
  - `suite run` writes or checks the stores before its jobs start; elsewhere the first load does. Each `.npy` is the `.npz`'s member copied out a block at a time and checked against its CRC-32. A store is used while the `.npz`'s size and CRC-32s are the ones it was written from and each `.npy` keeps the size and mtime it was written with; a store changed, cut short or missing a file since is written again. A file changed in place that keeps its size and mtime is not caught.
  - Writing the library's and its speckles' stores took 0.69 s at a 98 MB footprint, and the 808 library's 0.11 s; reading the arrays whole to write them had taken 1.74 s and 1.1 GB (1.4 GB after a match). The files are the same bytes either way.
  - Jobs that find a store missing at once write it one at a time, under a lock on the `.npz`: before, 3 such jobs each wrote it, and 1–2 of them fell back to memory for the run in 4 of 5 trials.
  - It takes about 650 MB beside the libraries. Where it cannot be written or read, loading falls back to memory as before, with a warning.
  - The jobs of a run share one copy of these arrays instead of each holding its own.
  - In a fresh process, loading the library, its speckles and the 808 library took 0.02 s and 85 MB of physical footprint, against 0.09–0.33 s and 706 MB before; 225 MB against 846 MB after the same match, with the same ranking.
- **Peak memory per job, 2 jobs, dev subset, no cache** (physical footprint, sampled every second): 1,814 and 1,777 MB at 0c58ba9, 1,020 and 998 MB now. RSS stays at 1.67–1.68 GB (1.79–1.93 GB before), because it counts the shared mapped pages in each process. Whether this prevents the 7–9 GB of swap seen at 4 jobs with Live open was not tested.
- **The outputs are the same.** A fresh run of the dev subset equals m5's and m5-ft's on all 11 beats, file for file but `log.txt`, seconds and run records aside; so do PIRAMIT's match, fit-808 and plan, and match on all 48 beats of both models. fit-808 was not run again on all 48 beats. After the store's checks and lock, match, fit-808, plan and score again on the dev subset, with `--reuse m5` and the stores written by the run before its jobs: every output equals m5's but `log.txt` (352 files byte for byte, 33 JSON files apart from the run record), match 33.0 s and fit-808 46.8 s a beat as before, 472 s wall at 2 jobs.
- **match on threads, kept workers, a key per step** (2026-11-11, perf/speed-rest; the dev subset, 2 jobs, `--render`, no cache, with other agents' suites on the machine: load 3–15). Every output equals m5's and m5-ft's on all 11 beats (352 files byte for byte, 33 JSON files apart from seconds and the run record, `log.txt` aside).
  - At 2c34390 (sp-base) and at the branch (sp-new, sp-new-ft), seconds a beat: analyze 35.9 / 39.7 / 34.7, melodic 3.1 / 1.9 / 1.3, match 37.1 / 29.0 / 22.4, fit-808 52.4 / 58.6 / 50.6, a beat 129.3 / 129.9 / 109.8; wall 781 / 758 / 647 s; CPU 1,387 / 1,802 / 1,545 s. The machine was shared, so only the steps measured apart below are firm.
  - match alone on v1-1, one process, three runs each: 38.3 s at 2c34390 and with one thread, 23.2 s on 4 (`REFDISSECT_THREADS`), at 57 s of CPU instead of 38, with the same `matches.json`.
  - beat_this and Basic Pitch on v1-1's stems: 1.75 and 2.3 s a call, 0.50 and 0.58 s from a worker kept running after its first call.
  - Peak physical footprint: a job 1.15 and 1.11 GB at 2c34390, 1.04 and 0.99 GB on htdemucs_ft at the branch; a kept beat_this worker 1.69–1.71 GB during a call and 0.66 GB between calls, a Basic Pitch worker 0.25–0.27 GB. The run's whole process tree peaked at 4.0 GB at 2c34390, 5.8 GB with the workers kept before torch's GPU cache was given back after each call (sp-new), and 4.7 and 4.6 GB after (sp-new2 and sp-new-ft, at the branch's last code; sp-new2's outputs equal m5's too, 130.0 s a beat, 759 s wall).
- **fit-808's loss on two threads, match's next block transformed ahead** (2026-11-18, perf/same-output-speed; the dev subset, 2 jobs, `--steps match,fit-808,plan,score` over m5's and m5-ft's other outputs, no cache; A, B, A, B back to back: spd-a1, spd-new, spd-a2, spd-new2, and the same with -ft). Every output equals spd-base's and spd-base-ft's (the code before, run first) on all 11 beats of each model in each run: 352 files byte for byte, 33 JSON files apart from their own tag in paths, seconds and the run record (`log.txt` aside).
  - Seconds a beat, medians over the 11 beats of both runs, before → after: fit-808 46.4 → 32.2 (htdemucs_ft 46.6 → 31.4), match 20.8 → 18.5 (20.2 → 18.4), the steps run 66.9 → 50.2 (66.6 → 50.4); wall 382 and 379 → 283 and 283 s (380 and 380 → 282 and 283 s).
  - v1-1 alone, one process: the fit 44.1 → 26.7 s (two runs each), a candidate 1.80 → 1.08 ms; match 15.4 → 12.7 s (three runs each).
  - Peak memory, v1-1 alone through `suite run` at one job (`/usr/bin/time -l`, the largest RSS of the run's processes, two runs each): 1.43 → 1.36–1.37 GB; there match took 15.1 → 12.3–12.6 s and fit-808 45.4 → 27.7–27.8 s. match alone holds a block's spectra ahead: peak RSS 921 → 990 MB.
- **fit-808's search, not changed.** Popsize 10 took the step 46.3 → 24.1 s a beat on the dev subset, popsize 15 35.3 s, and a warm start from the previous fit 24.0 s at popsize 10. None gave the same fit on any of the 11 beats: 808 note starts moved up to 0.088 ms, Detune by ±1 cent and the 808 fader by 0.1–0.2 dB. The search stays at popsize 20 and 150 generations.
- **pytest** (363 passed, 3 skipped, 2 expected failures): 307 s in one process (310 s at 0c58ba9); 94–96 s at `-n 4` with `--dist worksteal` (132 s with xdist's default scheduling); the fast loop, `-m "not slow"`, 303 tests in 22 s at `-n 4`. With the library store's 3 tests: 366 passed in 94 s at `-n 4`, and the fast loop 306 tests in 22 s. The `slow` marker is on 48 test functions, 62 test items with their parameters. CI runs `-n auto`: a job (setup and ruff included) took 3m50s on ubuntu and 4m40s on macOS (PR #2), 4m44s and 7m55s (PR #3), 2m51s and 2m14s, then 6m10s and 7m23s on main after each merge; in one process 7.4 and 12.6 min (PR #1's last run). GitHub's runners vary from run to run.

## The stages and their files

```
song ──separate──▶ stems/
stems ──analyze──▶ analysis.json, bass808.json, templates/
      ──melodic──▶ melodic.json, basicpitch/
      ──match────▶ matches.json
      ──fit-808──▶ synth808.json, 808 (synth).wav
      ──plan─────▶ plan.json, midi/ ──live-build──▶ the Live set

events.json (the truth) ──▶ evaluate ◀── estimates from analysis.json and from plan.json
                                │
                                └──▶ scores.json, scores-<tag>.json
```

| step | writes | what replica mode changed |
|---|---|---|
| `separate` | `stems/*.wav`, `separation.json` | Seeded runs: seed 0 and one shift give byte-identical stems on one device. `separation.json` names the model, seed, shifts, device, package versions and the input's hash. |
| `analyze`: grid | `analysis.json` `grid` | beat_this's beats and downbeats decide the octave, the first bar line and the meter. The comb's phase moves onto the attacks. Swing per 8th and 16th, and a tempo map where the beats drift more than 10 ms. |
| `analyze`: drums | `analysis.json` `templates`, `events`, `layers`; `templates/` | Templates where sounds start, one per sound, then a residual pass. Every moment is fit with every template: layers, flams, rolls, pitched copies. Each view is fit right after its main. Each hit counted once. |
| `analyze`: 808 | `bass808.json`; `analysis.json` `notes_808`, `tuning` `808`; `cache/` | Notes read as transpositions of the song's own 808, to the cent. A note ends where the 808 falls silent, and a 9 dB rise attacks one. The 808's tuning is its template's settled pitch, read on the notes that reach past the template where its own notes never settle. |
| `melodic` | `melodic.json`, `basicpitch/` | New: Basic Pitch's notes per tonal stem, and chords with the 808 as their bass. |
| `match` | `matches.json` | Snare and hat bands at any pitch, to a quarter cent (the speckle index). Transpose and Detune per entry. Library layers are searched. A file that peaks under −60 dBFS is never a match, and a band whose five best sounds tie names none of them. |
| `fit-808` | `synth808.json`, `808 (synth).wav`, `templates/808.npy`; `cache/` | Fitted on the template's notes. The one-shot settles at the template's settled pitch and follows the template's own periods until its drop has settled, laid out as the template is (m4). |
| `plan` | `plan.json`, `midi/` | Pads on evidence: hits, a clean template, a close match or a place in the backbone; a residual sound must recur bar to bar. The backbone first, and each strike played once. Pads play their match's Transpose and Detune, each at a Volume of its own, read where the stems hold its sound, the loudest at 0 dB (m4). Every fader lower where the mix with the stems it does not replace would peak over −6 dBTP, the cut added to `headroom_db` (`fit_ceiling`, since 2026-11-29; [01](01-pipeline.md#plan)). A drum note starts as much before `t_attack` as its pad's sample takes to attack, and 1 ms earlier where Live starts it late, as it cuts its pad's sounding hit (m5). The 808 plays its written pitches with Transpose, Detune and, with slides on, Glide; a note that restarts the voice of its pitch starts 1 ms earlier too (m5), and under Glide one that takes over the one voice in its release, at any pitch (since 2026-11-18). A muted MIDI track per tonal stem; the grid's meter, in whole bars of it (m5); locators on bar lines. By default (since 2026-11-18; `--no-chokes` turns it off), the hat pads in one choke group where the drum stem shows the open hats cut. With `--live-sr 48000` (off by default: on the suite it makes the balance within each stem group worse), the levels and renders play each pad through Simpler's resampler at that device rate. With `--align-bar1` (off by default), moved later onto Live's bars where the grid's first bar line lies more than 20 ms from 0 s: notes, the stems' clips, locators and the end alike, recorded under `align_bar1` ([01](01-pipeline.md#bar-1-on-request)). |
| `live-build` | the Live set | Detune and Volume per pad, the Volume as a number, read back; a pad's choke group; the 808's one-shot, Detune, Glide Mode, Glide Time and voices. Snap off, the 808's filter off and its release sent; each pad's file copied under a name of its content and read back; Live's time signature from the plan, and a locator Live moves deleted (m5). Built and recorded with its calls on four m5 plans and PIRAMIT's ([07](07-building-in-live.md)). Now the plan as a blueprint, built by `build_from_blueprint`, files loaded by path, pads One-Shot with their filter off: run end to end in Live on 2026-11-14 and recorded equal to the build before it, `--direct`, which went on 2026-11-16. |
| `suite run` | `scores.json`, `scores-<tag>.json` | Strict scores of the analysis and of the plan against the truth's `events.json`. Nothing kept or read back unless `--cache`. |

Each step is described in [01](01-pipeline.md), the 808 voice in [05](05-808-synthesis.md), the build in [07](07-building-in-live.md).

### analysis.json

- `source`: the stems and their duration; with the 808 reader's result read back, `cached` names the file it came from.
- `grid`: `bpm`, `beats_per_bar`, `beat_unit`, `phase` (the first bar line, s), the octave taken from the tracker and why, `phase_correction_ms`, `swing`, `tempo_map`, `downbeat` (`ambiguous` when unsure), `warnings`, `offsets_by_beat`.
- `tuning`: per stem, and their median. `808` is the 808's own tuning: its template's settled pitch over the nearest MIDI note, in semitones. `808_agreement` (0–1) says how well the notes' settled pitches agree on one offset from equal temperament.
- `templates`, per sound:
  - `role_guess` and `band`;
  - `attack_s`: where the sound starts in its window;
  - `same_sound_as`: a view of another sound, found in another band;
  - `found`: `grid` (a place in the beat) or `residual` (the residual pass);
  - `detected_hits`, and `clean`: the share of its own hits at NCC 0.8 or more.
- `events`, per sound, each hit:
  - `t`, 5 ms into the matched window;
  - `t_attack`, where it attacks: the template's `attack_s` after the window start, sooner for a pitched copy by as much as Simpler plays it faster;
  - `ncc`, and `gain`: its coefficient in the joint fit, the hit's level;
  - `source`: `matched`, or `layer` for a hit found under another sound, with `under`, the template it was under;
  - `semitones` for a pitched copy, `flam_of` for a grace note.
- `layers`: the joint fit's record. It lists the templates left out as composites, the merged ones with their offset, the echoes, the tones, what each template holds, the pair offsets, the pitched copies, and each template's usual gain and null. There is no separate `layers.json`.
- `notes_808`: `bass808.json`'s notes as the plan reads them:
  - `t`, `t_attack`, `end`;
  - `pitch`: the MIDI note written;
  - `midi_float`: the pitch heard;
  - `midi_settled` and `cents`;
  - `slide`, `peak`, `glide`, `flags`.
- `bars` and `sections`.

### The other files

- **bass808.json**: the 808's template and its notes.
  - The template: `hz`, `midi`, `root_midi`, `tuning_cents`; `method`, how its settled pitch was read (`qifft_<from>_<to>ms`, the QIFFT of the sustain, `_falling` where the drop still falls there; `drop_fit`, the asymptote of its fitted drop; `qifft_tail`, the QIFFT of its last 300 ms; `notes_<from>_<to>ms`, read on the notes that reach past it); the onsets it was learnt from; its pitch curve.
- **melodic.json**: per tonal stem, the notes (pitch, cents, beats, velocity) and the stem's tuning, and the chord segments. Where other, piano or guitar plays one loop all song, its `loop` (period, pattern, filled and kept bars, and the notes plan plays instead); per stem a held layer under it in `sustained` (its bars, notes and sound, on a track of its own in the plan). `basicpitch/` keeps the model's notes and posteriorgrams.
- **matches.json**, per template:
  - `role`, `matched_in_band`, `same_as`;
  - `search`: `speckle` or `semitones`;
  - `top`: the five best entries, each with `semitones` (fractional), `transpose` (whole semitones), `cents` (`detune_cents` is the same number under Simpler's name), `ncc` and `lag_ms`;
  - `margin`, `per_hit`, `null_test_db`, `verdict`;
  - `layers` and `layer_search`: a second sound and why it was or was not accepted;
  - `source` and `kick_source`, with `--kick-sources`;
  - `tied_band`, for a template matched in its own band: the band passed over, whose five best sounds tie, and the NCC of its first and fifth.
- **synth808.json**: the voice's parameters, and the pitch the one-shot was rendered at.
  - `pitch_hz` is that pitch. `pitch_from` names it: the measuring method, `fit` or `agree`.
  - `measured_hz` is the template's pitch, and `fit_vs_measured_cents` how far the fit's own pitch lies from it.
  - `fit`: the loss and the search's seconds; `cached` names the file a fit was read back from.
  - `pitch_track`: how the one-shot follows the template's periods (`periods`, `followed`, `until_s`, `settled`, `pooled`, `attack_scale`, `start_ms`, `quiet_ms`, `attack_ms`, …), null where it is the fitted voice.
  - `compare`: `synth`, the fitted voice against the reference; `tracked`, the one-shot laid out as the template.
- **cache/** (by default for the `analyze` and `fit-808` commands, in the work folder; in each suite beat only with `--cache`): the 808 reader's results with their log lines, and the 808 fits, each under a hash of what decides it (`cache.py`: the inputs' samples, the settings, numpy's, scipy's and soxr's versions, the `.py` files of the step as the process loaded them: `bass808.py` and the 12 files it reaches for the reader, `synth808.py` and the 13 it reaches for a fit, of the package's 38).
- **plan.json**:
  - `tempo`, `beats_per_bar` and `beat_unit` (the grid's meter), `length_beats` (whole bars of it), `stems`, `locators`, `levels` (with `mix_true_peak_db` and `ceiling_db`);
  - `tracks.drums`: `pads` (note → template, file, `transpose`, `detune_cents`, `volume_db`, `vol_vel`, NCC, verdict, role, and `file_db` for a file that peaks over full scale: the scale its copy plays at) and `notes`;
  - `tracks.808`: `notes`, `sample` (the one-shot's name in the User Library, with its digest), `sample_path`, `transpose`, `detune_cents`, `vol_vel`, `tuning_cents`, `heard_cents`, `slides` (every glide), and with Glide on `voices`, `glide_mode` and `glide_time_ms`;
  - `tracks.melodic`: a muted track per tonal stem.
- **events.json** (schema `refdissect.events/1`) holds a truth or an estimate in one form, so one scorer reads both.
  - A scenario writes the truth (`kind: "truth"`):
    - the grid (`time`);
    - every drum hit (`sound`, `t`, `t_attack`, `gain`, `velocity`, `layer_of`, `flags`);
    - every 808 note (`t`, `t_attack`, `end`; `midi`, the pitch it sounds at, cents included; `midi_settled`, the pitch it settles to; `glide`);
    - the melodic notes (`layer`, `t`, `end`, `midi`, `cents`, `velocity`) and the chords (Harte labels);
    - every sound (`role`, `path`, `sha256`, `semitones`, `cents`, `attack_s`).
  - `evaluate.estimate_from_analysis` and `evaluate.estimate_from_plan` build estimates (`kind: "estimate"`) in the same form. `evaluate.validate` checks a file, and `evaluate.save_events` writes one.
- **scores.json**, per beat and tag: the analysis's and the plan's scores, each step's status (`run`, `reused`, `reused_stale`, `skipped`), `cache` and `cached` (the results read back), the seconds per step and the problems. `scores-<tag>.json` holds the means per scenario, and counts the beats that read each result back.

All of these but the scores hold note times or library file names, and all of them stay in the work folder ([09](09-data-and-copyright.md)). The scores' means per scenario are what `scripts/export_results.py --suite` publishes.

## How it is scored

[03](03-calibration.md) has the details. In short:
- **Strict.** Truth and estimate both time a hit where its sound attacks (`audio.attack_time` in its role's band), and no offset is removed. A hit counts within 20 ms.
- **Two levels.** The analysis is scored from `analysis.json` and `matches.json`. The plan is scored from `plan.json` as `render.py` plays it: each pad's sample at its Transpose and Detune, one voice per pad, and the 808's one-shot per note, released as Live releases it (m5).
- **Drums.** Each estimated sound plays the truth sound it scores best on. A truth sound's F1 pools the hits of every estimated sound that plays it, so a hit played twice is a false hit. A pitched copy or a layer is a sound of its own.
- **Means.** Over a scenario's beats, then over the 22 scenarios.

## What each stage measured

Means over the 22 scenarios of calibration v2. Columns are tags: `base` = base-htdemucs (60f0832), `m1` = after the rhythm and melodic steps (7356f38), `m2g` = after the four lanes and the merge's fixes (d576ff2), `m3` = after five fixes of 2026-10-29 (968542a), `m4` = after all seven, m3 plus a level per pad and the 808 one-shot on its template's periods (0374182), `m5` = m4 with the fixes of the first live check (e08d786), `base-ft`, `m2g-ft`, `m3-ft`, `m4-ft` and `m5-ft` the same code on htdemucs_ft stems. A cell is "analysis / plan" where both exist, and "–" where that tag's scorer had no such score or the step did not run.

| | base | m1 | m2g | m3 | m4 | m5 | base-ft | m2g-ft | m3-ft | m4-ft | m5-ft |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **End to end** | | | | | | | | | | | |
| drum hits and 808 onsets, F1@20 | 0.368 / 0.282 | 0.396 / 0.311 | 0.886 / 0.667 | 0.888 / 0.876 | 0.888 / 0.876 | 0.888 / 0.876 | 0.417 / 0.324 | 0.898 / 0.700 | 0.900 / 0.902 | 0.900 / 0.902 | 0.900 / 0.902 |
| **Grid** (beat_this, m1; the plan's meter, m5) | | | | | | | | | | | |
| beats, F (70 ms) | 0.715 / 0.920 | 0.962 / 0.962 | 0.962 / 0.962 | 0.962 / 0.962 | 0.962 / 0.962 | 0.962 / 0.962 | 0.686 / 0.936 | 0.962 / 0.962 | 0.962 / 0.962 | 0.962 / 0.962 | 0.962 / 0.962 |
| downbeats, F | 0.637 / 0.823 | 0.939 / 0.892 | 0.939 / 0.892 | 0.939 / 0.892 | 0.939 / 0.892 | 0.939 / 0.924 | 0.614 / 0.839 | 0.939 / 0.892 | 0.939 / 0.892 | 0.939 / 0.892 | 0.939 / 0.924 |
| meter right | 0.91 / 0.91 | 0.95 / 0.91 | 0.95 / 0.91 | 0.95 / 0.91 | 0.95 / 0.91 | 0.95 / 0.95 | 0.91 / 0.91 | 0.95 / 0.91 | 0.95 / 0.91 | 0.95 / 0.91 | 0.95 / 0.95 |
| tempo in the right octave | 0.89 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 |
| **Drums** (discovery and the joint fit, m2g; the kick view and the pad gate, m3) | | | | | | | | | | | |
| all drum sounds, F1@20 | 0.397 / 0.283 | 0.431 / 0.319 | 0.880 / 0.612 | 0.883 / 0.868 | 0.883 / 0.868 | 0.883 / 0.868 | 0.470 / 0.354 | 0.893 / 0.648 | 0.895 / 0.898 | 0.895 / 0.898 | 0.895 / 0.898 |
| kick | 0.247 / 0.182 | 0.305 / 0.201 | 0.872 / 0.845 | 0.882 / 0.871 | 0.882 / 0.871 | 0.882 / 0.871 | 0.581 / 0.637 | 0.927 / 0.919 | 0.935 / 0.925 | 0.935 / 0.925 | 0.935 / 0.925 |
| snare | 0.695 / 0.493 | 0.801 / 0.600 | 0.961 / 0.813 | 0.961 / 0.935 | 0.961 / 0.935 | 0.961 / 0.935 | 0.556 / 0.319 | 0.891 / 0.816 | 0.891 / 0.919 | 0.891 / 0.919 | 0.891 / 0.919 |
| hat | 0.508 / 0.549 | 0.504 / 0.569 | 0.859 / 0.845 | 0.860 / 0.861 | 0.860 / 0.861 | 0.860 / 0.861 | 0.626 / 0.589 | 0.913 / 0.916 | 0.913 / 0.919 | 0.913 / 0.919 | 0.913 / 0.919 |
| open hat | 0.326 / 0 | 0.303 / 0 | 0.979 / 0.043 | 0.980 / 0.981 | 0.980 / 0.981 | 0.980 / 0.981 | 0.324 / 0.006 | 0.993 / 0.022 | 0.993 / 0.993 | 0.993 / 0.993 | 0.993 / 0.993 |
| kick timing, median (p90), analysis | +16.6 (20.9) ms | +17.7 (22.0) ms | 0.0 (6.1) ms | +0.1 (5.3) ms | +0.1 (5.3) ms | +0.1 (5.3) ms | +2.0 (7.6) ms | −0.5 (3.4) ms | −0.5 (3.3) ms | −0.5 (3.3) ms | −0.5 (3.3) ms |
| snare timing | −6.4 (8.3) ms | −6.0 (7.7) ms | +0.8 (3.2) ms | +0.8 (3.2) ms | +0.8 (3.2) ms | +0.8 (3.2) ms | −6.1 (8.0) ms | +0.3 (3.8) ms | +0.3 (3.8) ms | +0.3 (3.8) ms | +0.3 (3.8) ms |
| hat timing | +1.1 (3.4) ms | −0.5 (2.9) ms | −0.4 (3.3) ms | −0.4 (3.3) ms | −0.4 (3.3) ms | −0.4 (3.3) ms | +0.2 (2.2) ms | −0.3 (1.7) ms | −0.3 (1.7) ms | −0.3 (1.7) ms | −0.3 (1.7) ms |
| kick timing, median (p90), plan | +9.6 (12.7) ms | +9.8 (12.6) ms | +2.1 (7.9) ms | −0.3 (5.6) ms | −0.3 (5.6) ms | −0.3 (5.6) ms | +3.2 (6.8) ms | +1.9 (3.4) ms | −0.6 (2.2) ms | −0.6 (2.2) ms | −0.6 (2.2) ms |
| sounds that play no truth sound, per beat | 0.16 / 0.05 | 0.16 / 0.05 | 1.96 / 0.71 | 1.96 / 0.05 | 1.96 / 0.05 | 1.96 / 0.05 | 0.18 / 0.02 | 1.95 / 0.32 | 1.98 / 0.02 | 1.98 / 0.02 | 1.98 / 0.02 |
| **808** (bass808, m2g; silences and the settled pitch, m3; the one-shot on its template's periods, m4) | | | | | | | | | | | |
| onsets, F1@20 | 0.270 / 0.303 | 0.270 / 0.303 | 0.935 / 0.935 | 0.935 / 0.935 | 0.935 / 0.934 | 0.935 / 0.934 | 0.207 / 0.214 | 0.944 / 0.944 | 0.944 / 0.944 | 0.944 / 0.944 | 0.944 / 0.944 |
| notes, F1 (50 ms, 50 cents) | 0.278 / 0.229 | 0.278 / 0.229 | 0.936 / 0.926 | 0.936 / 0.921 | 0.936 / 0.934 | 0.936 / 0.934 | 0.173 / 0.146 | 0.924 / 0.910 | 0.924 / 0.910 | 0.924 / 0.934 | 0.924 / 0.934 |
| notes, F1 (20 ms, 50 cents) | 0.160 / 0.159 | 0.160 / 0.158 | 0.911 / 0.901 | 0.911 / 0.896 | 0.911 / 0.909 | 0.911 / 0.909 | 0.102 / 0.092 | 0.913 / 0.896 | 0.913 / 0.896 | 0.913 / 0.920 | 0.913 / 0.920 |
| pitch, median abs error | 55.3 / 69.8 cents | 55.3 / 69.8 cents | 6.0 / 7.7 cents | 6.0 / 8.3 cents | 6.0 / 4.5 cents | 6.0 / 4.4 cents | 72.9 / 78.5 cents | 12.1 / 13.9 cents | 12.1 / 13.6 cents | 12.1 / 9.6 cents | 12.1 / 9.6 cents |
| written note right | – | – | 0.947 | 0.970 | 0.970 | 0.970 | – | 0.937 | 0.959 | 0.959 | 0.959 |
| onset timing, median (p90), analysis | −4.1 (37.1) ms | −4.1 (37.1) ms | +1.4 (8.0) ms | +1.4 (8.0) ms | +1.4 (8.0) ms | +1.4 (8.0) ms | −3.3 (37.4) ms | +1.4 (7.0) ms | +1.4 (7.0) ms | +1.4 (7.0) ms | +1.4 (7.0) ms |
| **Identification** (match v2, Detune per pad; plan only) | | | | | | | | | | | |
| truth sounds a pad plays with their own file | – | – | 0.574 | 0.839 | 0.839 | 0.839 | – | 0.641 | 0.898 | 0.898 | 0.898 |
| largest pitch error of such a pad | – | – | 0 cents | 0 cents | 0 cents | 0 cents | – | 0 cents | 0 cents | 0 cents | 0 cents |
| **Melodic** (Basic Pitch and chords, m1; 4 beats) | | | | | | | | | | | |
| notes, F1 (50 ms, 50 cents) | – | 0.630 | 0.630 | 0.630 | 0.630 | 0.630 | – | 0.635 | 0.635 | 0.635 | 0.635 |
| chords, majmin | – | 0.888 | 0.977 | 0.977 | 0.977 | 0.977 | – | 0.979 | 0.979 | 0.979 | 0.979 |
| **Levels** (plan, rendered; a level per pad, m4; one voice per pad and the 808's release, m5) | | | | | | | | | | | |
| median abs distance from a perfect kit | 7.18 dB | 7.19 dB | 3.67 dB | 4.09 dB | 1.25 dB | 1.20 dB | 3.81 dB | 3.21 dB | 3.70 dB | 1.23 dB | 1.15 dB |
| median abs balance | 4.15 dB | 3.82 dB | 2.25 dB | 3.03 dB | 0.55 dB | 0.51 dB | 2.67 dB | 1.98 dB | 2.84 dB | 0.50 dB | 0.48 dB |
| the 808 against the kit | +0.09 dB | +0.09 dB | −1.95 dB | −1.98 dB | −1.87 dB | −1.87 dB | +0.96 dB | −2.23 dB | −2.24 dB | −2.01 dB | −2.01 dB |
| **Seconds per beat** (jobs) | 190 (3) | 90 (2) | 142 (2) | 113 (2) | 57 (4) | 6 (4) | 203 (3) | 141 (2) | 128 (4) | 57 (4) | 4 (4) |

m3's and m3-ft's seconds are m3a's and m3a-ft's, which ran every step at 6d1a206, the same code but for the pad-files round (match only); m3a-ft ran at 4 jobs. m4's and m4-ft's cover fit-808, plan and score only, the steps they ran, so they compare with no other column; m5's and m5-ft's cover plan and score only. The exports give m4's plan note F1@20 as 0.9095 and m4-ft's note F1@50 as 0.9345; from the beats' counts their means over scenarios are 0.9094 and 0.9344. m2g's levels are under linear velocities; m2g-vel, the same plans under Live's velocity law, scored 3.67 and 2.24 dB and the 808 −1.97 dB (htdemucs_ft 3.21, 1.98 and −2.24).

- **The grid** changed in m1 and is unchanged since. The four lanes did not touch it.
- **The 808** changed only in its lanes. Its numbers are the same in m2 and m2g; m3 reads the settled pitch on the notes where a template's drop never settled, and ends notes at a silence ([01](01-pipeline.md#808-notes-bass808transcribe)).
- **Chords** rose from m1 to m2g because melodic now reads the new 808 notes as the chords' bass. m3 changes no chord or melodic number.
- **Kick timing on htdemucs_ft** was already near 0 before (base-ft +2.0 ms). On htdemucs drums a kick's body comes 26 ms after its click, as the rest of the kick goes to the bass stem, and the old templates timed kicks on their body.
- **Levels under Live's velocity law.** m2g-vel and m2g-ft-vel (`suite-m2g-vel.json`, `suite-m2g-ft-vel.json`) ran plan and score again on m2g's and m2g-ft's other outputs, with velocities from Live 12.4.6's law at "Vol < Vel" 35 %: 3.67 and 3.21 dB from a perfect kit, balance 2.24 and 1.98 dB, the 808 −1.97 and −2.24 dB; every other number is unchanged. With v/127 velocities, Live would have played m2g's plans 9.30 dB from a perfect kit and m2g-ft's 9.59 dB (computed from the law: pads at 45 %, the 808 at 35 %).
- **m2 and m2-ft** (`suite-m2.json`, `suite-m2-ft.json`) measured the first merge (73c6d3a), before five merge fixes: drums 0.847 / 0.600, open hat 0.901, and pads up to 300 cents off pitch (producer-2; drum_pitch-2: 30 cents). For that last number `suite-m2.json` gives 7.5 cents, a mean over scenarios of each beat's largest error.
- **m3 and m3-ft** (`suite-m3.json`, `suite-m3-ft.json`) measured the first five fixes of 2026-10-29, below. Against m2g-vel (m2g-ft-vel), no drum role of any scenario fell by more than 0.005, at analysis or plan level, and rhythm, melodic and chords are unchanged. Worse: the plan's levels and the plan's 808 on bass_low-1 (both resolved at m4); the plan's snare p90, 3.04 → 3.45 ms (2.91 → 3.60) over the 20 scenarios m2g-vel times a plan snare in (producer-1's snare, now played by a pad, carries the analysis' 41.8 ms p90); the analysis' hat p90, 3.329 → 3.337 ms; htdemucs_ft's extra sounds at analysis level, 1.955 → 1.977 a beat. False hits fell 23.0 → 9.6 a beat in the plan (10.2 → 3.7), and 42.4 → 41.7 at analysis level (35.23 → 35.15), but rose on single beats: v1-2 6 → 9, drum_pitch-2 4 → 5 (producer-2 4 → 9, rare-1 2 → 3).
- **m4 and m4-ft** (`suite-m4.json`, `suite-m4-ft.json`) measured the merge of the last two fixes, levels/pads (3bd2f9b) and glide/808 (0268f40), at 0374182: fit-808, plan and score over m3's other outputs, all 48 beats, `--render`.
  - Every analysis number, every drum note and pad but its Volume, and every melodic track equal m3's. Every 808 number equals glide/808's own tag (g8-f1), and every one-shot is the same, byte for byte.
  - Against m3 (m3-ft): plan levels 4.09 → 1.25 dB from a perfect kit (3.70 → 1.23), balance 3.03 → 0.55 dB (2.84 → 0.50); plan 808 note F1@50 0.921 → 0.934 (0.910 → 0.934), median error 8.3 → 4.5 cents (13.6 → 9.6). The two regressions of m3 are resolved.
  - Against levels/pads alone (lv-f3), the new one-shot moved 109 of 227 pad Volumes (102 of 229), by up to 1.7 dB (0.6), and the drum fader on 8 beats (9): a kick is read under the plan's own 808.
  - Worse than m3: plan strict F1@20 0.8757 → 0.8756, from swing58-1's 808 notes at 19.94–20.10 ms; full's 808 notes 0.890 → 0.851 (0.910 → 0.890); producer's median 808 error 6.8 → 8.2 cents (15.2 → 21.1); the kick against the snare on 2 of 42 beats (6 of 43); the 808's balance ([Known limits](#known-limits)).
- **m5 and m5-ft** (`suite-m5.json`, `suite-m5-ft.json`) measured the merge of live/build at e08d786: plan and score over m4's other outputs, all 48 beats, `--render`. Its 96 plans equal the branch's own (lb-5, lb-5-ft).
  - Better: distance from a perfect kit 1.247 → 1.198 dB (1.231 → 1.152), balance 0.552 → 0.512 dB (0.497 → 0.476); the plan's meter right 0.909 → 0.955 and its downbeat F 0.892 → 0.924 on both models, meter34 planned in 3/4 over 54 beats (56 in 4/4 before); the 808's onset error median 1.360 → 1.355 ms (1.435 → 1.433), its median error 4.47 → 4.42 cents (9.65 → 9.63). Per role against the kit, kick −0.96 → −0.84 dB (−0.08 → −0.04), snare −0.17 → +0.04 (−0.80 → −0.75), hat −1.10 → −0.90 (−0.69 → −0.57), crash −0.25 → −0.05 (−1.26 → −1.16), and on htdemucs_ft the open hat −0.83 → −0.72. bass_low went 2.55 → 0.67 dB from the kit (bass_low-2's drum fader −23.9 → −20.5 dB).
  - The same: every analysis number, every F1 of the plan, and each drum role's timing median and p90 within 0.01 ms.
  - Worse: the distance from the kit in 10 (7) scenarios, dynamics by 0.90 dB (1.27 → 2.16) and the others by 0.12 dB at most (0.045); balance in 11 (6), by up to 0.23 dB (0.08), full 0.94 → 1.17 (1.33 → 1.41) and flams 0.22 → 0.40; per role clap +0.60 → +0.70 (+1.58 → +1.73), tom +0.57 → +0.67 (−0.74 → −0.84), rim +0.64 → +0.84, open hat −0.09 → +0.15 dB; htdemucs_ft's 808 onset p90 7.0389 → 7.0393 ms. On dynamics-2 (0.34 → 2.03 dB) the drum track at unity plays 1.3 dB quieter with its pads on one voice (79 hits cut), so the RMS match raises its fader −23.5 → −22.2 dB and its snare and hats sit 2.0–2.4 dB over the kit.
  - Of the 34 (32) beats whose distance from the kit moved, 17 (12) moved with one voice per pad and 28 (25) with the 808's release and restart, some with both, none with the meter.
  - In Live: four of these plans (v1orig-3, meter34-1, bass_low-1, dynamics-1) are those the second live check built and recorded ([In Live](#in-live)); the other 92 are not built.
- **g1 and g1-ft** (`suite-g1.json`, `suite-g1-ft.json`) measured the 808's slides with `--slides` at ac77c43: every step, all 48 beats, `--render`, no cache (below). Slides are off by default, and off, the reader's notes equal m5's on all 96 beat runs (replayed in memory; no slides-off run of every step at this code), so m5 and m5-ft stay the default's numbers.
- **fs-1 and fs-1-ft, fs-3 and fs-3-ft** measured two rows of the open table on all 48 beats, `--render`, over m5's (m5-ft's) analysis, melodic and fit-808 outputs; match, plan and score run at the new index (fs-1, a728d88), then plan and score over fs-1's matches at the code that scales a file's copy (fs-3, 9b88702).
  - **A new index** (`index-library` again, 2026-11-11, 52 s, written beside the old one under a new name): 8,853 entries, the old index's 8,854 less its one silent file (−432 dBFS); every other entry's audio and spectra the same, byte for byte, in the same order. match wrote the same `matches.json` as with the old index on all 96 beat runs (fs-0, fs-0-ft: the old index at this code), and as m5's. Its time went 29.59 → 29.30 s a beat on htdemucs_ft (fs-0-ft → fs-1-ft, 2 jobs, the machine shared with other runs: not a controlled timing). The suite's own `library.npz` was not replaced then; it is that index now (below).
  - **Files over full scale.** 7 of the 227 pads of the m5 plans (8 of 229) play a float file that peaks over full scale, +1.3 to +7.3 dBFS, on 5 (6) beats: producer-2, tempo95-2, v1orig-3, v1orig-4 and v1orig-5 (melodic-2, producer-2, tempo72-2, v1orig-3, v1orig-4 and v1orig-5). Live plays such a file without clipping it (v1orig-3's, in the live check), and the levels read each file at its own level, so the drum fader had made up for it; but its Simpler, pad and the Drum Rack carried peaks over full scale ahead of the fader. Those pads now carry `file_db` (−1.3 to −7.3 dB), their Volumes rise by as much as 0 dB allows and the drum fader takes the rest (0.6 to 7.3 dB up, every other pad's Volume as much down), and the build plays a copy scaled so. Each pad's fader + Volume + `file_db` stays m5's, and every score of all 48 beats equals m5's (m5-ft's), value for value (fs-3). Read with the scaled file instead (fs-1, fs-2), the Volumes' rounding moved those 5 (6) beats by up to 0.1 dB either way against the kit, the distance 1.198 → 1.197 dB (1.1516 → 1.1523): that version was not kept.
- **gr-1 and gr-1-ft** (`suite-gr-1.json`, `suite-gr-1-ft.json`) measured the grittier 808 voice (`--grit`, feat/808-grit, 2026-11-11): fit-808, plan and score over m5's (m5-ft's) other outputs, all 48 beats, `--render`, no cache, 2 jobs ([05](05-808-synthesis.md#a-grittier-voice)). It is off by default, so m5 and m5-ft stay the default's numbers; without `--grit` the code takes the plain voice's path (checked on bass_low-1 and v1-2: the same parameters and loss as m5, the one-shot within the WAV's 24-bit step of m5's).
  - Better: harmonics 6–12 within 3 dB of the template's on 45 of 48 beats (21) [44 of 48 (24)], median 3.5 → 1.4 dB [3.05 → 1.4]; log-mel distance 12.3 → 8.9 dB [11.3 → 8.8]; the distance from a perfect kit 1.198 → 1.173 dB; the 808's median \|cents\| 4.42 → 4.41 [9.63 → 9.39].
  - The same: the glide (the plain fit's drop; the one-shot's read pitch a median 0.1 cents from the plain one-shot's over 50–300 ms), every analysis number, drum F1, plan 808 note F1@50 on htdemucs.
  - Worse: the kick against the kit −0.84 → −0.89 dB [−0.04 → −0.17], its balance −0.81 → −1.19 dB, the snare +0.04 → +0.35 dB; the distance from the kit in 9 [13] of 22 scenarios, by up to 0.74 dB (swing66; tempo95 0.73); the settled pitch 3.66 → 3.77 cents [6.89 → 7.14]; on htdemucs_ft the distance from the kit 1.152 → 1.193 dB, balance 0.476 → 0.551 dB and 808 note F1@50 0.9345 → 0.9342 (bass_low).
  - fit-808 took 85.5 s a beat (the plain search, then 39 s for the second), 2,070 s wall for the 48 beats at 2 jobs.
- **f808-3 and f808-3-ft** measured the 808's fader matched per note (plan/808-fader-as-scored, 2026-11-18): plan and score over m5's (m5-ft's) other outputs, all 48 beats, `--render`, against f808-base2 and f808-base2-ft, the same run at main's 011cc20, where choke groups are on by default (equal to m5's and m5-ft's but for producer-1 on htdemucs, whose open hat moved −2.04 → −1.99 dB from the kit). The fader puts the 808 where the bass stem holds it at each note's attack: the 808 band over 50 ms from the attack `estimate_from_plan` gives the note, the median over the notes (`live.level_808`), as `evaluate.level_scores` reads the 808 ([10](10-roadmap.md#done-in-replica-mode)).
  - Better: the 808 against the kit −1.87 → −0.29 dB [−2.01 → −1.48], closer in 19 [17] of 22 scenarios and on 37 [27] of 48 beats; the distance from a perfect kit 1.198 → 1.097 dB [1.152 → 1.110].
  - The same: every drum sound's level, balance within each group (0.598 [0.372] dB), and every score that is not a level, on all 96 beat runs.
  - Worse: balance across both groups on htdemucs, 0.5120 → 0.5131 dB (htdemucs_ft better, 0.4761 → 0.4705), the 808's own +2.50 → +4.06 dB [−0.14 → +0.36] (it is levelled against the bass stem, the drums against a drum stem further under its truth); the 808 further from the kit on the low-bass scenario, drum_pitch and producer [the low-bass scenario, layers, melodic, producer, v1orig], by up to 0.35 dB [0.80]; full's balance 1.17 → 1.56 dB [1.41 → 1.64]; on htdemucs_ft producer's distance from the kit 1.00 → 1.29 dB, tempo95's 0.45 → 0.62.
  - Read only on the notes clear of the plan's kick hits (none within 50 ms; at least 3, else every note, as on 16 [33] of 48 beats; f808-kc), the 808 sat −0.67 dB [−2.13] from the kit, mean size over scenarios 0.84 dB [2.19], and the two scenarios it overshoots on htdemucs moved +0.32 → +0.27 and +0.81 → +0.86 dB. Its readings at kicks hold part of the kick, but so does the kit level (the bass stem's RMS), so the fader reads every note.
  - Read under the per-note 808, the kicks read lower and the other pads rose over the kit (f808-1: hats +1.65 dB, snares +1.61; 1.198 → 1.94 dB from a perfect kit [1.152 → 1.295]), so a kick is still read under the 808 at its RMS-matched level.

**The first five fixes of 2026-10-29**, each on a branch of its own from 22e132a, measured there against m2g-vel (m2g-ft-vel), then merged; m3a ran every step of the merged code (6d1a206), and m3 the last round on top of it:
- **The pad gate** (fix/pad-gate, `live.py`; plan level, in memory on m2g-vel's analyses, render included: the harness gave the suite's own plan scores exactly on 4 code and tag pairs). Pads on evidence, the backbone first, each strike once, each note early by its sample's attack: plan drums 0.612 → 0.866 (0.648 → 0.898), open hat 0.043 → 0.980 (0.022 → 0.993), snare 0.813 → 0.935, false hits 23.0 → 10.3 a beat (10.2 → 3.7); levels 3.67 → 4.16 dB (3.21 → 3.79).
- **The kick view** (fix/kick-view, `layers.py`; re-fit in memory on m2g-vel's templates and stems, which reproduced every stored score, and the suite with render on the 16 (6) beats whose hits or plans change). A view right after its main, a merge's survivor by clean hits within one band, hand-offs at a tenth, no probe under an echo: analysis drums 0.880 → 0.883 (0.893 → 0.895), kick 0.872 → 0.882 (0.927 → 0.935), kick p90 6.13 → 5.28 ms.
- **The 808** (fix/808, `bass808.py`; `written()` replayed on inputs captured on all 96 beat runs, and analyze, fit-808, plan and score in a scratch folder on the changed beats). Notes end at a silence and start on their rise; the settled pitch read on the notes: written note right 0.947 → 0.970 (0.937 → 0.959), plan 808 note F1@50 0.926 → 0.921.
- **Speed** (fix/speed; tag fx-speed-2 at its own code, every step run, no cache). The 808 fit's filter, window and time axis made once; each of the 808 reader's fits made once; match's windows searched together; results kept by the `analyze` and `fit-808` commands, and by `suite run` only with `--cache`. Every output identical to m2g-vel's on 48 of 48 beats and to m2g-ft-vel's on the 8 htdemucs_ft beats run. A beat 140.3 → 112.0 s at the merged code, the mean over the 48 beats (m3a; 141.9 → 112.6 s over scenarios, [The suite](#the-suite)).
- **Pad files** (m3fix/pad-files, `library.py` and `pipeline.match`; match, plan and score run again over m3a). A silent file is never a match, a tied band names no sound: no pad plays a file under −60 dBFS (1 of 227 → 0; 1 of 229 → 0), plan levels 4.21 → 4.09 dB (3.79 → 3.70) against m3a. On htdemucs_ft full-1's balance went 1.17 → 3.14 dB: with its true kick at its kit level, the drum fader rose 6.7 dB and the beat's other pads play over their levels.

Merged, every lane's measured number held at m3a, the levels aside: with full-1's kick pad on a synth-bass file, m3a's plan levels were 4.21 dB (4.16 with the pad gate alone), which the pad-files round took to 4.09. The merge gained over the lanes: false hits 10.3 → 9.6 a beat, and layers-2's plan snare 1.0, which the kick view alone had at 0.

**The last two fixes**, each on a branch of its own and measured there, then merged as m4:
- **Pad levels** (levels/pads, `live.py` and `render.py`; tag lv-f3, plan and score over outputs equal to m3's). Each pad at a Volume of its own, read where the stems hold its sound, a kick on drums + bass less the plan's own 808, the loudest pad at 0 dB, the drum fader stopped where the loudest pad meets its stem: plan levels 4.09 → 1.27 dB (3.70 → 1.31), balance 3.03 → 0.56 dB (2.84 → 0.54).
- **The 808 one-shot** (glide/808, `synth808.py`, `pipeline.fit_808` and `live.py`; tag g8-f1, against m3a, whose 808 is m3's). The fitted voice on its template's periods, laid out as the template is, and `heard_cents` read from where the plan starts each note: plan 808 note F1@50 0.921 → 0.934 (0.910 → 0.934), median error 8.3 → 4.5 cents (13.6 → 9.6), bass_low-1 0.718 → 1.0 (0.449 → 0.981).

Merged, every 808 number held at g8-f1's. The levels moved from lv-f3's 1.27 to 1.25 dB (1.31 → 1.23) and 0.56 to 0.55 dB (0.54 → 0.50): better overall, worse in 11 of 22 scenarios by up to 0.20 dB (3, by up to 0.15).

**The Live fixes** (live/build, seven commits over 1f5506d after the first live check, merged as m5; tags lb-2, lb-4 and lb-5, plan and score over m4's other outputs, each against the one before):
- **One voice per pad** in `render_plan`, the level estimate and `estimate_from_plan`, and a note Live starts late placed 1 ms early (lb-2): distance from a perfect kit 1.247 → 1.197 dB (1.231 → 1.186), balance 0.552 → 0.489 (0.497 → 0.502, 0.005 dB over m4's); every drum timing median within 0.02 ms of m4's.
- **The 808's release and restart** (lb-4): 1.197 → 1.198 dB (1.186 → 1.152), balance 0.489 → 0.512 (0.502 → 0.476); the 808's onset error median 1.360 → 1.355 ms (1.435 → 1.433), its median error 4.47 → 4.42 cents (9.65 → 9.63). A variant that read a late note's pitch from its written start took htdemucs_ft bass_low-1's plan 808 note F1@20 0.98 → 0.76; a note's pitch is read from where Live starts the sample.
- **The meter** (lb-5): meter right 0.909 → 0.955, downbeat F 0.892 → 0.924; nothing else moved.
- Snap off, the 808's filter off, the pads by content and the build's messages change nothing `render.py` plays.
- m4's plans scored as Live plays them (lb-5s, score only) sit 1.259 dB (1.242) from a perfect kit, balance 0.566 dB (0.506), the 808's onset error median 1.636 ms (1.574): the fair baseline for the numbers above.
- Not adopted: each pad read against its hits cut as Live plays them, 1.302 and 0.600 dB (1.273 and 0.511; lb-1); read only on the hits clear of its own hit before, 1.156 and 0.530 dB (1.281 and 0.542; lb-1b).

**The 808's slides** (feat/808-glides, 2026-11-05: `bass808.glides`, `render.py`, `live.py`; tags g1 and g1-ft, every step at ac77c43 with `--slides`, all 48 beats, `--render`, no cache). Off by default. The thresholds were chosen on seed 1 and the dev subset, but seed 2's slide beats were seen, with their truth, while the rule was first designed (a per-move feature table labelled from the truth, 111 of its 195 rows from seed 2), so seed 2 is not out of sample. Held-out B's kit 2 and held-out A ([03](03-calibration.md#held-out-glide-beats)) are. m5 (m5-ft) is m4's analysis, melodic, match and fit-808 with m5's plan, where g1 ran every step, and no slides-off control ran every step at this code: that the default is unchanged rests on replaying the reader in memory on the stored stems, which gives m5's notes exactly on all 96 readings (and on the 44 held-out ones); drums, tempo, meter and locators are the same in every beat's scores.
- **Where m5 lost them.** Of the truth's 24 legato notes, 14 (11) were merged into the note before, 9 (12) read as attacked notes, 8 (9) of those at a wrong pitch, and 1 (1) dropped. A kick sits under 18 of the 24 slide starts, and the old rule's drum test called those attacked. Where it took a slide, its start, a 0.3-semitone crossing, came 24–43 ms late.
- **The reader.** A slide is read from the 808 band's period track, inside a run of notes one voice may have played: a hold, a straight move to a hold at a whole transposition of the template (within 0.35 semitones), and no restart, so no rise of 2.5 dB or more from 80 ms before the move to 40 ms after (seed 1's slides rise 1.9 dB at most). A drum attack alone is no attack, and neither is a template fit alone: segment() cuts a slide into notes that fit at 0.91–0.98, and with the fit counted, no synthetic slide up was read (0 of 4 up 3, 7 or 12 semitones), none at 72 or 160 BPM, against 3–4 of 4 down. A fit counts only with a rise of the band or a restart of the sample's drop, and a move with a fitted note from 30 ms before it to 60 ms after is that note's attack (`SLIDE_FIT_S`, chosen on seed 1, where without it 2 (3) beats without a slide got a legato note). The legato note starts where a least-squares ramp starts and glides over the ramp's length. The old `_slide` rule is gone.
- **Legato notes at analysis level** (matched of made; recall against the truth):

| beats | truth | htdemucs | htdemucs_ft |
|---|---|---|---|
| suite seed 1 (in-sample) | 10 | 8 of 8, recall 0.80; start a median 3.4 ms from the truth's | 8 of 8, 0.80; 4.8 ms |
| suite seed 2 (seen while designing) | 14 | 4 of 8, recall 0.286; 23.9 ms | 3 of 5, 0.214; 18.6 ms |
| suite, all 48 beats | 24 | 12 of 20: recall 0.50, precision 0.60 | 11 of 17: 0.458, 0.65 |
| held-out B, kit 1 (seed 1's kit, partly in-sample) | 18 | 7 of 9 | 8 of 8 |
| held-out B, kit 2 (held out in kit and pattern) | 22 | 5 of 9, recall 0.23 | 6 of 8, 0.27 |
| held-out A, new kits | 52 | 14 of 22, recall 0.27; 4.4 ms | 19 of 28, 0.365; 6.7 ms |

- **Beats without a slide.** None on seed 1. On seed 2, 4 (2) get false legato notes: bass_low-2, one, onset F1@20 0.9936 → 0.9872 and note F1@20 0.9038 → 0.8974 (one, 0.0276 → 0.0275); meter68-2, one, no score moves; swing66-2, one, note F1@50 0.9143 → 0.9245 but F1@20 0.9143 → 0.9057 (three, F1@50 0.9649 → 0.9474 and F1@20 0.9649 → 0.9123, and its htdemucs_ft plan turns Glide on at 110 ms); tempo160-2, one, a missed truth note found but called legato, analysis F1@50 0.9204 → 0.9123 and onset F1@20 0.9558 → 0.9474, plan F1@50 0.9204 → 0.9298. The other 39 (41) beats without a slide keep their 808 notes, and their plans equal m5's apart from the run folder's sample path. This is why slides stay off.
- **Over the 48 beats**, m5 → g1 (m5-ft → g1-ft). 808 note F1@50 0.9360 → 0.9391 at analysis (0.9245 → 0.9263), 0.9342 → 0.9377 in the plan (0.9345 → 0.9360); F1@20 0.9108 → 0.9122 (0.9133 → 0.9144) and 0.9095 → 0.9108 (0.9202 → 0.9210); median |cents| 6.05 → 6.00 (12.07 → 12.03) and 4.42 → 4.38 (9.63 → 9.54); chord scores move only on full-1, whose chords take the new 808 as their bass (labels also move on the beats whose 808 changed): tetrads 0.826 → 0.830 (0.810 → 0.814). glides 0.791 → 0.851 (0.839 → 0.884) at analysis, 0.782 → 0.842 (0.821 → 0.867) in the plan; full 0.8901 → 0.8969 (0.9225 → 0.9259) at analysis. Seed 1 is in-sample, so half of each scenario's gain is: per beat, glides-1 0.8785 → 0.9369 (0.8785 → 0.9369), glides-2 0.7037 → 0.7652 (0.8000 → 0.8319). Drums, tempo, downbeats, meter, swing, melodic F1 and locators did not move.
- **Worse.** The repo sets no numeric tolerance, and a fresh run reproduces stored outputs byte for byte, so each of these counts. htdemucs' 808 onset p90 7.98 → 8.03 ms (glides 17.0 → 17.9); htdemucs_ft's distance from a perfect kit 1.1516 → 1.1536 dB and balance 0.4761 → 0.4779; the 808's level spread p90 1.463 → 1.501 dB (0.946 → 0.994), glides 1.28 → 2.06 (0.74 → 1.74); tempo160's note F1@20 0.8875 → 0.8834 at analysis and in the plan, and F1@50 at analysis 0.933 → 0.929 (in the plan 0.933 → 0.938); swing66's F1@20 0.8923 → 0.8881 (htdemucs_ft's F1@50 0.9825 → 0.9737, F1@20 0.9825 → 0.9562); bass_low's F1@20 0.9487 → 0.9455 at analysis, 0.9744 → 0.9711 in the plan; htdemucs_ft full's plan F1@50 0.8901 → 0.8871 and F1@20 0.8838 → 0.8808, its distance from a perfect kit 1.925 → 1.97 dB and balance 1.41 → 1.44; full-1's plan F1@20 (0.9494 → 0.9434), whose 2 legato notes, under three, play as notes of their own; glides-2's 808 onset F1@20 (0.8364 → 0.8319).
- **Against this round's first g1** (the reader of 5115280, the plans of 0959c65): htdemucs 808 note F1@50 0.9385 → 0.9391 at analysis and 0.9367 → 0.9377 in the plan, glides 0.847 → 0.851 and 0.829 → 0.842, glides' plan median |balance| 0.29 → 0.24 dB (the takeover off, below); legato notes made 18 → 20 (13 → 17), the same right; htdemucs_ft's swing66-2 3 false legato notes (none before), its F1@50 0.9825 → 0.9737 for the scenario.
- **The plan with Glide.** glides-1 and glides-2 plan voices 1, Glide Mode "Glide" and 162.5 and 82.5 ms (165.0 and 137.5); their plan-level legato notes, 6 of 6 and 4 of 8 right (6 of 6 and 3 of 4), equal the analysis'. One Glide Time per track is a mean 46.6 ms off the truth's per-note glides on glides-1 (88–276 ms) and 93.2 ms on glides-2 (64–263 ms), on htdemucs (46.0 and 53.5 ms on htdemucs_ft).
- **One voice under Glide.** 0959c65 made a note in the release of the chain before, at any pitch, cut that chain and start 1 ms late, by analogy with the measured same-pitch restart, and the plan start it 1 ms earlier. Live had not measured that, and it moved glides-1's and glides-2's 808 notes with no 808 F1 gain while glides' median |balance| went 0.24 → 0.29 dB. It was kept behind `render.GLIDE_TAKEOVER`, off, until Live 12.4.16 measured it on 2026-11-18: one voice does take over that release, and it is on since ([07](07-building-in-live.md#live-12416-a-whole-plan-with-glide-2026-11-18)).
- **Held-out, all numbers** (m5 → g1). B (the suite's kits, new patterns): analysis 808 note F1@50 0.7834 → 0.7944 (0.8182 → 0.8312), glides 0.791 → 0.828 (0.835 → 0.875); worse, full 0.8927 → 0.8898 at analysis and 0.8655 → 0.8628 in the plan (F1@20 0.8591 → 0.8564), producer 0.6664 → 0.6651 (0.7136 → 0.7122), the 808's onset p90 11.71 → 13.03 ms (12.73 → 13.63), plan |balance| 0.6425 → 0.6467 (0.6325 → 0.6408). A (new kits): 0.5425 → 0.5568 (0.6391 → 0.6509), glides 0.590 → 0.619 (0.619 → 0.661), full 0.731 → 0.746 (0.780 → 0.774), no legato note on its 3 producer beats without a slide; worse, htdemucs_ft full's F1@50 0.780 → 0.774 (full-6's 4 false legato notes), plan |cents| 88.0 → 88.4 (58.54 → 58.55), plan |balance| 0.965 → 0.966 (0.960 → 0.963), htdemucs' 808 onset p90 25.76 → 25.85 ms.
- **Slides it does not read.** full-2's 100 ms legato notes (about 30 ms of hold after the ramp); producer-2's octave slides after notes of 17–83 ms (no hold before); slow 1-semitone slides over 263–276 ms; glides-2's octave-low readings near slides; a slide straight after a slide. On synthetic lines, a slide up an octave and a slide one 16th into a note at 160 BPM still read 1 of 4: segment() fits a note 41–51 ms into each, which `SLIDE_FIT_S` takes for an attack. Comparing a restarted sample against a ramp did not separate slides from retriggers (ratios 1.05–212 against 1.13–3.83) and was left out.
- **PIRAMIT**, with `--slides` as without: 101 notes, 0 legato in each of its 8 sections; the reader's notes equal the stored run's (replayed at ac77c43), so its plan and one-shot do, and no Glide.
- **The one-shot's length** was measured and left at 3 s: the longest suite chain reads 1.58 s of it (glides-1), and PIRAMIT has no chain.

**The lanes of m2g, each alone**, on m1's other steps:
- **Drum discovery** (m1 → l1a-fix, 48 beats, `suite-l1a-fix.json`):
  - drums 0.431 → 0.830 at analysis, 0.319 → 0.547 in the plan;
  - kick 0.305 → 0.871 and open hat 0.303 → 0.979 at analysis;
  - the kick's median error +17.7 → +0.04 ms.
- **The joint fit** (m1 → l1b-fix, still on m1's templates). On the 22 beats of the layers, rolls, flams, dynamics, v1, v1orig, producer, full and kick808 scenarios:
  - drums 0.421 → 0.584 at analysis, 0.282 → 0.440 in the plan;
  - hats within 20 ms of a snare or clap found: 16 → 324 of 432;
  - false hits per beat: 102 → 32.

  Over all 48 beats (`suite-l1b-fix.json`): drums 0.431 → 0.530 and 0.319 → 0.396.
- **The 808 reader**, on the 808 lane's 10 scenarios (bass_low, glides, kick808, v1, v1orig, full, producer, melodic, tempo72, tempo160; 24 beats): note F1@50 0.289 → 0.918 at analysis, 0.230 → 0.902 in the plan (m1 → m2g; the merge left the 808's numbers as its lane left them).
- **Identification** (identify-fix, 20 beats of 8 scenarios, `suite-identify-fix.json`):
  - templates whose top match is their sound's own file: 49 of 78 → 55 of 80;
  - drum_pitch's largest pad pitch error: 30 → 0 cents;
  - plan strict F1@20 unchanged at 0.326: identity changes which sample a pad plays, not when.

After the merge, the same counts on the lanes' beats: hats near a snare or clap 376 of 432, and 75 of 95 templates with the right file.

## In Live

The plan carries every setting below, and `live.build_spec` sends it to `build_tracks` ([07](07-building-in-live.md)). Two live checks built plans with the build's calls and recorded them in Live 12.4.6, on 2026-10-29: eight m4 plans and PIRAMIT's, then four m5 plans and PIRAMIT's, after the fixes the first check led to.

**Measured in Live:**
- **Each pad plays its own file.** On the first check two pads played other files of their names, and a build stopped at a name the browser's search did not return. Each pad's file now goes into the User Library under a name of its content, and the build reads back the file each Simpler holds: on the second check all 30 Simplers held their plan's files.
- **Transpose and Detune** play the plan's pitch: pads at Transpose −1 and Detune +30, or Detune +25, and a pitched copy a semitone up, within 0.1 cent; the 808 within 0.11 cents of `render.py` at Detune −8, −1 and +1 (first check).
- **Pad Volumes**, sent as display text, were held a display step under it ("−6.6 dB" holds −6.605, "−14.9 dB" −14.95), and a hit plays what is held within 0.003 dB. The build now sends a number and reads it back (2026-11-11); in Live 12.4.6 all 13 pads of bass_low-1 and PIRAMIT held it ([07](07-building-in-live.md#verified-in-live), 2026-11-14).
- **"Vol < Vel"** reads back 0.35, and a hit plays 0.4 × 0.35 × (velocity − 70) − 0.096 dB over its Volume, from velocity 35 to 127, on the pads and on the 808.
- **One voice per pad.** A hit that comes while its pad's hit before still plays cuts it and starts 1 ms late (391 hits on 18 pads, first check). `render.py` now plays it so: on the second check the 254 such hits started 0.004–0.019 ms after `render.py`'s (medians per pad), and every one of the 1,320 planned hits within 0.04 ms.
- **Snap off.** Hits play their whole files: kicks and snares end within 0.04 ms of `render.py`'s (medians per pad), hats up to 0.8 ms earlier, likely as Simpler's top-end loss lowers their tails. Snap on had cut them 4.7–27 ms short.
- **The 808**: the one-shot on its template's periods, the notes at their onsets, Live's 50 ms release, which `render.py` now plays, and a restart 1 ms late after a note of its pitch. On the second check 408 notes started within 0.11 ms of `render.py`'s, at −43.1 to −50.8 dB of residual (medians per beat). With its filter on, the first check found the notes delayed 0.13–0.46 ms by their pitch; the filter is off now.
- **Glide**, on a probe (2026-10-29): Glide Mode and Glide Time read back, voices set to 1, the slide within 1.04 cents (p90) of `render.py`. On bars 3–10 of glides-1's g1 plan (2026-11-05, [07](07-building-in-live.md#live-1246-a-plan-with-glide-2026-11-05)): Glide Time 163.0 ms shown for 162.5 sent, the 808 alone 31.5 dB of residual under `render.py`'s, the 4 slides within 1.21 cents (p90 over 102 periods) and each starting and ending within 0.3 ms of `render.py`'s. By default no plan turns Glide on.
- **One voice under Glide** (2026-11-18, glides-1's whole `--slides` plan built by `live-build` in Live 12.4.16): a note that comes in the release of the chain before, at any pitch, cuts that release and starts about 1 ms late (0.78–0.97 ms against the notes after a release), as a pad's hit does. `render.GLIDE_TAKEOVER` plays it so since, and the plan starts such a note 1 ms earlier; every 808 note of the plan made so played within 0.18 ms of `render.py`'s ([07](07-building-in-live.md#live-12416-a-whole-plan-with-glide-2026-11-18)).
- **The meter.** A 3/4 plan is built in 3/4.
- **The scores.** On the four m5 beats, drum F1@20 per role read off Live's audio equals `render.py`'s. The recorded levels scored within −0.25 to +0.12 dB of `render.py`'s distance from a perfect kit and −0.12 to +0.40 dB of its balance: Simpler's top-end loss, which `render.py` does not model (hats up to 0.97 dB under it).
- **Melodic tracks and stems** (PIRAMIT, second check): 3 muted Drift tracks with their 1,150 notes as sent, 5 stems, 8 locators where planned.

**Not verified in Live:**
- A hit after its pad's choked hit is planned on time, which Live has not been measured doing on its own. A plan with a choke group (rolls-1, `--chokes`) was built and recorded on 2026-11-18: over 2–40 ms after each of its 12 cuts the recording held what `render.py`'s 1 ms cut leaves, within 0.19 dB ([07](07-building-in-live.md#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)). Of htdemucs_ft's plans only an excerpt has been built (full-2, bars 5–12, the same day).
- Locators off the Arrangement's grid: Live moves them, and the build deletes them (3 of meter34-1's 5). Zoomed in with `zoom_view(3, "Arranger", False)`, 25 steps or more, every whole beat lands (probes, 2026-11-16); ableton-live-mcp v2.4.1 zooms in before placing them (`build_from_blueprint`, so `live-build`): a 3/4 blueprint's locators on beats 0, 9, 21, 33 and 45 all landed (Live 12.4.16, 2026-11-16); `live-build --direct` (gone on 2026-11-16) did not zoom.
- Bar 1: Live's bar 1 sits at 0 s, so full's first bar line, 0.4 s in, lands 400 ms off it. The LOM cannot move it; only shifting the plan can, which `plan --align-bar1` does (off by default). full-1's plan made with it was built and recorded on 2026-11-18: its locators and stems' clips where planned, its drums and 808 `render.py`'s render delayed by the move ([07](07-building-in-live.md#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)). An excerpt (`--bars`) of such a plan has not been built in Live.
- A plan made with `--live-sr`, built and recorded.

## Known limits

**Choke groups** (on by default since 2026-11-18, `--no-chokes` turns them off; tags lp-1, lp-2, ch-2)
- In `scores-<tag>.json` a tag before 2026-11-18 records `"chokes": true` under `options.plan` when they were on; since then a run records `"chokes": false` when they are off, and nothing means on.
- The plan reads chokes off the drum stem (`live.choked_hats`): where an open hat is followed by a closed hat inside its file, the stem 40–150 ms after the closed hat against what the open hat's tail alone would ring there. Of the suite's 6 choke beats (rolls, producer and full) it finds 5 on htdemucs and 3 on htdemucs_ft (rolls-1's and producer-1's open hats have no open-hat pad there; producer-2 shows 2 cut windows of 6), and none of the other 42 beats on either model.
- The suite scores a sound over 50 ms from its attack, and a closed hat follows an open hat 46–445 ms after it there: the cut barely reaches the scores. With `--chokes` only producer-1 moved (htdemucs): its open hat's Volume read 0.05 dB higher with the cut in the reading, −2.04 → −1.99 dB from a perfect kit (lp-2; on 2026-11-18's code, ch-2, −1.11 → −1.01 dB), and the suite's balance 0.5117 → 0.5120 dB; on htdemucs_ft nothing moved. It stayed off until a plan with choke groups was built in Live (rolls-1, 2026-11-18): its cuts played as `render.py`'s, and it is on since.
- Pitched copies stay out of the group: in one group a roll's pitched copies, each on its own pad, cut each other, which the songs' rolls do not. With them in, full's hats sat 0.11 dB further under the kit and htdemucs_ft's full balance went 1.41 → 1.50 dB.
- In Live a choke group cuts both ways: an open hat also cuts a sounding closed hat of its group, where the suite's truth cuts only open hats. `render.py` plays it as Live does.

All measured on the suite (m5 unless named; m4 equals m3 on everything but the plan's 808 and levels, and m5 equals m4 on everything but the plan's levels, meter and 808 timing; htdemucs_ft in brackets where given).

**Levels**
- **The kick against the snare, per beat.** The plan sits 1.20 dB from a perfect kit [1.15] and its balance at 0.51 dB [0.48] at m5 (1.25 [1.23] and 0.55 [0.50] at m4; 1.10 [1.11] and 0.51 [0.47] with the 808's fader matched per note, f808-3), against 4.09 [3.70] and 3.03 [2.84] at m3, and no scenario is further off on either than at m3. Per beat at m4 (not counted again at m5), |kick − snare| against the kit is 1.45 dB as a mean over scenarios [1.16] (4.67 [2.86] at m3), but further off than at m3 on 2 of 42 beats [6 of 43: drum_pitch-2, dynamics-2, full-2, meter68-2, producer-2, tempo160-2]:
  - bass_low-2, −19.09 → −26.59 dB, whose kick's hits play the hat's file (the analysis gave its kick sound the hat's file, and its hats, found 29 ms early, a kick file that is neither sound's); bass_low's kick sits 15.4 dB under the kit (12.1 at m3; 13.5 at m5);
  - tempo95-2, +0.74 → −1.46 dB: its kick plays where it did at m3 (−1.44 dB from the kit at both) and its snare 2.2 dB louder (−2.18 → +0.02 dB). Its kick reads 1.74 dB lower under the new one-shot than under m3's (levels alone): its Volume went −0.5 → −2.2 dB and the drum fader, matched by RMS, −24.8 → −23.2 dB, which lifted the other pads.
  - on htdemucs_ft, dynamics' snare sits 3.8 dB under the kit (1.0 at m3-ft; 4.3 at m5-ft) and tempo72's 2.9 dB (0.4; 2.9).
- **A kick is read under the plan's own 808**, so the drum levels move with the 808. Against levels/pads alone, the new one-shot moved 109 of 227 pad Volumes [102 of 229], by up to 1.7 dB [0.6], and the distance from the kit got worse in 11 of 22 scenarios [3], by up to 0.20 dB [0.15], while better overall. The grittier one-shot (`--grit`, gr-1) moves them again: the distance from the kit worse in 9 of 22 scenarios [13], by up to 0.74 dB, which keeps it off by default. A kick with no plan 808 to read under (no one-shot, or no bass stem) is read with the 808 in it, or on the drum stem alone; no suite beat lacks either.
- **Why a kick is read on drums + bass.** Each pad set to the drum stem's level at its hits, with the drum fader at the stem's own level, scored 4.04 dB [1.54] over m3a's outputs, with the htdemucs kick 5.85 dB under the kit: htdemucs moves much of a kick into the bass stem.
- **Balance mixes two stem groups.** It is each sound against the median sound, the 808 included, and the htdemucs drum stem sits 5.52 dB under the truth's drums [2.51] where its bass stem sits 0.96 dB under the truth's bass [1.31]. With the drums at their kit level the 808's balance reads +2.50 dB [−0.14] (+2.70 [−0.05] at m4, −1.76 [−3.96] at m3), and +4.06 dB [+0.36] with the 808 nearer its own kit level (f808-3), and from m3 to m4 per-role balance moved away from 0 in 25 [21] scenario values: on htdemucs mostly the 808's own (14), on htdemucs_ft mostly a role that was itself the median sound at m3 (15). Per-role `level_db`, against the truth stem, is worse for the same reason: over the suite by up to 5.8 dB (hats), in one scenario by 7.8 dB (rolls' hats) [only snares, by 3.0 dB, and toms, by 1.0]; `vs_kit_db` is the number within the kit. Since 2026-11-16 the suite also scores the balance within each group (`levels.balance_in_group_abs_db`: each sound against the median sound of its own group; the 808, alone in its group, adds nothing). On m5's plans as Live plays them (hf-0g) it is a median 0.190 dB over the 48 beats [0.195] and 0.566 dB over scenarios [0.378]. The mean over scenarios is higher than the balance's 0.472 dB on htdemucs because of one beat, the one whose kick plays the hat's file (above): its hat and kick sit 21.9 and 27.6 dB under a perfect kit, so with the 808 among the drums its median sound is among the loud ones (0.53 dB), and within the drums it falls between the two halves (10.48 dB). Over the other 21 scenarios the means are 0.334 dB within the group and 0.469 dB across both [0.373 and 0.476].
- **The levels are the stems'.** A song has no truth to say where it holds each sound. PIRAMIT's perc, its loudest pad, is read on hits it mostly shares with the hat; on its 2 clear hits it reads 2.4 dB lower (3.0 at 1f5506d; [02](02-case-study-piramit.md#in-live)).
- **One voice per pad moved dynamics** (m4 → m5): 1.27 → 2.16 dB from the kit. dynamics-2's drum track at unity plays 1.3 dB quieter with 79 hits cut, so the RMS match raised its fader −23.5 → −22.2 dB, and its snare and hats sit 2.0–2.4 dB over the kit.
- **A pad is read against its hits summed**, as the suite's truth sums them. A reference whose sampler cuts a sound's hits, as Live does, holds less of each, and there the reading runs low (PIRAMIT's kick: 81 of its 93 hits cut the one before). Read against the hits cut, the suite's plans sat 1.30 [1.27] dB from a perfect kit instead of 1.20 [1.19]; read only on the hits clear of their own hit before, 1.156 [1.281]. Neither is adopted. A late hit is also read where the plan writes it, 1 ms early: read where Live plays them, 37 [41] pad Volumes of 15 [16] of the m5 plans would move by −0.6 to +0.5 [−0.2 to +0.6] dB. Not fixed.
- **Simpler's top-end loss is modelled behind an option.** In Live hats played 0.06–0.97 dB and snares 0.03–0.16 dB under `render.py` (second check), which took v1orig-3's balance from 0.17 to 0.57 dB. It is Simpler's resampler, which filters even a 48 kHz file at 48 kHz (0.31 dB at 8–10 kHz, 1.2 dB at 14–16 kHz; a 44.1 kHz file 0.47 and 2.4 dB). `render.simpler_play` plays it ([07](07-building-in-live.md#live-12416-simplers-resampler-and-the-locators-2026-11-16)). With `--live-sr 48000` (tags hf-1, hf-1-ft), against m5's plans as Live plays them (hf-0, hf-0-ft), the plans sit 1.267 → 1.213 dB from a perfect kit [1.311 → 1.172], hats −1.26 → −0.94 dB [−0.93 → −0.57], but the balance goes 0.472 → 0.506 dB [0.500 → 0.487]: the hats, raised back, sit further from the median sound. Scored within each stem group (hf-0g → hf-1g, the same plans scored again), the balance is worse too, on both models: a median over the 48 beats of 0.190 → 0.240 dB [0.195 → 0.245], 18 beats better and 27 worse [24 and 22], and over scenarios 0.566 → 0.597 dB [0.378 → 0.381]. Off by default ([07](07-building-in-live.md#live-12416-simplers-resampler-and-the-locators-2026-11-16)).
- **Why `--live-sr` reads worse within each group: the suite's master clipper** (2026-11-18, main at 486ba6c; tags lsr-base, lsr-baseL and lsr-0, -ft for htdemucs_ft: plans made without it as `render.py` plays them, the same plans as Live plays them (`live_sr` 48000 written into each stored plan, then scored), and plans made with it).
  - `--live-sr` is consistent: made and played with it, a plan scores as one made and played without it. Within each group a median over the 48 beats of 0.240 dB both [0.250 → 0.245], over scenarios 0.598 → 0.597 dB [0.372 → 0.381]. Against a perfect reading of the separated drum stem (in the score's band and 50 ms window, at the truth's hits), its pads sit, within the group (median per role), hats −0.03, open hats 0.00, snares −0.01 dB [−0.00, −0.02, −0.06]; plans made without it, as Live plays them, sit −0.13, −0.24 and +0.15 [−0.09, −0.27, +0.10]. So the pad levels take Simpler's loss out exactly, and neither the band, the window, the pad's role nor the drum fader (one gain for every pad, which this balance does not see) breaks that.
  - The baseline reads better because Live plays its hats 0.3–0.5 dB under where the stems hold them, and the stems hold hats too loud against the truth. The truth is the stems before the master; the mix went through a tanh at +5 dB of drive, which takes more off loud attacks. Over the score's window, at each sound's hits in its band, the mp3 mix holds kicks −0.74, snares −0.13, hats +0.07 and open hats +0.23 dB against the sum of the truth's stems, within the group (median per role); per beat the hat band sits a median +0.35 dB over the snares. The separated stems keep part of it: read perfectly, open hats +0.27 dB [+0.14], the hat band +0.12 dB [+0.18] over the snares. The other sounds the stem holds at a hit add almost nothing (the truth's drum mix against each sound alone: within 0.01 dB for hats and kicks, 0.10 dB for snares).
  - Scored against what the clipped mix holds (each sound's level less the clipper's offset above, centred again on the group's median), the order turns: a median over the 48 beats of 0.270 dB as Live plays plans made without it against 0.193 with `--live-sr` [0.331 against 0.224].
  - Signed, within the drums (median per role over every sound of the 48 beats), plans made without it as Live plays them → with it: hats −0.08 → +0.01 dB, open hats +0.01 → +0.15, kicks 0.00 → −0.17, snares 0.00 → −0.11 [−0.08 → 0.00, −0.09 → +0.03, +0.64 → +0.21, +0.01 → −0.21]; beats better, worse and equal 18, 26 and 4 [24, 22 and 2].
  - Nothing changed. Only a model of the reference's master could take the clipper's share out of the stems, and the plan has none; lowering the hats by it would fit this suite's master. `--live-sr 48000` stays off: as the rule reads, it is still worse on both models.
- **full-1 on htdemucs_ft**: with its true kick at its kit level (the pad-files round), the drum fader rose 6.7 dB and its hats, snare and open hat played over their levels: balance 1.17 → 3.14 dB at m3, 2.33 dB at m4.

**Drums**
- **melodic-1's kick lands late (B9).** The kick's own low-band template now times it: the suite's kick F1@20 on the beat went 0.748 → 0.929. But its window starts on the body too. Scored on the truth kick alone, its F1 at 15 ms went 0.748 → 0.679 and its median error 11.8 → 14.7 ms (m2g-vel → m3a); htdemucs_ft times the same kicks at 0.5 ms.
  - A view its main explains within ±10 ms is left out. One whose window sits later on the sound stays, and the merge keeps the template averaged from more hits: a view 12–20 ms late on a synthetic kick takes all 24 kicks, late (a test pins it as an expected failure, at 12 and at 20 ms).
  - Merging into the template the fit takes first fixes that case but costs htdemucs_ft producer-2's plan snare (0.401 → 0.262) and PIRAMIT's kick pad 93 → 78 notes. Not adopted.
- **Which of two templates is the purer sound.** Merges keep the template with more clean hits only within one band. On layers-2 the snare-band snare template is kept; the low-band one would find 13 more hats under the snares (0.945 → 0.993). The plan plays the snare either way (plan snare on layers 0.5 → 1.0 since the pad gate).
- **Hat timing.** The analysis' p90 is 3.34 ms (3.33 at m2g-vel; 2.55 ms in the discovery lane).
  - Hats held by a snare's own top end at 15–24 ms remain on melodic-1, leadin-1 and tempo160-1, whose hat p90s are 22.2, 16.6 and 20.7 ms (their seed-2 beats: under 0.1 ms), and in producer (5.3 ms, the scenario's mean).
  - bass_low's hats are almost missing: F1@20 0.006, p90 32.0 ms. bass_low-2's are found 29.1 ms early, and in the plan their pad sets the mean of the hat's signed median: −1.24 ms over the suite, while 20 of 22 scenarios lie within 0.5 ms.
- **The plan's snare p90** rose 3.04 → 3.45 ms [2.91 → 3.60] over the 20 scenarios m2g-vel times a plan snare in (tempo72's and tempo95's snares had no pad; over m3's 22, 3.18 [3.31] ms): producer-1's snare, now played by a pad, carries the analysis' 41.8 ms p90. Without producer it fell, 3.16 → 2.53 ms [3.04 → 2.69].
- **A sound that always plays with another has no template of its own.** The layers scenario's clap sits on every snare, 0–8 ms late, and scores 0. Claps are 0.500 over the suite.
- **Pitched copies of residual templates are off.** Re-planned on 20 beats, allowing them gave rolls-2 +0.054 and producer-2 +0.051, but rolls-1 −0.043 (m2g).
- **False hits.** 41.7 a beat at analysis level over the 48 beats (42.4 at m2g-vel) [35.1]; on the layer lane's 22 beats, 35.6 a beat at m2g, against 31.5 in that lane.
  - Sounds that play no truth sound: 1.96 a beat in the analysis [1.98], 0.05 with a pad in the plan [0.02]. Most are residual templates on transients of the melodic loop that htdemucs left in the drum stem.
  - Recurrence keeps them off the pads because the suite's loop plays at its own tempo. A loop on the beat's tempo recurs: with recurrence waived, 0.37 such sounds get a pad [0.23] and the plan has 16.3 false hits a beat [7.1] (an estimate for such songs, on m2g-vel's analyses). No test of junk that does not depend on the loop's tempo is in the code.
  - Single beats got more in the plan: v1-2 6 → 9, drum_pitch-2 4 → 5 [producer-2 4 → 9, rare-1 2 → 3]. Not investigated.
  - On v1-2 and rare-2 a hat-band view of the kick (14 and 11 notes) gets a pad of its own. It plays no strike twice: all its notes lie more than 50 ms from the main kick's, and 8 and 9 of them within 20 ms of truth kicks the main missed.
- **One recording on two pads** can play one strike twice: the rule that plays a strike once looks at one pad. PIRAMIT's new hat doubles 2 of the main hat's notes 0.3 ms away with the same recording ([02](02-case-study-piramit.md#in-live)).
- **The backbone's strike rule is a timing rule.** A kick or snare template's hit within 15 ms of a backbone hit is not played, so a real kick layered on every backbone kick would not be (the layers scenario's second kick scored 0 before the rule too). Linking band views in the analysis would decide it there; not done.
- **A template's own ring is no hit.** That rule could drop a real ghost note that sits at a snare's tail level. The suite has no such case: on 48 beats the rule removed 55 snare-band hits, none of them a true hit of the template's sound.
- **A residual sound heard once every 16 bars never gets a pad.** Recurrence looks 1 to 8 bars away, so 5 hits 16 bars apart recur at 0 (8 bars apart: 1.0), however clean or close their match: a crash on each 16-bar section of a 72-bar song, which the gate's floor (5 hits there) lets through. The suite's beats are too short to hold one; not measured on a song.
- **Cases the code does not handle, met on no suite beat** (found in review):
  - clean hits are counted once, before the merges, so a later merge round compares counts that an earlier round's merge did not update (`layers._one_each`); no suite beat has a two-way merge within one band;
  - an `analysis.json` written before templates carried `found` (before m2g) reads every template as found on the grid: a residual template is then not held to recurrence and can be backbone. Analyze again.

**808**
- **A note's own cents.** One Detune per Simpler plays every note at the line's tuning ([05](05-808-synthesis.md#in-live)). On full the analysis writes one note a semitone high and hears 5 short notes 41 cents low, which m3's one-shot, falling too fast, happened to offset: full's plan note F1@50 0.890 → 0.851 [0.910 → 0.890]. producer's plan median error rose 6.8 → 8.2 cents [15.2 → 21.1], its note F1@50 0.770 → 0.804 [0.698 → 0.770]. m3's regression on bass_low-1, one Detune for notes of every length under a fitted one-shot that fell faster than the 808, is resolved: plan note F1@50 0.718 → 1.0 [settled within 50 cents 0 → 0.987].
- **The one-shot's head** is not judged by ear: the pitch step at the first crossing followed, the quiet (20 %) head of a one-shot whose voice attacks early and the cut head of one whose voice attacks late. On PIRAMIT its waveform matches the fit's reference less than the m3 code's one-shot did (NCC 0.880 against 0.921), while its pitch follows the template's.
- **The 20 ms edge.** One of swing58-1's 808 notes, 19.981 ms after the truth's at m3, sits 20.001 ms after it at m4, outside 20 ms: plan strict F1@20 0.8757 → 0.8756, 808 onset F1@20 0.9348 → 0.9344.
- **bass_low-2 on htdemucs_ft**: its template is read from its tail 57 cents flat. `settle()` refuses its reading (the window's halves lie 120 cents apart), and would only lower a template anyway, so its written pitch stays at 0.130. On htdemucs_ft bass_low's note F1@50 is 0.338 (plan 0.513 at m4, bass_low-1 0.981).
- **An attack under 9 dB** over a note still ringing, with no kick on it, stays in that note (once on PIRAMIT, 6.5 dB). Candidates inside a silence are dropped after the segmentation, not before it.
- **Legato notes are off by default.** Legato recall is 0; the truth has 24 legato notes on 5 beats.
  - With `--slides` (g1), recall is 0.50 [0.458]: 8 of seed 1's 10 (in-sample), 4 [3] of seed 2's 14 (seen while designing), 5 [6] of held-out B kit 2's 22 and 14 [19] of held-out A's 52. It stays off because 4 [2] beats without a slide get false legato notes (bass_low-2, meter68-2, swing66-2, tempo160-2 [bass_low-2, swing66-2 three, whose plan then turns Glide on]), which costs htdemucs_ft's swing66-2 0.0175 of 808 note F1@50.
  - Not read with it: legato notes of about 100 ms (full-2), octave slides after notes of 17–83 ms (producer-2), slow 1-semitone slides over 263–276 ms, a slide straight after a slide; on synthetic lines, a slide up an octave and one a 16th into a note at 160 BPM (1 of 4 each). Before ac77c43, synthetic slides up and at 72 or 160 BPM were not read at all (0 of 4, against 3–4 of 4 down).
  - Merging every unattacked note into the note before loses a few real notes (tempo160-1 1.000 → 0.946 in the lane).
  - Two 16th notes at one pitch at 160 BPM are split only in part: 2 of the 4 pairs of the unit-test bar still merge.
- **The plan's 808 sits 0.3 dB under a perfect kit** [1.5] (−0.29 dB [−1.48] with its fader matched per note, f808-3; −1.87 dB [−2.01] at m4 and m5; −1.98 dB at m3, −1.97 dB at m2g-vel, −1.95 dB at m2g; +0.09 dB in m1). Its fader puts it where the bass stem holds each note's attack, as the score reads the 808; matched to the stem's whole-track RMS it sat under, as our 808 track holds more of its energy away from the notes' attacks than the stem does. What is left is the stem's: read against the truth, the separated bass stem holds the 808 at the plan's attacks 0.29 dB [1.53] under its whole-track ratio to the truth's bass stem, the kit level.
- **The tails of legato chains longer than the one-shot are silent.** The one-shot is 3 s long; the longest suite chain reads 1.58 s of it (glides-1), and PIRAMIT has none.
- **The 808 reader and the plan's estimate disagree on short restarted notes.** The suite's plan-level 808 scores come from `estimate_from_plan`. Run on the plan's own 808 audio, Live's or `render.py`'s, the pipeline's reader reads bass_low-1's 64 notes of 110 ms 63–68 cents flat: note F1@50 0.59, where the estimate gives 1.0. With m4's notes, before restarts started 1 ms early, it read 6 of the 156 more than 50 cents off. On the truth's own 808 stem it misreads 92 of them, so it cannot say which is right.
- **Glide** is off in every default plan: no plan of the suite or of PIRAMIT turns it on without `--slides`.
  - One Glide Time per track: a mean 46.6 ms off the truth's per-note glides on glides-1 and 93.2 ms on glides-2 (htdemucs; 64–276 ms), [46.0 and 53.5 ms].
  - The reader reads few of the slides Glide plays: on Live's recording of glides-1's excerpt 3 legato notes, each within 2 ms of a planned slide, and 1 on `render.py`'s. (The check first reported none: its script read a key the notes do not carry.) Plan-level legato comes from `estimate_from_plan`. Why `render.py`'s audio reads fewer is not investigated.
- **A beat without an 808** gets an 808 track that doubles its kicks where the bass stem holds the kick's leak: the reader learns a template from the leak, fit-808 fits a one-shot to it, and the plan plays it on the kicks. On synthetic stems (8 bars at 140 BPM, 32 kicks, no 808) a leak at 0.15 or 0.5 of the kick's level gave 31 notes from a 71.2 Hz template, the same at 22e132a; a silent bass stem gives none. Nothing refuses a template learnt on drum attacks alone, and the suite has no beat without an 808.
- **A kick inside a held note** is taken back into it (`legato()`: an attacked note of 120 ms or less whose follower settles at the held note's pitch). That rule can take a note that a rest or a rise kept, and hold the note before over the rest (found in review). No suite beat reaches it: the silence and rise rules change one beat run of 96.

**Identification**
- **Library layers** (`matches.json` `layers`) are searched but not played. No layer was given on the 20 beats of the identify lane.
- **Kick sources are off by default.** fit-808 runs after match, and with fit-808's one-shot the rule found 13 of 20 kicks against 12 without it.
- **Wrong files.** 75 of 95 templates have the right file on the identify lane's 8 scenarios (m2g). The misses are hat templates that carry the snare on beat 3, and near-copies across kits.
- **Pads that play a file of another role** (not judged by ear): dynamics-2's kick pad plays a snare file (NCC 0.813), melodic-1's snare pad a hat file (0.928), tempo160-1's snare pads a hat file (0.696); on htdemucs_ft rolls-1's hat template, matched as a kick, plays the truth's hat file on kick pads (plan kick F1@20 0.466 there).
- **Files over full scale** (1 % of the library's entries peak over +6.4 dBFS, the loudest +19.4) play from a copy scaled to full scale, made up in the pad's Volume and the drum fader (`file_db`, [What each stage measured](#what-each-stage-measured)). Built in Live 12.4.16 on 2026-11-18 (v1orig-3's kick and snare files, +5.1 and +1.6 dBFS): every Simpler held its scaled copy, and the kick's hits played a median 0.002 dB from `render.py`'s, the snare's 0.006 dB below 2.5 kHz ([07](07-building-in-live.md#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)).
- **An index built before the −60 dBFS floor**, as the suite's `library.npz` was, reads each listed entry's file once: 4.7 % of match over 6 beats. A new index (`fs1-library.npz`, written beside the old one) holds the same entries less the silent one and gave the same matches on all 96 beat runs; `library.npz` is now that index (read on 2026-11-18: one entry fewer and its floor stored; the earlier one kept as `library-old.npz`). A `matches.json` written before the floor can still name a silent file; match again.

**Melodic and rhythm**
- **Chords follow the sections, which follow the drum hits.** In an intermediate run (m2e), full-2's section A split and majmin fell 0.999 → 0.961 with the same notes.
- **The plan's time.** The plan carries the grid's meter (m5), which the build sets in Live.
  - The plan's meter is right on 0.955 of the scenarios (0.909 at m4), and its downbeat F is 0.924 (0.892): meter34 is planned and built in 3/4.
  - Live's bar 1 is still at 0 s: full's first bar line, at 0.4 s, lands 400 ms off. `plan --align-bar1` (off by default) moves a plan onto Live's bars; a bar line the analysis reads wrong (tempo72's) moves with it ([01](01-pipeline.md#bar-1-on-request)).
  - A locator off Live's grid is deleted: 3 of meter34-1's 5 in Live, where the grid follows the Arrangement's zoom. 11 of the 169 locators of the m5 plans (11 of 170 on m5-ft) lie off Live's bar lines (full and tempo72), likely to go the same way (not built).
- **Bar lines and meters missed.**
  - tempo72's bar line is wrong on both beats (downbeat F 0).
  - meter68 is read in 4/4, at x2/3.
  - The seed-1 swing beats read as straight 8ths.

**Speed and models**
- **analyze takes 34.4 s a beat** at 2 jobs (m3a; 38.7 s at m2g, 5.7 s in m1). The 808 reader was about 30 s of it at m2g by its lane's measure; the rest is the joint fit and the attack-based discovery, not separated. match takes 28.0 s (49.1 at m2g, 24.4 in m1; on 4 threads since 2026-11-11, 23.2 s instead of 38.3 on v1-1 alone), fit-808 46.2 s (50.9). melodic went 2.7 → 3.3 s, not investigated.
- **The seconds are not a controlled comparison.** m3a ran with Live open (load 3.2–6.1), m2g on a quiet machine. The fit's popsize was not changed: popsize 10 is about twice as fast but changed the fit on 11 of 11 dev beats ([The suite](#the-suite)).
- **The caches key on the step's own modules.** An edit to a module the step imports, at any depth, makes its kept results stale; an import the source does not show (`importlib`) would not be seen, and the package has none (a test runs each step in a fresh process and checks every package module it loaded is in the key). `library.py`, `audio.py` and `scenarios.py` are in both steps' keys, so an edit to match's search still makes both stale. A caller's own code is not in the key: what it decides goes through the settings. Code patched in memory is not seen, nor an edit undone before the next check.
- **Long input.** In the discovery lane, analyze peaked at 2.27 GB on 192 s of tiled input. That was not measured again after the merge; on PIRAMIT's 126 s it peaks at 2.16 GB (6d1a206).
- **htdemucs_ft is not the default.** Its drums are better (plan 0.868 → 0.898; at m2g +0.039 [+0.017, +0.062], paired over the 48 beats). But its 808 notes are worse (0.936 → 0.924; bass_low 0.949 → 0.338), and so are its snares (0.961 → 0.891).
- **Songs have no truth.** These numbers come from synthetic beats; PIRAMIT's measurements are in [02](02-case-study-piramit.md).

## Next

In order ([10](10-roadmap.md) has the metrics, targets and gaps):
1. **The plan with Live's measured behaviour:** Simpler's top-end loss on by default (now `--live-sr`, off while it makes the balance within each stem group worse), choke groups on by default (done, 2026-11-18), bar 1 (now `--align-bar1`, off by default; the locators land since ableton-live-mcp v2.4.1); the levels per beat (the kick against the snare, dynamics) and balance within each stem group (scored since 2026-11-16). Velocities follow Live's law (m2g-vel), pads are given on evidence (m3), each pad has a level of its own (m4), and Snap, one voice per pad, the 808's release and the meter follow Live (m5).
2. **The 808 in the plan:** slides on by default once no beat without a slide gets one (`--slides`), a note's own cents (full, producer), the reader against the estimate on short restarted notes, and the one-shot's head by ear. Its pitch on short, low notes is done (m4).
3. **The build in Live:** `refdissect live-build` end to end and one `build_tracks` call of a song's size are done (2026-11-14); a whole plan with Glide, an htdemucs_ft plan's excerpt, a plan with a choke group, a plan moved onto Live's bars, files over full scale and a build that stops half way too (2026-11-18, [07](07-building-in-live.md#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)). Still open: a plan made with `--live-sr`, plans whose locators lie off Live's bar lines, a whole htdemucs_ft plan, an excerpt of a moved plan, and a hit after its pad's choked hit on its own. Suite plans and PIRAMIT's were built, recorded and scored as the plan is scored on 2026-10-29 ([In Live](#in-live)).
4. **The closed loop:** measure the recording, correct levels, pitch and timing, rebuild, and stop when the distance stops falling.
5. **Speed:** a controlled timing of the whole suite, and fit-808 faster with the same outputs. The tests run in parallel, the dev subset, the shared library, a cache key per step, match on threads and the kept workers are done ([The suite](#the-suite)).
6. **The open limits above.**

## Sources

Where a choice rests on published work:
- **Separation.** Demucs, htdemucs and htdemucs_ft: Rouard, Massa and Défossez, "Hybrid Transformers for Music Source Separation", ICASSP 2023 ([arXiv:2211.08553](https://arxiv.org/abs/2211.08553)); code at [github.com/adefossez/demucs](https://github.com/adefossez/demucs).
- **Beats and downbeats.** Foscarin, Schlüter and Widmer, "Beat this! Accurate beat tracking without DBN postprocessing", ISMIR 2024 ([arXiv:2407.21658](https://arxiv.org/abs/2407.21658)); code and weights MIT, at [github.com/CPJKU/beat_this](https://github.com/CPJKU/beat_this). madmom's models were left out: they are CC BY-NC-SA.
- **Melodic notes.** Bittner, Bosch, Rubinstein, Meseguer-Brocal and Ewert, "A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation", ICASSP 2022 ([arXiv:2203.09893](https://arxiv.org/abs/2203.09893)); [github.com/spotify/basic-pitch](https://github.com/spotify/basic-pitch).
- **Scoring.** [mir_eval](https://github.com/mir-evaluation/mir_eval) 0.8 (Raffel et al., ISMIR 2014): one-to-one event matching, note F1, the beat F-measure and the chord comparisons.
- **The joint fit.** Its relative is NMF deconvolution with fixed drum templates, which explains overlapping hits together in the magnitude domain. See the review by Wu et al., IEEE/ACM TASLP 2018 (its [result tables](https://audiolabs-erlangen.com/resources/MIR/2017-DrumTranscription-Survey)), and [libnmfd](https://github.com/groupmm/libnmfd). Here the fit runs on waveforms, one moment at a time, with non-negative least squares.
- **The 808's settled pitch.** QIFFT, quadratic interpolation of FFT magnitude peaks: Abe and Smith, AES 117th Convention, 2004 ([PDF](https://ccrma.stanford.edu/files/papers/stanm117.pdf)); J. O. Smith, [Spectral Audio Signal Processing](https://ccrma.stanford.edu/~jos/mus423h/Sinusoidal_Parameter_Estimation_based.html).
- **The speckle index** is this project's own. Related: Raffel and Ellis, "Estimating Timing and Channel Distortion Across Related Signals", ICASSP 2014 ([PDF](https://www.ee.columbia.edu/~dpwe/pubs/RaffelE14-remix.pdf)), which estimates the resampling between a remix and its source; Cohen, "The Scale Representation", IEEE Transactions on Signal Processing, 1993 ([PDF](https://www.ee.columbia.edu/~dpwe/papers/Cohen93-scale.pdf)).
- **Simpler.** Its Transpose (±48 semitones) and Detune (±50 cents) are in the [Live 12 manual](https://www.ableton.com/en/live-manual/12/live-instrument-reference/). That both keep whole numbers was measured in Live 12.4.6, as above.
