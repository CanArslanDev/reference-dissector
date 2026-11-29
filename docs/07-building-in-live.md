# 07 – Building in Ableton Live

`refdissect live-build` turns `plan.json` into an Arrangement in the open Live set. It works through [ableton-live-mcp](https://github.com/CanArslanDev/ableton-live-mcp): the MCP server and its Remote Script. It writes the plan as a blueprint (`blueprint.json` beside the plan, [below](#a-blueprint-for-build_from_blueprint)) and has ableton-live-mcp's `build_from_blueprint` tool build it. The build imports the server, with its full profile (`ABLETON_MCP_PROFILE=full`, where that tool is), and calls the tool in-process (`mcp.call_tool`) over the server's own connection to Live: the same tool an AI client uses. Until 2026-11-16, `live-build --direct` kept the build from before `build_from_blueprint` ([below](#the-build-before-build_from_blueprint)); in Live 12.4.16 (2026-11-14, [below](#verified-in-live)) the two builds played the same audio sample for sample, and `--direct` was removed.

```bash
uv sync --extra live          # pulls ableton-live-mcp v2.4.2 (build_from_blueprint since v2.4.0)
uv run refdissect live-build "$W/song/refdissect"
```

Live must be running with the AbletonMCP Remote Script selected as a control surface (see ableton-live-mcp's README). `build_from_blueprint` loads each file by its path, which needs Live 12.4 or later; on older Live, `build_tracks` loads it through the browser by its name, and the report says so (`loaded_by_name`). The server holds one connection to Live. The Remote Script serves at most 8 clients at once: with 8 MCP servers of other sessions connected, Live refuses the build's connection, and `live-build` says so. The build refuses unless every track in the set is empty. `build_tracks` adds every track in one call; empty tracks already in the set are left as they are.

## What gets built

| track | content |
|---|---|
| 808 (synth) | Simpler with the one-shot (the fitted voice on the template's own periods, [05](05-808-synthesis.md#in-live)), Volume 0 dB, "Vol < Vel" 35 %, warping off, Snap and its filter off, Ve Release at Live's own 50 ms, at the plan's Transpose and Detune (whole numbers, `live.tune_808`). With Glide on, also Glide Mode "Glide", the Glide Time and one voice. An Arrangement clip holds every 808 note at its written pitch and length, each starting so that the one-shot's attack lands on the note's attack; a note that comes while the voice of its pitch still sounds (with Glide on, the one voice at any pitch) starts 1 ms earlier, as Live starts it 1 ms late. |
| Drums (library) | Drum Rack: one pad per sound the plan gives one on evidence ([01](01-pipeline.md#plan)), each a Simpler with a copy of its file named by its content (a file that peaks over full scale copied scaled to it, a float WAV named with the gain, `file_db`), at a Volume of its own (at most 0 dB), "Vol < Vel" 35 %, Snap off and One-Shot, with its match's Transpose and Detune (whole cents). `live-build` also turns each pad's filter off and says One-Shot itself, as Live's browser loads a pad (below). The backbone's kick and snare take the first pads of their roles (36, 38). A pitched copy, or the same file found at another pitch, plays on a pad of its own from note 54 up. An Arrangement clip holds every hit, each note as much before its hit's attack as its pad's sample takes to attack, and 1 ms more where the hit cuts its pad's sounding hit; a pad plays each strike once. |
| other / piano / guitar / vocals (notes) | a MIDI track per tonal stem with `melodic`'s notes, Drift as a placeholder instrument, muted |
| other / piano / guitar (sustained) | where `melodic` found a held layer under that stem: its notes on a track of its own, as above; its sound (`hint`, harmonics, side over mid, vibrato) goes in the blueprint's `meta.hints` under the track's name, since a blueprint's track holds no such field; its `bars` are the song's (`bars_counted` says so, and on which Live bar the song's bar 1 lies after `plan --align-bar1`). Plan writes the track's `midi/<stem>_sustained.mid`; `refdissect sustained` writes the notes as found, at the song's beats, to `midi/<stem>_sustained_raw.mid` |
| REF drums / bass / other / piano / vocals | the stems as Arrangement audio clips from beat 0 (from the plan's move with `plan --align-bar1`, [01](01-pipeline.md#bar-1-on-request)), warping off; drums, bass and vocals muted |

**Track names.** English by default, as above. `plan --lang tr` keeps `"lang": "tr"` in `plan.json` (an English plan has no `lang`, and is what it was), and `blueprint` and `live-build` then name the tracks and their clips in Turkish: 808, Davul, Diğer / Piyano / Gitar / Vokal (nota), Diğer / Piyano / Gitar (uzun ses), Referans Davul / Bas / Diğer / Piyano / Vokal (`live.TRACK_NAMES`). `blueprint --lang` and `live-build --lang` override the plan's; `suite run --lang` hands it to plan (no score reads a name). Only the names change: the build finds the 808's track among `live.NAMES_808`, and reads a sampler `build_from_blueprint` reports as `<track> pad <note>` by its note.

Glide is on only for an 808 line with three legato notes or more, and the 808 reader writes legato notes only with `--slides` ([01](01-pipeline.md#808-notes-bass808transcribe)): by default no plan of the suite or of PIRAMIT turns Glide on. With `--slides`, glides-1's and glides-2's plans do (162.5 and 82.5 ms, htdemucs), and so does htdemucs_ft's swing66-2 (110 ms), from 3 false legato notes on a beat without a slide; PIRAMIT's still has no legato note.

Also set:
- the song tempo, to the fitted grid (136.999 for PIRAMIT; 137.002 before replica mode), and the time signature, to the plan's meter (3/4 for meter34), before any locator;
- locators at section starts, on the last eighth of a beat at or before each section's first bar line (never after it: [below](#a-blueprint-for-build_from_blueprint)); one that Live puts elsewhere is deleted and reported;
- the view, to the Arrangement with the playhead at 0;
- levels: each pad at a Volume of its own, read where the stems hold its sound (a kick on drums + bass less the plan's 808), the loudest pad at 0 dB; the drum track at the drum stem's RMS, the 808 where the bass stem holds each note's attack, the drum fader stopping where the loudest pad plays as loud as the stem holds its sound; everything 4 dB down for headroom, and every fader lower still where the mix with the stems it does not replace would peak over −6 dBTP ([01](01-pipeline.md#plan)). Live held a pad's Volume sent as text a display step under it and played what it held within 0.003 dB (below); the build now sends a number and reads it back: in Live 12.4.16 every pad's held (2026-11-14, [below](#verified-in-live)).

After `build_tracks` the build reads back the file each Simpler holds and compares it with the plan's.

**A/B:**
- mute *808* and *Drums*, unmute *REF drums* and *REF bass* to hear the original;
- solo pairs to compare one part.

## How `live-build` builds

`blueprint.build(work)`, in order:
1. The blueprint, written to `blueprint.json` beside the plan, with `refdissect blueprint`'s checks: an 808 one-shot fitted again after the plan, or a pad file that cannot be read, stops it. So does a plan the blueprint cannot hold (below).
2. One `build_from_blueprint` call (ableton-live-mcp's `docs/blueprint-v1.md`), with `bars="A-B"` under `--bars`. It:
   - validates the blueprint and checks its files on disk, by SHA-1, before it touches Live;
   - with `--bars`, makes the excerpt ([below](#a-short-live-check));
   - refuses a set that is not empty;
   - sets the tempo and the time signature, before any locator;
   - copies the files into `Samples/AbletonMCP Generated/` of the User Library it finds (where its Remote Script is installed), a pad with `gain_db` scaled;
   - makes every track in one `build_tracks` call, each Simpler pointed at its copy by path (Live 12.4+: a Simpler made with `insert_device`, then `replace_sample`, read back);
   - sets the 808's voices, places the locators and deletes a cue Live moved;
   - reads back the time signature, every Simpler's file (by SHA-1), each pad's Volume (sent again as text where the number did not hold), each pad's choke group (set again where it differs) and the voices;
   - puts the playhead at 0 and shows the Arrangement.
3. Then the Arrangement's loop off (`set_song_properties`), every track the build made that Live left armed disarmed (`run_batch`; the report's `disarmed`, [below](#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)), and the 808's track selected (`select_in_live`).

The report is one JSON line in the keys the build before `build_from_blueprint` reported (`blueprint.as_live_build`), with each difference logged:

| key | from `build_from_blueprint`'s report |
|---|---|
| `tracks`, `problems` | its rows per track, and their `problems` |
| `locators`, `locators_moved` | how many Live placed, and the ones it moved: name, the beat asked, Live's beat, deleted |
| `choke_groups` | per pad of a group: plan, live, same |
| `volumes_held`, `volumes_not_held` | Volumes held as the number sent; a pad that held only its text is listed with `held_by_text` |
| `samples_checked`, `wrong_samples` | per `808` or pad note; `plan` is the copy the Simpler is to hold |
| `808_voices` | want, live, same |
| `time_signature`, `tempo`, `files`, `excerpt`, `ok` | Live's signature and tempo against the plan's, the copies, the excerpt's bars, beats and seconds, and `ok`, false where anything differs |
| `build_from_blueprint` | its whole report |

The exit code is 0 once the set is built, also where a read-back differs (it is logged and in the report); a build that cannot start or stops ends in its message on stderr, exit 1 (`live-build: …`; a stopped build's names the tracks it left in the set).

### What changed from `--direct`

`live-build --direct` was the build before `build_from_blueprint` ([below](#the-build-before-build_from_blueprint)), removed on 2026-11-16 once the two had built the same audio in Live ([below](#verified-in-live)). What changed:

| | `--direct` | `live-build` | |
|---|---|---|---|
| loading a file | through Live's browser, by the copy's name | by its path (Live 12.4+); by name on older Live | accepted |
| what loading leaves to Live | the browser loads a pad One-Shot with its filter off (the battery, 2026-10-19, below) | a Simpler made with `insert_device` starts Classic with its filter on, so the blueprint says `playback_mode` (pads `one_shot`, the 808 `classic`, as `render.py` plays them) turns each pad's `F On` off and its `Fade In` to 0 (a Simpler made by path starts at 0.1 ms, the browser's at 0) | filled; in Live the rest (Fade Out 0.1 ms, Trigger) came out the same, and so did the audio |
| names | the Simpler, the pad and its chain named after the file | the Simpler "Simpler"; the pad's and chain's names Live's | not filled: names only |
| a pad's chain | made by the browser's drop | made with `insert_chain`, its receiving note set; its playing note Live's default | checked in Live 12.4.16 (2026-11-14): every pad's playing note C3 (60), as the browser's |
| the Arrangement's loop | off, before the build | `build_from_blueprint` leaves it | filled: off after the build |
| the selected track | the 808's | none | filled |
| where the copies go | the User Library `--user-library` named | the User Library ableton-live-mcp finds (where its Remote Script is installed) | not filled; a copy loads by its path wherever it is |
| plans the blueprint cannot hold (a choke group past 16, voices outside 1–32) | built | refused | none in the suite's or PIRAMIT's plans |
| a locator that comes to the plan's end or past it | sent; Live refuses a playhead past the song's end | left out and logged, so a job's `blueprint` step does not fail | none in the suite's or PIRAMIT's plans |
| two locators that come to one place | both sent; Live keeps one | the first kept, the other logged (Live keeps one cue in one place, and 2.4.0's validator refuses two) | the same locators in Live |
| a plan without pads | an empty Drums track | no Drums track (an empty `drum_rack` is not a rack to `build_tracks`, and the schema refuses one) | – |
| a Volume that holds only as text | not held | held within 0.06 dB, listed as `held_by_text` | reported, as before |
| a copy of the same name with other content | kept for a scaled pad | replaced, and reported (`files.replaced`) | better |
| a build that stops | the track, pad and file, logged as JSON | `build_from_blueprint`'s message: where, and the tracks it left | reported |

With `--bars`:

| | `--direct` | `live-build` | |
|---|---|---|---|
| the excerpt | made from the plan (`live.excerpt`) | made from the blueprint by `build_from_blueprint` (`MCP_Server.blueprint.excerpt`); with `--stems-out`, by the same function in-process | the same notes and clips |
| a track with no note in those bars | no clip | an empty clip | not filled: it plays nothing |
| the stems | cut under their own names into `excerpt-A-B/` beside the plan, or `--stems-out` | cut at the same instants into `excerpt-A-B/` beside the blueprint (beside the plan), or `--stems-out`, each named by its content (`drums 1a2b3c4d.wav`), so the clips carry that name | the same samples |
| a stem that ends before bar A | an empty clip | left out | – |
| locators | moved by bar A's start, then rounded to whole beats | lowered to the eighth of a beat, then moved | the same where bar A starts on an eighth of a beat (every meter in quarters or eighths); one within an eighth of a beat of bar B's end can go in or out |

**Checked without Live** (`tests/test_live_build_blueprint.py`, with the [live] extra; skipped without it): a synthetic plan with a choke group, a pad scaled to full scale and Glide is built into an empty set of ableton-live-mcp's simulator (its Remote Script over its fake Live), whole, as an excerpt (`--bars 2-3`) and in 3/4, and the set is read back. Its tracks, devices, parameters, notes, Simpler files, Volumes, choke groups, voices, faders, mutes, audio clips (by content), tempo, signature, locators, loop and selected track are what `--direct` built of the same plan in the same simulator: until 2026-11-16 the test built the plan by both paths into two sets and compared them. What it left out of the comparison is what the table says differs: names, the pads' `F On` (the fake starts every Simpler with it on, and the browser's One-Shot pads had it off in Live) and `Fade In` (0 by the blueprint, Live's own on `--direct`'s pads), and, with `--bars`, the empty clip and the stems' file names. The same comparison on a suite plan's m5 plan with `--bars 1-8` and on PIRAMIT's whole plan found the two sets equal (2026-11-14, logged).

### Verified in Live

Live 12.4.16 Trial, 2026-11-14 (Live's own log: 12.4.16 ran from 16:02 that day, 12.4.6 last on 2026-11-08), an empty set, the plan built by `live-build` and by `live-build --direct` in turn, each recorded with `capture_stems` (the 808 track, the drum track and REF other as the clock), 48 kHz:

| plan | build | read-back | the two recordings |
|---|---|---|---|
| bass_low-1 (m5), `--bars 1-8` | 4.4 s, 8 tracks, 133 notes | 4 files, 3 of 3 Volumes as numbers, 3 locators, 4/4: nothing moved or wrong | before the `Fade In` fix, the drum track differed only at 36 kick and hat onsets, 4 samples each (residual −68.4 dB); after it, every track equal sample for sample, as the 808's and REF other's already were |
| PIRAMIT, whole | 7.1 s (`--direct` 7.6 s), 10 tracks, 1,881 notes in one call | 11 files, 10 of 10 Volumes, 8 locators, 4/4: nothing moved or wrong | 128 s, every track equal sample for sample |

- Every pad's chain plays at C3 (60), One-Shot, filter off; the 808 Classic. A pad's other Simpler settings differ from the browser's (voices 6 against 3; LFO and pitch envelope on with no amount; envelope times), none of which a One-Shot pad with no modulation plays.
- Against `render.py`'s render of the same plan, bass_low-1's first 8 bars: lag 0.021 ms (one sample), the drum track −0.009 dB, the 808 −0.135 dB (residual −26.1 and −18.5 dB, Simpler's filtering and the 808's pitch as measured before, [12](12-replica-mode.md#known-limits)).
- The Remote Script served 4 clients; `live-build`'s own connection was not refused.
- The recordings stay outside the repo.

## The `build_tracks` spec

`live.build_spec(plan)` is the whole spec of the one `build_tracks` call, which the blueprint carries as its tracks ([below](#a-blueprint-for-build_from_blueprint)):
- **808**: `{"sample": "<song> 808 (synth) <digest>.wav", "warping": false}`. `<digest>` is the first 8 hex digits of the one-shot's SHA-1 (`live.sample_808`), and the build refuses a one-shot that changed after the plan named it. Its settings come from `live.simpler_808`:
  - `"Volume": "0.0 dB"`;
  - `"Transpose"`, `"Detune"` and `"Vol < Vel"` (0.35, raw) as numbers;
  - `"Snap": "Off"`, and `"F On": "Off"`, the filter;
  - `"Ve Release": "50.0 ms"`, Live's own default, sent so that `render.py`'s release holds;
  - with Glide, `"Glide Mode": "Glide"` and `"Glide Time": "<ms> ms"`.
- **Each pad**: `{"sample": "<file name> <digest>.<ext>", "warping": false, "settings": {"Volume": <x.y>, "Transpose": …, "Detune": …, "Vol < Vel": 0.35, "Snap": "Off"}}`, and `"choke_group": 1` on a pad of a choke group.
  - The name is the file's own, its spaces run together, with the first 8 hex digits of its SHA-1 (`live.pad_sample`). Live's browser finds a sample by its name, and other files of a pad's name can come first (below).
  - The build refuses a pad whose file cannot be read.
  - The Volume is the pad's `volume_db`, at most 0 dB (`render.pad_settings`), as a number in dB (`live.pad_volume`), which `build_tracks` sets as the parameter's value. Sent as display text ("-6.6 dB"), Live held it a display step under the text (−6.605 dB; 0.05 dB from −10 dB down). After the build `build_from_blueprint` reads the value back; where it is not the plan's, the pad gets the text as before and is listed under `volumes_not_held`. In Live 12.4.16 every pad held the number (2026-11-14, [above](#verified-in-live)).
  - By default (since 2026-11-18; `--no-chokes` turns it off), the hat pads, pitched copies aside, go in one choke group where the plan found the closed hats choking the open hats ([12](12-replica-mode.md#the-stages-and-their-files)). `build_tracks` reads `choke_group` from ableton-live-mcp 2.3.0 (2.2.0 did not, and `--direct` set it on each pad's chain after the call: `live_set tracks <i> devices 0 drum_pads <note> chains 0`, `choke_group`); `build_from_blueprint` reads it back and sets it again where it differs, under `choke_groups`. The battery set it on a chain in Live 12.4.6; rolls-1's plan with one was built and recorded in Live 12.4.16 on 2026-11-18 ([below](#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)).
- **Melodic tracks**: `"instrument": "Drift"`, muted, with their notes.
- **Stems**: audio tracks with one clip each, warping off.
- **Faders**: `volume_db` from the plan's levels, at most +6 dB.
- **The 808's `voices`**, with Glide on: not a Simpler parameter but a property of the device, which `build_tracks` does not read. The blueprint carries it, and `build_from_blueprint` sets it after the call.

On the 96 plans of the suite's m5 and m5-ft, the spec passes a check written against ableton-live-mcp 2.2.0's `build_tracks` code: only keys `build_tracks` reads (a pad's `choke_group`, which no m5 plan has, is read by its replica-mode branch, not by 2.2.0), no NaN, each of the 456 pads named after its own file's content, and Snap, F On and Ve Release as above. On m4's 96 plans an earlier check of the same kind found pad Volumes from −20.7 to 0.0 dB, the 808's Detune from −8 to +14 cents, and Glide on in none.

ableton-live-mcp's replica-mode branch, merged into its main, adds more to `build_tracks`: files loaded by path (`sample_path`), `playback_mode`, `start_marker`, `choke_group` and the time signature. The spec carries `choke_group` on a pad of a choke group and uses none of the others; the blueprint has `build_from_blueprint` load every file by path and says each Simpler's `playback_mode` ([above](#what-changed-from---direct)). Loading by path spares the browser's search: how long the search takes for a content name was not timed.

## The build before `build_from_blueprint`

Until 2026-11-16, `live-build --direct` (`live.build`) sent the spec itself, with calls of its own:
1. `get_session_overview`: every track had to be empty. A connection Live refused ended here, with the reason (`live.refused`, which `live-build` still gives).
2. `set_song_properties`: the tempo, loop off, and the plan's meter as the time signature (`live.meter_of`).
3. The one-shot and every pad's file copied into the User Library (`Samples/AbletonMCP Generated/`, or `--user-library`) under names of their content, unless a file there held that content already.
4. `build_tracks`, with `live.build_spec(plan)`: every file loaded through Live's browser by its copy's name. A call that raised ended the build with the track, pad and file it stopped at, and the tracks it left in the set.
5. `place_locators`, with the Arrangement as Live had it (no zoom), then the cue points read back; a cue Live made elsewhere was deleted (`transport`: `jump_to` it, then `toggle_cue`; a cue's time cannot be set through the LOM) and listed under `locators_moved`.
6. The choke group of each pad that had one, set on its chain with `lom_set_property` and read back.
7. Each pad's Volume read back; a pad that did not hold the number sent got the display text and was listed under `volumes_not_held`.
8. Every Simpler's file read back (`lom_get_object`, its sample's `file_path`) and compared with the plan's by the first 8 hex digits of their SHA-1s; one that held another file was listed under `wrong_samples`.
9. With Glide on, the 808's voices; then the view.

`build_from_blueprint` does each of these now ([above](#how-live-build-builds)), and in Live 12.4.16 the two builds played the same audio sample for sample ([above](#verified-in-live)). The report keeps `--direct`'s keys.

## ableton-live-mcp tools used

`live-build`: `build_from_blueprint` (one call), then `set_song_properties` (loop off), `get_session_overview` and `select_in_live` (the 808's track). Until 2026-11-16, `--direct` called these itself:

| step | tool or command |
|---|---|
| look at the set, and its cue points after the locators | `get_session_overview` |
| tempo, loop, time signature | `set_song_properties` |
| every track, device, setting, clip and note | `build_tracks` (ableton-live-mcp 2.1.2+), one call with the spec above |
| locators | `place_locators` |
| a locator Live moved | `transport` (`jump_to`, then `toggle_cue`) |
| the file each Simpler holds | `lom_get_object` (its sample's `file_path`) |
| the 808's voices, with Glide on | `lom_set_property` (`voices` on the 808 track's Simpler) |
| a pad's choke group | `lom_set_property` (`choke_group` on the pad's chain), then `lom_get_object` |
| each pad's Volume, read back | `lom_get_object` (`value` and `$display`); `run_batch` (`param_set_display`) where the number did not hold |
| view | `select_in_live`, `transport` |

Until 2026-10-17 the build called `manage_track`, `add_device`, `browser_load`, `edit_clip_notes` (200 notes per call), `set_track_mixer` and the LOM directly, track by track.

Other ableton-live-mcp tools that fit this work:
- **`separate_stems`**: Demucs, the same model.
- **`audio_to_midi`**: Basic Pitch, for melodies.
- **`find_similar_sounds`**: CLAP search by description or by example.
- **`import_midi_file`**: takes `midi/drums.mid`, `midi/808.mid` and the melodic tracks' files.
- **`compare_to_reference`**: loudness, dynamics, stereo and tonal balance of the mix against a reference, with EQ Eight settings.
- **`render_and_analyze`**, **`capture_stems`**: record the set and analyze it.
- **`generate_audio`**: MusicGen, CC-BY-NC.
- **`agent_changes(undo=N)`**: undoes the last N tool calls exactly.

## Live behaviour measured here

### Live 12.4, while building PIRAMIT (2026-10-11 to 2026-10-17)

**Simpler:**
- **Loads samples at −12 dB.** The build sets the 808's 0 dB through the display value ("0.0 dB"), so the offline level estimate holds. A pad's own Volume went the same way ("-6.5 dB"), and Live held it a display step under the text (2026-10-29, below); it now goes as a number and is read back.
- **Plays a sample at its own pitch on C3 (MIDI 60).** To keep real note numbers, set Transpose to 60 − root; Transpose reaches ±48 semitones.

**Browser:**
- **New files.** A file written into the User Library (here `Samples/AbletonMCP Generated/`) is listed by the browser within a few seconds. Until then `browser_search` does not find it, so the build retries for up to 40 s.
- **Pads.** Samples load onto Drum Rack pads through the browser: select the pad, then `load_item`. A file elsewhere on disk has to be in the User Library or a Places folder first. The browser finds a file by its name, and another file of that name can come first (2026-10-29, below).

**Stems:** `create_audio_clip` places a file at a beat position on an audio track; with `warping` off, the clip plays at its own speed.

**Live moves a new audio clip's start.** Its warp analysis puts the clip's start at the first transient: 21–30 ms on four stems, a few seconds on the `other` stem, whose intro is quiet. The start stays there after warping is turned off, so the stem plays that much early against the notes.
- **Fix.** Set the clip's `loop_start` to 0, which carries `start_marker` with it. The build does this and reports each stem's `start_marker` (0) and length.
- **Check.** Unwarped at 137 BPM, PIRAMIT's 126.17 s stems are then 288.09 beats long. Before the fix, `other` was 279.86 beats long.

**Locators:** `place_locators` at fractional beats (0.0685) failed with "Live did not create it"; at whole beats (0, 96, …) it worked. The plan's locators were rounded to whole beats from then on. A whole beat off the Arrangement's grid moves too (2026-10-29, below); zoomed in, an eighth of a beat lands (2026-11-16, below), and since 2026-11-29 the blueprint puts each locator on the eighth at or before its bar line.

**Speed:** 8 tracks, 565 notes, 5 stems and 5 locators in 4.6 s. The Remote Script answers in about 10 ms per command, and notes go in batches of 200.

**The Trial cannot save.** Keep `plan.json`: rebuilding is one command. The plan, the one-shot and the MIDI files are the durable result, not the set.

### Live 12.4.6, a battery for replica mode (2026-10-19)

Measured in Live 12.4.6 (Trial) with Remote Script 2.1.0 and ableton-live-mcp's replica-mode `build_tracks`: values read back, and recordings at the audio device's 48 kHz.
- **Transpose keeps whole semitones.** A fraction is truncated toward zero: 11.99 plays as 11.
- **Detune keeps whole cents, −50 to +50.** A number is truncated (11.5 → 11); display text goes to the nearest value ("11.5 ct" → +12). Played pitches follow the stored values within 0.002 cents. The plan therefore writes whole numbers (`pad_pitch`, `tune_808`).
- **Velocity sets the level:** dB = 0.4 × "Vol < Vel" × (velocity − 70) − 0.096 over the Volume, "Vol < Vel" as a fraction. It is 35 % on a Simpler made directly (`insert_device`) and 45 % on a pad loaded through the browser. Velocity 70 plays 0.096 dB under the Volume; velocity 127 adds 7.9 dB at 35 % and 10.2 dB at 45 %. Volume set as "0.0 dB" lands on −0.005 dB.
- **Defaults depend on how the Simpler was made.** One made directly is Classic with its filter on; a pad loaded through the browser is One-Shot with the filter off. Both start at Volume −12 dB.
- **Snap**, on by default, stops a sample 10–30 ms before its end with a short fade, the same on every hit: a kick lost 28.8 of its 163.5 ms, a hat 9.9 of 71.4.
- **A choke group** cuts the sounding pad with a linear 1 ms fade from the new hit's onset. Groups 0 (none) to 16 are accepted; 17, 99 and −1 are refused. `render.py` cuts so (`render.CHOKE_S`); it had faded a cut over 5 ms.
- **Glide.** With one voice and Glide Mode "Glide", overlapping notes slide linearly in semitones over exactly the Glide Time (29.95–249.5 ms for 30–250 ms), for 2 to 12 semitones alike, without starting the sample again. Notes 25 ms apart jump.
- **Timing.** A note sounds within 0.04 ms of its time (drum hits of a 5-track build: mean +0.017 ms), and a recording adds no offset of its own.
- **The browser keeps old content.** A pad loaded through the browser by a name Live has loaded before still plays the old file after it is overwritten on disk; a file loaded by path is read again.
- A 5-track `build_tracks` call took 7.7 s.

### Live 12.4.6, eight m4 plans and PIRAMIT's built and recorded (2026-10-29)

The code of 1f5506d. Eight plans of the suite's m4 (a bass plan, glides-1, dynamics-1, full-1, v1orig-3, swing66-1, meter34-1 and drum_pitch-1, htdemucs), two probes and PIRAMIT's plan were built with the calls `live.build` makes and recorded with `capture_stems` at the audio device's 48 kHz, each pad on a copy of the Drums track with the other pads muted (the copies sum to the Drums track within −120 dB). Probe A put one kick file on 7 pads at 0 to −30 dB, played at 7 velocities, and the 808 one-shot at Detune −23 with Glide. `refdissect live-build` itself could not connect: Live's Remote Script serves at most 8 clients, and 8 MCP servers of other sessions were connected ("Connection reset by peer"). The calls went through the check's own session, whose ableton-live-mcp 2.2.0 is the same code.

**Notes and the recording.** Live held every note sent, at its start, pitch and velocity (read back at 480 PPQ on every build). 9 notes at the plan's 0.05-beat floor were shortened to the gap before the next note of their pitch (0.021–0.044 beat). A stem clip recorded in the same pass lined up with its file within 0.0002 samples and played its −4.0 dB fader within 0.004 dB.

**A pad plays one voice.** A pad loaded through the browser is One-Shot, with 3 voices and retrigger on.
- A hit that comes while its pad's hit before still plays fades that one out along a straight line over 1 ms from its note, and starts late: 391 hits on 18 pads, a median 1.000 ms (98 % within 0.95–1.05 ms).
- Which hits do depends on how long Live plays the voice, not on the file: 13 hits that came inside their file but after Snap had ended the voice started on time.
- Where most of a role's hits do this, its timing moves about 1 ms: 28 of dynamics-1's 38 snare hits, 15 of meter34-1's 16, 31 of v1orig-3's 56 kicks.
- At bass_low-1's kick rolls Live played up to 5.6 dB under `render.py`'s render, which summed a pad's hits, and every one of its 66 kick hits within 0.29 dB of a render on one voice.
- Hits clear of the one before sounded 0.005–0.035 ms after `render.py`'s (medians per pad).

**Snap**, on by default, ended pads before their files did: v1orig-3's snare pad 19.1 ms early (16 hits); PIRAMIT's snare file 25.4 and 26.9 ms early on its two pads, its unmatched snare 4.7 ms. On glides-1's kick it started 21.8 ms before the file's end, where the tail lay 51.9 dB under its peak; glides-1 scored the same with Snap off.

**The 808's Simpler**, loaded through the browser, was Classic, with 6 voices, retrigger on, Snap on, Ve Release 50 ms and its filter on (lowpass at 22.0 kHz, "Filt < Key" 100 %).
- **The filter** delayed every note by 0.13–0.46 ms, the lower the note the more (0.46 ms at MIDI 12, 0.13 ms at 36), and took 0.14 dB off the 8th harmonic, 0.55 dB off the 16th and 2.2 dB off the 32nd, against the fundamental. swing66-1 has three notes at MIDI 12 that the plan puts 19.6–19.9 ms from the truth; that delay takes them past 20 ms (its 808 F1@20 0.944 → 0.889 with the measured lags).
- **The release.** After a note's end the voice played −4.0 dB over 0–5 ms, −17.4 dB over 5–20 ms and −45 dB over 20–50 ms, against the note's last 50 ms, and nothing after 50 ms (probe A, isolated notes). It falls 1.683 dB a ms, a straight line in dB within 0.44 dB, and stops at −60 dB, 35.7 ms after the end; −40 dB comes at 23.8 ms. `render.py` faded a note out in 5 ms.
- **The restart.** A note that came while the voice of a note of its pitch still sounded started 0.94–1.05 ms after the other notes of its pitch (110 notes on 3 beats), over the filter's delay.

**Pitch.** The 808 played at `render.py`'s pitch within 0.11 cents on every beat (Detune −8, −1 and +1), within 0.03 cents over whole long notes. Pads at Transpose −1 and Detune +30, or at Detune +25, played the plan's pitch within 0.1 cent.

**Pad Volume.** A Volume sent as "−6.6 dB" was held as −6.605 dB, and from −10 dB on a display step lower ("−14.9 dB" held −14.95). A hit played the held value within 0.003 dB.

**Velocity.** "Vol < Vel" read back 0.35, as sent. A hit played 0.4 × 0.35 × (velocity − 70) − 0.096 dB over its held Volume, from velocity 35 (−4.90 dB against velocity 70) to 127 (+7.98 dB), on the pads and on the 808 (probe A).

**Glide** (probe A). Glide Mode "Glide", Glide Time "120 ms" and Detune −23 read back as sent, and voices went from 6 to 1 with `lom_set_property`. Over a legato chain Live's pitch stayed within 1.04 cents (p90) of `render.py`'s. Notes 25 ms apart started the sample again.

**Simpler loses some highs.** Against its own file at the held Volume, a 48 kHz hat lost 0.14 dB at 4–8 kHz, 0.32 dB at 8–12 kHz and 0.9–2.5 dB above 12 kHz. 44.1 kHz files lost more: about 0.5 dB at 8–12 kHz, 1.6–1.8 dB at 12–16 kHz and 3.1–3.7 dB at 16–18 kHz. A stem clip recorded the same way is flat within 0.02 dB to 12 kHz. Measured as Simpler's resampler and modelled since 2026-11-16, behind `plan --live-sr` ([below](#live-12416-simplers-resampler-and-the-locators-2026-11-16)).

**The one-shot's digest name works.** A one-shot under a new digest name played the new file; loaded again by its old name after that file was overwritten, Live still played the old content.

**Pads loaded by name.** `build_tracks` (2.2.0) loads a pad's sample through Live's browser by its file name.
- v1orig-3's open-hat pad got an 808 of the same name from another folder: 14.9 dB louder over the whole hit than its own file.
- PIRAMIT's other hat (Transpose +1) got an FX hit of the same name.
- One of PIRAMIT's snares has a one-character name, which so many items match that its file was not among the 20 the search keeps. After 40 s `build_tracks` raised, and the build stopped after the 808 track, leaving an unnamed empty Drum Rack.
- 4 of the 466 pads in the 97 plans of m4, m4-ft and PIRAMIT named a file that other files of other content share.

**Meter and locators.** meter34-1's 3/4 plan was built in 4/4, Live's bar 1 at 0 s. Asked for locators at beats 9, 21 and 33, Live made cues at 8, 20 and 32, and `place_locators` reported "Live did not create it"; with 3/4 set, beat 9 went to 12.

**The check's own scores.** Its plan-level "Live" scores (drum F1, 808 note F1, cents, timing) were the plan's estimate moved by the lags measured on Live's audio, not read off the audio, so "unchanged" followed largely from how they were made; v1orig-3's higher drum F1 came from the wrong file's hits being dropped as silent. Its level scores were read off the recordings: against `render.py`, levels.vs_kit_abs_db moved by −0.25 to +0.13 dB and levels.balance_abs_db by −0.22 to +0.38 dB over the eight beats. The second check read every score off the audio.

### Live 12.4.6, four m5 plans and PIRAMIT's rebuilt and recorded (2026-10-29, second check)

The code of the live/build branch (706fe66), merged as e08d786: its plans are m5's. Four of the suite's m5 plans (v1orig-3, meter34-1, a bass plan and dynamics-1, htdemucs) and PIRAMIT's plan were built with `live.build`'s calls and recorded at 48 kHz as above (the pad copies sum to the Drums track within −123 dB; the stem clip lined up within 0.0002 samples and played −4.0 dB within 0.004 dB). `live-build` was refused again, now with its own message: Live held 8 clients. So the calls went through the check's own session again, and the build's read-back and locator deletion ran as the same commands. PIRAMIT's spec went as 5 `build_tracks` calls in track order: its 1,881 notes did not fit one message from that session.

Each recording was read the way the suite reads a rebuild, and `render.py`'s render of the same plan the same way:
- the drum hits: found on each pad's track by the pad's own sample as a matched filter, with no plan times;
- the 808: note by note against `render.py`'s, and by the pipeline's 808 reader;
- the levels: `evaluate.level_scores` on the recordings.

**Every Simpler holds its plan's file.** All 30 (5 one-shots and 25 pads) hold a file whose SHA-1 is the plan's file's, the three pads that had played other files or none among them. PIRAMIT built whole: the 808 (101 notes), 10 pads (630 notes), 3 muted Drift tracks (1,150 notes), 5 stems and 8 locators. Live held all 3,173 notes of the five builds (PIRAMIT's 1,881 and 1,292 on the suite's four) at their starts, pitches and velocities; it shortened 2 notes at the 0.05-beat floor.

**Settings read back as sent** (5 one-shots and 12 pads read). Snap and F On off, Ve Release 50.0 ms, "Vol < Vel" 0.35, Transpose and Detune; the 808's Simpler Classic with 6 voices, the pads One-Shot with 3; pad Volumes a display step under the text, as before.

**Drum hits play where `render.py` plays them.**
- All 1,320 planned hits were found (at NCC 0.93 or more), within 0.04 ms of `render.py`'s.
- The 254 that cut their pad's sounding hit started 0.004–0.019 ms after `render.py`'s (medians per pad), which starts them 1 ms late: 253 on 10 pads, and one on PIRAMIT's perc, read among the repeats of its attack within its file. Against the render before one voice per pad they had been about 1 ms late.
- With Snap off a hit plays its whole file, where Snap had cut 4.7 to 27 ms. Read 60 dB under its peak, a kick's or snare's end lies within 0.04 ms of `render.py`'s (medians per pad), a hat's up to 0.8 ms earlier, likely as Simpler's top-end loss lowers its tail.
- Drum F1@20 per role, read off Live's audio, equals `render.py`'s and the suite's on all four beats (v1orig-3 0.654, meter34-1 0.944, bass_low-1 0.721, dynamics-1 0.966). Per-role timing medians lie within 0.03 ms of `render.py`'s.

**The 808 matches `render.py` note by note.** Over 408 notes, Live less `render.py` leaves a residual of −43.1 to −50.8 dB (medians per beat; −42.7 to −55.2 dB with restarts and other notes apart; the worst note −34.6 dB), and every note starts within 0.11 ms of `render.py`'s, the 186 that restart a note of their pitch among them. With the filter off no delay by pitch is left. Notes that end in a rest fall as `render.py`'s release does: −40 dB 25 ms after the end on PIRAMIT (20 notes) in both, 23–27 ms on the suite's beats.

**Levels differ only by Simpler's top-end loss.** Scored as the suite scores them, on the recordings and on `render.py`'s render:

| | v1orig-3 | meter34-1 | bass_low-1 | dynamics-1 |
|---|---|---|---|---|
| distance from a perfect kit, Live / `render.py` | 0.57 / 0.51 dB | 0.76 / 0.88 dB | 0.63 / 0.51 dB | 2.04 / 2.29 dB |
| balance, Live / `render.py` | 0.57 / 0.17 dB | 0.19 / 0.31 dB | 0.54 / 0.51 dB | 0.48 / 0.29 dB |

Kicks played within 0.004 dB of `render.py` and the 808 within 0.022 dB; snares 0.03–0.16 dB and hats 0.06–0.97 dB under it. v1orig-3's bright 48 kHz hat, 0.97 dB under, sets its balance.

**The 808 reader on a plan's own 808.** It reads Live's 808 as it reads `render.py`'s: note F1@50 0.85 against 0.86 on v1orig-3, the same on the other three. It does not read it as the plan's estimate does. On bass_low-1 it reads the 64 shortest notes (110 ms) 63–68 cents flat in both, note F1@50 0.59, where the estimate gives 1.0. With m4's notes, before the restarts start 1 ms early, it read 6 of the 156 notes more than 50 cents off; on the truth's own 808 stem it misreads 92 of them, so which is right is not settled. The suite's plan-level 808 scores come from the estimate.

**The meter.** meter34-1 was built in 3/4 (read back), Live's bar 1 at 0 s. Two of its five locators landed where planned, at beats 0 and 48. Live made the other three (9, 21 and 33) at 12, 24 and 36, and the build deleted and reported them. A new cue goes to the nearest line of the Arrangement's grid, which follows its zoom (6 beats at the zoom found); zoomed in four steps (`zoom_view`), beat 9 landed exactly. In 4/4, 24 of 24 locators on the other four builds landed where planned.

### Live 12.4.6, a plan with Glide (2026-11-05)

Bars 3–10 of glides-1's g1 plan (htdemucs, `--slides`; 32 beats, 3.53–17.65 s of the plan) at 0c80ddd, built with the calls `live.build` sent for the excerpt (`live.build_spec`), through the check's own session: Live's Remote Script served 8 clients, so `live-build`'s own client could not connect. 8 tracks, no problem reported; the 808's Simpler set from 6 voices to 1.
- **Read back:** Glide Mode "Glide", Glide Time 163.0 ms shown for 162.5 ms sent, Transpose 36, the filter off, Ve Release 50 ms, "Vol < Vel" 35 %, the fader −16.3 dB.
- **The 808 alone, recorded** (34 beats, 15.0 s, 48 kHz, resampled to 44.1 kHz), against `render.py`'s render of the same excerpt plan: aligned at 0 ms, the same RMS (−13.14 dB), the difference 31.5 dB under the render, each note's first 100 ms within 0.76 dB (median 0.0 dB, 30 notes).
- **The slides.** The excerpt holds 5 legato notes: 4 slide inside it, and the fifth is cut by the excerpt's end and slides in neither. Over the 4 slides' 102 periods Live's pitch lies within 1.21 cents of `render.py`'s (p90; median 0.0), 1.18–3.5 cents per slide (p90 over the ramp; 3.5 on the 9-semitone one), and each slide starts and ends within 0.3 ms of `render.py`'s.
- **The pipeline's 808 reader on both**, with slides on: 30 notes on Live's audio and 28 on `render.py`'s, 28 of them within 20 ms of each other at the same pitch; Live's other 2 are read an octave low. It reads 3 legato notes on Live's recording, each within 2 ms of a planned slide, and 1 on `render.py`'s (the same at the reader of ac77c43). The check first reported none on either: its script looked for a `legato` key, where a note carries `"legato"` in its flags (found in the fix stage). Why it reads fewer slides on `render.py`'s audio than on Live's is not investigated.
- **Not measured then:** the one-voice takeover on its own (a note 1, 10 or 25 ms after a held chain at Release 35.7 ms), per-note Glide Time, and a whole plan with Glide. A whole plan was built and recorded on 2026-11-18 (below); its notes in a release came 0.4–27.6 ms after a chain ended, which covers those gaps, but no probe of single notes was run. Nothing was judged by ear.

### Live 12.4.16, Simpler's resampler and the locators (2026-11-16)

Live 12.4.16 Trial (build 2026-10-30), the user's empty scratch set, the audio device at 48 kHz. Probe plans of click trains and white noise were built by `live-build` (ableton-live-mcp 2.4.0's `build_from_blueprint`: each file loaded by path, `F On` off and `Fade In` 0 on every pad) and recorded with `capture_stems`. The probes and recordings stay outside the repo. The first probe was recorded in the same Live session, which was found at 12.4.16 right after it.

**Simpler resamples every pad, also at the device's own rate.** A click in a 48 kHz file, untransposed, plays five taps: −0.0122, 0.0620, 0.9009, 0.0620, −0.0122. Played at another rate, Simpler reads its source at ρ = file rate ÷ 48,000 × 2^(semitones/12) samples per output sample through one kernel: a Blackman-windowed sinc with its cutoff at 0.45 of the source rate ÷ max(1, ρ), half-width 3n/7 source samples, n = 2·max(3, ⌈3.5ρ − 1.5⌉) + 1 (`render.simpler_play`, `simpler_taps`). Read off click trains of 22.05, 44.1, 48, 88.2, 96 and 192 kHz files, 40 pads in all, ρ 0.46 to 4.24, it fits every phase within 3·10⁻³ of the peak (residual −42 to −60 dB). It is the same at every sub-sample start of a note (16 starts a sixteenth of a sample apart): a note starts on a whole output sample. It adds no delay. Simpler's interpolation cannot be read or set through the LOM: neither `SimplerDevice` nor its `Sample` has such a property. Live's default Simpler preset stores it as `InterpolationMode` 3 (Core Library, `Defaults/Instruments/Simpler.adv`), which only a preset could change.

Simpler's loss against an ideal resampler, white noise (dB per band; the 0–2 kHz band within 0.01 dB):

| file, transposition | 4–6 kHz | 6–8 | 8–10 | 10–12 | 12–14 | 14–16 | 16–18 | 18–20 |
|---|---|---|---|---|---|---|---|---|
| 48 kHz, 0 | −0.07 | −0.16 | −0.31 | −0.55 | −0.85 | −1.21 | −1.60 | −1.98 |
| 48 kHz, +2 | −0.16 | −0.32 | −0.56 | −0.93 | −1.43 | −2.04 | −2.86 | −3.78 |
| 48 kHz, −2 | −0.10 | −0.24 | −0.52 | −0.97 | −1.67 | −2.67 | −4.02 | −5.70 |
| 44.1 kHz, 0 | −0.09 | −0.22 | −0.47 | −0.88 | −1.51 | −2.39 | −3.62 | −5.09 |
| 44.1 kHz, +2 | −0.09 | −0.21 | −0.41 | −0.74 | −1.23 | −1.87 | −2.68 | −3.69 |
| 44.1 kHz, −2 | −0.12 | −0.31 | −0.69 | −1.28 | −2.18 | −3.52 | −5.27 | images |

Transposed down, Simpler adds images above the source's top that an ideal resampler leaves out (a 44.1 kHz file 7 semitones down: 11 dB under the passband at 16 kHz, 32 dB at 22 kHz). The kernel reproduces all of it: against Live, 20 noise pads (44.1 and 48 kHz, −7 to +5 semitones and +25 cents) lie within 0.02 dB in every 2 kHz band to 22 kHz, and 44 click-train pads within 0.05 dB, all with a constant +0.008 dB of Live's over the velocity law's level.

**Against the second check's recordings** (Live 12.4.6, 2026-10-29, the per-pad captures of four m5 plans and PIRAMIT's), `render.py`'s render of the same plans with `live_sr` 48000 plays all 25 pads within 0.045 dB of Live, full band and hat band (3.5 kHz up): 19 within 0.003 dB, and the 6 whose Volume Live held a display step under (−0.045 dB, sent as text then) at −0.042 dB. Without it the same pads lay 0.002–0.95 dB under Live's level as `render.py` gave it (v1orig-3's 48 kHz hat 0.95 dB, PIRAMIT's hats 0.33–0.38 dB, its two 192 kHz snares 0.17–0.18 dB). The kernel measured on 12.4.16 holds on 12.4.6.

**In the plan** (`plan --live-sr 48000`, `suite run --live-sr 48000`; off by default). The plan carries `live_sr`, and `estimate_levels` and `render_plan` play each pad through Simpler's resampler at it (`render.pad_shot`): a pad's Volume rises by what Simpler takes off its sound. Kicks and the 808 are left as they were (the 808 stays on the ideal resampler). Timing and lengths stay as before: the kernel is symmetric, and a pad's voice keeps its length. Tags hf-1 and hf-1-ft are m5's and m5-ft's outputs planned and scored so. Tags hf-0 and hf-0-ft are m5's own plans rendered and scored with `live_sr`, as Live plays them.

| plan level (48 beats, mean over the 22 scenarios) | m5 as `render.py` played it | m5 as Live plays it (hf-0) | with `--live-sr` (hf-1) |
|---|---|---|---|
| distance from a perfect kit | 1.198 dB [1.152] | 1.267 dB [1.311] | 1.213 dB [1.172] |
| balance | 0.512 dB [0.476] | 0.472 dB [0.500] | 0.506 dB [0.487] |
| balance within its stem group | not scored | 0.566 dB [0.378] | 0.597 dB [0.381] |
| hats against the kit | −0.90 dB [−0.57] | −1.26 dB [−0.93] | −0.94 dB [−0.57] |
| open hats | +0.15 dB [−0.72] | −0.28 dB [−1.13] | +0.14 dB [−0.71] |

htdemucs_ft in brackets. Every other score of all 48 beats equals m5's (m5-ft's): drum, 808 and timing scores, analysis and plan. Against hf-0, `--live-sr` brings 13 scenarios closer to a perfect kit and 9 further off [16 and 6]. On htdemucs the balance is worse on 13 scenarios and better on 9 [10 and 12], since the hats, raised back to the plan's levels, now sit further from the median sound.

**Scored within each stem group, it stays off** (2026-11-16). The balance above is each sound against the median sound with the 808 among the drums, though the two groups' faders are matched to two stems. `levels.balance_in_group_abs_db` takes each sound against the median sound of its own group (`evaluate.level_scores`' `balance_in_group_db`); the 808, alone in its group on every beat, adds nothing. Tags hf-0g, hf-1g, hf-0g-ft and hf-1g-ft are hf-0's, hf-1's and their -ft's stored plans scored again (`suite run --steps score --reuse hf-0`, and so on): every score the records held before came out the same on all 48 beats. The rule set beforehand: `--live-sr 48000` becomes the default if, with it, the median over the 48 beats of this balance is no worse on both models. It is worse on both:

| plan level, median over the 48 beats | m5 as Live plays it (hf-0g) | with `--live-sr` (hf-1g) | beats better / worse / equal |
|---|---|---|---|
| balance within its stem group | 0.190 dB [0.195] | 0.240 dB [0.245] | 18 / 27 / 3 [24 / 22 / 2] |
| balance | 0.305 dB [0.365] | 0.340 dB [0.405] | 20 / 25 / 3 [27 / 19 / 2] |
| distance from a perfect kit | 0.990 dB [0.720] | 0.905 dB [0.755] | 23 / 21 / 4 [33 / 10 / 5] |

Over scenarios the balance within the group is better on 9, worse on 12 and equal on 1 [10, 12 and 0]. Per sound (medians over every sound of a role on the 48 beats), `--live-sr` brings the hats and open hats closer to a perfect kit and leaves the kicks and snares about where they were: hats −0.88 → −0.43 dB [−0.65 → −0.40], open hats −0.34 → +0.16 dB [−0.65 → −0.28], snares −0.34 → −0.24 dB [−0.57 → −0.57], kicks −0.05 → −0.05 dB [+0.10 → +0.13], while within the drums the snares' |balance| goes 0.17 → 0.28 dB [0.17 → 0.35] and the kicks' 0.66 → 0.81 dB [0.64 → 0.54]. Why (2026-11-18, [12](12-replica-mode.md#known-limits)): with `--live-sr` the pads sit where the separated stems hold them, as they do made and played without it, and the suite's clipped mix holds the hats about 0.35 dB over the snares against the truth (its master clipper takes more off loud attacks), of which the separated stems keep part (+0.12 dB, htdemucs_ft +0.18); Live's loss on the hats of plans made without it happens to offset that. `--live-sr 48000` stays an option, off by default.

**The locators.** In 3/4 (meter34-1's meter) a cue asked at beat 9 went to 12, as on 2026-10-29: `set_or_delete_cue` puts a cue on the nearest line of the Arrangement's grid, which follows the horizontal zoom. `zoom_view(3, "Arranger", False)` zooms in. Four steps put beat 9 and 10.5 on the grid. 25 more put 90.125 (an eighth of a beat, off screen) there exactly. After 20 steps out, 10.5 went to 12 again. Up and down (0 and 1) zoom the tracks' height: 13 steps left beat 9 at 12. `current_song_time` takes effect only after the call that sets it, and refuses a time past the song's length ("Cannot set the Songtime behind the Songlength"). Nothing in the LOM sets the grid, Snap to Grid or a cue's time. The song's first bar line cannot be moved off 0 s either: `Song.start_time` is the playback start marker, and there is no song offset or time signature marker to set. So bar 1 can only land on the music's first bar line by shifting the plan: every note, clip and locator starts (bar − phase) beats later. `plan --align-bar1` does that, off by default ([01](01-pipeline.md#bar-1-on-request)); no plan made with it had been built in Live then (full-1's was on 2026-11-18, [below](#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)).

### Live 12.4.16, a whole plan with Glide (2026-11-18)

glides-1's whole plan (htdemucs, `--slides` on the g1 analysis: 72 beats at 135.986 BPM, 55 808 notes, 6 of them legato), built by `live-build` (ableton-live-mcp 2.4.2's `build_from_blueprint`, 5 s, every read-back clean, voices 1), its 808 and drums recorded with `capture_stems` (76 beats at 48 kHz, resampled to 44.1 kHz) and set against `render.py`'s render of the same plan:
- **One voice takes over the release of the chain before, at any pitch.** 43 notes came while the note before still sounded in its release, 0.4–27.6 ms after its end (37 at another pitch, 6 at its own). Each note's lag behind `render.py`'s was read by cross-correlation over a window from 1 ms before it; the 6 notes that came after a release (the first included) lag 0.43, 0.38, 0.19 and 0.09 ms over windows of 20, 30, 40 and 60 ms, so the window's length shifts every lag alike and the 43 are read against those 6. With `render.GLIDE_TAKEOVER` off, which starts them on time, the 43 lagged 0.78–0.97 ms more than the 6 (median 1.05–1.22 ms); rendered with the takeover on (1 ms late), 0.04–0.22 ms less. The 6 slides then lay within 0.04 ms of the clean notes over 30–60 ms windows, and the 808's difference from the render went from 19.9 to 32.4 dB under it. `GLIDE_TAKEOVER` is on since.
- **The plan made with it** (sl-2: those 43 notes planned 1 ms earlier, their ends kept), built and recorded the same way: every 808 note within 0.18 ms of `render.py`'s (p90 0.17 ms), each note's level within 0.03 dB, the difference 32.6 dB under the render. The drums played within 0.05 ms of `render.py`'s.
- **Still different:** `render.py`'s 808 has short bursts above 1 kHz about 8 ms before the end of 3 chains' last notes that Live's recording lacks, about 50 dB under the track's energy. Not investigated.
- **On the suite** with `--slides` (sl-0 → sl-2, the same analyses and matches): only glides-1 and glides-2 moved, and swing66-2 on htdemucs_ft. glides' 808 median |cents| 3.25 → 3.20 and onset p90 17.945 → 17.935 ms, its median |balance| 0.24 → 0.29 dB and within each stem group 0.18 → 0.205 dB (htdemucs_ft: 5.05 → 5.10 cents; swing66's balance 0.19 → 0.18 dB). Over the 48 beats, plan |balance| 0.5088 → 0.5111 dB (htdemucs_ft 0.4779 → 0.4774) and the 808's median |cents| 4.3765 → 4.3742 (9.5379 → 9.5402). The takeover is on because Live plays it, though glides' balance reads worse with it.
- **Not measured:** per-note Glide Time. Nothing was judged by ear.

### Live 12.4.16, four more plans and a stopped build (2026-11-18)

Live 12.4.16 Trial, an empty, unsaved scratch set. Plans of the suite (calibration v2) were built by `live-build` (ableton-live-mcp 2.4.2's `build_from_blueprint`, the [live] extra), their drum and 808 tracks recorded with `capture_stems` (48 kHz, resampled to 44.1 kHz) and set against `render.py`'s render of the same plan: each hit's and note's lag by cross-correlation, levels over a window after each hit. Tags ab-0 and ab-1 are current main's plans without and with `--align-bar1`, on m5's analyses; -ft marks htdemucs_ft.
- **A plan moved onto Live's bars** (full-1, `plan --align-bar1`, htdemucs). Its first bar line lay 0.4059 s in, and the plan moved 3.0798 beats, onto bar 2. Built in 4 s, every read-back clean. Both locators landed where planned, on beats 4.0 and 68.0. The four reference stems' clips started at beat 3.0798, a fractional beat, unwarped, start marker 0. Recorded from beat 0, its drums and 808 were `render.py`'s render delayed by exactly the move: 198 drum hits within 0.03 ms (p90; max 0.20 ms), each pad within 0.19 dB (the drum track 1.1 dB under at 8–16 kHz: Simpler's top-end loss), 76 808 notes within 0.16 ms (p90) and 0.06 dB, the 808's pitch within 0.13 cents (p90).
  - **On the suite** (ab-0 → ab-1, both models), `--align-bar1` changes no score but the plan's rhythm, whose first bar line becomes the analysis'. The plan's downbeat F goes 0.924 → 0.939 on both models: full-1 and full-2 0 → 1 (their first bar line was 400 ms off), tempo72-1 and tempo72-2 0.667 → 0 (the analysis' bar line is 420 and 1,250 ms off). leadin-1's first bar line goes from 0 to 27 ms off, the analysis' error. The mean |first bar line error| over scenarios goes 18.2 → 57.5 ms (htdemucs_ft 18.2 → 56.9). 5 plans moved, 7 on htdemucs_ft; two of those by about 1 ms, a first bar line 1 ms before a bar line of Live's, which the 20 ms rule, measured from 0 s, does not leave in place.
  - It stays off by default, as [01](01-pipeline.md#bar-1-on-request) argued: a wrong bar line moves with it. Now measured.
- **A plan with choke groups** (rolls-1, `--chokes`, htdemucs; the closed and open hat pads in group 1). Every read-back clean: `choke_groups` checked 2, none wrong. Of its 280 hits, 12 were cut by another pad of the group. Over 2–40 ms after each cut the recording held what `render.py`'s 1 ms cut leaves, within 0.19 dB (median 0.04 dB); an open hat that rang on would read higher. Drum hits within 0.03 ms (p90).
  - **On the suite** with `--chokes` (both models, 48 beats): 5 plans get a choke group on htdemucs (full-1, full-2, producer-1, rolls-1, rolls-2), 3 on htdemucs_ft. Only producer-1's scores move: its open hat 0.10 dB closer to a perfect kit (−1.11 → −1.01 dB) and 0.10 dB further off within its stem group (0.11 → 0.21 dB), the plan's |balance| over the 48 beats 0.5117 → 0.5120 dB. Nothing moves on htdemucs_ft.
- **Files over full scale** (v1orig-3: the kick's file at +5.1 dBFS and the snare's at +1.6 dBFS, played from copies scaled to full scale; `files.scaled` 2). Every Simpler held its scaled copy. The kick's 56 hits where it holds over 80 % of the window played a median 0.002 dB from `render.py`'s. The snare's 16 hits played a median 0.006 dB from them below 2.5 kHz (in its own bands: it never holds 80 % of a full-band window).
- **An htdemucs_ft plan, as a short check** (full-2, 12 pads, `live-build --bars 5-12`; no locator in the excerpt). 13 Simplers and 12 pad Volumes read back clean. 134 drum hits within 0.025 ms (p90). Against `render.py`, the kick 0.0 dB, the snare −0.03 dB and the hats 0.5–0.86 dB under (Simpler's top-end loss). 35 808 notes within 0.08 ms (p90) and 0.08 dB. The whole check took about 35 s: the build 7 s, 34 beats (the 8 bars and a 2-beat tail) recorded in 15 s, scored in seconds. Deleting its tracks afterwards is not counted.
- **An 808 note in the release of its own pitch.** One note, 36.3 ms after the note before it ended, started 1.085 ms late in Live. `render.py`, whose release reaches −60 dB 35.7 ms after a note's end, plays it on time. Live's voice may last to its 50 ms Release time. One note only; nothing was changed ([10](10-roadmap.md#6-the-open-issues)).
- **A build that stops half way.** A test blueprint had, on its 4th track, an instrument Live does not have. `build_from_blueprint` stopped with "build_tracks stopped: Could not insert 'NoSuchSynth': Device NoSuchSynth not found.. It left '808 (synth)' (…), 'Drums (library)' (Drum Rack), 'other (notes)' (Drift), '8-MIDI' (no device) in the set: delete them, or open a new set, before building again". The set held exactly those 4 tracks, with the plan's tempo already set and no locator.
  - A set that still held a build's locators was refused before anything was built: "The set is not empty (locator 'A (1)' at beat 0, …): open a new Live set first".
  - `refdissect live-build` printed both as a traceback; since 2026-11-18 it prints the message alone on stderr and exits 1.
- **The muted "vocals (notes)" track was armed.** After every build that track, the last MIDI track the build makes, was armed. The recordings were made after disarming it. Found on 2026-11-29 (İÇERİYE's build, the same): Live 12.4.16 arms a MIDI track that a device lands on while it has none, and takes the arm from every other track (exclusive arm), so the last MIDI track `build_tracks` fills keeps it. ableton-live-mcp 2.5.0 puts the arms back itself (`put_back_arms`); the 2.4.2 the [live] extra pins does not. `live-build` now reads every track's arm after `build_from_blueprint` and disarms the tracks this build made (the last ones of the set, one per row of `build_from_blueprint`'s report, by index) that Live left armed; the report's `disarmed` lists those Live disarmed. An armed empty track of the user's is left as it was, also one named as a track of the blueprint, and the 808's track selected is the build's (checked in the simulator, with Live's arming done by hand; not yet in Live).

### What the build does with it

- **Snap is off** on every Simpler, and **the 808's filter** too. Measured on the second check: hits play their whole files, and no 808 note is delayed by its pitch.
- **The 808's release stays at Live's 50 ms.** It is sent explicitly, and `render.py` and the level estimate play it (`render._release`). It was chosen over a short release for two reasons: Live was measured at 50 ms only, and on PIRAMIT's 20 plan notes that end in a rest the bass stem holds a median −7.5 dB over the next 40 ms (against the note's last 20 ms), where Live's release gives −7.9 dB, `render.py`'s old 5 ms fade −10.7 and the same law at 5 ms −18.3 (the last one extrapolated, not measured).
- **One voice per pad, and the 808's restart.** `render_plan`, the level estimate and `estimate_from_plan` play a hit or 808 note that comes while its voice still sounds as Live does: the old voice fades over 1 ms and the new one starts 1 ms late. `make_plan` starts each such note 1 ms early, so Live sounds it where the analysis heard it: on PIRAMIT 98 of the 630 drum notes and 62 of the 101 808 notes.
- **With Glide, a note in the release of the chain before takes the voice over** (since 2026-11-18). At any pitch, it cuts that chain over 1 ms and starts 1 ms late in `render.py` and `estimate_from_plan`, and the plan starts it 1 ms earlier, as a note of its pitch does without Glide; Live 12.4.16 played it so on a whole plan ([above](#live-12416-a-whole-plan-with-glide-2026-11-18)). 0959c65 had made it so by analogy, and it was kept behind `render.GLIDE_TAKEOVER`, off, until Live measured it. Plans without Glide are unchanged either way.
- **`pad_levels` still reads a pad against its own hits summed.** Read against the hits cut as Live plays them, the suite's plans sat 1.30 dB from a perfect kit instead of 1.20 (htdemucs_ft 1.27 instead of 1.19): a stem keeps a sound's tail under its next hit, as the suite's truth sums them.
- **Pads load by content, and the build checks them.** Each pad's file goes into the User Library under a name of its content, and every Simpler's file is read back.
- **The plan carries its meter**, which the build sets before the locators; a locator Live still moves is deleted, not kept where Live put it.
- **On the suite** (plan and score again, m4 → m5, htdemucs_ft in brackets; [12](12-replica-mode.md#what-each-stage-measured) has the rest): distance from a perfect kit 1.247 → 1.198 dB [1.231 → 1.152], balance 0.552 → 0.512 dB [0.497 → 0.476]; the plan's meter right 0.909 → 0.955 and its downbeat F 0.892 → 0.924; every F1 the same. m4's own plans, played as Live plays them, would sit at 1.259 [1.242] and 0.566 [0.506] dB.

## A blueprint for `build_from_blueprint`

`refdissect blueprint WORK [--out FILE]` writes the plan as a blueprint, version 1: one JSON document that ableton-live-mcp's `build_from_blueprint` tool builds in an empty set. The format is ableton-live-mcp's (`docs/blueprint-v1.md` and the JSON Schema `MCP_Server/schemas/blueprint-v1.schema.json`, released in v2.4.0, unchanged in v2.4.1, which the [live] extra pins). It goes to `WORK/blueprint.json` by default, and the command exits 1 on a plan it cannot write.

```bash
uv run refdissect blueprint "$W/song/refdissect"     # no Live, no [live] extra
```

It is what `live-build` writes and builds ([above](#how-live-build-builds)): the tempo, the meter, the locators and `live.build_spec`'s tracks, decided without Live, plus what loading by path leaves to Live, each Simpler's `playback_mode` and each pad's filter off.

| Blueprint | From |
|---|---|
| `format`, `version` | `"ableton-mcp-blueprint"`, `1` |
| `name` | the song's name, as the plan names the 808's one-shot: the folder that holds the stems' folder (else the work folder's) |
| `made_by` | `"refdissect <version> <commit>"`, `+` after the commit when the package's files differ from it |
| `tempo`, `length_beats` | the plan's |
| `time_signature` | the plan's meter (`live.meter_of`) |
| `locators` | `{"name", "beat"}`: each section's first bar line (the plan's beat, on the notes' time base: the song's seconds) lowered to the eighth of a beat at or before it, a beat within 0.001 under an eighth on it (`blueprint.locator_beat`) |
| `files["808"]` | the one-shot (source, the name `live.sample_808` gave it, the first 8 hex digits of its SHA-1), when the plan has one |
| `files["pad-<note>"]` | each pad's file, under the name `live.pad_sample` gives it, with `gain_db` (the pad's `file_db`) only where that is under 0, and its SHA-1's start |
| `tracks` | `live.build_spec(plan)`, with each sampler naming its file by its key in `files` (`"file": "808"`, `"file": "pad-38"`) in place of `"sample"`, and its `playback_mode` (`render.pad_settings`' for a pad, `one_shot`; `render.settings_808`'s for the 808, `classic`); `"F On": "Off"` and `"Fade In": 0` in each pad's settings (`blueprint.PAD_OFF`; a Simpler made by path starts with a 0.1 ms Fade In, the browser's with none); the 808's `voices` only where the plan has them; stems' paths absolute, their clips' `start` the plan's move (`render.moved_beats`: 0 unless the plan was made with `--align-bar1`) |
| `meta` | the plan file's name and the first 12 hex digits of its SHA-1 (the build ignores `meta`) |

There is no `checks` field: every read-back is on by default. The command keeps `live-build`'s checks that need no Live: an 808 one-shot whose content is not the one the plan named, and a pad whose file cannot be read, stop it. It also refuses what the format cannot hold: a choke group past 16 and a voices count outside 1–32. A locator at or past the plan's end, which `--direct` sent and the blueprint's validator refuses, is left out and logged. No plan of the suite or PIRAMIT's has one.

**Locators, and why they are not at the notes' exact beat.** The plan's locators and notes share one time base: beats from the song's 0 s, so a section's locator sits on its first bar line (İÇERİYE's at 0.453, 16.453, … beats: the first bar line lies 0.2719 s in, at 100 BPM). Live cannot place a cue there: `set_or_delete_cue` puts a new cue on the nearest line of the Arrangement's grid, and nothing in the LOM sets a cue's time. At the default zoom beat 0.0685 was refused and a 3/4 beat 9 went to 12; zoomed in as `build_from_blueprint` does (30 steps), an eighth of a beat landed exactly (90.125, Live 12.4.16, 2026-11-16), the finest grid measured. So the blueprint lowers each locator to the eighth of a beat at or before it (`blueprint.locator_beat`): never after its bar line, at most an eighth of a beat before it, a short pre-roll (İÇERİYE's 0.375, 16.375, …: 46.8 ms early). Raised to the eighth above (0.5, 16.5: 28 ms late), playback started from a locator would miss the section's downbeat notes. The plan keeps 3 decimals, so a beat within 0.001 under an eighth counts as on it (3.9995 is 4.0), and one just over it stays there (4.001 is 4.0, not 4.0 less 75 ms or 4.125). Until 2026-11-29 the blueprint rounded to the nearest whole beat, which could put a locator up to half a beat early: İÇERİYE's sat at 0, 16, …, 272 ms before every section's first notes. A plan made with `--align-bar1` has its bar lines on Live's, whole beats, which stay where they are. Not yet built in Live at an eighth that is not a whole beat other than the probe's 90.125: a cue Live moves is still deleted and reported (`locators_moved`).

Checked on PIRAMIT's plan and on three m5 plans of the suite (v1orig-3, producer-1, glides-1), plus v1orig-3's fs-3 plan, whose kick and snare files peak over full scale (2026-11-14):
- ableton-live-mcp's validator (`python -m MCP_Server.blueprint`, at 0dcca86 of `feat/reference-jobs`) found no problem in any of the five, files on disk included.
- Turned back into a `build_tracks` spec by ableton-live-mcp's own `blueprint.build_spec`, every track equals `live.build_spec(plan)`: the same notes (1,881 on PIRAMIT's, 328 to 459 on the others), devices, settings, pad Volumes and faders, with the 808's `voices` the plan's. The only difference is that `build_from_blueprint` adds each copy's `sample_path`, so Live 12.4 and later load the files by path, not through the browser.
- The copies `build_from_blueprint` writes into the User Library have the names and SHA-1s of the ones `live-build --direct` wrote, the two scaled ones (−5.1 and −1.6 dB) included.
- The m5 plans were made before `file_db` (2026-10-29), so no pad of v1orig-3's m5 plan is scaled; its fs-3 plan carries the scaling.
- These checks came before the blueprint said each Simpler's `playback_mode` and turned the pads' filter off (later on 2026-11-14); the tests turn a blueprint back into `live.build_spec`'s spec without those two.

`build_from_blueprint` built blueprints of `refdissect`'s in Live 12.4.16 on 2026-11-14 ([above](#verified-in-live)).

## A short live check

Live has no export API and the Trial cannot export, so a live check records in real time: the two checks of 2026-10-29 took about 1 to 1.5 h each. `refdissect live-build work --bars A-B` builds bars A to B of the plan only, counted from 1 on Live's ruler in the plan's meter.
- The excerpt starts at 0. Its drum, 808 and melodic notes that start in those bars move back by bar A's start and end by bar B's end. Its locators move alike, and its clips last the excerpt.
- The stems are cut, sample for sample in their own format, at the same instants (bar A's start and bar B's end at the plan's tempo). They go into `excerpt-A-B/` beside the plan, or `--stems-out`. `live-build` has `build_from_blueprint` cut them, each named by its content (`--direct` cut them under their own names, [what changed](#what-changed-from---direct)).
- The 808's one-shot and settings, the pads and the levels are the plan's.
- A note that starts before bar A is left out, also where it still sounds into the excerpt. An 808 note that slid from it starts on its own.
- Bars count on Live's ruler from beat 0, not from the grid's bar lines. By default the plan stays at the song's seconds and its locators carry the first bar line (full-1's m5 plan has them at beats 0.92 and 64.92), so an excerpt can start mid-bar in the music.
- A plan made with `plan --align-bar1` has the grid's bar lines on Live's ([01](01-pipeline.md#bar-1-on-request)), so the bars of `--bars` are the music's. Where the first bar line came after 0 s, bar 1 is the pickup and bar 2 starts on that line; where it came before, bar 1 does. Its stems' clips start at the move, and `build_from_blueprint` cuts them from where the excerpt starts in the song: at 120 BPM in 4/4, a first bar line 0.4 s in moves 3.2 beats, bars 2–3 take the stems from 0.4 s on and place them at 0, and bar 1 takes 0–0.4 s and places it at beat 3.2 (checked offline on ableton-live-mcp's `blueprint.excerpt` and its simulator).

8 bars at 140 BPM play in 14 s (computed). A whole short check took about 35 s in Live 12.4.16 (2026-11-18, full-2's htdemucs_ft plan, bars 5–12): the build 7 s, 34 beats (the 8 bars and a 2-beat tail) recorded in 15 s, scored in seconds; deleting its tracks afterwards not counted ([above](#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)).

Checked offline on full-1's m5 plan, `render.py`'s render of bars 5–12 (32 beats, 14.116 s) against the same span of the whole plan's render (2026-11-05, logged; Live not called; amplitudes as a fraction of full scale):
- The excerpt's 98 drum hits are the whole render's 98 in those bars, with the same pads, velocities and gains.
- Bar 5 starts at 7.0579413 s, 311,255.21 samples at 44.1 kHz, so 24 hits start one sample apart from the whole render's span and 73 at the same sample. The first starts 45 samples (1 ms) earlier in the excerpt: in the whole plan its pad was still playing a hit from before bar 5, and a retrigger starts 1 ms late. 12 hits end on another sample.
- After the first 0.5 s, where sounds from before bar 5 still ring in the whole render, the difference holds 22 dB less energy than the excerpt's drums and 45 dB less than its 808. Each track's energy is the same within 0.0001 dB. The largest single-sample difference is 0.20 on the drums and 0.22 on the 808, which peak at 0.32 and 0.26.
- Tested with a synthetic plan and ableton-live-mcp faked.

## Not verified in Live

- **How long the browser takes** to find a pad's content name: not timed.
- **A hit after its pad's choked hit**, which the plan starts on time: not yet measured on its own in Live. A plan with a choke group (rolls-1) and an htdemucs_ft plan's excerpt (full-2, bars 5–12) were built and recorded on 2026-11-18 ([above](#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)); no whole htdemucs_ft plan has been built.
- **A pad's Volume sent again as text** where the number did not hold (`build_from_blueprint`'s read-back): every pad held the number in Live 12.4.16 (2026-11-14), so the fallback has not run in Live.
- **Locators off the Arrangement's grid.** Live moves them, and the build deletes them. Zoomed in far enough (`zoom_view(3, "Arranger", False)`, 25 steps or more), every whole beat lands, as the 2026-11-16 probes found ([above](#live-12416-simplers-resampler-and-the-locators-2026-11-16)); ableton-live-mcp v2.4.1 zooms in before placing them (`build_from_blueprint`, so `live-build`): a 3/4 blueprint's locators on beats 0, 9, 21, 33 and 45 all landed (Live 12.4.16, 2026-11-16); `live-build --direct` (gone on 2026-11-16) did not zoom. 11 of the 169 locators of the suite's m5 plans (11 of 170 on m5-ft) lie off Live's bar lines (full and tempo72, whose first bar line is not at 0 s) and are likely to be deleted the same way; such plans, left at the song's seconds, are still not built. With `plan --align-bar1` such a plan's locators lie on Live's bar lines: full-1's, built on 2026-11-18, landed on beats 4.0 and 68.0 as planned ([above](#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)).
- **Bar 1: an excerpt of a moved plan.** Live's bar 1 sits at 0 s, and `plan --align-bar1` moves a plan onto Live's bars. full-1's plan made with it was built and recorded on 2026-11-18: its stems' clips started at the move (beat 3.0798), and its drums and 808 played `render.py`'s render delayed by the move ([above](#live-12416-four-more-plans-and-a-stopped-build-2026-11-18)). An excerpt of such a plan (`--bars`), whose stems are cut from where the excerpt starts in the song, was checked offline only ([above](#a-short-live-check)).
- **A plan made with `--live-sr`, built and recorded.** The kernel was measured on probes, and it matches the second check's per-pad recordings within 0.045 dB. No plan made with it has been built, and no device rate other than 48 kHz has been measured.
- **PIRAMIT against the song.** It has no truth: Live was measured against `render.py`. A later plan of the song was heard as a whole in Live 12.4.16 on 2026-11-16 ([02](02-case-study-piramit.md#in-live)); no pad, level or the one-shot was judged by ear on its own.

## Runs

- **The first draft, by hand.** Before `live-build` existed, the PIRAMIT draft was built with a script calling the same tools: the same tracks plus a separate click track, with the snares chosen by hand. It built 8 tracks, 565 notes, 5 stems and 5 locators in 4.6 s.
- **`refdissect live-build`, into an empty Live 12.4 set** (2026-10-11): 7 tracks, 6 Drum Rack pads with the identified samples and their transpositions, 549 drum notes, 126 808 notes, 5 stems and 8 locators in 9.7 s. That includes waiting for the browser to list the new 808 file.
  - Checked afterwards: every pad holds its sample, every note is in its clip (`read_clip_notes`), every stem is unwarped and starts at beat 0. That last point needed the start-marker fix above, found on this run.
- **`live-build` on `build_tracks`, Live 12.4.2** (2026-10-17): the same plan re-run with the corrected tuning, seven tracks with no problem reported. Read back from Live: the 808's Simpler at +36 st and 0 dB with warping off, the pads at their transpositions (−3, −1, 0 st…), faders and stem mutes as planned, tempo 137, 8 locators. 4.9 s once the 808 file was listed (the first run waits for Live's browser to see it).
- **PIRAMIT with replica mode** (2026-10-22): planned, not built ([02](02-case-study-piramit.md#in-live)).
- **PIRAMIT with replica mode's fixes** (2026-10-29, the m3 code): planned, not built. 630 drum notes on 10 pads (607 on 7 on 2026-10-22), 101 808 notes at Transpose +36 and Detune +2, 8 locators. Three sounds changed pad number (two because the backbone is planned first, one because the new hat took its pad by NCC), so a set built by hand from the 2026-10-22 plan would not line up with it.
- **PIRAMIT at 1f5506d** (`fit-808` and `plan` again on the same analysis): the same notes and pads, each pad at a Volume of its own, −12.1 to 0 dB under a −12.5 dB drum fader (−20.2 dB, every pad at 0 dB, with the m3 code); the 808 on the one-shot that follows its template's periods, at Transpose +36 and Detune +1, its notes starting at their onsets ([02](02-case-study-piramit.md#in-live)). The plan's tracks pass the format check against ableton-live-mcp 2.2.0's `build_tracks`.
- **The first live check** (2026-10-29, the code of 1f5506d, Live 12.4.6): eight m4 plans of the suite, two probes and PIRAMIT's plan, built with `live.build`'s calls and recorded (above). PIRAMIT's build stopped at a pad whose file the browser did not list; its drums were built again without that pad and recorded, and its melodic tracks and stems were not built.
- **PIRAMIT at the live/build merge** (e08d786, `plan` again on the same analysis): 4/4 over 292 beats and the 8 locators as before; 98 of the 630 drum notes and 62 of the 101 808 notes start 1 ms earlier; the kick's pad at −8.1 dB (−8.5) under a −12.6 dB drum fader (−12.5).
- **The second live check** (2026-10-29, the code of 706fe66, Live 12.4.6): four m5 plans and PIRAMIT's plan of e08d786, built and recorded (above). PIRAMIT's plan built whole, in 5 `build_tracks` calls, and every Simpler held its plan's file.
