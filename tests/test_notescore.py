"""notescore: notes against a reference reading, on a grid of 16ths."""

from refdissect import notescore as ns

GRID = {"bpm": 120.0, "phase": 0.5}
STEP = 60 / 120 / 4
TRUTH = {"grid": GRID,
         "patterns": {"A": {"required": [{"pitch": 60, "on": 0, "off": 8}, {"pitch": 64, "on": 8, "off": 16}],
                            "dontcare": [{"pitch": 62, "on": 7, "off": 9}]}},
         "bars": {"A": [1, 3]}, "background": [48]}


def note(pitch, bar, on, off):
    t0 = GRID["phase"] + (bar - 1) * 16 * STEP
    return {"pitch": pitch, "t": t0 + on * STEP, "end": t0 + off * STEP}


def right():
    return [note(60, b, 0, 8) for b in (1, 3)] + [note(64, b, 8, 16) for b in (1, 3)]


def test_the_reference_itself_scores_one():
    s = ns.score(right(), TRUTH)
    assert (s["recall"], s["precision"], s["onset"]["f1"], s["pieces"]) == (1.0, 1.0, 1.0, 1.0)
    assert s["wrong_cells"] == 0 and s["bars"] == 2


def test_a_bar_without_a_pattern_is_not_scored():
    assert ns.score(right() + [note(71, 2, 0, 16)], TRUTH)["wrong_cells"] == 0


def test_wrong_cells_by_kind():
    extra = [note(72, 1, 0, 4), note(35, 1, 0, 2), note(61, 1, 0, 3), note(48, 1, 0, 16), note(62, 1, 7, 9),
             note(60 - 12, 3, 8, 9), note(64 - 12, 3, 8, 10)]
    s = ns.score(right() + extra, TRUTH)
    # 48 is a background pitch (bar 1, and under the C in bar 3), 62 at 7-9 is not asked about
    assert s["wrong"] == {"harmonic": 4, "sub": 2, "low": 2, "other": 3}
    assert s["background_cells"] == 17 and s["recall"] == 1.0
    assert s["precision"] == round(32 / (32 + 11), 3)


def test_a_late_start_keeps_its_cells_and_loses_its_onset():
    late = [note(60, 1, 3, 8), note(64, 1, 8, 16), note(60, 3, 0, 8), note(64, 3, 9, 16)]
    s = ns.score(late, TRUTH)
    assert s["held_cells"] == 32 - 3 - 1
    assert s["onset"]["matched"] == 3 and s["onset"]["given"] == 4  # one 16th late is within the tolerance
    assert ns.score(late, TRUTH, tol=3.0)["onset"]["f1"] == 1.0


def test_a_held_note_in_pieces():
    cut = [note(60, 1, 0, 3), note(60, 1, 3, 6), note(60, 1, 6, 8), note(64, 1, 8, 16)]
    s = ns.score(cut, dict(TRUTH, bars={"A": [1]}))
    assert s["recall"] == 1.0 and s["pieces"] == 2.0  # 3 pieces and 1
    assert s["onset"]["given"] == 4 and s["onset"]["matched"] == 2


def test_readers():
    assert ns.from_beats([{"pitch": 60, "start_time": 2.0, "duration": 1.0}], 120.0) == [
        {"pitch": 60, "t": 1.0, "end": 1.5}]
    assert ns.from_basicpitch([{"midi": 61, "start_s": 0.1, "end_s": 0.3}]) == [{"pitch": 61, "t": 0.1, "end": 0.3}]


def test_a_start_is_counted_once_in_the_bar_whose_16ths_it_is_nearest():
    """Truth in bars 1 and 2; a wrong start on the last 16th of bar 1 counts
    against precision at any tolerance (at 3 16ths it fell between the two
    bars' windows), and a start a little before bar 2's line that its first
    note takes is not also a wrong one of bar 1's."""
    truth = {"grid": GRID, "patterns": {"A": {"required": [{"pitch": 60, "on": 0, "off": 8}]}},
             "bars": {"A": [1, 2]}}
    notes = [note(60, 1, 0, 8), note(60, 2, -0.8, 8), note(67, 1, 15, 16)]
    for tol in (1.0, 3.0):
        s = ns.score(notes, truth, tol=tol)["onset"]
        assert (s["matched"], s["asked"], s["given"]) == (2, 2, 3), tol


def test_a_truth_of_bars_that_play_nothing():
    """Bars where the listener hears no note: nothing is asked, and every
    cell held there is wrong."""
    truth = {"grid": GRID, "patterns": {"V": {"required": []}}, "bars": {"V": [1, 2]}}
    s = ns.score([note(64, 1, 0, 4)], truth)
    assert s["recall"] is None and s["wrong_cells"] == 4 and s["precision"] == 0.0
    assert ns.score([], truth)["wrong_cells"] == 0
