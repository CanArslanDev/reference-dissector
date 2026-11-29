"""Each drum sound alone (shots.one_shots): the one-shot a pad plays."""

import numpy as np
import pytest
import soundfile as sf

from refdissect import pipeline, shots
from refdissect.audio import SR, band, samples


def inside(shot: np.ndarray, sound: np.ndarray, band_name: str = "hat", lag_ms: float = 2.0) -> float:
    """dB of the shot's band_name band (mono, first 120 ms) that the sound,
    at its best lag within lag_ms and its least-squares gain, explains."""
    s = band(np.atleast_2d(shot.T).mean(axis=0), band_name).astype(np.float64)
    h = band(sound, band_name).astype(np.float64)
    n = min(len(s), len(h), samples(120))
    best = 0.0
    for lag in range(samples(5 - lag_ms), samples(5 + lag_ms) + 1):  # the shot's sound starts PRE (5 ms) in
        hh = np.r_[np.zeros(lag), h][:n]
        c = max(0.0, float(s[:n] @ hh) / float(hh @ hh))
        best = max(best, c * c * float(hh @ hh) / float(s[:n] @ s[:n]))
    return 10 * np.log10(best + 1e-12)


@pytest.fixture(scope="module")
def wide(kit, tmp_path_factory):
    """12 bars at 137 BPM in stereo: a hat on every 8th, left (1 : 0.3),
    so under the snare on beats 2 and 4, which is in the middle with the
    kick on 1 and the "and" of 3."""
    d = tmp_path_factory.mktemp("wide")
    step = 60 / 137 / 4
    n = int((0.03 + 12 * 16 * step + 1) * SR)
    x = np.random.default_rng(9).standard_normal((n, 2)).astype(np.float32) * 0.002
    for s in range(12 * 16):
        a = int(round((0.03 + s * step) * SR))
        if s % 2 == 0:
            h = kit["hat"] * (0.4 if s % 4 == 0 else 0.3)
            x[a:a + len(h)] += h[:, None] * np.array([1.0, 0.3], np.float32)
        if s % 8 == 4:
            x[a:a + len(kit["snare"])] += 0.8 * kit["snare"][:, None]
        if s % 16 in (0, 10):
            x[a:a + len(kit["kick"])] += 0.9 * kit["kick"][:, None]
    sf.write(d / "drums.wav", x, SR, subtype="FLOAT")
    sf.write(d / "bass.wav", np.zeros(len(x), np.float32), SR, subtype="FLOAT")
    return d


@pytest.mark.slow
def test_a_co_hitting_sound_s_one_shot_holds_it_alone(wide, kit, tmp_path):
    """The hat plays under every snare: the snare template (the hits'
    average) holds it, and a pad that played the template played both
    (İÇERİYE: plan --own-sounds' snare pad). templates/<name>.wav is the
    sound alone, in the stem's channels, as long as the sound itself."""
    a = pipeline.analyze(wide, tmp_path, log=lambda *_: None, tracker=False)
    tpl = {name: sf.read(tmp_path / "templates" / f"{name}.wav")[0] for name in a["templates"]}
    snare = max(tpl, key=lambda k: inside(tpl[k], kit["snare"], "snare"))
    hat = max(tpl, key=lambda k: inside(tpl[k], kit["hat"]))
    assert snare != hat
    one = tpl[snare]
    assert one.ndim == 2 and one.shape[1] == 2  # the stem's two channels
    # the template held the hat at -13.3 dB of its hat band; the snare alone at -23.7 dB (noise against noise)
    assert inside(np.load(tmp_path / "templates" / f"{snare}.npy"), kit["hat"]) > -15
    assert inside(one, kit["hat"]) < -22
    assert inside(one, kit["snare"], "snare") > -0.1  # and is the snare
    # the snare's sample is 250 ms long, the next hat 219 ms on: not the template's fixed 350 ms
    assert 0.2 <= a["templates"][snare]["one_shot"]["length_s"] < 0.3
    # the hat, left: louder on the left channel by 1 / 0.3 (10.5 dB) in its band
    h = [band(tpl[hat][:, c].astype(np.float32), "hat") for c in (0, 1)]
    assert 9.5 < 10 * np.log10((h[0] ** 2).sum() / (h[1] ** 2).sum()) < 11.5
    # match and evaluate compare the template, which stays the hits' average
    assert np.load(tmp_path / "templates" / f"{snare}.npy").shape == (samples(350),)


def test_one_shots_take_out_what_plays_with_a_sound(kit):
    """Unit: a snare that always plays with a hat, the hat also alone; the
    templates are the averages discover would give (snare + hat); events
    carry the gains layers.explain gives."""
    from types import SimpleNamespace
    n = 30 * SR
    x = np.zeros((2, n), np.float32)
    rng = np.random.default_rng(1)
    events = {"hat": [], "snare": []}
    hat, snare = kit["hat"], kit["snare"]
    for k in range(120):
        t = 0.2 + k * 0.23
        g = float(rng.uniform(0.6, 1.0))
        a = int(round(t * SR))
        x[:, a:a + len(hat)] += g * hat * np.array([[1.0], [0.5]])
        events["hat"].append({"t": t, "gain": g})  # t: where the sound starts, PRE into its window
        if k % 4 == 2:
            gs = float(rng.uniform(0.7, 1.0))
            x[:, a:a + len(snare)] += gs * snare
            events["snare"].append({"t": t, "gain": gs})
    pre = samples(5)

    def avg(y):
        return np.r_[np.zeros(pre), y][:samples(350)].astype(np.float32)
    both = snare.copy()
    both[:len(hat)] += hat
    tps = [SimpleNamespace(name="hat", band="hat", audio=avg(hat)),
           SimpleNamespace(name="snare", band="snare", audio=avg(both))]
    got = shots.one_shots(x, tps, events)
    one, info = got["snare"]
    assert one.shape[1] == 2 and info["hits"] == 30 and info["with_others"] == 30
    assert inside(one, hat) < -20  # the snare alone: -23.7 dB (noise against noise)
    assert inside(np.c_[avg(both)], hat) > -6  # the template's average held it
    m = min(len(one), pre + len(snare))
    truth = np.r_[np.zeros(pre), snare][:m]
    r = float(one[:m, 0] @ truth / np.sqrt((one[:m, 0] @ one[:m, 0]) * (truth @ truth)))
    assert r > 0.99
    mono, _ = shots.one_shots(x.mean(axis=0), tps, events)["hat"]
    assert mono.ndim == 1


def test_a_long_song_reads_a_bounded_number_of_hits():
    """Every hit kept a 700 ms stereo window: a 4-minute 16th hat (2,226
    hits) peaked at 3.4 GB. At most MAX_HITS are read, evenly over the song,
    in float32: here 90 s of 16ths at 140 BPM (826 hits) peaked at 1,274 MB
    before, 127 MB now."""
    import tracemalloc
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((2, 90 * SR)) * 0.01).astype(np.float32)
    tpl = rng.standard_normal(samples(350)).astype(np.float32)
    times = np.arange(0.5, 89.0, 60 / 140 / 4)
    events = {"hat": [{"t": float(t), "gain": 0.5} for t in times]}
    tracemalloc.start()
    try:
        got = shots.one_shots(x, [SimpleNamespace(name="hat", audio=tpl, band="hat")], events, passes=2)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(times) > 3 * shots.MAX_HITS and got["hat"][1]["hits"] == shots.MAX_HITS
    assert peak < 200e6


def test_the_hits_read_do_not_fall_on_one_place_in_the_bar(kit):
    """A 16th hat with another sound on each downbeat, as one template:
    read evenly spaced, a step of a whole bar (241 hits, 16 read: every
    16th) read only the downbeats, and the one-shot was the other sound."""
    from types import SimpleNamespace

    from conftest import burst
    hat, down = kit["hat"], burst(11, 200, 2000, 9000, 60)
    step, pre = 60 / 140 / 4, samples(5)
    x = np.random.default_rng(0).standard_normal(int((241 * step + 2) * SR)).astype(np.float32) * 1e-4
    events = []
    for i in range(241):
        a, y = int(round((0.5 + i * step) * SR)), down if i % 16 == 0 else hat
        x[a:a + len(y)] += 0.5 * y
        events.append({"t": a / SR, "gain": 1.0})
    tp = SimpleNamespace(name="hat", audio=np.r_[np.zeros(pre), hat].astype(np.float32), band="hat")
    one, info = shots.one_shots(x, [tp], {"hat": events}, passes=1, max_hits=16)["hat"]
    assert info["hits"] == 16 and info["with_others"] <= info["hits"]
    y = one[pre:pre + len(hat)]
    assert float(y @ hat / np.linalg.norm(y) / np.linalg.norm(hat)) > 0.95


def test_a_one_shot_ends_where_its_sound_does():
    t = np.arange(SR) / SR
    decaying = np.random.default_rng(0).standard_normal(SR) * np.exp(-t / 0.02)
    end = shots.decay_end(decaying[None, :])
    assert abs(end / SR - 0.02 * 50 / 8.69 - 0.01) < 0.03  # -50 dB at 20 ms per 8.69 dB
    # another sound 150 ms on, as loud (İÇERİYE's perc and the next downbeat): cut before it
    later = decaying + np.r_[np.zeros(int(0.15 * SR)), decaying[:SR - int(0.15 * SR)]]
    assert shots.decay_end(later[None, :]) < int(0.15 * SR) + samples(10)
    # a clap's bursts rise again within 40 ms of its peak: not cut there
    clap = sum(np.r_[np.zeros(samples(d)), decaying][:SR] for d in (0, 12, 24))
    assert shots.decay_end(clap[None, :]) > samples(60)
