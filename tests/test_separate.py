"""The separator's command line and how its output is read, with a stand-in
worker: no Demucs, torch or model download."""

import json
import sys

import pytest

from refdissect import separate as sep


def test_separator_command_and_its_output(tmp_path, monkeypatch):
    cmd = sep.command([("a.wav", "out")], "htdemucs_ft", None, 3, 2)
    assert cmd[-7:] == [str(sep.WORKER), "htdemucs_ft", "auto", "3", "2", "a.wav", "out"]
    lines = ["Downloading", json.dumps({"stems": {}, "seed": 3}), "mps failed (x); using the CPU",
             json.dumps({"stems": {}, "seed": 3})]
    script = "import sys\nfor line in sys.argv[1:]: print(line)"
    monkeypatch.setattr(sep, "command", lambda *a, **k: [sys.executable, "-c", script, *lines])
    seen = []
    out = sep.separate_many([("a", "b"), ("c", "d")], log=seen.append)
    assert [o["seed"] for o in out] == [3, 3] and len(seen) == 2
    fails = [sys.executable, "-c", "import sys; print('boom'); sys.exit(1)"]
    monkeypatch.setattr(sep, "command", lambda *a, **k: fails)
    with pytest.raises(RuntimeError, match="boom"):
        sep.separate("a.wav", tmp_path)


def test_the_worker_pins_torch():
    """torch 2.15.0 (what an unpinned environment resolved) gave wrong MPS
    stems; the pinned 2.14.1 gives the stored ones."""
    cmd = sep.command([("a.wav", "out")])
    pins = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--with"]
    assert "torch==2.14.1" in pins and "demucs==4.1.0" in pins


def _m4a(tmp_path):
    """A 1 s stereo tone as .m4a (AAC), and the WAV it was made from."""
    import shutil
    import subprocess

    import numpy as np
    import soundfile as sf
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    t = np.arange(44100) / 44100
    x = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], 1) * 0.5
    sf.write(tmp_path / "a.wav", x, 44100)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp_path / "a.wav"), "-c:a", "aac",
                    str(tmp_path / "a.m4a")], check=True)
    return tmp_path / "a.m4a", x


def test_an_m4a_is_separated_from_its_ffmpeg_decode(tmp_path, monkeypatch):
    """libsndfile does not open .m4a ("Format not recognised" on İÇERİYE's
    .m4a, and the worker crashed); it is decoded to the stems' decoded/ and
    separation.json says from what."""
    import hashlib

    import soundfile as sf
    m4a, x = _m4a(tmp_path)
    script = ("import json, sys, pathlib\n"
              "for a, o in zip(sys.argv[1::2], sys.argv[2::2]):\n"
              "    i = {'stems': {}, 'audio': a}\n"
              "    pathlib.Path(o).mkdir(parents=True, exist_ok=True)\n"
              "    (pathlib.Path(o) / 'separation.json').write_text(json.dumps(i))\n"
              "    print(json.dumps(i))")
    monkeypatch.setattr(sep, "command", lambda jobs, *a, **k: [sys.executable, "-c", script,
                                                                *[str(p) for j in jobs for p in j]])
    info = sep.separate(m4a, tmp_path / "stems")
    wav = tmp_path / "stems" / "decoded" / "a.wav"
    assert info["audio"] == str(wav)
    assert info["decoded_from"]["path"] == str(m4a) and info["decoded_from"]["decoder"].startswith("ffmpeg")
    assert info["decoded_from"]["sha256"] == hashlib.sha256(m4a.read_bytes()).hexdigest()
    assert json.loads((tmp_path / "stems" / "separation.json").read_text()) == info
    y, sr = sf.read(wav, always_2d=True)
    assert sr == 44100 and y.shape[1] == 2 and abs(len(y) - len(x)) < 4096
    assert sorted((tmp_path / "stems").glob("*.wav")) == []  # no extra "stem" beside the stems


def test_the_song_is_read_through_ffmpeg(tmp_path):
    """analyze (the mix in separation.json), check-rebuild --reference and a
    listening round read the song with audio.read / audio.native."""
    import numpy as np

    from refdissect import audio
    m4a, x = _m4a(tmp_path)
    y = audio.read(m4a, stereo=True)
    assert y.shape[0] == 2 and 0.3 < float(np.sqrt(np.mean(y[0] ** 2))) < 0.4  # 0.354 in the WAV
    z, sr = audio.native(m4a)
    assert sr == 44100 and z.shape[1] == 2


def test_without_ffmpeg_it_says_what_to_do(tmp_path, monkeypatch):
    import shutil

    from refdissect.audio import read
    (tmp_path / "a.m4a").write_bytes(b"\0\0\0\x20ftypM4A " + bytes(64))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="install ffmpeg"):
        read(tmp_path / "a.m4a")
    with pytest.raises(RuntimeError, match="install ffmpeg"):
        sep.separate(tmp_path / "a.m4a", tmp_path / "stems")


def test_a_path_starting_with_a_dash_is_not_an_option(tmp_path, monkeypatch):
    """ffmpeg read the output "-o/decoded/-dash.wav" as an option
    ("Unrecognized option 'o/decoded/-dash.wav'")."""
    import shutil
    m4a, _ = _m4a(tmp_path)
    shutil.copy(m4a, tmp_path / "-dash.m4a")
    monkeypatch.chdir(tmp_path)
    jobs, decoded = sep._decoded([("-dash.m4a", "-o")])
    assert (tmp_path / "-o" / "decoded" / "-dash.wav").is_file() and decoded[0]["path"] == "-dash.m4a"
    assert str(jobs[0][0]) == "-o/decoded/-dash.wav"


def test_space_reads_an_m4a(tmp_path, capsys):
    """refdissect space read the song with sf.read: "Format not recognised"."""
    from refdissect.cli import main
    m4a, _ = _m4a(tmp_path)
    main(["space", str(m4a)])
    assert len(json.loads(capsys.readouterr().out)["width"]) == 1
