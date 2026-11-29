"""Stem separation with Demucs, in an environment uv builds on first use
(torch and the model: a few hundred MB, cached after that).

Runs are seeded (seed 0 and one shift by default), so a file separates to the
same stems every time on one device. Two runs of a 30 s v1 beat gave
byte-identical stems on MPS with htdemucs and with htdemucs_ft; seeds 0 and 1
gave drums 20.0 and 20.3 dB SDR apart. separation.json next to the stems says
how they were made (model, seed, shifts, device, package versions, the
input's hash).

torch is pinned: unpinned, the environment resolved torch 2.15.0, whose
MPS stems are wrong (the bass goes to "other": the bass stem's correlation
with the true bass stem -0.01 to 0.06 on 22 new suite beats, against
0.98 for the stored stems), while with 2.14.1 a suite beat separates
byte-identical to its stored stems."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections import deque
from pathlib import Path

WORKER = Path(__file__).with_name("workers") / "separate_worker.py"
PACKAGES = ("demucs==4.1.0", "torch==2.14.1", "soundfile>=0.12", "scipy>=1.11")
DEFAULT_MODEL = "htdemucs"


def command(jobs: list[tuple[str | Path, str | Path]], model: str = DEFAULT_MODEL, device: str | None = None,
            seed: int = 0, shifts: int = 1) -> list[str]:
    """The worker's command line for (audio, out_dir) jobs."""
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is needed to run Demucs in its own environment: https://docs.astral.sh/uv/")
    cmd = [uv, "run", "--isolated", "--no-project", "--python", "3.12"]
    for p in PACKAGES:
        cmd += ["--with", p]
    cmd += ["python", str(WORKER), model, device or "auto", str(int(seed)), str(int(shifts))]
    for audio, out_dir in jobs:
        cmd += [str(Path(audio).expanduser()), str(Path(out_dir).expanduser())]
    return cmd


def separate_many(jobs: list[tuple[str | Path, str | Path]], model: str = DEFAULT_MODEL, device: str | None = None,
                  seed: int = 0, shifts: int = 1, log=None) -> list[dict]:
    """separate() for several files with one model load. Every job is seeded
    alike, so its stems are the ones separate() gives it alone (byte for byte
    on a v1 beat, MPS). log(info) is called as each job finishes."""
    if not jobs:
        return []
    jobs, decoded = _decoded(jobs)
    proc = subprocess.Popen(command(jobs, model, device, seed, shifts), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    done, tail = [], deque(maxlen=40)
    for line in proc.stdout:
        if line.startswith("{") and '"stems"' in line:
            done.append(json.loads(line))
            source = decoded.get(len(done) - 1)
            if source:
                done[-1]["decoded_from"] = source
                info = Path(jobs[len(done) - 1][1]).expanduser() / "separation.json"
                info.write_text(json.dumps(done[-1], indent=1), encoding="utf-8")
            if log:
                log(done[-1])
        else:
            tail.append(line.rstrip())
    if proc.wait() != 0 or len(done) != len(jobs):
        raise RuntimeError("Demucs failed:\n" + "\n".join(tail)[-2000:])
    return done


def _decoded(jobs: list[tuple[str | Path, str | Path]]) -> tuple[list, dict[int, dict]]:
    """The jobs with each file libsndfile cannot open replaced by its ffmpeg
    decode in OUT_DIR/decoded/, and per such job what it was decoded from."""
    from .audio import decode, readable
    out, decoded = [], {}
    for i, (audio, out_dir) in enumerate(jobs):
        audio = Path(audio).expanduser()
        if audio.is_file() and not readable(audio):  # a missing file is the worker's error, as before
            wav = Path(out_dir).expanduser() / "decoded" / f"{audio.stem}.wav"
            decoded[i] = {**decode(audio, wav), "sha256": hashlib.sha256(audio.read_bytes()).hexdigest()}
            audio = wav
        out.append((audio, out_dir))
    return out, decoded


def separate(audio: str | Path, out_dir: str | Path, model: str = DEFAULT_MODEL, device: str | None = None,
             seed: int = 0, shifts: int = 1) -> dict:
    """Stems of audio in out_dir (drums, bass, other, vocals[, guitar, piano])
    and what separation.json records about them."""
    return separate_many([(audio, out_dir)], model, device, seed, shifts)[0]
