import hashlib
import json
import math
import os
import select
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import modal

SHAPES = str(Path.home() / "Developer/wave-bakes/go/shapes.sdf")
HERE = Path(__file__).resolve().parent
DATA = Path("/data")
GPUS = ("L4", "A10", "L40S", "A100-80GB", "RTX-PRO-6000", "H100", "H200", "B200")
OWN = {"scene", "dx", "seconds", "fps", "dir", "shapes", "save", "checkpoint", "resume"}

app = modal.App("wave-cuda")
vol = modal.Volume.from_name("wave-bakes", create_if_missing=True, version=2)
locks = modal.Dict.from_name("wave-locks", create_if_missing=True)

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("g++", "zlib1g-dev")
    .add_local_dir(HERE, "/src", ignore=~modal.FilePatternMatcher("*.cpp", "*.h"))
)
pack_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++")
    .pip_install("numpy", "scipy")
    .add_local_file(HERE.parent / "pack.py", "/pack/pack.py")
    .add_local_file(HERE.parent / "refine.cpp", "/pack/refine.cpp")
)


def compile_bake(arch: str = "native") -> str:
    start = time.monotonic()
    subprocess.run(
        ["nvcc", "-std=c++20", "-O3", f"-arch={arch}", "-x", "cu", "/src/main.cpp", "-lz", "-o", "/tmp/bake"],
        check=True,
        timeout=300,
    )
    print(f"compiled for {arch} in {time.monotonic() - start:.0f}s", flush=True)
    return "/tmp/bake"


def frames_of(run: dict) -> int:
    return math.floor(run["seconds"] * run["fps"] + 0.5) + 1


def saved(folder: Path) -> int:
    end = size = count = 0
    for line in (folder / "frames.txt").read_text().splitlines():
        at, size = map(int, line.split())
        if at != end or size <= 8:
            raise RuntimeError(f"Bad frame {count} in {folder.name}")
        end, count = at + size, count + 1
    if (folder / "frames.raw").stat().st_size != end:
        raise RuntimeError(f"Wrong size of frames.raw in {folder.name}")
    if count:
        with open(folder / "frames.raw", "rb") as f:
            f.seek(end - size)
            data = f.read()
        if len(zlib.decompress(data[8:])) != struct.unpack("<Q", data[:8])[0]:
            raise RuntimeError(f"Bad last frame in {folder.name}")
    return count


def checkpoint_frames(folder: Path) -> int:
    state = folder / "state"
    if not state.is_file():
        return 0
    with open(state, "rb") as f:
        return struct.unpack("<i", f.read(4))[0]


def stamp(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


def finish(name: str) -> None:
    vol.commit()
    count, want = saved(DATA / name), frames_of(json.loads((DATA / name / "run.json").read_text()))
    if count != want:
        raise RuntimeError(f"{name} has {count} of {want} frames")


def bake(folder: Path, run: dict, deadline: float, *options: str) -> bool:
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    binary = compile_bake()
    if time.time() >= deadline:
        return False
    state = folder / "state"
    seen = stamp(state)
    keys = ("scene", "dx", "seconds", "fps")
    cmd = [binary, *(f"{k}={run[k]}" for k in keys), *run["extra"], f"dir={folder}", f"shapes={DATA / run['shapes']}", *options]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        try:
            while True:
                if select.select([proc.stdout], [], [], 5)[0]:
                    text = os.read(proc.stdout.fileno(), 4096)
                    if not text:
                        break
                    sys.stdout.buffer.write(text)
                    sys.stdout.buffer.flush()
                if stamp(state) != seen:
                    seen = stamp(state)
                    vol.commit()
                    print(f"checkpoint at {checkpoint_frames(folder)} frames", flush=True)
                if time.time() >= deadline:
                    return False
            if proc.wait():
                raise RuntimeError(f"bake failed with exit code {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()
    return True


@app.function(image=cuda_image, cpu=4, memory=8192, timeout=600)
def build(arch: str = "sm_89") -> None:
    compile_bake(arch)


@app.function(image=cuda_image, gpu="L40S", volumes={DATA: vol}, cpu=4, memory=16384, timeout=1800)
def _test(name: str, run: dict, deadline: float) -> None:
    vol.reload()
    folder = DATA / name if name else Path("/tmp/test")
    if name and folder.exists():
        raise RuntimeError(f"{name} already exists, pick another --run")
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(run))
    start = time.monotonic()
    if not bake(folder, run, deadline, f"save={int(bool(name))}"):
        raise RuntimeError("Stopped at the time limit")
    if name:
        finish(name)
    print(f"{frames_of(run)} frames in {time.monotonic() - start:.0f}s with compiling", flush=True)


@app.function(image=cuda_image, gpu="L40S", volumes={DATA: vol}, cpu=4, memory=32768, timeout=3600, retries=0)
def _render(name: str, run: dict, checkpoint: int, deadline: float) -> str:
    locks[name] = deadline
    try:
        vol.reload()
        folder = DATA / name
        note = folder / "run.json"
        resume = folder.exists()
        if resume:
            old = json.loads(note.read_text()) if note.is_file() else {}
            if {**old, "seconds": 0} != {**run, "seconds": 0}:
                raise RuntimeError(f"{name} was made with other settings, pick another --run")
            if old["seconds"] == run["seconds"] and checkpoint_frames(folder) and (folder / "done").is_file():
                finish(name)
                return "done"
            if not checkpoint_frames(folder):
                raise RuntimeError(f"{name} has no checkpoint, pick another --run or delete it")
            (folder / "done").unlink(missing_ok=True)
        folder.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps(run))
        done = bake(folder, run, deadline - 60, "save=1", f"checkpoint={checkpoint}", f"resume={int(resume)}")
        if not done:
            vol.commit()
            return f"Stopped at the time limit with {checkpoint_frames(folder)} of {frames_of(run)} frames kept. Run the same command to continue."
        finish(name)
        (folder / "done").touch()
        vol.commit()
        return "done"
    finally:
        locks.pop(name, None)


@app.function(image=pack_image, volumes={DATA: vol}, cpu=6, memory=16384, timeout=3600)
def pack(run: str = "dam", step: float = 1.0, born: int = 1500) -> None:
    vol.reload()
    finish(run)
    with tempfile.TemporaryDirectory() as tmp:
        shim = Path(tmp) / "c++"
        shim.write_text('#!/bin/sh\nexec /usr/bin/c++ -fPIC "$@"\n')
        shim.chmod(0o755)
        env = os.environ | {"PATH": f"{tmp}:{os.environ['PATH']}"}
        cmd = [sys.executable, "/pack/pack.py", str(DATA / run), f"{tmp}/web", str(step), str(born)]
        subprocess.run(cmd, env=env, check=True)
        web = DATA / f"{run}_web"
        shutil.rmtree(web, ignore_errors=True)
        shutil.copytree(f"{tmp}/web", web)
    vol.commit()
    print(f"packed to {run}_web", flush=True)


def prepare(run: str, gpu: str, hours: float, shapes: str, extra: str, **settings) -> dict:
    if run != Path(run).name or run in (".", ".."):
        raise SystemExit("--run must be a plain name")
    if gpu not in GPUS:
        raise SystemExit(f"--gpu must be one of {', '.join(GPUS)}")
    if not 0.05 <= hours <= 24:
        raise SystemExit("--hours must be from 0.05 to 24")
    options = sorted(shlex.split(extra))
    if any("=" not in o or o.split("=")[0] in OWN for o in options):
        raise SystemExit(f"--extra takes key=value, and not {', '.join(sorted(OWN))}")
    data = Path(shapes).expanduser().read_bytes()
    remote = f"shapes-{hashlib.sha256(data).hexdigest()[:12]}.sdf"
    if remote not in [e.path for e in vol.listdir("/")]:
        with vol.batch_upload() as batch:
            batch.put_file(str(Path(shapes).expanduser()), f"/{remote}")
    return {**settings, "extra": options, "shapes": remote}


@app.local_entrypoint()
def test(
    run: str = "",
    gpu: str = "L40S",
    hours: float = 0.1,
    scene: str = "dam",
    dx: float = 0.157,
    seconds: float = 2.0,
    fps: float = 30.0,
    extra: str = "every=10",
    shapes: str = SHAPES,
) -> None:
    job = prepare(run, gpu, hours, shapes, extra, scene=scene, dx=dx, seconds=seconds, fps=fps)
    limit = hours * 3600
    _test.with_options(gpu=gpu, timeout=math.ceil(limit)).remote(run, job, time.time() + limit)


@app.local_entrypoint()
def render(
    run: str = "dam",
    gpu: str = "RTX-PRO-6000",
    hours: float = 2.5,
    scene: str = "dam",
    dx: float = 0.0379,
    seconds: float = 60.0,
    fps: float = 30.0,
    checkpoint: int = 60,
    extra: str = "every=10",
    shapes: str = SHAPES,
) -> None:
    if not run or checkpoint < 1:
        raise SystemExit("--run and --checkpoint are needed")
    job = prepare(run, gpu, hours, shapes, extra, scene=scene, dx=dx, seconds=seconds, fps=fps)
    if locks.get(run, 0) > time.time():
        raise SystemExit(f"{run} is already running")
    limit = hours * 3600
    result = _render.with_options(gpu=gpu, timeout=math.ceil(limit)).remote(run, job, checkpoint, time.time() + limit)
    if result != "done":
        raise SystemExit(result)
    print(f"Finished {run}")
