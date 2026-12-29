"""Runs queued songs one at a time: stems -> chords -> lyrics.

Each step is its own process. That frees GPU memory between steps, lets Stop work mid-step, and keeps
Demucs (PyTorch) and Whisper (CTranslate2) from loading each other's CUDA libraries.
"""
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import db

STEMS_PYTHON = os.environ.get("STEMS_PYTHON", sys.executable)
DEVICE = os.environ.get("DEVICE", "cuda")
ROOT = Path(__file__).resolve().parent.parent
MIXES = {"backing": ("drums", "bass", "other"), "noguitar": ("drums", "bass", "vocals"),
         "vocals": ("vocals",), "bass": ("bass",), "guitar": ("other",)}


class Stopped(Exception):
    pass


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


def beat(con):
    db.set_state(con, "heartbeat", time.time())


def run(con, sid, step, cmd, env=None):
    """Run a step, tracking progress from its output, and kill it if the user presses Stop."""
    db.update(con, sid, step=step, pct=0)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT,
                         env={**os.environ, **(env or {})}, start_new_session=True)
    tail, last = b"", 0.0
    try:
        while True:
            if select.select([p.stdout], [], [], 1)[0]:
                chunk = os.read(p.stdout.fileno(), 4096)
                if not chunk:
                    break
                tail = (tail + chunk)[-6000:]
            if time.time() - last > 1:
                last = time.time()
                beat(con)
                if con.execute("SELECT abort FROM songs WHERE id=?", (sid,)).fetchone()["abort"]:
                    raise Stopped()
                seen = re.findall(rb"(\d+)%\||PROGRESS (\d+)", tail)
                if seen:
                    db.update(con, sid, pct=float(seen[-1][0] or seen[-1][1]))
        if p.wait():
            text = re.split(r"[\r\n]+", tail.decode(errors="replace").strip())
            raise RuntimeError(f"{step} failed: " + " / ".join(x for x in text if "%|" not in x)[-600:])
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def stems(con, sid, src, home):
    dest = home / "stems"
    if not all((dest / f"{n}.flac").exists() for n in ("drums", "bass", "other", "vocals")):
        tmp = home / "tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        run(con, sid, "Splitting instruments",
            [STEMS_PYTHON, "-m", "demucs", "-n", "htdemucs", "-d", DEVICE, "--flac", "-o", str(tmp),
             "--filename", "{stem}.{ext}", str(src)], {"LD_LIBRARY_PATH": ""})
        shutil.rmtree(dest, ignore_errors=True)
        (tmp / "htdemucs").rename(dest)
        shutil.rmtree(tmp, ignore_errors=True)
    out = home / "mix"
    out.mkdir(exist_ok=True)
    for name, parts in MIXES.items():
        part = out / f"{name}.part.mp3"
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
        for s in parts:
            cmd += ["-i", str(dest / f"{s}.flac")]
        if len(parts) > 1:
            cmd += ["-filter_complex", f"amix=inputs={len(parts)}:normalize=0,alimiter=limit=0.95:level=0"]
        run(con, sid, "Making practice mixes", cmd + ["-b:a", "192k", str(part)])
        part.replace(out / f"{name}.mp3")


def chords(con, sid, src, home):
    out = home / "chords.json"
    opt = json.loads(con.execute("SELECT options FROM songs WHERE id=?", (sid,)).fetchone()["options"])
    run(con, sid, "Finding chords",
        [sys.executable, "-m", "app.chord_step", str(src), str(home / "stems"), str(out), json.dumps(opt)])
    db.update(con, sid, analysis=json.loads(out.read_text()))


def lyrics(con, sid, src, home):
    out = home / "words.json"
    run(con, sid, "Listening to the lyrics",
        [sys.executable, "-m", "app.lyrics", str(home / "stems" / "vocals.flac"), str(out)],
        {"WHISPER_CACHE": str(db.DATA / "models")})
    db.update(con, sid, words=json.loads(out.read_text()))


STEPS = {"stems": stems, "chords": chords, "lyrics": lyrics}


def process(con, row):
    sid, home = row["id"], db.folder(row["id"])
    db.update(con, sid, status="running", error=None, abort=0)
    log(f"start: {row['title']}")
    t0 = time.time()
    try:
        todo = [s for s in row["todo"].split(",") if s]
        while todo:
            STEPS[todo[0]](con, sid, home / row["filename"], home)
            todo.pop(0)
            db.update(con, sid, todo=",".join(todo))
        db.update(con, sid, status="done", step=None, pct=None, queued_at=None)
        log(f"done: {row['title']} in {time.time() - t0:.0f}s")
    except Stopped:
        db.update(con, sid, status="stopped", step=None, pct=None, abort=0)
        log(f"stopped: {row['title']}")
    except Exception as e:
        if con.execute("SELECT 1 FROM songs WHERE id=?", (sid,)).fetchone() is None:
            return
        db.update(con, sid, status="failed", error=str(e), step=None, pct=None)
        log(f"FAILED: {row['title']}: {e}")


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    con = db.connect()
    con.execute("UPDATE songs SET status='queued' WHERE status='running'")
    con.commit()
    log(f"worker up, device {DEVICE}")
    while True:
        row = con.execute("SELECT * FROM songs WHERE status='queued' ORDER BY queued_at, id LIMIT 1").fetchone()
        beat(con)
        if row:
            process(con, row)
        elif "--once" in sys.argv:
            return
        else:
            time.sleep(1.5)


if __name__ == "__main__":
    main()
