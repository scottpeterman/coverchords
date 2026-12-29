import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from flask import Flask, abort, g, jsonify, render_template, request, send_file

from . import db, sheet

app = Flask(__name__)
EXTS = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".webm"}
MIXES = {"backing", "noguitar", "vocals", "bass", "guitar"}
app.jinja_env.globals["exts"] = ",".join(sorted(EXTS))


@app.before_request
def same_origin():
    """Only this app's own pages may change anything."""
    origin = request.headers.get("Origin")
    if request.method != "GET" and origin and origin.split("://")[-1] != request.host:
        abort(403)


def con():
    if "con" not in g:
        g.con = db.connect()
    return g.con


@app.teardown_appcontext
def close(_exc):
    if "con" in g:
        g.con.close()


def song_or_404(sid):
    return con().execute("SELECT * FROM songs WHERE id=?", (sid,)).fetchone() or abort(404)


@app.get("/")
def index():
    q = request.args.get("q", "").strip()
    rows = con().execute(
        "SELECT id, title, artist, duration, status, error, analysis FROM songs WHERE title LIKE :q OR artist LIKE :q "
        "OR lyrics LIKE :q ORDER BY title COLLATE NOCASE", {"q": f"%{q}%"}).fetchall()
    songs = []
    for r in rows:
        a = json.loads(r["analysis"]) if r["analysis"] else None
        songs.append({**dict(r), "key": a["key"] if a else None, "tempo": round(a["tempo"]) if a else None})
    return render_template("index.html", songs=songs, q=q)


@app.get("/song/<int:sid>")
def song(sid):
    return render_template("song.html", s=song_or_404(sid))


def tags(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags=title,artist:stream=codec_type",
                        "-of", "json", str(path)], capture_output=True, text=True)
    info = json.loads(p.stdout or "{}")
    if not any(s.get("codec_type") == "audio" for s in info.get("streams", [])):
        return None
    f = info["format"]
    t = {k.lower(): v for k, v in f.get("tags", {}).items()}
    return float(f.get("duration", 0)), t.get("title"), t.get("artist")


@app.put("/api/upload")
def upload():
    name = Path(request.args.get("name", "")).name
    ext = Path(name).suffix.lower()
    if ext not in EXTS:
        return jsonify(error="not an audio file this app reads"), 400
    db.DATA.mkdir(parents=True, exist_ok=True)
    tmp, sha = db.DATA / f"upload-{os.getpid()}-{time.time_ns()}{ext}", hashlib.sha256()
    try:
        with open(tmp, "wb") as f:
            while chunk := request.stream.read(1 << 20):
                sha.update(chunk)
                f.write(chunk)
        old = con().execute("SELECT id, title FROM songs WHERE sha=?", (sha.hexdigest(),)).fetchone()
        if old:
            return jsonify(id=old["id"], title=old["title"], duplicate=True)
        info = tags(tmp)
        if not info:
            return jsonify(error="no audio found in that file"), 400
        title = info[1] or re.sub(r"[_]+", " ", Path(name).stem).strip() or "Untitled"
        now = time.time()
        # 'new' keeps the worker away until the file is in place.
        cur = con().execute("INSERT INTO songs (title, artist, filename, sha, duration, added, queued_at, status, todo) "
                            "VALUES (?,?,?,?,?,?,?,'new','stems,chords,lyrics')",
                            (title, info[2], "original" + ext, sha.hexdigest(), info[0], now, now))
        home = db.folder(cur.lastrowid)
        shutil.rmtree(home, ignore_errors=True)
        home.mkdir(parents=True)
        tmp.replace(home / ("original" + ext))
        db.update(con(), cur.lastrowid, status="queued")
        return jsonify(id=cur.lastrowid, title=title)
    finally:
        tmp.unlink(missing_ok=True)


def with_fixes(a, fixes):
    """Chord fixes are stored as time ranges, so they survive a change of beat grid."""
    chords = list(a["chords"])
    for t0, t1, c in fixes:
        for i, b in enumerate(a["beats"]):
            if t0 - .05 <= b < t1 - .05:
                chords[i] = c
    return chords


@app.get("/api/song/<int:sid>")
def song_data(sid):
    s = song_or_404(sid)
    out = {k: s[k] for k in ("id", "title", "artist", "duration", "status", "step", "pct", "error", "lyrics")}
    out.update(options=json.loads(s["options"]), view=json.loads(s["view"]), fixes=len(json.loads(s["fixes"])))
    out["mixes"] = [m for m in MIXES if (db.folder(sid) / "mix" / f"{m}.mp3").exists()]
    words = json.loads(s["words"]) if s["words"] else []
    out["heard"] = sheet.heard_text(words)
    if s["analysis"]:
        a = json.loads(s["analysis"])
        a["chords"] = with_fixes(a, json.loads(s["fixes"]))
        out["analysis"] = a
        out["sheet"] = sheet.build(words, s["lyrics"], a["beats"], a["chords"], a["per_bar"], a["duration"])
    return jsonify(out)


@app.post("/api/song/<int:sid>")
def save(sid):
    """Save any of: title, artist, lyrics, view, fix ([t0, t1, chord]), clear_fixes."""
    s, d, cols = song_or_404(sid), request.get_json(), {}
    if "title" in d:
        cols["title"] = str(d["title"]).strip() or s["title"]
    if "artist" in d:
        cols["artist"] = str(d["artist"]).strip() or None
    if "lyrics" in d:
        cols["lyrics"] = str(d["lyrics"]).strip() or None
    if "view" in d:
        cols["view"] = {**json.loads(s["view"]), **d["view"]}
    if "fix" in d:
        t0, t1, c = d["fix"]
        if c is not None and not (0 <= int(c[0]) < 12 and re.fullmatch(r"[\w#+/()°]{0,12}", c[1])):
            abort(400)
        cols["fixes"] = json.loads(s["fixes"]) + [[float(t0), float(t1), c]]
    if d.get("clear_fixes"):
        cols["fixes"] = []
    if cols:
        db.update(con(), sid, **cols)
    return jsonify(ok=True)


@app.post("/api/song/<int:sid>/run")
def rerun(sid):
    """Queue steps again. Unfinished steps stay on the list."""
    s, d = song_or_404(sid), request.get_json(silent=True) or {}
    if s["status"] in ("running", "queued"):
        return jsonify(error="already queued"), 409
    want = set(d.get("steps", [])) | {x for x in s["todo"].split(",") if x}
    cols = {"todo": ",".join(x for x in ("stems", "chords", "lyrics") if x in want)}
    if "options" in d:
        o = d["options"]
        half = o.get("half", "auto")
        bpm = float(o["bpm"]) if o.get("bpm") else None
        if (bpm is not None and not 30 <= bpm <= 300) or not 2 <= int(o.get("per_bar", 4)) <= 12:
            return jsonify(error="tempo must be 30-300 and beats per bar 2-12"), 400
        cols["options"] = {"half": half if half == "auto" else bool(half), "per_bar": int(o.get("per_bar", 4)),
                           "shift": int(o.get("shift", 0)), "detail": bool(o.get("detail")), "bpm": bpm}
    db.update(con(), sid, status="queued", queued_at=time.time(), error=None, abort=0, **cols)
    return jsonify(ok=True)


@app.post("/api/song/<int:sid>/stop")
def stop(sid):
    song_or_404(sid)
    con().execute("UPDATE songs SET status='stopped' WHERE id=? AND status='queued'", (sid,))
    con().execute("UPDATE songs SET abort=1 WHERE id=? AND status='running'", (sid,))
    con().commit()
    return jsonify(ok=True)


@app.delete("/api/song/<int:sid>")
def delete(sid):
    if song_or_404(sid)["status"] == "running":
        return jsonify(error="stop it first"), 409
    con().execute("DELETE FROM songs WHERE id=?", (sid,))
    con().commit()
    shutil.rmtree(db.folder(sid), ignore_errors=True)
    return jsonify(ok=True)


@app.get("/audio/<int:sid>/<mix>")
def audio(sid, mix):
    s = song_or_404(sid)
    if mix != "original" and mix not in MIXES:
        abort(404)
    p = db.folder(sid) / (s["filename"] if mix == "original" else f"mix/{mix}.mp3")
    return send_file(p, conditional=True) if p.exists() else abort(404)


@app.get("/api/status")
def status():
    rows = con().execute("SELECT id, title, status, step, pct FROM songs WHERE status IN ('running','queued') "
                         "ORDER BY status DESC, queued_at").fetchall()
    return jsonify(online=time.time() - db.get_state(con(), "heartbeat", 0) < 30, jobs=[dict(r) for r in rows])


if __name__ == "__main__":
    from waitress import serve
    db.connect().close()
    serve(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8096")), threads=8, max_request_body_size=2 << 30)
