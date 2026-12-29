"""python -m app.chord_step SONG STEMS_DIR OUT.json OPTIONS_JSON"""
import json
import sys
from pathlib import Path

from . import chords

song, stems, out, opt = sys.argv[1:]
opt = json.loads(opt)
r = chords.analyse(Path(song), stems=Path(stems), bpm=opt.get("bpm"), per_bar=opt.get("per_bar", 4),
                   detail=opt.get("detail", False), half=opt.get("half", "auto"), shift=opt.get("shift", 0))
r["beats"] = [round(b, 3) for b in r["beats"]]
r["bars"] = chords.make_bars(r)
Path(out).write_text(json.dumps(r))
