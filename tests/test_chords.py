"""Synthesise songs with known chords and score the analyser against them.

    python -m tests.test_chords            (prints a table, exits non-zero on failure)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from app import chords as cc

SR = 44100
NOTES = "C C# D D# E F F# G G# A A# B".split()
rng = np.random.default_rng(7)


def hz(midi, cents=0):
    return 440 * 2 ** ((midi - 69 + cents / 100) / 12)


def tone(f, dur, decay, partials=8, vib=0.0):
    t = np.arange(int(dur * SR)) / SR
    phase = 2 * np.pi * f * t + vib * np.sin(2 * np.pi * 5.5 * t)
    y = sum(np.sin(k * phase) * np.exp(-t * decay * (1 + .4 * k)) / k ** 1.2 for k in range(1, partials + 1))
    return y * np.minimum(1, t / .004) * np.minimum(1, (dur - t) / .01)


def add(buf, y, at, gain):
    i = int(at * SR)
    y = y[:max(0, len(buf) - i)]
    buf[i:i + len(y)] += gain * y


def song(chords, bpm, reps, cents=0, band=False, per_bar=4):
    """chords: list of (root, quality, beats)."""
    beat = 60 / bpm
    total = sum(c[2] for c in chords) * reps * beat
    buf = np.zeros(int((total + .5) * SR))
    stems = {n: np.zeros_like(buf) for n in ("drums", "bass", "other", "vocals")}
    truth, t, n = [], 0.0, 0
    for _ in range(reps):
        for root, q, beats in chords:
            truth.append((t, t + beats * beat, (root, q)))
            ivs = cc.QUALITIES[q]
            low = 40 + (root - 4) % 12
            notes = [low] + [m for m in range(low + 5, 68) if (m - root) % 12 in ivs][:5]
            for b in range(beats):
                at = t + b * beat
                for s, m in enumerate(notes):
                    add(stems["other"], tone(hz(m, cents), beat * 1.1, 2.5), at + s * .008, .11 if n % per_bar else .15)
                if band:
                    add(stems["bass"], tone(hz(low - 12, cents), beat * .95, 1.5, 5), at, .3)
                    kick = np.sin(2 * np.pi * 55 * np.arange(int(.15 * SR)) / SR) * np.exp(-np.arange(int(.15 * SR)) / SR * 25)
                    snare = rng.normal(size=int(.12 * SR)) * np.exp(-np.arange(int(.12 * SR)) / SR * 35)
                    add(stems["drums"], kick if n % 2 == 0 else snare, at, .6 if n % 2 == 0 else .25)
                    hat = rng.normal(size=int(.04 * SR)) * np.exp(-np.arange(int(.04 * SR)) / SR * 90)
                    for h in (0, .5):
                        add(stems["drums"], hat, at + h * beat, .12)
                    # Melody: mostly chord tones, one in three is a passing note
                    m = 60 + (root + (rng.choice(ivs) if rng.random() > .33 else rng.choice([2, 5, 9]))) % 12
                    add(stems["vocals"], tone(hz(m, cents), beat, .6, 6, .25), at, .22)
                n += 1
            t += beats * beat
    mix = sum(stems.values())
    peak = np.abs(mix).max() / .8
    return mix / peak, {k: v / peak for k, v in stems.items()}, truth


def score(r, truth):
    good = total = 0
    edges = r["beats"] + [r["duration"]]
    for x in np.arange(.1, truth[-1][1], .05):
        want = next(c for a, b, c in truth if a <= x < b)
        got = r["chords"][max(0, np.searchsorted(edges, x, side="right") - 1)]
        good += got == want
        total += 1
    return good / total


M, m = "", "m"
CASES = [  # name, chords, bpm, reps, key, options, minimum accuracy
    ("I-V-vi-IV in G, guitar", [(7, M, 4), (2, M, 4), (4, m, 4), (0, M, 4)], 96, 5, (7, "major"), {}, .9),
    ("Same, full band", [(7, M, 4), (2, M, 4), (4, m, 4), (0, M, 4)], 96, 5, (7, "major"), {"band": True}, .85),
    ("i-VI-III-VII in F#m, auto half", [(6, m, 4), (2, M, 4), (9, M, 4), (4, M, 4)], 72, 5, (6, "minor"), {"band": True, "half": True}, .85),
    ("i-iv-V in Am, guitar", [(9, m, 8), (2, m, 4), (4, M, 4)], 84, 5, (9, "minor"), {}, .9),
    ("Blues-ish I-IV-V in E, band", [(4, M, 8), (9, M, 4), (4, M, 4), (11, M, 4), (9, M, 4), (4, M, 8)], 120, 3, (4, "major"), {"band": True}, .85),
    ("Two chords a bar in C, band", [(0, M, 2), (7, M, 2), (9, m, 2), (5, M, 2)], 80, 8, (0, "major"), {"band": True}, .8),
    ("Bb, 35 cents flat, band", [(10, M, 4), (7, m, 4), (3, M, 4), (5, M, 4)], 104, 5, (10, "major"), {"band": True, "cents": -35}, .85),
    ("Waltz in D, guitar", [(2, M, 3), (7, M, 3), (2, M, 3), (9, M, 3)], 110, 7, (2, "major"), {"per_bar": 3}, .85),
    ("Sevenths in A, --detail", [(9, "7", 4), (2, "7", 4), (9, "7", 4), (4, "7", 4)], 100, 5, (9, "major"), {"detail": True}, .75),
]


def main():
    failed = 0
    print(f"{'case':32} {'key':10} {'bpm':>9} {'chords':>7} {'w/stems':>8}")
    with tempfile.TemporaryDirectory() as tmp:
        for label, chords, bpm, reps, key, opt, need in CASES:
            opt = dict(opt)
            detail, _ = opt.pop("detail", False), opt.pop("half", None)
            mix, stems, truth = song(chords, bpm, reps, **opt)
            wav = Path(tmp) / "s.wav"
            sf.write(wav, mix, SR)
            per = opt.get("per_bar", 4)
            r = cc.analyse(wav, per_bar=per, detail=detail)
            acc, s_acc = score(r, truth), None
            if opt.get("band"):
                for k, v in stems.items():
                    sf.write(Path(tmp) / f"{k}.wav", v, SR)
                s_acc = score(cc.analyse(wav, per_bar=per, detail=detail, stems=Path(tmp)), truth)
            ok = acc >= need and r["key"] == key and (s_acc is None or s_acc >= need)
            failed += not ok
            print(f"{label:32} {NOTES[r['key'][0]] + ' ' + r['key'][1]:10} {r['tempo']:4.0f}/{bpm:<4} {acc:7.0%} "
                  f"{'' if s_acc is None else format(s_acc, '8.0%')} {'' if ok else '  FAIL'}", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
