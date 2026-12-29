"""Key, beat grid and chord detection (from coverchords)."""
import subprocess
from pathlib import Path

import librosa
import numpy as np

SR = 22050
HOP = 512

QUALITIES = {
    "": (0, 4, 7), "m": (0, 3, 7),
    "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11),
    "sus4": (0, 5, 7), "sus2": (0, 2, 7),
}
SIMPLE = ["", "m"]
# Bigger chords match more notes by accident, so they must win by a margin.
QUALITY_PENALTY = {"": 0, "m": 0, "7": .03, "m7": .03, "maj7": .03, "sus4": .06, "sus2": .06}

KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
DIATONIC_MAJOR = {(0, "M"), (2, "m"), (4, "m"), (5, "M"), (7, "M"), (9, "m")}
DIATONIC_MINOR = {(0, "m"), (3, "M"), (5, "m"), (7, "m"), (7, "M"), (8, "M"), (10, "M")}


def decode(path, rate=SR):
    """Any format ffmpeg can read -> mono float32 at `rate`."""
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(rate), "-f", "f32le", "-"], capture_output=True)
    if p.returncode or not p.stdout:
        raise ValueError(f"ffmpeg could not read {Path(path).name}: {p.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


# ------------------------------------------------------------------- features

def pitch_classes(y, tuning):
    """Semitone spectrogram, C1 up 6 octaves, log compressed."""
    c = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, tuning=tuning, bins_per_octave=36, n_bins=216,
                           fmin=librosa.note_to_hz("C1") / 2 ** (1 / 36)))
    semis = c[0::3] * .5 + c[1::3] + c[2::3] * .5
    return np.log1p(100 * semis / (semis.max() + 1e-9))


def fold(semis, centre, width):
    w = np.exp(-.5 * ((np.arange(72) - centre) / width) ** 2)[:, None]
    return (semis * w).reshape(6, 12, -1).sum(axis=0)


def beat_grid(y, duration, bpm):
    """Beat times covering the whole song, extended into the intro and outro."""
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, trim=False,
                                            start_bpm=bpm or 110, tightness=200 if bpm else 100)
    beats = librosa.frames_to_time(frames, sr=SR, hop_length=HOP)
    if len(beats) < 4:
        step = 60 / (bpm or 100)
        return np.arange(0, duration, step), 60 / step
    step = float(np.median(np.diff(beats)))
    before = np.arange(beats[0] - step, 0, -step)[::-1]
    after = np.arange(beats[-1] + step, duration - step / 2, step)
    return np.concatenate([before, beats, after]), 60 / float(np.mean(np.diff(beats)))


def per_beat(feature, beats, duration):
    edges = librosa.time_to_frames(np.append(beats, duration), sr=SR, hop_length=HOP)
    n = feature.shape[1]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        a = min(max(a, 0), n - 1)
        out.append(np.median(feature[:, a:max(a + 1, min(b, n))], axis=1))
    return np.array(out).T


# --------------------------------------------------------------------- chords

def make_templates(qualities):
    names, treble, bass, penalty = [], [], [], []
    for q in qualities:
        for root in range(12):
            t = np.zeros(12)
            for iv in QUALITIES[q]:
                pc = root + iv
                t[pc % 12] += 1.0            # the note and its octaves
                t[(pc + 7) % 12] += .20      # 3rd harmonic
                t[(pc + 4) % 12] += .08      # 5th harmonic
            b = np.zeros(12)
            for iv in QUALITIES[q][:3]:
                b[(root + iv) % 12] = 1.0 if iv == 0 else (.45 if iv == 7 else .25)
            names.append((root, q))
            treble.append(t)
            bass.append(b)
            penalty.append(QUALITY_PENALTY[q])
    return names, np.array(treble), np.array(bass), np.array(penalty)


def correlate(templates, feature):
    t = templates - templates.mean(axis=1, keepdims=True)
    f = feature - feature.mean(axis=0, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return t @ (f / (np.linalg.norm(f, axis=0, keepdims=True) + 1e-6))


def viterbi(score, change_cost):
    """Best path where switching state at beat t costs change_cost[t]."""
    n, T = score.shape
    best = score[:, 0].copy()
    back = np.zeros((n, T), dtype=int)
    for t in range(1, T):
        top = int(best.argmax())
        switch = best[top] - change_cost[t]
        stay = best >= switch
        back[:, t] = np.where(stay, np.arange(n), top)
        best = np.where(stay, best, switch) + score[:, t]
    path = [int(best.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[path[-1], t]))
    return np.array(path[::-1])


def family(q):
    return "m" if q in ("m", "m7") else "M"


def is_diatonic(chord, key):
    tonic, mode = key
    return ((chord[0] - tonic) % 12, family(chord[1])) in (DIATONIC_MAJOR if mode == "major" else DIATONIC_MINOR)


def find_key(chroma, chords):
    """Krumhansl profile match, cross-checked against the chords themselves."""
    mean = chroma.mean(axis=1)
    played = [c for c in chords if c]
    total = max(len(played), 1)
    ranked = []
    for mode, profile in (("major", KRUMHANSL_MAJOR), ("minor", KRUMHANSL_MINOR)):
        fam = "M" if mode == "major" else "m"
        for tonic in range(12):
            s = np.corrcoef(np.roll(profile, tonic), mean)[0, 1]
            s += sum(is_diatonic(c, (tonic, mode)) for c in played) / total
            home = [c[0] == tonic and family(c[1]) == fam for c in played]
            s += .8 * sum(home) / total
            if home:
                s += .15 * home[0] + .25 * home[-1]
            ranked.append((float(s), (tonic, mode)))
    ranked.sort(key=lambda r: -r[0])
    return ranked


def find_downbeat(chords, bass, per_bar):
    """Bar phase on which chords change most often and the bass moves most."""
    hits = np.zeros(per_bar)
    move = np.r_[0, np.linalg.norm(np.diff(bass, axis=1), axis=0)]
    move /= move.max() + 1e-9
    for i in range(1, len(chords)):
        hits[i % per_bar] += (chords[i] != chords[i - 1]) + .3 * move[i]
    return int(hits.argmax())


def looks_doubled(base, tempo):
    """A quick tempo where chords typically last two bars or more is usually a slow song counted double."""
    if tempo < 115:
        return False
    path = viterbi(base, np.full(base.shape[1], .45))
    lengths = np.diff(np.flatnonzero(np.r_[True, np.diff(path) != 0, True]))
    lengths = lengths[lengths > 1]
    return len(lengths) > 3 and float(np.median(lengths)) >= 7


def stem_file(folder, name):
    for ext in ("flac", "wav"):
        p = Path(folder) / f"{name}.{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no {name} stem in {folder}")


def analyse(path, bpm=None, per_bar=4, detail=False, stems=None, half="auto", shift=0):
    mix = decode(path)
    duration = len(mix) / SR
    if duration < 5:
        raise ValueError("Need at least 5 seconds of audio.")
    if stems:
        part = {n: decode(stem_file(stems, n)) for n in ("bass", "other")}
        n = min(map(len, part.values()))
        harmonic, low = part["bass"][:n] + part["other"][:n], part["bass"][:n]
    else:
        harmonic = low = librosa.effects.harmonic(mix, margin=2.0)
    tuning = float(librosa.estimate_tuning(y=harmonic, sr=SR, bins_per_octave=12))
    beats, tempo = beat_grid(mix, duration, bpm)

    semis = pitch_classes(harmonic, tuning)
    low_semis = pitch_classes(low, tuning) if stems else semis
    high, low = fold(semis, 38, 11), fold(low_semis, 16, 6)
    names, t_tpl, b_tpl, penalty = make_templates(list(QUALITIES) if detail else SIMPLE)

    def match(grid):
        t, b = per_beat(high, grid, duration), per_beat(low, grid, duration)
        return t, b, correlate(t_tpl, t) + .4 * correlate(b_tpl, b) - penalty[:, None]

    treble, bass, base = match(beats)
    if half == "auto":
        half = looks_doubled(base, tempo)
    if half:
        # Keep the half of the beats that the chord changes land on.
        rough = viterbi(base, np.full(len(beats), .45)).tolist()
        beats, tempo = beats[find_downbeat(rough, bass, per_bar * 2) % 2::2], tempo / 2
        treble, bass, base = match(beats)
    rms = librosa.feature.rms(y=mix, hop_length=HOP)
    loud = per_beat(rms, beats, duration)[0]
    silent = loud < .02 * np.percentile(loud, 90)

    none = np.where(silent, 5.0, .25)[None, :]

    def decode_chords(score, cost):
        states = viterbi(np.vstack([score, none]), cost)
        return [names[s] if s < len(names) else None for s in states]

    # Pass 1 knows nothing. Pass 2 favours the key and changes on the bar line.
    T = len(beats)
    chords = decode_chords(base, np.full(T, .45))
    key = find_key(treble, chords)[0][1]
    phase = (find_downbeat(chords, bass, per_bar) + shift) % per_bar
    position = (np.arange(T) - phase) % per_bar
    cost = np.full(T, .75)
    cost[position == 0] = .25
    if per_bar == 4:
        cost[position == 2] = .45
    bonus = np.array([.08 if is_diatonic(c, key) else 0 for c in names])[:, None]
    chords = decode_chords(base + bonus, cost)
    ranked = find_key(treble, chords)

    return {
        "duration": duration, "tempo": tempo, "halved": bool(half), "per_bar": per_bar,
        "tuning_cents": tuning * 100, "key": ranked[0][1],
        "alternatives": [k for _, k in ranked[1:3]], "key_margin": ranked[0][0] - ranked[1][0],
        "beats": beats.tolist(), "phase": phase, "chords": chords,
    }


def make_bars(r):
    n, per = len(r["chords"]), r["per_bar"]
    starts = ([0] if r["phase"] else []) + list(range(r["phase"], n, per))
    return [list(range(s, e)) for s, e in zip(starts, starts[1:] + [n])]
