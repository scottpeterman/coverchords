"""Turn timed words, optional known lyrics and chord changes into a lyric sheet."""
import re
from difflib import SequenceMatcher

CHORD = re.compile(r"^[A-G][#b]?(maj|min|m|dim|aug|sus|add|\+|°)*\d*((sus|add|maj|b|#)\d+)*(/[A-G][#b]?)?$")
HEADER = re.compile(r"^(no )?capo\b|^tuned down a (half|whole) step", re.I)
FILLER = re.compile(r"^(N\.?C\.?|[|%\-–x\d.:]+)$", re.I)


def is_chord_line(line):
    toks = re.sub(r"\([^)]*\)", " ", line).split()
    return any(CHORD.match(t) for t in toks) and all(CHORD.match(t) or FILLER.match(t) for t in toks)


def parse(text):
    """Accepts plain lyrics, chords-over-lyrics sheets and ChordPro. Chords are dropped."""
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        tag = re.match(r"^\{\s*([^:}]+?)\s*(?::\s*(.*?)\s*)?\}$", line)
        if tag:                                       # ChordPro: comments and start_of_x label sections
            name = tag[1].lower()
            if tag[2] and (name in ("c", "comment") or name.startswith("start_of_")) and not HEADER.match(tag[2]):
                out.append({"section": tag[2]})
            elif name.startswith("start_of_"):
                out.append({"section": name[9:].replace("_", " ").capitalize()})
            continue
        head = re.match(r"^\[([^\]]+)\]\s*(\([^)]*\))?$", line)
        if head and not CHORD.match(head[1]):
            out.append({"section": head[1]})
            continue
        line = re.sub(r"\[([^\]]+)\]", lambda m: "" if CHORD.match(m[1]) else m[0], line)
        if (not re.search(r"\w", line) or is_chord_line(line) or HEADER.match(line)
                or re.search(r"\b[A-G][#b]?m?\s*=\s*[A-G]", line)):
            continue
        out.append({"words": line.split()})
    return out


def heard_lines(words):
    """Line breaks for Whisper's own text."""
    lines, cur = [], []
    for w in words:
        if cur and (w[4] != cur[-1][4] or w[0] - cur[-1][1] > 1.2 or
                    (len(cur) >= 9 and re.search(r"[,.!?]$", cur[-1][2]))):
            lines.append(cur)
            cur = []
        cur.append(w)
    return lines + [cur] if cur else lines


def heard_text(words):
    return "\n".join(" ".join(w[2] for w in line) for line in heard_lines(words))


def norm(w):
    return re.sub(r"[^\w]", "", w.lower())


def align(ref, hyp):
    """Match known words to heard words in order. Returns the heard index (or None) for each known word.

    Skipping the end of the lyrics is free, so a clip that stops after the first chorus lands on the
    first chorus rather than the last one."""
    R, H = [norm(w) for w in ref], [norm(w) for w in hyp]
    n, m = len(R), len(H)
    sim = {}

    def score(a, b):
        if a == b:
            return 2.0
        if (a, b) not in sim:
            sim[a, b] = .8 if SequenceMatcher(None, a, b).ratio() >= .6 else -1.2
        return sim[a, b]

    D = [[-.5 * j for j in range(m + 1)]]
    back = [[2] * (m + 1)]
    for i in range(1, n + 1):
        row, bk = [-.5 * i], [1]
        for j in range(1, m + 1):
            best, b = D[i - 1][j - 1] + score(R[i - 1], H[j - 1]), 0
            if D[i - 1][j] - .5 > best:
                best, b = D[i - 1][j] - .5, 1
            if row[j - 1] - .5 > best:
                best, b = row[j - 1] - .5, 2
            row.append(best)
            bk.append(b)
        D.append(row)
        back.append(bk)
    out = [None] * n
    i, j = max(range(n + 1), key=lambda k: D[k][m]), m
    while i > 0 and j > 0:
        b = back[i][j]
        if b == 0:
            if score(R[i - 1], H[j - 1]) > 0:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif b == 1:
            i -= 1
        else:
            j -= 1
    return out


def time_line(words, hits):
    """Fill in times for words Whisper missed, from their neighbours. None if too little of the line was heard."""
    known = [k for k, h in enumerate(hits) if h]
    if len(known) < max(1, .4 * len(words)):
        return None
    span = [(h[0], h[1]) if h else None for h in hits]
    for k in range(len(words)):
        if span[k]:
            continue
        before = max((x for x in known if x < k), default=None)
        after = min((x for x in known if x > k), default=None)
        if before is None:
            t = hits[after][0] - .3 * (after - k)
            span[k] = (max(0, t), max(0, t) + .3)
        elif after is None:
            t = hits[before][1] + .3 * (k - before - 1)
            span[k] = (t, t + .3)
        else:
            a, b = hits[before][1], hits[after][0]
            step = max(0, b - a) / (after - before - 1)
            span[k] = (a + step * (k - before - 1), a + step * (k - before))
    return [{"w": w, "s": round(s, 2), "e": round(e, 2)} for w, (s, e) in zip(words, span)]


def timed_items(words, lyrics):
    if not (lyrics or "").strip():
        return [{"words": [{"w": w[2], "s": w[0], "e": w[1]} for w in line]} for line in heard_lines(words)]
    items = parse(lyrics)
    flat = [w for it in items for w in it.get("words", [])]
    hit = align(flat, [w[2] for w in words])
    out, at = [], 0
    for it in items:
        if "section" in it:
            out.append(it)
            continue
        n = len(it["words"])
        timed = time_line(it["words"], [words[h] if h is not None else None for h in hit[at:at + n]])
        out.append({"words": timed} if timed else {"words": [{"w": w} for w in it["words"]], "unheard": True})
        at += n
    return out


def changes(beats, chords):
    return [[beats[i], c] for i, c in enumerate(chords) if i == 0 or c != chords[i - 1]]


def build(words, lyrics, beats, chords, per_bar, duration):
    """Lyric lines with chords attached to the word being sung when the chord changes."""
    items = timed_items(words, lyrics)
    changed = changes(beats, chords)
    bar = per_bar * (beats[-1] - beats[0]) / max(1, len(beats) - 1)
    lines = [it for it in items if "words" in it and not it.get("unheard")]
    for it, nxt in zip(lines, lines[1:] + [None]):
        it["start"], it["until"] = it["words"][0]["s"], nxt["words"][0]["s"] if nxt else duration
    out = []

    def instrumental(a, b):
        got = [[t, c] for t, c in changed if a <= t < b and c]
        if got:
            out.append({"play": got, "start": a, "until": b})

    first = True
    for it in items:
        if "section" in it or it.get("unheard"):
            out.append(it)
            continue
        ws = it["words"]
        if first:
            intro = []
            while out and "section" in out[-1]:
                intro.insert(0, out.pop())
            if it["start"] > bar:
                instrumental(0, it["start"] - .15)
            out += intro
            first = False
        end, gap = ws[-1]["e"], it["until"] - ws[-1]["e"]
        own_until = end + bar if gap > 2 * bar else it["until"]
        held = next((c for t, c in reversed(changed) if t <= it["start"] + .15), None)
        ws[0]["c"], ws[0]["held"] = [held], not any(abs(t - it["start"]) <= .15 for t, _ in changed)
        for t, c in changed:
            if not it["start"] + .15 < t < own_until - (.15 if own_until == it["until"] else 0):
                continue
            if t >= end:
                it.setdefault("tail", []).append(c)
            else:
                next(w for w in ws if w["e"] > t).setdefault("c", []).append(c)
        out.append(it)
        if gap > 2 * bar:
            it["until"] = own_until
            nxt = next((x["start"] for x in lines if x["start"] > it["start"]), duration)
            instrumental(own_until, nxt - .15)
    if not lines:
        out.append({"play": [c for c in changed if c[1]], "start": 0, "until": duration})
    return out
