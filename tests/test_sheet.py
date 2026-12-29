"""python -m unittest tests.test_sheet"""
import unittest

from app import sheet

PASTED = """CAPO 2 — D shapes (sounds in E)
  D = E    G = A

[VERSE 1]
D                G
Walking down the gravel road,
A         D   (let ring)
carrying a heavy load.

[CHORUS]  (building)
Bm           Asus4  A
Sing it to the river

[VERSE 2]
G
Nobody home at the mill

[CHORUS]
Bm           Asus4  A
Sing it to the river
----"""


def heard(text, start=2.0, step=.5, seg=0):
    return [[start + i * step, start + i * step + .4, w, .9, seg] for i, w in enumerate(text.split())]


class Parse(unittest.TestCase):
    def test_pasted_chord_sheet(self):
        got = sheet.parse(PASTED)
        self.assertEqual([g["section"] for g in got if "section" in g], ["VERSE 1", "CHORUS", "VERSE 2", "CHORUS"])
        self.assertEqual([" ".join(g["words"]) for g in got if "words" in g][:2],
                         ["Walking down the gravel road,", "carrying a heavy load."])

    def test_inline_chords_and_short_words(self):
        self.assertEqual(sheet.parse("[G]Oh my [D/F#]home")[0]["words"], ["Oh", "my", "home"])
        self.assertEqual(sheet.parse("A man came by")[0]["words"], ["A", "man", "came", "by"])
        self.assertTrue(sheet.is_chord_line("G  D/F#  Em7  Cadd9 | Bbmaj7 F#m7b5"))


    def test_reads_back_exports(self):
        text = "TUNED DOWN A HALF STEP — E minor shapes (sounds in D# minor)\n  Em = D#m\n\n[Verse]\nEm   C\nHello river"
        pro = "{title: X}\n{key: Em}\n{comment: Tuned down a half step}\n[Em] [C]\n{comment: Verse}\n[Em]Hello [C]river\n{soc}\n{start_of_bridge}"
        want = [{"section": "Verse"}, {"words": ["Hello", "river"]}]
        self.assertEqual(sheet.parse(text), want)
        self.assertEqual(sheet.parse(pro), want + [{"section": "Bridge"}])


class Align(unittest.TestCase):
    def test_clip_lands_on_first_chorus(self):
        words = heard("walking down a gravel road carrying heavy load sing it to the river")
        items = sheet.timed_items(words, PASTED)
        lines = [i for i in items if "words" in i]
        self.assertEqual([bool(i.get("unheard")) for i in lines], [False, False, False, True, True])
        self.assertEqual(lines[2]["words"][0]["s"], words[8][0])
        a = lines[1]["words"][1]                      # "a" was missed and is timed between its neighbours
        self.assertTrue(words[5][1] <= a["s"] <= a["e"] <= words[6][0])

    def test_no_words(self):
        self.assertTrue(all(i.get("unheard") for i in sheet.timed_items([], PASTED) if "words" in i))


class Build(unittest.TestCase):
    def test_chords_sit_on_sung_words(self):
        words = heard("one two three four", 8.0, 1.0) + heard("five six", 13.0, 1.0, 1)
        beats = [i * .5 for i in range(60)]           # bars of 2 s
        chord = {0: [7, ""], 8: [0, ""], 10: [2, ""], 12.5: [4, "m"], 20: [7, ""]}
        chords = [chord[max(k for k in chord if k <= b)] for b in beats]
        out = sheet.build(words, None, beats, chords, 4, 30)
        self.assertEqual(out[0]["play"], [[0, [7, ""]]])
        self.assertEqual([w.get("c") for w in out[1]["words"]], [[[0, ""]], None, [[2, ""]], None])
        self.assertEqual(out[1]["tail"], [[4, "m"]])
        self.assertTrue(out[2]["words"][0]["held"])
        self.assertEqual(out[3]["play"], [[20, [7, ""]]])

    def test_instrumental(self):
        self.assertEqual(sheet.build([], None, [0, 1, 2, 3], [[0, ""]] * 4, 4, 4)[0]["play"], [[0, [0, ""]]])


if __name__ == "__main__":
    unittest.main()
