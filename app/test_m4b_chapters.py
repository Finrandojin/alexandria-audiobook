#!/usr/bin/env python3
"""Unit tests for M4B chapter building.

Run from the app directory (inside the runtime environment that has pydub):
    python -m unittest test_m4b_chapters.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from project import ProjectManager, _heading_regex


def _chunk(text, speaker="Narrator"):
    return {"speaker": speaker, "text": text}


def _timeline(texts, seg_ms=1000, pause_ms=10):
    timeline = []
    start = 0
    for text in texts:
        timeline.append((_chunk(text), [0] * seg_ms, start))
        start += seg_ms + pause_ms
    return timeline


EPUB = [
    {"title": "1: Erster Teil", "heading": "1\nErster Teil"},
    {"title": "2: Zweiter Teil", "heading": "2\nZweiter Teil"},
]


class HeadingRegexTest(unittest.TestCase):
    def test_matches_line_start_heading(self):
        regex = _heading_regex("5\nDie Arroganz loslassen")
        self.assertIsNotNone(regex)
        self.assertIsNotNone(regex.search("Ende.\n\n5\nDie Arroganz loslassen"))

    def test_ignores_mid_sentence_mention(self):
        regex = _heading_regex("5\nDie Arroganz loslassen")
        text = "wie in Kapitel 5, „Die Arroganz loslassen“ beschrieben wird."
        self.assertIsNone(regex.search(text))

    def test_tolerates_punctuation_between_tokens(self):
        regex = _heading_regex("4: Schneller als das Denken")
        self.assertIsNotNone(regex.search("4\nSchneller als das Denken"))

    def test_does_not_match_number_prefix(self):
        regex = _heading_regex("Kapitel 1")
        self.assertIsNone(regex.search("Kapitel 17 beginnt hier."))
        self.assertIsNotNone(regex.search("Kapitel 1 beginnt hier."))

    def test_no_tokens_returns_none(self):
        self.assertIsNone(_heading_regex("!!!"))
        self.assertIsNone(_heading_regex(""))


class EpubChapterGroupingTest(unittest.TestCase):
    def setUp(self):
        self.pm = ProjectManager.__new__(ProjectManager)
        self.pm.root_dir = "."

    def test_groups_follow_epub_structure(self):
        chunks = [
            _chunk("1\nErster Teil"),
            _chunk("Inhalt des ersten Teils."),
            _chunk("Noch etwas Text."),
            _chunk("2\nZweiter Teil"),
            _chunk("Inhalt des zweiten Teils."),
        ]
        groups = self.pm._epub_chapter_groups(chunks, EPUB)
        self.assertEqual(
            groups,
            [("1: Erster Teil", 0, 2), ("2: Zweiter Teil", 3, 4)],
        )

    def test_leading_chunks_become_introduction(self):
        chunks = [
            _chunk("Vorwort."),
            _chunk("1\nErster Teil"),
            _chunk("Inhalt."),
        ]
        groups = self.pm._epub_chapter_groups(chunks, EPUB[:1])
        self.assertEqual(
            groups,
            [("Introduction", 0, 0), ("1: Erster Teil", 1, 2)],
        )

    def test_missing_chapter_is_skipped(self):
        chunks = [_chunk("1\nErster Teil"), _chunk("Inhalt.")]
        groups = self.pm._epub_chapter_groups(chunks, EPUB)
        self.assertEqual(groups, [("1: Erster Teil", 0, 1)])

    def test_two_headings_in_one_chunk_do_not_collapse(self):
        chunks = [_chunk("1\nErster Teil\n\n2\nZweiter Teil"), _chunk("Inhalt zwei.")]
        groups = self.pm._epub_chapter_groups(chunks, EPUB)
        self.assertEqual(
            groups,
            [("1: Erster Teil", 0, 0), ("2: Zweiter Teil", 1, 1)],
        )

    def test_no_match_returns_empty(self):
        chunks = [_chunk("Nur Fließtext ohne Überschrift.")]
        self.assertEqual(self.pm._epub_chapter_groups(chunks, EPUB), [])


class BuildM4bChaptersTest(unittest.TestCase):
    def setUp(self):
        self.pm = ProjectManager.__new__(ProjectManager)
        self.pm.root_dir = "."

    def test_epub_chapters_get_timings(self):
        texts = ["1\nErster Teil", "Inhalt eins.", "2\nZweiter Teil", "Inhalt zwei."]
        timeline = _timeline(texts)
        chapters = self.pm._build_m4b_chapters(timeline, False, EPUB)

        self.assertEqual([title for title, _, _ in chapters],
                         ["1: Erster Teil", "2: Zweiter Teil"])
        self.assertEqual(chapters[0][1], timeline[0][2])
        self.assertEqual(chapters[0][2], timeline[1][2] + len(timeline[1][1]))
        self.assertEqual(chapters[1][1], timeline[2][2])
        self.assertEqual(chapters[1][2], timeline[-1][2] + len(timeline[-1][1]))

    def test_per_chunk_option_wins(self):
        timeline = _timeline(["A.", "B."])
        chapters = self.pm._build_m4b_chapters(timeline, True, EPUB)
        self.assertEqual(len(chapters), 2)
        self.assertTrue(all(title.startswith("[Narrator]") for title, _, _ in chapters))

    def test_single_chapter_when_nothing_detected(self):
        timeline = _timeline(["Erster Satz.", "Zweiter Satz."])
        chapters = self.pm._build_m4b_chapters(timeline, False, None)
        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0][0], "Audiobook")
        self.assertEqual(chapters[0][1], timeline[0][2])
        self.assertEqual(chapters[0][2], timeline[-1][2] + len(timeline[-1][1]))

    def test_english_headings_still_grouped(self):
        texts = ["Prelude text.", "Chapter 1", "Body one.", "Chapter 2", "Body two."]
        timeline = _timeline(texts)
        chapters = self.pm._build_m4b_chapters(timeline, False, None)
        self.assertEqual([title for title, _, _ in chapters],
                         ["Introduction", "Chapter 1", "Chapter 2"])


if __name__ == "__main__":
    unittest.main()
