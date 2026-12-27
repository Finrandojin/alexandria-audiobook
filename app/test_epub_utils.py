#!/usr/bin/env python3
"""Unit tests for EPUB chapter extraction.

Run from the app directory:
    python -m unittest test_epub_utils.py
"""

import os
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from epub_utils import chapter_metadata, extract_epub_chapters, extract_epub_text


CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""


def _xhtml(title, body):
    return f"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>{title}</title></head>
<body>{body}</body>
</html>
"""


def _make_epub(path, manifest_items, spine_ids, files, nav=None, ncx=None, book_title="Test Book"):
    manifest = "\n".join(
        f'<item id="{item_id}" href="{href}" media-type="{media_type}"'
        + (f' properties="{properties}"' if properties else "")
        + "/>"
        for item_id, href, media_type, properties in manifest_items
    )
    spine = "\n".join(f'<itemref idref="{item_id}"/>' for item_id in spine_ids)
    toc_attr = ' toc="ncx"' if ncx else ""
    opf = f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>{book_title}</dc:title>
  </metadata>
  <manifest>
    {manifest}
  </manifest>
  <spine{toc_attr}>
    {spine}
  </spine>
</package>
"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml", CONTAINER)
        zf.writestr("OEBPS/content.opf", opf)
        if nav:
            zf.writestr("OEBPS/nav.xhtml", nav)
        if ncx:
            zf.writestr("OEBPS/toc.ncx", ncx)
        for name, content in files.items():
            zf.writestr(f"OEBPS/{name}", content)


class EpubChapterTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def _path(self, name="book.epub"):
        return os.path.join(self.tmpdir.name, name)

    def test_epub3_nav_titles_and_fallbacks(self):
        nav = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<body>
  <nav epub:type="toc">
    <ol>
      <li><a href="chapter1.xhtml">Prologue</a></li>
      <li><a href="chapter2.xhtml#start">The Beginning</a></li>
    </ol>
  </nav>
  <nav epub:type="page-list"><ol><li><a href="chapter1.xhtml#p1">1</a></li></ol></nav>
</body>
</html>
"""
        files = {
            "chapter1.xhtml": _xhtml("Ignored title", "<h1>Prologue</h1><p>One two three.</p>"),
            "chapter2.xhtml": _xhtml("Ignored title", "<h1>The Beginning</h1><p>Four five six seven.</p>"),
            "chapter3.xhtml": _xhtml("Ignored title", "<h2>Heading Only</h2><p>Eight nine.</p>"),
            "chapter4.xhtml": _xhtml("Document Title", "<p>Ten eleven twelve.</p>"),
            "empty.xhtml": _xhtml("Empty", "<p> </p>"),
        }
        path = self._path()
        _make_epub(
            path,
            manifest_items=[
                ("nav", "nav.xhtml", "application/xhtml+xml", "nav"),
                ("c1", "chapter1.xhtml", "application/xhtml+xml", None),
                ("c2", "chapter2.xhtml", "application/xhtml+xml", None),
                ("c3", "chapter3.xhtml", "application/xhtml+xml", None),
                ("c4", "chapter4.xhtml", "application/xhtml+xml", None),
                ("empty", "empty.xhtml", "application/xhtml+xml", None),
            ],
            spine_ids=["nav", "c1", "c2", "c3", "c4", "empty"],
            files=files,
            nav=nav,
        )

        chapters = extract_epub_chapters(path)
        self.assertEqual(
            [chapter["title"] for chapter in chapters],
            ["Prologue", "The Beginning", "Heading Only", "Document Title"],
        )
        self.assertEqual([chapter["index"] for chapter in chapters], [0, 1, 2, 3])
        self.assertTrue(all(chapter["characters"] > 0 for chapter in chapters))
        self.assertTrue(all(chapter["estimated_seconds"] > 0 for chapter in chapters))
        self.assertIn("One two three.", extract_epub_text(path))

        metadata = chapter_metadata(chapters)
        self.assertNotIn("text", metadata[0])
        self.assertEqual(metadata[0]["title"], "Prologue")
        self.assertIn("estimated_duration", metadata[0])

    def test_epub2_ncx_titles(self):
        ncx = """<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <navMap>
    <navPoint id="n1" playOrder="1">
      <navLabel><text>First Part</text></navLabel>
      <content src="part1.xhtml"/>
    </navPoint>
  </navMap>
</ncx>
"""
        path = self._path("epub2.epub")
        _make_epub(
            path,
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", None),
                ("c1", "part1.xhtml", "application/xhtml+xml", None),
            ],
            spine_ids=["c1"],
            files={
                "part1.xhtml": _xhtml("Book title again", "<p>Chapter text goes here.</p>"),
            },
            ncx=ncx,
        )
        chapters = extract_epub_chapters(path)
        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0]["title"], "First Part")

    def test_cjk_duration_estimate(self):
        path = self._path("cjk.epub")
        _make_epub(
            path,
            manifest_items=[("c1", "chapter.xhtml", "application/xhtml+xml", None)],
            spine_ids=["c1"],
            files={"chapter.xhtml": _xhtml("Chapter", "<h1>第一章</h1><p>" + "这是一个测试。" * 100 + "</p>")},
        )
        chapters = extract_epub_chapters(path)
        self.assertEqual(len(chapters), 1)
        self.assertGreater(chapters[0]["estimated_seconds"], 0)
        self.assertGreater(chapters[0]["words"], 0)


if __name__ == "__main__":
    unittest.main()
