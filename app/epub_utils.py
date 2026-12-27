"""EPUB parsing and chapter estimation helpers.

The extractor intentionally uses only the standard library so EPUB uploads
keep working without optional dependencies. Each spine document becomes one
chapter; titles come from the EPUB 3 navigation document, the EPUB 2 NCX, the
document's first heading, or the document title (in that order).
"""

import posixpath
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser

# Average audiobook narration speed. Used only for the UI estimate.
ESTIMATED_WORDS_PER_MINUTE = 155
ESTIMATED_CJK_CHARS_PER_MINUTE = 250


def _local_name(tag):
    """Return an XML tag name without its namespace."""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _clean_text(text):
    """Collapse HTML whitespace into readable plain text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _resolve_href(base_dir, href):
    """Resolve an EPUB href to a ZIP member name."""
    if not href:
        return None
    href = href.split("#", 1)[0].split("?", 1)[0]
    href = urllib.parse.unquote(href).strip()
    if not href:
        return None
    path = posixpath.normpath(posixpath.join(base_dir, href))
    return path.lstrip("/")


def _format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def _estimate_seconds(text):
    """Approximate narration time, with a CJK-aware fallback."""
    if not text:
        return 0
    cjk_chars = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    if cjk_chars and cjk_chars >= max(20, len(text) * 0.3):
        return max(1, round(cjk_chars / ESTIMATED_CJK_CHARS_PER_MINUTE * 60))
    words = len(re.findall(r"\S+", text))
    return max(1, round(words / ESTIMATED_WORDS_PER_MINUTE * 60))


def _chapter_metrics(chapter):
    """Compute display metrics for a chapter dict."""
    text = chapter.get("text", "")
    seconds = _estimate_seconds(text)
    chapter["characters"] = len(text)
    chapter["words"] = len(re.findall(r"\S+", text))
    chapter["estimated_seconds"] = seconds
    chapter["estimated_duration"] = _format_duration(seconds)
    return chapter


def chapter_metadata(chapters):
    """Return chapter details without the full text, safe for JSON APIs."""
    return [
        {
            "index": chapter.get("index", index),
            "title": chapter.get("title") or f"Chapter {index + 1}",
            "characters": chapter.get("characters", len(chapter.get("text", ""))),
            "words": chapter.get("words", len(re.findall(r"\S+", chapter.get("text", "")))),
            "estimated_seconds": chapter.get("estimated_seconds", 0),
            "estimated_duration": chapter.get("estimated_duration", ""),
        }
        for index, chapter in enumerate(chapters)
    ]


class _HTMLTextExtractor(HTMLParser):
    """Strip HTML tags from EPUB content, preserving block-level structure."""

    BLOCK_TAGS = frozenset({
        "p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
        "li", "blockquote", "br", "hr", "tr", "section", "article",
    })
    SKIP_TAGS = frozenset({"style", "script", "head", "title"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._pending_newline = False
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self.BLOCK_TAGS:
            self._pending_newline = True

    def handle_endtag(self, tag):
        if tag.lower() in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth > 0:
            return
        if self._pending_newline and self.parts:
            self.parts.append("\n")
            self._pending_newline = False
        self.parts.append(data)

    def get_text(self):
        return "".join(self.parts)


class _HeadingTitleParser(HTMLParser):
    """Collect the first non-empty heading and the document <title>."""

    HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.heading = None
        self.title = None
        self._heading_buf = None
        self._title_buf = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.HEADING_TAGS and self.heading is None and self._heading_buf is None:
            self._heading_buf = []
        elif tag == "title" and self.title is None and self._title_buf is None:
            self._title_buf = []

    def handle_data(self, data):
        if self._heading_buf is not None:
            self._heading_buf.append(data)
        if self._title_buf is not None:
            self._title_buf.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.HEADING_TAGS and self._heading_buf is not None:
            text = " ".join("".join(self._heading_buf).split())
            if text and self.heading is None:
                self.heading = text
            self._heading_buf = None
        elif tag == "title" and self._title_buf is not None:
            text = " ".join("".join(self._title_buf).split())
            if text and self.title is None:
                self.title = text
            self._title_buf = None


class _NavParser(HTMLParser):
    """Collect anchor labels from an EPUB 3 navigation document."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.toc_links = []
        self.all_links = []
        self._nav_depth = 0
        self._in_toc = False
        self._anchor_href = None
        self._anchor_text = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attrs = {key.lower(): value for key, value in attrs}
        if tag == "nav":
            self._nav_depth += 1
            if self._nav_depth == 1:
                nav_type = (attrs.get("epub:type") or "").split()
                role = (attrs.get("role") or "").split()
                nav_id = (attrs.get("id") or "").lower()
                self._in_toc = (
                    "toc" in nav_type
                    or "doc-toc" in role
                    or nav_id == "toc"
                )
        elif tag == "a":
            href = attrs.get("href")
            if href:
                self._anchor_href = href
                self._anchor_text = []

    def handle_data(self, data):
        if self._anchor_href is not None:
            self._anchor_text.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "a" and self._anchor_href is not None:
            text = " ".join("".join(self._anchor_text).split())
            if text:
                link = (self._anchor_href, text)
                self.all_links.append(link)
                if self._in_toc:
                    self.toc_links.append(link)
            self._anchor_href = None
            self._anchor_text = []
        elif tag == "nav" and self._nav_depth > 0:
            self._nav_depth -= 1
            if self._nav_depth == 0:
                self._in_toc = False


def _read_opf(zf):
    """Return the package document path, manifest, spine, and book title."""
    container = ET.fromstring(zf.read("META-INF/container.xml"))
    rootfile = next(
        (element for element in container.iter() if _local_name(element.tag) == "rootfile"),
        None,
    )
    if rootfile is None:
        raise ValueError("Invalid EPUB: no rootfile found in container.xml")
    opf_path = rootfile.get("full-path")
    if not opf_path:
        raise ValueError("Invalid EPUB: rootfile has no path")

    opf = ET.fromstring(zf.read(opf_path))
    opf_dir = posixpath.dirname(opf_path)

    book_title = None
    manifest = {}
    spine = []
    spine_toc = None
    for element in opf.iter():
        name = _local_name(element.tag)
        if name == "title" and book_title is None:
            book_title = " ".join((element.text or "").split())
        elif name == "item":
            item_id = element.get("id")
            href = element.get("href")
            if not item_id or not href:
                continue
            manifest[item_id] = {
                "href": _resolve_href(opf_dir, href),
                "media_type": (element.get("media-type") or "").lower(),
                "properties": (element.get("properties") or "").split(),
            }
        elif name == "spine":
            spine_toc = element.get("toc")
        elif name == "itemref":
            idref = element.get("idref")
            if idref:
                spine.append((idref, (element.get("linear") or "yes").lower()))

    return manifest, spine, spine_toc, book_title


def _parse_nav_titles(zf, nav_path):
    """Map ZIP member names to titles from an EPUB 3 nav document."""
    titles = {}
    if not nav_path:
        return titles
    try:
        content = zf.read(nav_path).decode("utf-8", errors="replace")
    except KeyError:
        return titles
    parser = _NavParser()
    try:
        parser.feed(content)
    except Exception:
        return titles
    base_dir = posixpath.dirname(nav_path)
    links = parser.toc_links or parser.all_links
    for href, text in links:
        path = _resolve_href(base_dir, href)
        if path:
            titles.setdefault(path, text)
    return titles


def _parse_ncx_titles(zf, ncx_path):
    """Map ZIP member names to titles from an EPUB 2 NCX document."""
    titles = {}
    if not ncx_path:
        return titles
    try:
        root = ET.fromstring(zf.read(ncx_path))
    except (KeyError, ET.ParseError):
        return titles
    base_dir = posixpath.dirname(ncx_path)
    for nav_point in root.iter():
        if _local_name(nav_point.tag) != "navPoint":
            continue
        label = None
        src = None
        for child in nav_point:
            child_name = _local_name(child.tag)
            if child_name == "navLabel" and label is None:
                for text_el in child.iter():
                    if _local_name(text_el.tag) == "text":
                        label = " ".join("".join(text_el.itertext()).split())
                        break
            elif child_name == "content" and src is None:
                src = child.get("src")
        if label and src:
            path = _resolve_href(base_dir, src)
            if path:
                titles.setdefault(path, label)
    return titles


def extract_epub_chapters(epub_path):
    """Extract chapters from an EPUB in spine order.

    Returns a list of dicts with index, title, text, line/word counts, and an
    estimated narration duration. Empty spine documents are skipped.
    """
    with zipfile.ZipFile(epub_path, "r") as zf:
        manifest, spine, spine_toc, book_title = _read_opf(zf)

        nav_path = next(
            (
                item["href"]
                for item in manifest.values()
                if "nav" in item["properties"] and item["href"]
            ),
            None,
        )
        ncx_path = None
        if spine_toc and spine_toc in manifest:
            ncx_path = manifest[spine_toc]["href"]
        if not ncx_path:
            ncx_path = next(
                (
                    item["href"]
                    for item in manifest.values()
                    if item["media_type"] == "application/x-dtbncx+xml"
                ),
                None,
            )

        nav_titles = _parse_nav_titles(zf, nav_path)
        ncx_titles = _parse_ncx_titles(zf, ncx_path)
        titles = {**ncx_titles, **nav_titles}

        chapters = []
        for idref, linear in spine:
            if linear == "no":
                continue
            item = manifest.get(idref)
            if not item or not item["href"]:
                continue
            if "html" not in item["media_type"]:
                continue
            if "nav" in item["properties"]:
                continue

            try:
                html_bytes = zf.read(item["href"])
            except KeyError:
                continue
            html_content = html_bytes.decode("utf-8", errors="replace")

            extractor = _HTMLTextExtractor()
            extractor.feed(html_content)
            text = _clean_text(extractor.get_text())
            if not text:
                continue

            title_parser = _HeadingTitleParser()
            try:
                title_parser.feed(html_content)
            except Exception:
                pass

            title = titles.get(item["href"])
            if not title:
                title = title_parser.heading
            if not title:
                doc_title = title_parser.title
                if doc_title and doc_title != book_title:
                    title = doc_title
            if not title:
                title = f"Chapter {len(chapters) + 1}"

            chapter = {
                "index": len(chapters),
                "title": title,
                "text": text,
            }
            chapters.append(_chapter_metrics(chapter))

    return chapters


def extract_epub_text(epub_path):
    """Extract plain text from an EPUB in spine order (backwards compatible)."""
    return "\n\n".join(chapter["text"] for chapter in extract_epub_chapters(epub_path))


def extract_epub_metadata(epub_path):
    """Return Dublin Core title/author metadata from an EPUB package document."""
    from book_metadata import metadata_from_opf

    with zipfile.ZipFile(epub_path, "r") as zf:
        container = ET.fromstring(zf.read("META-INF/container.xml"))
        rootfile = next(
            (element for element in container.iter() if _local_name(element.tag) == "rootfile"),
            None,
        )
        if rootfile is None:
            return {"title": "", "author": ""}
        opf_path = rootfile.get("full-path")
        if not opf_path:
            return {"title": "", "author": ""}
        opf = ET.fromstring(zf.read(opf_path))
    return metadata_from_opf(opf)
