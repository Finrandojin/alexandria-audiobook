"""Best-effort extraction of book title and author without user input."""

import os
import re

DC_NAMESPACE = "http://purl.org/dc/elements/1.1/"

_BY_AUTHOR_RE = re.compile(r"^(?P<title>.+?)\s+by\s+(?P<author>.+)$", re.IGNORECASE)
_SEPARATORS = (" - ", " – ", " — ")


def metadata_from_filename(path):
    """Infer title and author from a conventional ``Title - Author`` filename."""
    if not path:
        return {"title": "", "author": ""}

    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"\s+", " ", stem).strip(" ._-")
    if not stem:
        return {"title": "", "author": ""}

    by_match = _BY_AUTHOR_RE.match(stem)
    if by_match:
        return {
            "title": by_match.group("title").strip(),
            "author": by_match.group("author").strip(),
        }

    for separator in _SEPARATORS:
        if separator not in stem:
            continue
        parts = [part.strip() for part in stem.split(separator) if part.strip()]
        if len(parts) >= 2:
            # Assume the last segment is the author; earlier ones belong to the title.
            return {"title": separator.join(parts[:-1]), "author": parts[-1]}

    return {"title": stem, "author": ""}


def metadata_from_state(state):
    """Resolve stored metadata, falling back to the uploaded filename."""
    if not isinstance(state, dict):
        state = {}

    stored = state.get("book_metadata")
    metadata = {"title": "", "author": ""}
    if isinstance(stored, dict):
        metadata["title"] = str(stored.get("title") or "").strip()
        metadata["author"] = str(stored.get("author") or "").strip()

    input_path = state.get("input_file_path") or ""
    if input_path and (not metadata["title"] or not metadata["author"]):
        derived = metadata_from_filename(input_path)
        metadata["title"] = metadata["title"] or derived["title"]
        metadata["author"] = metadata["author"] or derived["author"]
    return metadata


def metadata_from_opf(opf):
    """Read Dublin Core title/creator elements from a parsed OPF document."""
    title = ""
    creators = []
    dc_prefix = "{" + DC_NAMESPACE + "}"

    for element in opf.iter():
        if not isinstance(element.tag, str) or not element.tag.startswith(dc_prefix):
            continue
        name = element.tag[len(dc_prefix):]
        text = (element.text or "").strip()
        if not text:
            continue
        if name == "title" and not title:
            title = text
        elif name == "creator":
            creators.append(text)

    return {"title": title, "author": ", ".join(dict.fromkeys(creators))}
