import os
import json
import time
import tempfile
import zipfile


def safe_extract_zip(zip_path, dest_dir):
    """Extract a user-supplied ZIP into dest_dir, rejecting path traversal.

    Every member's resolved destination must stay inside dest_dir; absolute
    paths and ``..`` escapes raise ValueError before anything is extracted
    for that member. (zipfile.extractall without a filter happily writes
    outside the target for crafted archives — the classic Zip Slip.)
    """
    dest_root = os.path.abspath(dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = os.path.abspath(os.path.join(dest_root, member.filename))
            if target != dest_root and not target.startswith(dest_root + os.sep):
                raise ValueError(f"Unsafe ZIP entry path: {member.filename}")
            zf.extract(member, dest_dir)


def atomic_json_write(data, target_path, max_retries=5):
    """Atomically write JSON data using a temp file and os.replace.

    Includes retry logic with exponential backoff for Windows file locking
    (Access is denied / file in use errors).
    """
    directory = os.path.dirname(target_path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        for attempt in range(max_retries):
            try:
                os.replace(tmp_path, target_path)
                return
            except OSError as e:
                if attempt < max_retries - 1 and (
                    e.errno == 5
                    or "Access is denied" in str(e)
                    or "being used by another process" in str(e)
                ):
                    delay = 0.05 * (2 ** attempt)
                    time.sleep(delay)
                    continue
                raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
