"""Stdlib-only tests for app.utils.safe_extract_zip (Zip Slip regression).

Run: python -m unittest discover -s tests -v
No GPU, torch, or running server required — utils.py is dependency-free.
"""

import importlib.util
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("alexandria_utils", ROOT / "app" / "utils.py")
utils = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = utils
spec.loader.exec_module(utils)


def make_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


class SafeExtractCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.dest = self.work / "dataset"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_normal_nested_zip_extracts(self) -> None:
        archive = make_zip(self.work / "ok.zip", {
            "metadata.jsonl": b'{"text": "hi"}\n',
            "sub/voice.wav": b"RIFFfake",
        })
        utils.safe_extract_zip(str(archive), str(self.dest))
        self.assertEqual((self.dest / "metadata.jsonl").read_bytes(), b'{"text": "hi"}\n')
        self.assertEqual((self.dest / "sub" / "voice.wav").read_bytes(), b"RIFFfake")

    def test_dotdot_traversal_rejected_and_writes_nothing_outside(self) -> None:
        archive = make_zip(self.work / "evil.zip", {
            "metadata.jsonl": b"{}\n",
            "../evil.txt": b"pwned",
        })
        with self.assertRaises(ValueError):
            utils.safe_extract_zip(str(archive), str(self.dest))
        self.assertFalse((self.work / "evil.txt").exists())

    def test_absolute_path_entry_rejected(self) -> None:
        archive = make_zip(self.work / "abs.zip", {"/tmp/evil-abs.txt": b"x"})
        with self.assertRaises(ValueError):
            utils.safe_extract_zip(str(archive), str(self.dest))

    def test_traversal_after_valid_entries_still_rejected(self) -> None:
        archive = make_zip(self.work / "sneaky.zip", {
            "a/b/c.txt": b"ok",
            "a/../../evil2.txt": b"pwned",
        })
        with self.assertRaises(ValueError):
            utils.safe_extract_zip(str(archive), str(self.dest))
        self.assertFalse((self.work / "evil2.txt").exists())


if __name__ == "__main__":
    unittest.main()
