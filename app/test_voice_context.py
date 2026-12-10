import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import app as application


class VoiceContextTest(unittest.TestCase):
    def _voices(self, script, directory):
        script_path = os.path.join(directory, "script.json")
        with open(script_path, "w", encoding="utf-8") as output:
            json.dump(script, output)
        with patch.object(application, "SCRIPT_PATH", script_path), \
             patch.object(application, "VOICE_CONFIG_PATH", os.path.join(directory, "voices.json")):
            return {voice["name"]: voice for voice in asyncio.run(application.get_voices())}

    def test_excerpt_includes_name_mention_and_spoken_line(self):
        script = [
            {"speaker": "NARRATOR", "text": "The room was cold. Elena stood at the window."},
            {"speaker": "ELENA", "text": "Tell me the truth."},
        ]
        with tempfile.TemporaryDirectory() as directory:
            voices = self._voices(script, directory)
        context = voices["ELENA"]["voice_context"]
        self.assertEqual([entry["speaker"] for entry in context["entries"]], ["NARRATOR", "ELENA"])
        self.assertEqual(context["entries"][0]["text"], "The room was cold. Elena stood at the window.")
        self.assertTrue(context["entries"][0]["mention"])
        self.assertEqual(context["entries"][1]["text"], "Tell me the truth.")
        self.assertFalse(context["entries"][1]["mention"])

    def test_excerpt_connects_a_mention_after_the_spoken_line(self):
        script = [
            {"speaker": "ALICE", "text": "Third line."},
            {"speaker": "NARRATOR", "text": "x" * 600 + " Alice spoke."},
        ]
        with tempfile.TemporaryDirectory() as directory:
            voices = self._voices(script, directory)
        context = voices["ALICE"]["voice_context"]
        self.assertEqual([entry["speaker"] for entry in context["entries"]], ["ALICE", "NARRATOR"])
        self.assertIn("Alice", context["entries"][1]["text"])
        self.assertLessEqual(len(context["entries"][1]["text"]), 406)
        self.assertEqual(context["entries"][0]["text"], "Third line.")

    def test_far_apart_mention_falls_back_to_first_spoken_line(self):
        script = [
            {"speaker": "DORY", "text": "Come along!"},
            *({"speaker": "NARRATOR", "text": f"Narration {index}."} for index in range(10)),
            {"speaker": "EBBECHE", "text": "Dory."},
        ]
        with tempfile.TemporaryDirectory() as directory:
            voices = self._voices(script, directory)
        context = voices["DORY"]["voice_context"]
        speakers = [entry["speaker"] for entry in context["entries"]]
        self.assertIn("DORY", speakers)
        self.assertEqual(context["entries"][0]["text"], "Come along!")

    def test_without_a_mention_the_first_spoken_line_is_used(self):
        script = [
            {"speaker": "NARRATOR", "text": "A" * 410},
            {"speaker": "ALICE", "text": ""},
            {"speaker": "BOB", "text": "Who is there?"},
            {"speaker": "ALICE", "text": "Hello. It is me."},
            {"speaker": "NARRATOR", "text": "B" * 410},
            {"speaker": "EMPTY", "text": ""},
        ]
        with tempfile.TemporaryDirectory() as directory:
            voices = self._voices(script, directory)
        context = voices["ALICE"]["voice_context"]
        self.assertEqual(context["entries"][0], {"speaker": "BOB", "text": "Who is there?", "mention": False})
        self.assertEqual(context["entries"][1], {"speaker": "ALICE", "text": "Hello. It is me.", "mention": False})
        self.assertEqual(context["entries"][2]["speaker"], "NARRATOR")
        self.assertTrue(context["entries"][2]["text"].startswith("..."))
        self.assertIsNone(voices["EMPTY"]["voice_context"])

    def test_partial_character_names_do_not_match(self):
        script = [
            {"speaker": "ANNA", "text": "First."},
            {"speaker": "NARRATOR", "text": "Johanna replied."},
            {"speaker": "ANNA", "text": "Second."},
        ]
        with tempfile.TemporaryDirectory() as directory:
            voices = self._voices(script, directory)
        context = voices["ANNA"]["voice_context"]
        self.assertEqual(context["entries"][0]["speaker"], "ANNA")
        self.assertEqual(context["entries"][0]["text"], "First.")
        self.assertFalse(any(entry["mention"] for entry in context["entries"]))

    def test_missing_script_returns_no_voices(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(application, "SCRIPT_PATH", os.path.join(directory, "missing.json")):
            self.assertEqual(asyncio.run(application.get_voices()), [])


if __name__ == "__main__":
    unittest.main()
