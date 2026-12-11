import io
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException

from fish_casting import analyze_audio, match_voices, read_metadata, save_metadata


TRAITS = {"gender": "feminine", "age": "adult", "adjectives": ["warm", "soft"]}
LLM_CONFIG = {"base_url": "http://localhost/v1", "model_name": "test", "api_key": "key"}


def completion(data):
    return Mock(choices=[Mock(message=Mock(content=json.dumps(data)))])


class CastingTest(unittest.TestCase):
    @patch("fish_casting.OpenAI")
    def test_audio_analysis_sends_wav_and_validates_traits(self, factory):
        factory.return_value.chat.completions.create.return_value = completion(TRAITS)
        audio = io.BytesIO()
        sf.write(audio, np.zeros(2400), 24000, format="WAV")
        audio.seek(0)
        self.assertEqual(analyze_audio(audio, LLM_CONFIG), TRAITS)
        call = factory.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(call["messages"][0]["content"][1]["input_audio"]["format"], "wav")
        factory.return_value.chat.completions.create.return_value = completion({**TRAITS, "adjectives": ["one"]})
        audio.seek(0)
        with self.assertRaisesRegex(ValueError, "invalid voice characteristics"):
            analyze_audio(audio, LLM_CONFIG)

    def test_metadata_persists_multiple_voices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "traits.json")
            save_metadata(path, "one", TRAITS)
            save_metadata(path, "two", TRAITS)
            self.assertEqual(set(read_metadata(path)), {"one", "two"})

    @patch("fish_casting.OpenAI")
    def test_matching_validates_unique_complete_assignments(self, factory):
        script = [{"speaker": "A", "text": "Hello"}, {"speaker": "B", "text": "Hi"}]
        voices = [{"id": "one", "traits": TRAITS}, {"id": "two", "traits": TRAITS}]
        create = factory.return_value.chat.completions.create
        create.return_value = completion({"A": "one", "B": "two"})
        self.assertEqual(match_voices(script, voices, LLM_CONFIG), {"A": "one", "B": "two"})
        for invalid in ({"A": "one", "B": "one"}, {"A": "one"}, {"A": "one", "B": "other"}):
            create.return_value = completion(invalid)
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "nothing was changed"):
                match_voices(script, voices, LLM_CONFIG)
        factory.reset_mock()
        with self.assertRaisesRegex(ValueError, "Not enough analyzed Fish voices"):
            match_voices(script, voices[:1], LLM_CONFIG)
        factory.assert_not_called()

    def test_match_route_is_atomic_on_shortage_and_updates_on_success(self):
        import app as application

        with tempfile.TemporaryDirectory() as directory:
            script_path = os.path.join(directory, "script.json")
            config_path = os.path.join(directory, "voices.json")
            metadata_path = os.path.join(directory, "metadata.json")
            with open(script_path, "w", encoding="utf-8") as output:
                json.dump([{"speaker": "A", "text": "Hi"}, {"speaker": "B", "text": "Hello"}], output)
            original = {"A": {"voice": "old", "alias_of": "B"}}
            with open(config_path, "w", encoding="utf-8") as output:
                json.dump(original, output)
            save_metadata(metadata_path, "one", TRAITS)
            client = Mock()
            client.list_voices.return_value = [{"id": "one", "name": "One"}]
            with patch.object(application, "SCRIPT_PATH", script_path), \
                 patch.object(application, "VOICE_CONFIG_PATH", config_path), \
                 patch.object(application, "FISH_METADATA_PATH", metadata_path), \
                 patch.object(application, "_fish_app_config", return_value={"tts": {"mode": "fish"}}), \
                 patch.object(application, "_fish_client", return_value=client):
                with self.assertRaises(HTTPException):
                    application.fish_match(application.FishMatchRequest(
                        voices={"A": application.VoiceConfigItem(voice="unsaved")}))
                with open(config_path, encoding="utf-8") as source:
                    self.assertEqual(json.load(source), original)
                save_metadata(metadata_path, "two", TRAITS)
                client.list_voices.return_value.append({"id": "two", "name": "Two"})
                with patch.object(application, "match_voices", return_value={"A": "one", "B": "two"}):
                    self.assertEqual(application.fish_match(application.FishMatchRequest()), {"matched": 2})
                with open(config_path, encoding="utf-8") as source:
                    updated = json.load(source)
                self.assertEqual(updated["A"]["voice"], "one")
                self.assertNotIn("alias_of", updated["A"])
                self.assertEqual(updated["B"]["voice"], "two")

    def test_no_existing_voice_analysis_endpoint(self):
        import app as application

        self.assertNotIn("/api/fish/analyze", {route.path for route in application.app.routes})

    def test_clone_does_not_create_voice_if_analysis_fails(self):
        import app as application

        with patch.object(application, "analyze_audio", side_effect=ValueError("analysis failed")), \
             patch.object(application, "_fish_client") as client:
            with self.assertRaises(HTTPException):
                application.fish_clone(application.FishCloneRequest(path="sample.wav"))
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
