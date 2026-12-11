import io
import os
import asyncio
import json
import tempfile
import unittest
import wave
from unittest.mock import Mock, patch

import numpy as np
import requests
import soundfile as sf

from fish_tts import FishTTS


def response(body=None, content=b"", status=200):
    result = Mock()
    result.ok = status < 400
    result.status_code = status
    result.text = "API error"
    result.content = content
    result.json.return_value = body
    return result


class FishTTSTest(unittest.TestCase):
    def setUp(self):
        self.client = FishTTS({"api_key": "test-key", "model": "drama-3", "language": "German"})

    @patch("fish_tts.requests.get")
    def test_list_models_uses_tts_header_enum(self, get):
        get.return_value = response({"paths": {"/v1/tts": {"post": {"parameters": [
            {"in": "query", "name": "model", "schema": {"enum": ["unrelated"]}},
            {"in": "header", "name": "model", "schema": {
                "enum": ["s3-pro", "s3-pro-free", "s3-pro"]}},
        ]}}}})
        self.assertEqual(FishTTS.list_models(), ["s3-pro", "s3-pro-free"])
        self.assertEqual(get.call_args.args[0], "https://api.fish.audio/openapi.json")
        self.assertNotIn("headers", get.call_args.kwargs)

    @patch("fish_tts.requests.get")
    def test_list_models_rejects_invalid_schema_and_network_errors(self, get):
        for schema in ({}, {"paths": {"/v1/tts": {"post": {"parameters": [
                {"in": "header", "name": "model", "schema": {"enum": []}}
        ]}}}}):
            get.return_value = response(schema)
            with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, "model list"):
                FishTTS.list_models()
        get.side_effect = requests.Timeout("timed out")
        with self.assertRaises(requests.Timeout):
            FishTTS.list_models()

    def test_models_route_reports_failure(self):
        import app as application
        from fastapi import HTTPException

        with patch.object(FishTTS, "list_models", return_value=["s3-pro-free"]):
            self.assertEqual(application.fish_models(), ["s3-pro-free"])
        with patch.object(FishTTS, "list_models", side_effect=ValueError("bad schema")):
            with self.assertRaises(HTTPException) as raised:
                application.fish_models()
            self.assertEqual(raised.exception.status_code, 502)

    @patch("fish_tts.requests.post")
    def test_synthesis_uses_voice_and_wav_pcm(self, post):
        post.return_value = response(content=b"\0\0" * 240)
        result = self.client.generate_one(
            {"speaker": "Anna", "text": "Guten Tag.", "instruct": "warm"},
            {"Anna": {"voice": "voice-id", "character_style": "calm"}})
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.fish.audio/v1/tts")
        self.assertEqual(kwargs["headers"]["model"], "drama-3")
        self.assertEqual(kwargs["json"], {
            "text": "[calm, warm] Guten Tag.", "reference_id": "voice-id",
            "format": "pcm", "sample_rate": 24000, "normalize": False, "language": "de"})
        with wave.open(io.BytesIO(result)) as audio:
            self.assertEqual((audio.getframerate(), audio.getnframes()), (24000, 240))

    @patch("fish_tts.requests.post")
    def test_speed_is_sent_globally(self, post):
        post.return_value = response(content=b"\0\0" * 10)
        client = FishTTS({"api_key": "test-key", "model": "drama-3", "speed": 0.8})
        voices = {"Anna": {"voice": "anna-id"}, "Bob": {"voice": "bob-id"}}
        client.generate_one({"speaker": "Anna", "text": "Hello"}, voices)
        client.generate_one({"speaker": "Bob", "text": "Hello"}, voices)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["prosody"], {"speed": 0.8})
        self.assertEqual(post.call_args_list[1].kwargs["json"]["prosody"], {"speed": 0.8})

    @patch("fish_tts.requests.post")
    def test_invalid_speed_is_rejected_before_request(self, post):
        for speed in (0.49, 2.01, "bad", float("nan")):
            with self.subTest(speed=speed):
                with self.assertRaisesRegex(ValueError, "between 0.5 and 2.0"):
                    FishTTS({"api_key": "test-key", "model": "drama-3", "speed": speed})
        post.assert_not_called()

    @patch("fish_tts.requests.get")
    def test_list_includes_private_then_licensed_without_duplicates(self, get):
        own = {"_id": "one", "type": "tts", "state": "trained", "title": "Own"}
        library = {"_id": "two", "type": "tts", "state": "trained", "title": "Library"}
        get.side_effect = [response({"items": [own]}), response({"items": [own, library]})]
        self.assertEqual(self.client.list_voices(), [
            {"id": "one", "name": "Own", "source": "own"},
            {"id": "two", "name": "Library", "source": "licensed"}])
        self.assertEqual(get.call_args_list[0].kwargs["params"]["self"], "true")
        self.assertEqual(get.call_args_list[1].kwargs["params"]["licensed"], "true")

    @patch("fish_tts.requests.get")
    def test_own_voices_do_not_depend_on_public_library(self, get):
        voice = {"_id": "clone-id", "type": "tts", "state": "trained", "title": "My clone"}
        get.return_value = response({"items": [voice]})
        self.assertEqual(self.client.list_voices("own"), [
            {"id": "clone-id", "name": "My clone", "source": "own"}])
        self.assertEqual(get.call_count, 1)
        self.assertEqual(get.call_args.kwargs["params"]["self"], "true")

    @patch("fish_tts.requests.get")
    def test_list_voices_fetches_all_pages(self, get):
        first = {"_id": "first", "type": "tts", "state": "trained", "title": "First"}
        second = {"_id": "second", "type": "tts", "state": "trained", "title": "Second"}
        get.side_effect = [
            response({"total": 101, "items": [first] * 100}),
            response({"total": 101, "items": [second]}),
        ]
        voices = self.client.list_voices("own")
        self.assertEqual([voice["id"] for voice in voices], ["first", "second"])
        self.assertEqual(get.call_args_list[0].kwargs["params"]["page_number"], 1)
        self.assertEqual(get.call_args_list[1].kwargs["params"]["page_number"], 2)

    @patch("fish_tts.requests.get")
    def test_list_voices_keeps_page_order_when_fetching_concurrently(self, get):
        def fetch(*args, **kwargs):
            page = kwargs["params"]["page_number"]
            voice = {"_id": f"id-{page}", "type": "tts", "state": "trained", "title": f"Voice {page}"}
            return response({"total": 250, "items": [voice]})

        get.side_effect = fetch
        voices = self.client.list_voices("own")
        self.assertEqual([voice["id"] for voice in voices], ["id-1", "id-2", "id-3"])
        self.assertEqual({call.kwargs["params"]["page_number"] for call in get.call_args_list}, {1, 2, 3})

    @patch("fish_tts.requests.post")
    def test_clone_uploads_private_wav_and_transcript(self, post):
        post.return_value = response({"_id": "clone-id", "state": "trained"})
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sample.flac")
            sf.write(path, np.zeros(2400), 24000)
            result = self.client.clone_voice(path, "Anna", "Guten Tag")
        self.assertEqual(result["id"], "clone-id")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["data"]["visibility"], "private")
        self.assertEqual(kwargs["data"]["texts"], "Guten Tag")
        self.assertTrue(kwargs["files"]["voices"][1].startswith(b"RIFF"))

    @patch("fish_tts.requests.post")
    def test_failures_and_batch_callback(self, post):
        post.return_value = response(status=402)
        callbacks = []
        results = self.client.generate_batch(
            [{"index": 2, "speaker": "A", "text": "Hello"}],
            {"A": {"voice": "id"}}, on_result=lambda *args: callbacks.append(args))
        self.assertIn("402", results[2][1])
        self.assertEqual(callbacks[0][0], 2)
        with self.assertRaisesRegex(ValueError, "clone the recording first"):
            self.client.generate_one({"speaker": "A", "text": "Hello"}, {"A": {"type": "clone"}})

    @patch("fish_tts.requests.post")
    def test_failed_clone_is_not_returned(self, post):
        post.return_value = response({"_id": "id", "state": "failed"})
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sample.wav")
            sf.write(path, np.zeros(2400), 24000)
            with self.assertRaisesRegex(ValueError, "could not train"):
                self.client.clone_voice(path, "Anna")

    def test_engine_batch_and_single_dispatch(self):
        from tts import TTSEngine

        engine = TTSEngine({"tts": {"mode": "fish", "fish": {"api_key": "test-key"}}})
        audio = b"RIFF-test"
        engine._fish_tts.generate_one = Mock(return_value=audio)
        engine._fish_tts.generate_batch = Mock(return_value={3: (audio, None)})
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "single.wav")
            self.assertTrue(engine.generate_voice("hello", "", "Anna", {}, path))
            with open(path, "rb") as source:
                self.assertEqual(source.read(), audio)
            result = engine.generate_batch([{"index": 3}], {}, directory)
            self.assertEqual(result["completed"], [3])
            with open(os.path.join(directory, "temp_batch_3.wav"), "rb") as source:
                self.assertEqual(source.read(), audio)

    def test_config_and_clone_route(self):
        import app as application

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(application, "CONFIG_PATH", os.path.join(directory, "config.json")):
                config = asyncio.run(application.get_config())
                config["tts"]["mode"] = "fish"
                config["tts"]["fish"] = {"api_key": "key", "model": "drama-3", "concurrency": 2}
                asyncio.run(application.save_config(application.AppConfig(**config)))
                self.assertEqual(asyncio.run(application.get_config())["tts"]["fish"]["model"], "drama-3")
                payload = application.FishCloneRequest(path="samples/sample.wav")
                traits = {"gender": "feminine", "age": "adult", "adjectives": ["warm", "soft"]}
                with patch.object(FishTTS, "clone_voice", return_value={"id": "abc", "name": "sample.wav"}) as clone, \
                     patch.object(application, "analyze_audio", return_value=traits), \
                     patch.object(application, "FISH_METADATA_PATH", os.path.join(directory, "metadata.json")):
                    result = application.fish_clone(payload)
                    self.assertEqual(result["id"], "abc")
                    self.assertEqual(result["traits"], traits)
                    with open(application.FISH_METADATA_PATH, encoding="utf-8") as source:
                        self.assertEqual(json.load(source)["abc"], traits)
                    self.assertTrue(clone.call_args.args[0].endswith("/sample.wav"))
                    self.assertEqual(clone.call_args.args[1], "sample.wav")

    def test_preview_route(self):
        import app as application

        with patch.object(application, "_fish_client") as client:
            client.return_value.generate_one.return_value = b"RIFF-audio"
            result = application.fish_preview(application.FishPreviewRequest(voice_id="voice-id"))
            self.assertEqual(result.body, b"RIFF-audio")
            self.assertEqual(result.media_type, "audio/wav")
            self.assertEqual(client.return_value.generate_one.call_args.args[1],
                             {"preview": {"voice": "voice-id"}})

    def test_preview_line_combines_short_sentences(self):
        import app as application

        script = [
            {"speaker": "MARTIN", "text": "Danke."},
            {"speaker": "MARTIN", "text": "Sei still, Owen, das Mikro ist an."},
            {"speaker": "NARRATOR", "text": "Neun Leben."},
            {"speaker": "NARRATOR", "text": "1969"},
            {"speaker": "NARRATOR", "text": "Im Innern war sie lebendig, außen hingegen tot. Ein dritter Satz darf nicht vorgelesen werden."},
            {"speaker": "PUGH", "text": "Gott verfluche diesen furzenden Planeten. Ich freu mich drauf, mal wieder ein menschliches Gesicht zu sehen."},
            {"speaker": "SILENT", "text": "Ja."},
            {"speaker": "SILENT", "text": "Nein."},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "script.json")
            with open(path, "w", encoding="utf-8") as source:
                json.dump(script, source)
            with patch.object(application, "SCRIPT_PATH", path):
                self.assertEqual(application._preview_line_for_speaker("Martin"),
                                 "Danke. Sei still, Owen, das Mikro ist an.")
                self.assertEqual(application._preview_line_for_speaker("NARRATOR"),
                                 "Neun Leben. 1969. Im Innern war sie lebendig, außen hingegen tot.")
                self.assertEqual(application._preview_line_for_speaker("PUGH"),
                                 "Gott verfluche diesen furzenden Planeten. "
                                 "Ich freu mich drauf, mal wieder ein menschliches Gesicht zu sehen.")
                self.assertEqual(application._preview_line_for_speaker("SILENT"), "Ja. Nein.")
                self.assertEqual(application._preview_line_for_speaker("UNKNOWN"), "")

    def test_global_voice_speed_is_validated_and_persisted(self):
        from pydantic import ValidationError
        import app as application

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "config.json")
            with patch.object(application, "CONFIG_PATH", path):
                config = asyncio.run(application.get_config())
                config["tts"]["fish"] = {"speed": 0.75}
                asyncio.run(application.save_config(application.AppConfig(**config)))
                self.assertEqual(asyncio.run(application.get_config())["tts"]["fish"]["speed"], 0.75)
        with self.assertRaises(ValidationError):
            application.FishConfig(speed=2.1)

    @patch("fish_tts.requests.post")
    def test_project_batch_applies_global_speed(self, post):
        from project import ProjectManager

        post.return_value = response(content=b"\0\0" * 24000)
        with tempfile.TemporaryDirectory() as directory:
            manager = ProjectManager(directory)
            manager.config_path = os.path.join(directory, "config.json")
            with open(manager.config_path, "w", encoding="utf-8") as output:
                json.dump({"tts": {"mode": "fish", "fish": {"api_key": "test-key", "speed": 0.8}}}, output)
            with open(manager.voice_config_path, "w", encoding="utf-8") as output:
                json.dump({"Anna": {"voice": "a"}, "Bob": {"voice": "b"}}, output)
            manager.save_chunks([
                {"speaker": "Anna", "text": "Hello", "status": "pending"},
                {"speaker": "Bob", "text": "Goodbye", "status": "pending"},
            ])
            result = manager.generate_chunks_batch([0, 1], batch_size=2)
            self.assertEqual(set(result["completed"]), {0, 1})
            self.assertEqual(result["failed"], [])
            payloads = {call.kwargs["json"]["reference_id"]: call.kwargs["json"]
                        for call in post.call_args_list}
            self.assertEqual(payloads["a"]["prosody"]["speed"], 0.8)
            self.assertEqual(payloads["b"]["prosody"]["speed"], 0.8)
            self.assertTrue(all(chunk["status"] == "done" for chunk in manager.load_chunks()))

    @patch("fish_tts.requests.post")
    def test_project_streams_results_and_reports_progress_across_batches(self, post):
        from project import ProjectManager

        post.return_value = response(content=b"\0\0" * 24000)
        progress = []
        with tempfile.TemporaryDirectory() as directory:
            manager = ProjectManager(directory)
            manager.config_path = os.path.join(directory, "config.json")
            with open(manager.config_path, "w", encoding="utf-8") as output:
                json.dump({"tts": {"mode": "fish", "fish": {"api_key": "test-key"}}}, output)
            with open(manager.voice_config_path, "w", encoding="utf-8") as output:
                json.dump({"Anna": {"voice": "a"}}, output)
            manager.save_chunks([
                {"speaker": "Anna", "text": "Hello", "status": "pending"},
                {"speaker": "Anna", "text": "Goodbye", "status": "pending"},
            ])
            result = manager.generate_chunks_batch(
                [0, 1], batch_size=1, progress_callback=lambda *args: progress.append(args))
            self.assertEqual(result["completed"], [0, 1])
            self.assertEqual(result["failed"], [])
            self.assertEqual(progress, [(1, 0, 2), (2, 0, 2)])
            self.assertTrue(all(chunk["status"] == "done" for chunk in manager.load_chunks()))

    @patch("fish_tts.requests.post")
    def test_stream_persistence_failure_is_reported(self, post):
        from project import ProjectManager

        post.return_value = response(content=b"\0\0" * 24000)
        progress = []
        with tempfile.TemporaryDirectory() as directory:
            manager = ProjectManager(directory)
            manager.config_path = os.path.join(directory, "config.json")
            with open(manager.config_path, "w", encoding="utf-8") as output:
                json.dump({"tts": {"mode": "fish", "fish": {"api_key": "test-key"}}}, output)
            with open(manager.voice_config_path, "w", encoding="utf-8") as output:
                json.dump({"Anna": {"voice": "a"}}, output)
            manager.save_chunks([{"speaker": "Anna", "text": "Hello", "status": "pending"}])
            with patch("project.AudioSegment.from_file", side_effect=OSError("decode failed")):
                with patch("project.shutil.copy", side_effect=OSError("disk full")):
                    result = manager.generate_chunks_batch(
                        [0], progress_callback=lambda *args: progress.append(args))
            self.assertEqual(result["completed"], [])
            self.assertEqual(result["failed"], [(0, "disk full")])
            self.assertEqual(progress, [(0, 1, 1)])
            self.assertEqual(manager.load_chunks()[0]["status"], "error")


if __name__ == "__main__":
    unittest.main()
