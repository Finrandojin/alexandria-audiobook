"""Fish Audio cloud voice library, cloning and speech synthesis."""

import io
import math
import os
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import soundfile as sf

LANGUAGES = {
    "english": "en", "chinese": "zh", "french": "fr", "german": "de",
    "italian": "it", "japanese": "ja", "korean": "ko", "portuguese": "pt",
    "russian": "ru", "spanish": "es",
}


class FishTTS:
    BASE_URL = "https://api.fish.audio"

    @classmethod
    def list_models(cls):
        response = cls._check(requests.get(f"{cls.BASE_URL}/openapi.json", timeout=10))
        try:
            parameters = response.json()["paths"]["/v1/tts"]["post"]["parameters"]
            parameter = next(item for item in parameters
                             if item.get("in") == "header" and item.get("name") == "model")
            models = parameter["schema"]["enum"]
            if not isinstance(models, list) or not models or any(
                    not isinstance(model, str) or not model.strip() for model in models):
                raise ValueError("Invalid model list")
            return list(dict.fromkeys(models))
        except (KeyError, TypeError, StopIteration, ValueError) as exc:
            raise ValueError("Fish Audio's API schema does not contain a valid TTS model list") from exc

    def __init__(self, config):
        self.api_key = (config.get("api_key") or os.environ.get("FISH_API_KEY") or "").strip()
        self.model = (config.get("model") or "s2.1-pro").strip()
        self.language = LANGUAGES.get((config.get("language") or "").lower(), "")
        self.concurrency = max(1, min(int(config.get("concurrency", 3)), 32))
        try:
            self.speed = float(config.get("speed", 1.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Fish Audio speed must be between 0.5 and 2.0") from exc
        if not math.isfinite(self.speed) or not 0.5 <= self.speed <= 2.0:
            raise ValueError("Fish Audio speed must be between 0.5 and 2.0")

    def _headers(self):
        if not self.api_key:
            raise ValueError("Set a Fish Audio API key first")
        return {"Authorization": f"Bearer {self.api_key}"}

    @staticmethod
    def _check(response):
        if not response.ok:
            raise RuntimeError(f"Fish Audio HTTP {response.status_code}: {response.text[:300]}")
        return response

    def _fetch_voice_page(self, params, page_number):
        response = self._check(requests.get(
            f"{self.BASE_URL}/model", headers=self._headers(),
            params={**params, "page_number": page_number}, timeout=30))
        return response.json()

    def list_voices(self, scope="all"):
        voices = []
        seen = set()
        scopes = {
            "own": {"page_size": 100, "self": "true"},
            "licensed": {"page_size": 100, "licensed": "true", "sort_by": "task_count"},
        }
        if scope not in ("all", *scopes):
            raise ValueError("Invalid Fish Audio voice scope")
        for source, params in scopes.items():
            if scope != "all" and scope != source:
                continue
            first_page = self._fetch_voice_page(params, 1)
            items = first_page.get("items", [])
            total = first_page.get("total")
            page_count = max(1, math.ceil(total / params["page_size"])) if isinstance(total, int) else 1
            page_bodies = [first_page]
            if page_count > 1:
                # The Fish API caps page_size at 100. Fetch the remaining pages
                # concurrently instead of waiting ~2s for each one in sequence.
                pages = {}
                with ThreadPoolExecutor(max_workers=min(page_count - 1, 8)) as pool:
                    futures = {
                        pool.submit(self._fetch_voice_page, params, page_number): page_number
                        for page_number in range(2, page_count + 1)
                    }
                    for future in as_completed(futures):
                        pages[futures[future]] = future.result()
                page_bodies.extend(pages[page_number] for page_number in range(2, page_count + 1))

            for body in page_bodies:
                for voice in body.get("items", []):
                    voice_id = voice.get("_id")
                    if voice_id and voice_id not in seen and voice.get("type") == "tts" and voice.get("state") == "trained":
                        seen.add(voice_id)
                        voices.append({"id": voice_id, "name": voice.get("title") or voice_id,
                                       "source": source})
        return voices

    def status(self):
        self._check(requests.get(
            f"{self.BASE_URL}/model", headers=self._headers(),
            params={"page_size": 1, "self": "true"}, timeout=15))
        return {"connected": True, "model": self.model}

    def clone_voice(self, path, title, text=""):
        if not path or not os.path.isfile(path):
            raise ValueError("Choose an existing reference recording")
        audio, rate = sf.read(path, dtype="float32")
        if not len(audio):
            raise ValueError("Reference recording is empty")
        wav = io.BytesIO()
        sf.write(wav, audio, rate, format="WAV", subtype="PCM_16")
        fields = {
            "type": "tts", "title": title, "train_mode": "fast",
            "visibility": "private", "enhance_audio_quality": "true",
        }
        if text.strip():
            fields["texts"] = text.strip()
        response = self._check(requests.post(
            f"{self.BASE_URL}/model", headers=self._headers(), data=fields,
            files={"voices": ("voice.wav", wav.getvalue(), "audio/wav")}, timeout=180))
        result = response.json()
        if result.get("state") == "failed":
            raise ValueError("Fish Audio could not train a voice from this sample")
        if not result.get("_id"):
            raise ValueError("Fish Audio did not return a voice ID")
        return {"id": result["_id"], "name": title}

    def generate_one(self, chunk, voices, seed=None):
        voice = voices.get(chunk.get("speaker", ""), {})
        if voice.get("type", "custom") != "custom":
            raise ValueError("Fish Audio requires a voice ID; clone the recording first")
        voice_id = (voice.get("voice") or "").strip()
        text = (chunk.get("text") or "").strip()
        if not voice_id:
            raise ValueError("Choose a Fish Audio voice ID")
        if not text:
            raise ValueError("Chunk has no text")
        instructions = ", ".join(
            value.strip().strip("[]")
            for value in (voice.get("character_style") or voice.get("default_style", ""),
                          chunk.get("instruct", ""))
            if value and value.strip())
        if instructions:
            text = f"[{instructions}] {text}"
        payload = {"text": text, "reference_id": voice_id, "format": "pcm",
                   "sample_rate": 24000, "normalize": False}
        if self.speed != 1.0:
            payload["prosody"] = {"speed": self.speed}
        if self.language:
            payload["language"] = self.language
        response = self._check(requests.post(
            f"{self.BASE_URL}/v1/tts", headers={**self._headers(), "model": self.model},
            json=payload, timeout=600))
        if not response.content:
            raise ValueError("Fish Audio returned empty audio")
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(response.content)
        return output.getvalue()

    def generate_batch(self, chunks, voices, seed=None, on_progress=None, on_result=None):
        results = {}
        done = failed = 0

        def run(chunk):
            try:
                return chunk["index"], (self.generate_one(chunk, voices, seed), None)
            except Exception as exc:
                return chunk["index"], (None, str(exc))

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = [pool.submit(run, chunk) for chunk in chunks]
            for future in as_completed(futures):
                index, result = future.result()
                results[index] = result
                if result[0] is None:
                    failed += 1
                else:
                    done += 1
                if on_result:
                    on_result(index, *result)
                if on_progress:
                    on_progress(done, failed, len(chunks))
        return results
