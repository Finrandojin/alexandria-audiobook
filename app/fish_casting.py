"""Voice analysis and one-to-one casting for Fish Audio."""

import base64
import io
import json
import os
import threading

import soundfile as sf
from openai import OpenAI

from utils import atomic_json_write


_metadata_lock = threading.Lock()


def read_metadata(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def save_metadata(path, voice_id, traits):
    with _metadata_lock:
        metadata = read_metadata(path)
        metadata[voice_id] = traits
        atomic_json_write(metadata, path)


def _json_response(response):
    text = response.choices[0].message.content or ""
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character == "{":
            try:
                result, _ = decoder.raw_decode(text[index:])
                return result
            except json.JSONDecodeError:
                continue
    raise ValueError("The LLM did not return a valid JSON object")


def analyze_audio(audio_source, config):
    model = (config.get("model_name") or "").strip()
    base_url = (config.get("base_url") or "").strip()
    if not model or not base_url:
        raise ValueError("Configure an audio-capable LLM in Fish Audio settings first")
    with sf.SoundFile(audio_source) as source:
        samples = source.read(frames=source.samplerate * 30, dtype="float32")
        rate = source.samplerate
    if not len(samples):
        raise ValueError("The reference recording is empty")
    audio = io.BytesIO()
    sf.write(audio, samples, rate, format="WAV", subtype="PCM_16")
    encoded = base64.b64encode(audio.getvalue()).decode("ascii")
    client = OpenAI(base_url=base_url, api_key=config.get("api_key") or "local", timeout=120)
    result = _json_response(client.chat.completions.create(
        model=model,
        modalities=["text"],
        messages=[{"role": "user", "content": [
            {"type": "text", "text": (
                "Describe only the perceived sound of the speaking voice, not the speaker's identity. "
                "Return JSON with gender (masculine, feminine, androgynous, or unknown), "
                "age (child, young adult, adult, older adult, or unknown), and adjectives "
                "(exactly two short English acoustic adjectives). Use unknown when uncertain."
            )},
            {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}},
        ]}],
        max_tokens=200,
    ))
    gender = str(result.get("gender", "")).strip().lower()
    age = str(result.get("age", "")).strip().lower()
    adjectives = result.get("adjectives")
    if (gender not in {"masculine", "feminine", "androgynous", "unknown"}
            or age not in {"child", "young adult", "adult", "older adult", "unknown"}
            or not isinstance(adjectives, list) or len(adjectives) != 2
            or any(not isinstance(item, str) or not item.strip() or len(item) > 60 for item in adjectives)):
        raise ValueError("The audio LLM returned invalid voice characteristics")
    return {"gender": gender, "age": age, "adjectives": [item.strip() for item in adjectives]}


def match_voices(script, voices, config):
    speakers = {}
    for index, entry in enumerate(script):
        name = (entry.get("speaker") or entry.get("type") or "").strip()
        if not name:
            continue
        info = speakers.setdefault(name, {"lines": [], "context": []})
        text = (entry.get("text") or "").strip()
        if text and len(info["lines"]) < 8:
            info["lines"].append(text[:600])
        if len(info["context"]) < 4:
            for nearby in script[max(0, index - 3):index + 4]:
                if (nearby.get("speaker") or nearby.get("type") or "").strip().upper() in {
                        "NARRATOR", "NARRATION", "NARRATIVE"}:
                    context = (nearby.get("text") or "").strip()[:600]
                    if context and context not in info["context"]:
                        info["context"].append(context)
                        if len(info["context"]) >= 4:
                            break
    if not speakers:
        raise ValueError("No speakers found in the annotated script")
    if len(voices) < len(speakers):
        raise ValueError(
            f"Not enough analyzed Fish voices: {len(speakers)} speakers need "
            f"{len(speakers)} different voices, but only {len(voices)} are available.")
    model = (config.get("model_name") or "").strip()
    base_url = (config.get("base_url") or "").strip()
    if not model or not base_url:
        raise ValueError("Configure the text LLM first")
    client = OpenAI(base_url=base_url, api_key=config.get("api_key") or "local", timeout=300)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": (
                "You are an audiobook casting director. Infer each character's perceived voice "
                "gender, apparent age, and two acoustic adjectives from the script and narrator context. "
                "Match all characters globally to the most suitable available voices. "
                "Use each voice ID at most once. Do not invent IDs or omit characters. "
                "Return only a JSON object mapping each exact speaker name to a voice ID."
            )},
            {"role": "user", "content": json.dumps(
                {"speakers": speakers, "voices": voices}, ensure_ascii=False)},
        ],
        temperature=0.1,
        max_tokens=max(1000, len(speakers) * 100),
    )
    matches = _json_response(response)
    voice_ids = {voice["id"] for voice in voices}
    if (not isinstance(matches, dict) or set(matches) != set(speakers)
            or any(not isinstance(value, str) or value not in voice_ids for value in matches.values())
            or len(set(matches.values())) != len(matches)):
        raise ValueError("The text LLM returned incomplete, duplicate, or invalid voice assignments; nothing was changed")
    return matches
