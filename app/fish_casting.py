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


def _json_completion(client, model, messages, max_tokens, reasoning_effort=None):
    """Request a JSON completion, falling back for providers without JSON mode."""
    options = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        options["reasoning_effort"] = reasoning_effort
    try:
        response = client.chat.completions.create(
            **options, response_format={"type": "json_object"})
    except Exception:
        try:
            response = client.chat.completions.create(**options)
        except Exception:
            options.pop("reasoning_effort", None)
            response = client.chat.completions.create(**options)
    return _json_response(response)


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


VOICE_GENDERS = {"masculine", "feminine", "androgynous", "unknown"}
VOICE_AGES = {"child", "young adult", "adult", "older adult", "unknown"}
# Reasoning models can spend thousands of completion tokens before emitting the
# JSON answer, so keep enough headroom for both the reasoning and the result.
JSON_MAX_TOKENS = 32768
_AGE_ORDER = {"child": 0, "young adult": 1, "adult": 2, "older adult": 3, "unknown": 4}
_GENDER_LABELS = {"feminine": "female", "masculine": "male"}
_GENDER_ORDER = {"feminine": 0, "masculine": 1, "androgynous": 2, "unknown": 3}


def _speaker_material(script):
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
    return speakers


def _voice_profile(profiles):
    if not isinstance(profiles, dict):
        return None
    gender = str(profiles.get("gender") or "unknown").strip().lower()
    age = str(profiles.get("age") or "unknown").strip().lower()
    if gender not in VOICE_GENDERS or age not in VOICE_AGES:
        return None
    return gender, age


def _format_profile_deficits(deficits):
    grouped = {}
    for (gender, age), count in deficits.items():
        grouped.setdefault(gender, []).append((age, count))
    parts = []
    for gender in sorted(grouped, key=lambda value: _GENDER_ORDER.get(value, 99)):
        ages = sorted(grouped[gender], key=lambda item: _AGE_ORDER.get(item[0], 99))
        total = sum(count for _, count in ages)
        age_text = ", ".join(f"{count} {age}" for age, count in ages)
        noun = "voice" if total == 1 else "voices"
        label = _GENDER_LABELS.get(gender, gender)
        parts.append(f"{total} {label} {noun} ({age_text})")
    return "; ".join(parts)


def describe_missing_voices(script, voices, config):
    """Name the missing voice profiles by gender and age when casting is short.

    Returns None when enough voices exist or when no text LLM is configured.
    """
    speakers = _speaker_material(script)
    if not speakers or len(voices) >= len(speakers):
        return None
    model = (config.get("model_name") or "").strip()
    base_url = (config.get("base_url") or "").strip()
    if not model or not base_url:
        return None
    client = OpenAI(base_url=base_url, api_key=config.get("api_key") or "local", timeout=120)
    compact = {
        name: {"lines": info["lines"][:2], "context": info["context"][:1]}
        for name, info in speakers.items()
    }
    profiles = _json_completion(
        client,
        model,
        [
            {"role": "system", "content": (
                "You are an audiobook casting director. Infer each character's perceived voice "
                "gender and apparent age from the script and narrator context. "
                f"Use one of {sorted(VOICE_GENDERS)} for gender and one of {sorted(VOICE_AGES)} "
                "for age. Use unknown when uncertain. Do not explain or think step by step. "
                "Return only the JSON object mapping each exact speaker name to "
                "{\"gender\": ..., \"age\": ...}."
            )},
            {"role": "user", "content": json.dumps({"speakers": compact}, ensure_ascii=False)},
        ],
        JSON_MAX_TOKENS,
        reasoning_effort="low",
    )
    if not isinstance(profiles, dict) or set(profiles) != set(speakers):
        raise ValueError("The text LLM returned invalid speaker voice profiles")
    required = {}
    for name in speakers:
        traits = _voice_profile(profiles.get(name))
        if traits is None:
            raise ValueError("The text LLM returned invalid speaker voice profiles")
        required[traits] = required.get(traits, 0) + 1
    available = {}
    for voice in voices:
        traits = _voice_profile(voice.get("traits"))
        if traits:
            available[traits] = available.get(traits, 0) + 1
    deficits = {traits: count - available.get(traits, 0)
                for traits, count in required.items() if count > available.get(traits, 0)}
    if not deficits:
        return None
    return (
        f"Not enough analyzed Fish voices: {len(speakers)} speakers need "
        f"{len(speakers)} different voices, but only {len(voices)} are available. "
        f"Missing: {_format_profile_deficits(deficits)}."
    )


def match_voices(script, voices, config):
    speakers = _speaker_material(script)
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
    matches = _json_completion(
        client,
        model,
        [
            {"role": "system", "content": (
                "You are an audiobook casting director. Infer each character's perceived voice "
                "gender, apparent age, and two acoustic adjectives from the script and narrator context. "
                "Match all characters globally to the most suitable available voices. "
                "Use each voice ID at most once. Do not invent IDs or omit characters. "
                "Do not explain. Return only a JSON object mapping each exact speaker name to a voice ID."
            )},
            {"role": "user", "content": json.dumps(
                {"speakers": speakers, "voices": voices}, ensure_ascii=False)},
        ],
        JSON_MAX_TOKENS,
    )
    voice_ids = {voice["id"] for voice in voices}
    if (not isinstance(matches, dict) or set(matches) != set(speakers)
            or any(not isinstance(value, str) or value not in voice_ids for value in matches.values())
            or len(set(matches.values())) != len(matches)):
        raise ValueError("The text LLM returned incomplete, duplicate, or invalid voice assignments; nothing was changed")
    return matches
