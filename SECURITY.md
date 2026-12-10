# Security Policy

## Supported Versions

Security fixes land on the latest release line (`v1.5.x` and newer) and on
`main`. Older releases are not patched — please upgrade before reporting
against them.

| Version | Supported |
| :--- | :--- |
| Latest release (v1.5.x+) | ✅ |
| Older releases | ❌ (please upgrade) |

## Reporting a Vulnerability

**Do not open a public issue for security vulnerabilities.** Report privately
via [GitHub Security Advisories](https://github.com/Finrandojin/alexandria-audiobook/security/advisories/new)
("Report a vulnerability"). Include the affected endpoint/component, version,
reproduction steps, and impact.

## Security Model (read before exposing the UI)

Alexandria is a **local, single-user tool**:

- The web UI has **no built-in authentication or authorization**. Run it on
  `127.0.0.1` or a trusted LAN only. Never bind port 4200 to the public
  internet without an authenticated reverse proxy of your own in front.
- File uploads (LoRA dataset ZIPs, clone-voice audio, EPUB/text scripts) are
  processed with your privileges. Dataset ZIPs are extracted through
  `app.utils.safe_extract_zip`, which rejects path-traversal entries — keep
  it that way and don't bypass it.
- LLM/TTS endpoints you configure (LM Studio, Ollama, OpenAI-compatible APIs)
  receive your book text and prompts — treat those connections accordingly.
- LoRA training and batch TTS run heavy local subprocesses; a machine that
  can reach the UI can consume GPU/RAM/disk. Another reason to keep it local.

Voice cloning carries legal/ethical duties of its own — see "Voice Cloning &
Consent" in the README.
