"""Sampling options for OpenAI-compatible text models."""

from urllib.parse import urlsplit


def sampling_options(client, model, **options):
    """Hosted M4 uses fixed sampling and does not provide local sampler controls."""
    url = urlsplit(str(client.base_url))
    if (model == "MiniMax-M4" and url.scheme == "https"
            and url.hostname in {"api.minimax.io", "api.minimax.cn", "api.minimaxi.com"}
            and url.path.rstrip("/") == "/v1"):
        return {}
    return options
