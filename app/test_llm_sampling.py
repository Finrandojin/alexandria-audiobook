import json
import unittest

import httpx
from openai import OpenAI

from generate_script import process_chunk
from review_script import review_batch


class LLMSamplingTest(unittest.TestCase):
    def capture(self, url, model, temperature):
        payloads = []
        entries = [{"speaker": "NARRATOR", "text": "Hello"}]

        def handle(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(entries)}}]})

        transport = httpx.MockTransport(handle)
        with OpenAI(api_key="test", base_url=url, http_client=httpx.Client(transport=transport)) as client:
            options = dict(temperature=temperature, top_p=0.4, top_k=8, max_retries=0)
            self.assertEqual(process_chunk(client, model, "Hello", 1, 1, **options), entries)
            self.assertEqual(review_batch(client, model, entries, 1, 1, **options), entries)
        return payloads

    def test_regional_m4_uses_provider_sampling(self):
        for endpoint in ("api.minimax.io", "api.minimax.cn"):
            for temperature in (-0.5, 0.7, 1.5):
                with self.subTest(endpoint=endpoint, temperature=temperature):
                    for body in self.capture(f"https://{endpoint}/v1", "MiniMax-M4", temperature):
                        self.assertEqual(body["model"], "MiniMax-M4")
                        self.assertTrue(body["messages"])
                        self.assertFalse({"temperature", "top_p", "top_k", "presence_penalty"} & body.keys())

    def test_custom_server_keeps_sampling(self):
        for body in self.capture("http://localhost:1234/v1", "MiniMax-M4", 1.5):
            self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (1.5, 0.4, 8))
