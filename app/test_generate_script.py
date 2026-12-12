import json
import unittest
from unittest.mock import Mock

from generate_script import process_chunk


def completion(text, reason="stop"):
    choice = Mock(finish_reason=reason)
    choice.message.content = json.dumps([{"speaker": "Alex", "text": text}])
    return Mock(choices=[choice], usage=None)


class TruncatedChunkTests(unittest.TestCase):
    def test_retries_both_parts_in_order_with_context(self):
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [
            completion("partial", "length"),
            completion("First."),
            completion("Last."),
        ]
        entries = process_chunk(client, "model", "First. Last.", 1, 1,
                                user_prompt_template="{context}|{chunk}", max_tokens=100)
        self.assertEqual([entry["text"] for entry in entries], ["First.", "Last."])
        prompts = [call.kwargs["messages"][1]["content"] for call in create.call_args_list]
        self.assertEqual("".join(p.split("|")[-1] for p in prompts[1:]), "First. Last.")
        self.assertIn("First.", prompts[2])
        self.assertEqual(create.call_args.kwargs["max_tokens"], 100)

    def test_repeated_truncation_stops_generation(self):
        client = Mock()
        create = client.chat.completions.create
        create.return_value = completion("partial", "length")
        with self.assertRaisesRegex(RuntimeError, "max_tokens"):
            process_chunk(client, "model", "word " * 500, 1, 1)
        self.assertLessEqual(create.call_count, 5)

    def test_failed_second_half_does_not_publish_first_half(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            completion("partial", "length"), completion("First."), OSError("offline")
        ]
        with self.assertRaises(RuntimeError):
            process_chunk(client, "model", "First. Last.", 1, 1, max_retries=0)

    def test_empty_truncated_response_and_text_without_spaces(self):
        client = Mock()
        empty = completion("", "length")
        empty.choices[0].message.content = None
        client.chat.completions.create.side_effect = [empty, completion("你好"), completion("世界")]
        entries = process_chunk(client, "model", "你好世界", 1, 1)
        self.assertEqual([entry["text"] for entry in entries], ["你好", "世界"])
