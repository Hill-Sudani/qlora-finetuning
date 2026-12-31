"""Prompt masking, padding and the train/validation split. No download needed."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ft_data  # noqa: E402


class CharTokenizer:
    """One id per character, and a separate end-of-text id."""

    eos_token = "\x00"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def text(ids) -> str:
    return "".join(chr(i) for i in ids)


class MaskTest(unittest.TestCase):
    def test_only_the_response_and_its_end_token_are_scored(self):
        item = ft_data.InstructionDataset(
            [{"instruction": "Say hi", "response": "hi there"}], CharTokenizer())[0]
        scored = item["labels"] != -100
        self.assertEqual(text(item["input_ids"][scored]), "hi there\x00")
        self.assertEqual(text(item["input_ids"][~scored]),
                         "### Instruction:\nSay hi\n\n### Response:\n")
        self.assertTrue(torch.equal(item["labels"][scored], item["input_ids"][scored]))
        self.assertEqual(item["n_response_tokens"], 9)

    def test_an_example_without_room_for_a_response_is_dropped(self):
        rows = [{"instruction": "x" * 100, "response": "lost"},
                {"instruction": "x", "response": "kept"}]
        data = ft_data.InstructionDataset(rows, CharTokenizer(), max_length=60)
        self.assertEqual(len(data), 1)
        self.assertIn("kept", text(data[0]["input_ids"]))

    def test_padding_is_neither_attended_nor_scored(self):
        items = [{"input_ids": torch.tensor([5, 6, 7]), "labels": torch.tensor([-100, 6, 7])},
                 {"input_ids": torch.tensor([8]), "labels": torch.tensor([8])}]
        batch = ft_data.make_collator(0)(items)
        self.assertEqual(batch["input_ids"].tolist(), [[5, 6, 7], [8, 0, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 6, 7], [8, -100, -100]])


class SplitTest(unittest.TestCase):
    def setUp(self):
        rows = [{"instruction": f"q{i}", "response": f"a{i}", "context": ""} for i in range(30)]
        rows += [{"instruction": "has context", "response": "a", "context": "c"},
                 {"instruction": "too long", "response": "a" * 901, "context": ""},
                 {"instruction": "empty", "response": " ", "context": ""}]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "dolly.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        patcher = mock.patch.object(ft_data, "download_dolly", return_value=path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unusable_rows_are_filtered(self):
        kept = {r["instruction"] for r in ft_data.load_examples()}
        self.assertEqual(kept, {f"q{i}" for i in range(30)})

    def test_train_and_validation_do_not_overlap_and_repeat_exactly(self):
        def prompts(data):
            return [text(f["input_ids"]) for f in data.features]

        train, val = ft_data.build_datasets(CharTokenizer(), 20, 10)
        again, _ = ft_data.build_datasets(CharTokenizer(), 20, 10)
        self.assertEqual((len(train), len(val)), (20, 10))
        self.assertFalse(set(prompts(train)) & set(prompts(val)))
        self.assertEqual(prompts(train), prompts(again))

    def test_asking_for_too_much_data_stops(self):
        with self.assertRaises(SystemExit):
            ft_data.build_datasets(CharTokenizer(), 30, 10)


if __name__ == "__main__":
    unittest.main()
