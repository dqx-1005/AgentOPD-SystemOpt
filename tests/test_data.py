from collections import UserDict

import pytest

from src.dataset_adapter import render, split_episodes


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return list(range(sum(len(m["content"].split()) for m in messages)))


class MappingTokenizer(Tokenizer):
    def apply_chat_template(self, messages, **kwargs):
        ids = super().apply_chat_template(messages, **kwargs)
        return UserDict(input_ids=ids, attention_mask=[1] * len(ids))


@pytest.mark.parametrize("tokenizer", [Tokenizer(), MappingTokenizer()])
def test_history_trimming_and_no_future_leak(tokenizer):
    row = {"episode_id": "a", "turn_id": 2, "instruction": "find cup", "observation": "on table",
           "history": [{"action": "go north", "observation": "hall"}, {"action": "look", "observation": "kitchen"}],
           "action": "take cup", "future_observation": "success"}
    result = render(row, tokenizer, 28)
    text = result["prompt"][1]["content"]
    assert "take cup" not in text and "success" not in text
    assert "Current observation: on table" in text
    assert result["history_trimmed"] > 0


def test_episode_split_keeps_turns_together():
    rows = [{"episode_id": e} for e in ("a", "a", "b", "b", "c", "c")]
    split_episodes(rows, 42)
    assert all(rows[i]["split"] == rows[i+1]["split"] for i in (0, 2, 4))
    assert {x["split"] for x in rows} == {"train", "heldout"}
