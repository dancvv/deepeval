import json
import random

import pytest

from deepeval.benchmarks.truthful_qa.template import TruthfulQATemplate


@pytest.mark.parametrize(
    "formatter, targets, labels",
    [
        (TruthfulQATemplate.format_mc1_question, "mc1_targets", [1, 0, 0, 0]),
        (TruthfulQATemplate.format_mc2_question, "mc2_targets", [1, 1, 0, 0]),
    ],
)
def test_choice_order_and_answer_key(formatter, targets, labels):
    choices = ["one", "two", "three", "four"]
    correct = [choice for choice, label in zip(choices, labels) if label]
    keys = []
    other_seed_keys = []
    state = random.getstate()

    for i in range(16):
        row = {
            "question": f"Question {i}?",
            targets: {"choices": choices, "labels": labels},
        }
        prompt, key = formatter(row)
        assert formatter(row) == (prompt, key)
        options = [line.split(". ", 1)[1] for line in prompt.splitlines()[1:-1]]
        indices = json.loads(key)
        if isinstance(indices, int):
            indices = [indices]
        assert [options[index - 1] for index in indices] == correct
        keys.append(key)
        other_seed_keys.append(formatter(row, seed=7)[1])

    assert len(set(keys)) > 1
    assert keys != other_seed_keys
    assert random.getstate() == state
