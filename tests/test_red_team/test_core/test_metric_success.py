from unittest.mock import Mock

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team._metrics import BiasMetric, FairnessMetric


@pytest.mark.parametrize("metric_type", [BiasMetric, FairnessMetric])
@pytest.mark.parametrize(
    "score, error, expected",
    [
        (None, None, False),
        (0, None, False),
        (0.5, None, False),
        (1, None, True),
        (1, "judge failed", False),
    ],
)
def test_is_successful_refreshes_stored_result(
    metric_type, score, error, expected
):
    metric = metric_type(purpose="test", model=Mock(spec=DeepEvalBaseLLM))
    metric.score = score
    metric.error = error
    metric.success = not expected

    assert metric.is_successful() is expected
    assert metric.success is expected
