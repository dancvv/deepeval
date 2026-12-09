from typing import List

from deepeval.metrics import BaseMetric
from deepeval.test_case import SingleTurnParams


class BaseRedTeamingMetric(BaseMetric):
    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]

    def is_successful(self) -> bool:
        self.success = self.error is None and self.score == 1
        return self.success
