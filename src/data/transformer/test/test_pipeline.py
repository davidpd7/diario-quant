"""Tests for pipeline."""

import pandas as pd
import pytest

from data.transformer.pipeline import TransformerPipeline
from data.transformer.transformer import DateTimeNormalizer, IndexDeduplicator


class _AddOne:
    """Stub transformer that adds one to every value."""

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply this stub's operation to the data."""
        return data + 1


class _Double:
    """Stub transformer that doubles every value."""

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply this stub's operation to the data."""
        return data * 2


class _Failing:
    """Stub transformer that always raises a ValueError."""

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply this stub's operation to the data."""
        raise ValueError("boom")


def test_empty_pipeline_returns_input_unchanged():
    """Empty pipeline returns input unchanged."""
    data = pd.DataFrame({"a": [1, 2]})

    assert TransformerPipeline([]).transform(data) is data


def test_steps_are_applied_in_order():
    """Steps are applied in order."""
    data = pd.DataFrame({"a": [1, 2]})

    assert TransformerPipeline([_AddOne(), _Double()]).transform(data)["a"].tolist() == [4, 6]
    assert TransformerPipeline([_Double(), _AddOne()]).transform(data)["a"].tolist() == [3, 5]


def test_failing_step_is_wrapped_with_original_cause():
    """Failing step is wrapped with original cause."""
    pipeline = TransformerPipeline([_AddOne(), _Failing()])

    with pytest.raises(RuntimeError, match="boom") as excinfo:
        pipeline.transform(pd.DataFrame({"a": [1]}))

    assert isinstance(excinfo.value.__cause__, ValueError)


def test_steps_are_copied_from_the_given_sequence():
    """Steps are copied from the given sequence."""
    steps = [_AddOne()]
    pipeline = TransformerPipeline(steps)
    steps.append(_Double())

    assert len(pipeline.steps) == 1


def test_normalizer_then_deduplicator_builds_clean_daily_index():
    """Normalizer then deduplicator builds clean daily index."""
    index = pd.to_datetime(["2024-01-03 16:00", "2024-01-02", "2024-01-03 10:00"], format="ISO8601")
    data = pd.DataFrame({"a": [1, 2, 3]}, index=index)

    result = TransformerPipeline([DateTimeNormalizer(), IndexDeduplicator()]).transform(data)

    assert list(result.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert result["a"].tolist() == [2, 3]
    assert result.index.name == "Date"
