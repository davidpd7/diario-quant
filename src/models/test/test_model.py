"""Tests for the shared model protocol helpers and fit-result containers."""

import numpy as np
import pandas as pd
import pytest

from models.model import ModelFitResult, ModelFitVisualizer


class TestModelFitResult:
    """The generic immutable fit-result container."""

    def test_stores_estimator_and_assignments(self):
        """Constructor stores all three attributes as given."""
        model = object()
        labels = np.array([0, 1, 1])
        probabilities = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])

        result = ModelFitResult(model, labels, probabilities)

        assert result.model is model
        np.testing.assert_array_equal(result.labels, labels)
        np.testing.assert_array_equal(result.probabilities, probabilities)

    def test_is_frozen(self):
        """Fit results are immutable snapshots of a fit."""
        result = ModelFitResult(object(), np.array([0]), np.array([[1.0]]))

        with pytest.raises(Exception):  # dataclasses.FrozenInstanceError
            result.labels = np.array([1])

    def test_two_results_carry_independent_field_values(self):
        """Results are plain containers: each keeps its own labels and probabilities."""
        first = ModelFitResult(object(), np.array([0, 1]), np.array([[1.0, 0.0], [0.0, 1.0]]))
        second = ModelFitResult(object(), np.array([1, 0]), np.array([[0.0, 1.0], [1.0, 0.0]]))

        np.testing.assert_array_equal(first.labels, [0, 1])
        np.testing.assert_array_equal(second.labels, [1, 0])


class TestModelFitVisualizerProtocol:
    """The base visualizer stores a result and renders nothing."""

    def test_stores_fit_result_by_reference(self):
        """The visualizer keeps the exact result object it was given."""
        result = ModelFitResult(object(), np.array([0]), np.array([[1.0]]))
        visualizer = ModelFitVisualizer(result)

        assert visualizer.fit_result is result

    def test_base_visualize_is_a_no_op(self):
        """The protocol default returns None without touching the result."""
        result = ModelFitResult(object(), np.array([0]), np.array([[1.0]]))
        visualizer = ModelFitVisualizer(result)

        assert visualizer.visualize() is None
        assert visualizer.fit_result is result


class TestLabelsConvention:
    """Guard the (n_samples,) label convention used across diagnostics."""

    def test_labels_column_is_one_dimensional(self):
        """Labels are a 1-D array: one cluster assignment per observation."""
        x = pd.Series([1.0, 2.0, 3.0]).to_numpy()
        labels = np.repeat(np.array([0, 1, 1]), 1)

        result = ModelFitResult(object(), labels, np.eye(2)[labels])

        assert result.labels.shape == x.shape
        assert result.probabilities.shape == (x.size, 2)
