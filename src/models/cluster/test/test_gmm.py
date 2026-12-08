"""Tests for the Gaussian mixture diagnostic and visualization wrappers."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

from models.cluster.gmm import (
    GmmFitDiagnostics,
    GmmFitResult,
    GmmFitVisualizer,
)


@pytest.fixture
def two_blobs() -> np.ndarray:
    """Two well-separated 1-D clusters, deterministically ordered."""
    return np.array([[0.0], [0.1], [10.0], [10.1]])


@pytest.fixture
def fitted_result(two_blobs) -> GmmFitResult:
    """A Gaussian mixture fit over the two blobs with n_components=2."""
    return GmmFitDiagnostics(GaussianMixture(n_components=2, random_state=0)).fit(two_blobs)


class TestGmmFitDiagnostics:
    """Fitting the configured mixture and collecting in-sample diagnostics."""

    def test_stores_the_supplied_estimator(self):
        """The wrapper keeps the caller's estimator, including its configuration."""
        estimator = GaussianMixture(n_components=2, random_state=0, covariance_type="full")

        diagnostics = GmmFitDiagnostics(estimator)

        assert diagnostics.model is estimator
        assert diagnostics.model.covariance_type == "full"

    def test_fits_and_returns_the_same_estimator(self, two_blobs):
        """The returned result references the estimator that was fitted in place."""
        estimator = GaussianMixture(n_components=2, random_state=0)

        result = GmmFitDiagnostics(estimator).fit(two_blobs)

        assert result.model is estimator
        assert hasattr(estimator, "weights_")

    def test_labels_are_one_component_per_observation(self, two_blobs, fitted_result):
        """Labels contain the most likely component for every sample."""
        assert fitted_result.labels.shape == (two_blobs.shape[0],)
        assert set(np.unique(fitted_result.labels)) == {0, 1}

    def test_probabilities_shape_and_rows_sum_to_one(self, two_blobs, fitted_result):
        """Responsibilities cover every observation and normalize per row."""
        assert fitted_result.probabilities.shape == (two_blobs.shape[0], 2)
        np.testing.assert_allclose(fitted_result.probabilities.sum(axis=1), 1.0)

    def test_labels_agree_with_probabilities(self, fitted_result):
        """The predicted label is the arg-max of the posterior responsibilities."""
        np.testing.assert_array_equal(
            fitted_result.labels, fitted_result.probabilities.argmax(axis=1)
        )

    def test_separated_blobs_are_confidently_assigned(self, fitted_result):
        """Well-separated blobs yield near-certain responsibilities."""
        np.testing.assert_allclose(fitted_result.probabilities.max(axis=1), 1.0, atol=0.01)

    def test_bic_and_aic_match_the_fitted_estimator(self, two_blobs, fitted_result):
        """Information criteria are forwarded from the fitted estimator."""
        assert fitted_result.bic == pytest.approx(fitted_result.model.bic(two_blobs))
        assert fitted_result.aic == pytest.approx(fitted_result.model.aic(two_blobs))

    def test_information_criteria_are_finite(self, fitted_result):
        """BIC and AIC are finite values usable for model comparison."""
        assert np.isfinite(fitted_result.bic)
        assert np.isfinite(fitted_result.aic)

    def test_silhouette_is_high_for_separated_clusters(self, fitted_result):
        """Silhouette is bounded and near 1 when clusters are well separated."""
        assert fitted_result.silhouette == pytest.approx(0.99, abs=0.01)

    def test_numeric_fields_are_python_floats(self, fitted_result):
        """Diagnostics expose plain floats rather than NumPy scalars."""
        assert type(fitted_result.bic) is float
        assert type(fitted_result.aic) is float
        assert type(fitted_result.silhouette) is float

    def test_result_is_frozen(self, fitted_result):
        """Diagnostics are immutable value snapshots."""
        with pytest.raises(FrozenInstanceError):
            fitted_result.bic = 0.0

    def test_single_component_configuration_is_rejected(self, two_blobs):
        """Silhouette is undefined for a single label, so the error propagates."""
        with pytest.raises(ValueError, match="Valid values are 2 to n_samples - 1"):
            GmmFitDiagnostics(GaussianMixture(n_components=1, random_state=0)).fit(two_blobs)


class TestGmmFitVisualizer:
    """Placeholder visualization wrapper."""

    def test_stores_fit_result(self, fitted_result):
        """The visualizer retains the exact diagnostics object."""
        assert GmmFitVisualizer(fitted_result).fit_result is fitted_result

    def test_visualize_returns_none_without_side_effects(self, fitted_result):
        """Visualization is not implemented yet and must stay a no-op."""
        visualizer = GmmFitVisualizer(fitted_result)

        assert visualizer.visualize() is None
        assert visualizer.fit_result is fitted_result
