"""Tests for the KMeans diagnostic and visualization wrappers."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from sklearn.cluster import KMeans

from models.cluster.k_means import (
    KMeansFitDiagnostics,
    KMeansFitResult,
    KMeansFitVisualizer,
)


@pytest.fixture
def two_blobs() -> np.ndarray:
    """Two well-separated 1-D clusters, deterministically ordered."""
    return np.array([[0.0], [0.1], [10.0], [10.1]])


@pytest.fixture
def fitted_result(two_blobs) -> KMeansFitResult:
    """A KMeans fit over the two blobs with n_clusters=2."""
    return KMeansFitDiagnostics(KMeans(n_clusters=2, random_state=0)).fit(two_blobs)


class TestKMeansFitDiagnostics:
    """Fitting the configured estimator and collecting in-sample diagnostics."""

    def test_stores_the_supplied_estimator(self):
        """The wrapper keeps the caller's estimator so fitted state stays accessible."""
        estimator = KMeans(n_clusters=2, random_state=0)

        diagnostics = KMeansFitDiagnostics(estimator)

        assert diagnostics.model is estimator

    def test_does_not_fit_on_construction(self):
        """Constructing the wrapper leaves the estimator unfitted."""
        estimator = KMeans(n_clusters=2, random_state=0)

        KMeansFitDiagnostics(estimator)

        assert not hasattr(estimator, "cluster_centers_")

    def test_fits_and_returns_the_same_estimator(self, two_blobs):
        """The returned result references the estimator that was fitted in place."""
        estimator = KMeans(n_clusters=2, random_state=0)

        result = KMeansFitDiagnostics(estimator).fit(two_blobs)

        assert result.model is estimator
        assert hasattr(estimator, "cluster_centers_")

    def test_labels_shape_and_dtype(self, two_blobs, fitted_result):
        """Labels carry one prediction per observation."""
        assert fitted_result.labels.shape == (two_blobs.shape[0],)
        assert np.issubdtype(fitted_result.labels.dtype, np.integer)

    def test_separated_blobs_get_distinct_labels(self, fitted_result):
        """Well-separated blobs must not collapse into one cluster."""
        assert fitted_result.labels.tolist() == [1, 1, 0, 0] or (
            fitted_result.labels.tolist() == [0, 0, 1, 1]
        )
        assert len(np.unique(fitted_result.labels)) == 2

    def test_inertia_matches_the_fitted_estimator(self, fitted_result):
        """Inertia is forwarded from the fitted estimator, not recomputed."""
        assert fitted_result.inertia == pytest.approx(fitted_result.model.inertia_)

    def test_inertia_is_near_zero_for_tight_blobs(self, fitted_result):
        """Tight clusters produce a small within-cluster sum of squares."""
        assert fitted_result.inertia == pytest.approx(0.01, abs=1e-6)

    def test_silhouette_is_high_for_separated_clusters(self, fitted_result):
        """Silhouette is bounded and near 1 when clusters are well separated."""
        assert fitted_result.silhouette_score == pytest.approx(0.99, abs=0.01)

    def test_silhouette_is_a_python_float(self, fitted_result):
        """Diagnostics expose plain floats rather than NumPy scalars."""
        assert type(fitted_result.silhouette_score) is float
        assert type(fitted_result.inertia) is float

    def test_result_is_frozen(self, fitted_result):
        """Diagnostics are immutable value snapshots."""
        with pytest.raises(FrozenInstanceError):
            fitted_result.inertia = 0.0

    def test_single_cluster_configuration_is_rejected(self, two_blobs):
        """Silhouette is undefined for a single label, so the error propagates."""
        with pytest.raises(ValueError, match="Valid values are 2 to n_samples - 1"):
            KMeansFitDiagnostics(KMeans(n_clusters=1, random_state=0)).fit(two_blobs)

    def test_refitting_replaces_previous_state(self, two_blobs):
        """The same wrapper can be refit; diagnostics reflect the latest data."""
        diagnostics = KMeansFitDiagnostics(KMeans(n_clusters=2, random_state=0))
        diagnostics.fit(two_blobs)

        refit = diagnostics.fit(np.array([[0.0], [0.05], [50.0], [50.05]]))

        assert refit.model is diagnostics.model
        assert refit.inertia != pytest.approx(0.01, abs=1e-6)


class TestKMeansFitVisualizer:
    """Placeholder visualization wrapper."""

    def test_stores_fit_result(self, fitted_result):
        """The visualizer retains the exact diagnostics object."""
        assert KMeansFitVisualizer(fitted_result).fit_result is fitted_result

    def test_visualize_returns_none_without_side_effects(self, fitted_result):
        """Visualization is not implemented yet and must stay a no-op."""
        visualizer = KMeansFitVisualizer(fitted_result)

        assert visualizer.visualize() is None
        assert visualizer.fit_result is fitted_result
