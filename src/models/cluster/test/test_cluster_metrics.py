"""Tests for the cluster label metrics in models.cluster.metrics.

The file is named test_cluster_metrics.py to avoid clashing with the existing
src/metrics/test/test_metrics.py module basename.
"""

import numpy as np
import pandas as pd
import pytest

from models.cluster.metrics import (
    _validate_labels,
    avg_episode,
    canonicalize,
    persistence,
)


def _labels(*values, index=None) -> pd.Series:
    """Build an ordered label Series, defaulting to a RangeIndex of the right length."""
    return pd.Series(list(values), index=index)


# --------------------------------------------------------------------------- #
# _validate_labels
# --------------------------------------------------------------------------- #


class TestValidateLabels:
    """Shared input contract for the temporal metric functions."""

    def test_returns_the_same_object_for_valid_input(self):
        """Valid input is returned unchanged so callers can chain on it."""
        labels = _labels(0, 1, 1)

        assert _validate_labels(labels) is labels

    @pytest.mark.parametrize(
        "bad_input",
        [pytest.param([0, 1, 2], id="list"), pytest.param(np.array([0, 1]), id="ndarray")],
    )
    def test_rejects_non_series_input(self, bad_input):
        """Non-Series input raises TypeError naming the offending type."""
        with pytest.raises(TypeError, match="labels must be a pandas Series, got"):
            _validate_labels(bad_input)

    def test_error_message_uses_the_supplied_name(self):
        """The name argument is echoed in error messages for caller context."""
        labels = pd.Series([0, 1], index=[2, 1])

        with pytest.raises(ValueError, match="cluster_labels must be sorted by time"):
            _validate_labels(labels, name="cluster_labels")

    def test_rejects_unsorted_index(self):
        """Out-of-order timestamps are rejected: runs are positional."""
        labels = pd.Series([0, 0], index=[2, 1])

        with pytest.raises(ValueError, match="sorted by time"):
            _validate_labels(labels)

    def test_rejects_duplicate_index(self):
        """Duplicate timestamps are rejected even when sorted."""
        labels = pd.Series([0, 0], index=[1, 1])

        with pytest.raises(ValueError, match="duplicate timestamps"):
            _validate_labels(labels)


# --------------------------------------------------------------------------- #
# canonicalize
# --------------------------------------------------------------------------- #


class TestCanonicalize:
    """Relabeling clusters by ascending mean of a reference series."""

    def test_orders_clusters_by_ascending_mean(self):
        """The cluster with the smallest mean becomes id 0, then 1, and so on."""
        labels = _labels(10, 10, 20, 20)
        data = pd.Series([5.0, 4.0, 1.0, 2.0])

        result = canonicalize(labels, data)

        assert result.tolist() == [1, 1, 0, 0]

    def test_output_is_int64_and_keeps_index(self):
        """Canonical ids are plain int64 and preserve the observation index."""
        index = pd.Index([5, 6, 7], name="t")
        labels = pd.Series([1, 1, 2], index=index)
        data = pd.Series([0.0, 1.0, 2.0], index=index)

        result = canonicalize(labels, data)

        assert result.dtype == np.int64
        pd.testing.assert_index_equal(result.index, index)

    def test_three_clusters_ranked_by_mean(self):
        """Ranking generalizes beyond two clusters."""
        labels = _labels("a", "b", "c")
        data = pd.Series([30.0, 10.0, 20.0])

        result = canonicalize(labels, data)

        assert result.tolist() == [2, 0, 1]

    def test_ties_are_broken_by_ascending_original_label(self):
        """Equal means fall back to ascending raw label for a deterministic order."""
        labels = _labels(7, 7, 3, 3)
        data = pd.Series([1.0, 1.0, 1.0, 1.0])

        _, mapping = canonicalize(labels, data, return_mapping=True)

        assert mapping == {3: 0, 7: 1}

    def test_return_mapping_defaults_to_false(self):
        """Without return_mapping only the relabeled Series is returned."""
        result = canonicalize(_labels(10, 20), pd.Series([5.0, 0.0]))

        assert isinstance(result, pd.Series)

    def test_return_mapping_returns_reusable_mapping(self):
        """The mapping can be applied to out-of-sample labels via Series.map."""
        labels = _labels(10, 10, 20, 20)
        data = pd.Series([5.0, 4.0, 1.0, 2.0])

        result, mapping = canonicalize(labels, data, return_mapping=True)

        assert mapping == {20: 0, 10: 1}
        assert labels.map(mapping).equals(result)

    def test_empty_input_returns_empty_int64_series(self):
        """Empty input is relabeled to an empty int64 Series with an empty mapping."""
        result, mapping = canonicalize(
            pd.Series([], dtype="int64"), pd.Series([], dtype="float64"), return_mapping=True
        )

        assert result.empty
        assert result.dtype == np.int64
        assert mapping == {}

    def test_infinite_mean_still_orders_clusters(self):
        """Infinities are not NaN, so they sort last without raising."""
        result = canonicalize(_labels(1, 1, 2), pd.Series([np.inf, 1.0, 0.0]))

        assert result.tolist() == [1, 1, 0]

    @pytest.mark.parametrize(
        "labels, data",
        [
            pytest.param([0, 1], pd.Series([1.0, 2.0]), id="labels-not-series"),
            pytest.param(pd.Series([0, 1]), [1.0, 2.0], id="data-not-series"),
        ],
    )
    def test_rejects_non_series_arguments(self, labels, data):
        """Both arguments must be pandas Series."""
        with pytest.raises(TypeError, match="must both be pandas Series"):
            canonicalize(labels, data)

    def test_rejects_length_mismatch(self):
        """Series of different lengths cannot be aligned."""
        with pytest.raises(ValueError, match="same length and the same index"):
            canonicalize(pd.Series([0, 1, 1]), pd.Series([1.0, 2.0]))

    def test_rejects_index_mismatch(self):
        """Equal lengths with different indexes are rejected, not silently realigned."""
        with pytest.raises(ValueError, match="same length and the same index"):
            canonicalize(pd.Series([0, 1], index=[0, 1]), pd.Series([1.0, 2.0], index=[1, 2]))

    def test_rejects_missing_labels(self):
        """Every observation must carry a label."""
        with pytest.raises(ValueError, match="labels contains NaN"):
            canonicalize(pd.Series([0, None]), pd.Series([1.0, 2.0]))

    def test_rejects_cluster_without_finite_mean(self):
        """A cluster whose observations are all NaN cannot be ranked."""
        with pytest.raises(ValueError, match="no finite data"):
            canonicalize(pd.Series([1, 1, 2]), pd.Series([np.nan, np.nan, 0.0]))

    def test_does_not_mutate_inputs(self):
        """Canonicalization is pure: both inputs are left untouched."""
        labels = _labels(10, 10, 20)
        data = pd.Series([5.0, 4.0, 1.0])
        labels_snapshot, data_snapshot = labels.copy(), data.copy()

        canonicalize(labels, data)

        pd.testing.assert_series_equal(labels, labels_snapshot)
        pd.testing.assert_series_equal(data, data_snapshot)


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #


class TestPersistence:
    """Empirical probability of staying in the same cluster."""

    def test_computes_stay_probability_per_cluster(self):
        """Persistence is stays / outgoing transitions for each cluster."""
        labels = _labels(0, 0, 1, 1, 0, 0)

        result = persistence(labels)

        assert result.to_dict() == pytest.approx({0: 2 / 3, 1: 0.5})

    def test_cluster_is_absorbing_when_never_left(self):
        """A trailing run that never transitions away has persistence 1."""
        result = persistence(_labels(0, 1, 1))

        assert result.to_dict() == {0: 0.0, 1: 1.0}

    def test_leaving_a_cluster_drops_its_persistence(self):
        """A single departure with no return makes that transition a certain switch."""
        result = persistence(_labels(0, 0, 1, 0))

        assert result.to_dict() == {0: 0.5, 1: 0.0}

    def test_trailing_cluster_appears_with_partial_observation(self):
        """A cluster seen only in the last row still reports its one stay."""
        result = persistence(_labels(0, 0, 1))

        assert result.to_dict() == {0: 0.5}

    def test_series_is_named_for_downstream_plotting(self):
        """The result carries the persistence name and a cluster index name."""
        result = persistence(_labels(0, 1, 1))

        assert result.name == "persistence"
        assert result.index.name == "cluster"

    @pytest.mark.parametrize(
        "alpha, expected",
        [
            pytest.param(0.0, pytest.approx({0: 2 / 3, 1: 1.0}), id="mle"),
            pytest.param(0.5, pytest.approx({0: 0.625, 1: 0.75}), id="jeffreys"),
            pytest.param(1.0, pytest.approx({0: 0.6, 1: 2 / 3}), id="laplace"),
        ],
    )
    def test_alpha_smooths_toward_one_half(self, alpha, expected):
        """Added pseudo-counts shift rarely-visited clusters further than frequent ones."""
        labels = _labels(0, 0, 0, 1, 1)

        assert persistence(labels, alpha=alpha).to_dict() == expected

    def test_return_counts_reports_stays_and_transitions(self):
        """Counts expose the raw stays and outgoing transitions behind the ratio."""
        labels = _labels(0, 0, 1, 1, 0, 0)

        result = persistence(labels, return_counts=True)

        assert result.loc[0, "persistence"] == pytest.approx(2 / 3)
        assert (result.loc[0, "stays"], result.loc[0, "transitions"]) == (2, 3)
        assert (result.loc[1, "stays"], result.loc[1, "transitions"]) == (1, 2)

    def test_missing_values_bridge_the_gap(self):
        """Dropping NaNs joins the observations on either side of a gap."""
        labels = pd.Series([0, 0, np.nan, 0, 1])

        result = persistence(labels)

        assert result.to_dict() == {0: 2 / 3}

    def test_nullable_dtype_labels_are_supported(self):
        """Nullable integer labels are handled like plain integers."""
        labels = pd.Series([0, 0, 1, None], dtype="Int64")

        result = persistence(labels)

        assert result.to_dict() == {0: 0.5}

    @pytest.mark.parametrize(
        "labels",
        [
            pytest.param(pd.Series([], dtype="int64"), id="empty"),
            pytest.param(pd.Series([0]), id="single-label"),
            pytest.param(pd.Series([np.nan, np.nan]), id="all-missing"),
        ],
    )
    def test_too_few_labels_yields_empty_series(self, labels):
        """Fewer than two observed labels leaves no transition to measure."""
        result = persistence(labels)

        assert result.empty
        assert result.name == "persistence"

    def test_too_few_labels_with_counts_yields_typed_empty_frame(self):
        """The counts variant keeps its documented schema when empty."""
        result = persistence(pd.Series([], dtype="int64"), return_counts=True)

        assert result.empty
        assert result.columns.tolist() == ["persistence", "stays", "transitions"]

    def test_string_labels_are_preserved(self):
        """Labels are not coerced to numbers; string cluster ids survive."""
        result = persistence(pd.Series(["up", "up", "down"]))

        assert result.to_dict() == {"up": 0.5}

    def test_does_not_mutate_input(self):
        """Persistence only reads the label Series."""
        labels = _labels(0, 0, 1, 1)
        snapshot = labels.copy()

        persistence(labels, return_counts=True)

        pd.testing.assert_series_equal(labels, snapshot)

    def test_rejects_unsorted_labels(self):
        """Temporal ordering is required for transition counts."""
        with pytest.raises(ValueError, match="sorted by time"):
            persistence(pd.Series([0, 1], index=[1, 0]))


# --------------------------------------------------------------------------- #
# avg_episode
# --------------------------------------------------------------------------- #


class TestAvgEpisode:
    """Mean length of uninterrupted runs per cluster."""

    def test_averages_run_lengths_per_cluster(self):
        """Each cluster's mean is computed over its individual runs."""
        labels = _labels(0, 0, 1, 1, 0, 0)

        result = avg_episode(labels)

        assert result.to_dict() == {0: 2.0, 1: 2.0}

    def test_asymmetric_run_lengths(self):
        """Averaging is per run, not per observation."""
        labels = _labels(0, 0, 0, 1, 1, 0)

        result = avg_episode(labels)

        assert result.to_dict() == {0: 2.0, 1: 2.0}

    def test_single_observation_cluster(self):
        """A one-row run still counts as a length-1 episode."""
        result = avg_episode(_labels(0, 0, 0, 1))

        assert result.to_dict() == {0: 3.0, 1: 1.0}

    def test_series_is_named_for_downstream_plotting(self):
        """The result carries the avg_episode name and a cluster index name."""
        result = avg_episode(_labels(0, 0))

        assert result.name == "avg_episode"
        assert result.index.name == "cluster"

    def test_bridge_policy_joins_across_single_missing_label(self):
        """The default policy drops the gap and merges the surrounding runs."""
        labels = pd.Series([0, 0, np.nan, 0, 1])

        result = avg_episode(labels, gap_policy="bridge")

        assert result.to_dict() == {0: 3.0, 1: 1.0}

    def test_break_policy_splits_runs_at_missing_labels(self):
        """With break each missing label ends the current run."""
        labels = pd.Series([0, 0, np.nan, 0, 1])

        result = avg_episode(labels, gap_policy="break")

        assert result.to_dict() == {0: 1.5, 1: 1.0}

    def test_break_policy_ignores_trailing_missing_label_as_a_run(self):
        """A trailing NaN only terminates a run; it never creates one."""
        labels = pd.Series([0, 0, 1, 1, np.nan])

        result = avg_episode(labels, gap_policy="break")

        assert result.to_dict() == {0: 2.0, 1: 2.0}

    def test_bridge_and_break_agree_without_gaps(self):
        """Both policies reduce to plain run lengths when no label is missing."""
        labels = _labels(0, 0, 1, 1, 0)

        assert avg_episode(labels, gap_policy="bridge").equals(
            avg_episode(labels, gap_policy="break")
        )

    def test_nullable_dtype_labels_are_supported(self):
        """Nullable integer labels are handled like plain integers."""
        result = avg_episode(pd.Series([0, 0, 1, None], dtype="Int64"))

        assert result.to_dict() == {0: 2.0, 1: 1.0}

    def test_return_stats_reports_descriptive_statistics(self):
        """Stats add median, episode count, and observed-label count per cluster."""
        labels = _labels(0, 0, 0, 1, 1, 0)

        result = avg_episode(labels, return_stats=True)

        assert result.loc[0, "mean"] == 2.0
        assert result.loc[0, "median"] == 2.0
        assert result.loc[0, "episodes"] == 2
        assert result.loc[0, "observations"] == 4
        assert result.loc[1, "median"] == 2.0
        assert result.loc[1, "episodes"] == 1
        assert result.loc[1, "observations"] == 2

    def test_return_stats_median_differs_from_mean(self):
        """Median is reported per episode, complementing the mean."""
        labels = _labels(0, 0, 0, 0, 1, 0)

        result = avg_episode(labels, return_stats=True)

        assert result.loc[0, "mean"] == 2.5
        assert result.loc[0, "median"] == 2.5

    @pytest.mark.parametrize(
        "labels",
        [
            pytest.param(pd.Series([], dtype="int64"), id="empty"),
            pytest.param(pd.Series([np.nan, np.nan]), id="all-missing"),
        ],
    )
    def test_no_runs_yields_empty_series(self, labels):
        """With no observed labels there is no episode to average."""
        result = avg_episode(labels)

        assert result.empty
        assert result.name == "avg_episode"

    def test_no_runs_with_stats_yields_typed_empty_frame(self):
        """The stats variant keeps its documented schema when empty."""
        result = avg_episode(pd.Series([], dtype="int64"), return_stats=True)

        assert result.empty
        assert result.columns.tolist() == ["mean", "median", "episodes", "observations"]

    def test_invalid_gap_policy_is_rejected(self):
        """Only the documented policies are accepted."""
        with pytest.raises(ValueError, match="gap_policy must be 'bridge' or 'break'"):
            avg_episode(_labels(0, 0), gap_policy="forward-fill")

    def test_does_not_mutate_input(self):
        """Episode counting only reads the label Series."""
        labels = pd.Series([0, 0, np.nan, 1])
        snapshot = labels.copy()

        avg_episode(labels, gap_policy="break", return_stats=True)

        pd.testing.assert_series_equal(labels, snapshot)

    def test_rejects_unsorted_labels(self):
        """Runs are positional, so the index must be sorted by time."""
        with pytest.raises(ValueError, match="sorted by time"):
            avg_episode(pd.Series([0, 1], index=[1, 0]))
