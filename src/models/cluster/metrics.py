"""Compute label-ordering and temporal-stability metrics for cluster assignments.

Every function expects one label per timestamp in a positionally meaningful
order: the caller must supply a pandas Series sorted by time with a unique
index. Metrics are computed on consecutive observations, so reordering the
input changes run lengths and transition counts.

Clusters are identified by their raw labels; use `canonicalize` first when
labels from different fits must be compared.
"""

from __future__ import annotations

from collections.abc import Hashable

import pandas as pd


def _validate_labels(labels: pd.Series, name: str = "labels") -> pd.Series:
    """Return `labels` unchanged after checking its type, time order, and index uniqueness."""
    if not isinstance(labels, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(labels).__name__}")
    if not labels.index.is_monotonic_increasing:
        raise ValueError(f"{name} must be sorted by time: runs and transitions are positional.")
    if labels.index.has_duplicates:
        raise ValueError(f"{name} index contains duplicate timestamps.")
    return labels


def canonicalize(
    labels: pd.Series,
    data: pd.Series,
    *,
    return_mapping: bool = False,
) -> pd.Series | tuple[pd.Series, dict[Hashable, int]]:
    """Relabel clusters as 0..k-1 in ascending order of their mean value in `data`.

    Cluster identity is otherwise arbitrary between fits, so canonical ids let
    results be compared across runs. Ties in the mean are broken by ascending
    original label. Labels are grouped positionally, matching `data` by
    position rather than by index (though the two indexes must be equal).

    Args:
        labels: Cluster label per observation, aligned with `data`. Must not
            contain missing values.
        data: Scalar measurement per observation used to rank the clusters,
            typically a feature or a series value. Observations in a cluster
            must have a finite mean.
        return_mapping: When True, also return the ``{raw_label: canonical_id}``
            dict so the same ordering can be applied to out-of-sample labels
            via ``labels.map(mapping)``.

    Returns:
        The relabeled series as ``int64`` with the original index, or a tuple
        ``(relabeled, mapping)`` when `return_mapping` is True.

    Raises:
        TypeError: If either argument is not a pandas Series.
        ValueError: If the series differ in length or index, `labels`
            contains missing values, a cluster's mean is not finite, or a
            label cannot be mapped to a canonical id.

    Example:
        >>> labels = pd.Series([10, 10, 20, 20])
        >>> data = pd.Series([5.0, 4.0, 1.0, 2.0])
        >>> canonicalize(labels, data).tolist()
        [1, 1, 0, 0]
        >>> canonicalize(labels, data, return_mapping=True)[1]
        {20: 0, 10: 1}
    """
    if not isinstance(labels, pd.Series) or not isinstance(data, pd.Series):
        raise TypeError("labels and data must both be pandas Series.")
    if len(labels) != len(data) or not labels.index.equals(data.index):
        raise ValueError("labels and data must have the same length and the same index.")
    if labels.isna().any():
        raise ValueError("labels contains NaN; a label is required for every observation.")

    # Group positionally: grouping by a Series would align on the index implicitly.
    means = data.groupby(labels.to_numpy()).mean()
    if means.isna().any():
        raise ValueError("At least one cluster has no finite data; cannot order clusters.")

    order = means.sort_values(kind="stable").index  # ties -> ascending original label
    mapping = {old: new for new, old in enumerate(order)}
    out = labels.map(mapping)
    if out.isna().any():
        raise ValueError("Failed to map every label to a canonical id.")
    out = out.astype("int64")
    return (out, mapping) if return_mapping else out


def persistence(
    labels: pd.Series,
    *,
    alpha: float = 0.0,
    return_counts: bool = False,
) -> pd.Series | pd.DataFrame:
    """Estimate each cluster's probability of remaining unchanged in the next step.

    Computes the empirical ``P(label[t+1] == c | label[t] == c)`` for every
    cluster ``c`` over consecutive pairs after dropping missing labels, so
    gaps join the observations on either side.

    Args:
        labels: Cluster label per observation, sorted by time; missing values
            are ignored.
        alpha: Symmetric prior mass added to the stay and switch counts, so
            the estimate is ``(stays + alpha) / (transitions + 2 * alpha)``.
            ``alpha=0`` reproduces the plain maximum-likelihood estimate;
            ``0.5`` is the Jeffreys prior.
        return_counts: When True, also return per-cluster stay and transition
            counts alongside the probability.

    Returns:
        A float Series named ``persistence`` indexed by cluster, or a
        DataFrame with columns ``persistence``, ``stays``, and
        ``transitions`` when `return_counts` is True. Both are empty when
        fewer than two non-missing labels are available.

    Raises:
        TypeError: If `labels` is not a pandas Series.
        ValueError: If `labels` is not sorted by time or its index contains
            duplicate timestamps.

    Example:
        >>> labels = pd.Series([0, 0, 1, 1, 0, 0])
        >>> persistence(labels).round(2).to_dict()
        {0: 0.67, 1: 0.5}
    """
    labels = _validate_labels(labels)
    s = labels.dropna().to_numpy()
    if s.size < 2:
        empty = pd.Series(dtype="float64", index=pd.Index([], name="cluster"), name="persistence")
        if not return_counts:
            return empty
        return pd.DataFrame(
            {"persistence": empty,
             "stays": pd.Series(dtype="int64"),
             "transitions": pd.Series(dtype="int64")}
        )

    a, b = s[:-1], s[1:]
    counts = (
        pd.DataFrame({"from": a, "stay": (a == b).astype("int64")})
        .groupby("from")["stay"]
        .agg(["sum", "count"])
    )
    p = (counts["sum"] + alpha) / (counts["count"] + 2.0 * alpha)
    p.index.name, p.name = "cluster", "persistence"
    if not return_counts:
        return p
    return pd.DataFrame(
        {"persistence": p, "stays": counts["sum"], "transitions": counts["count"]}
    )


def avg_episode(
    labels: pd.Series,
    *,
    gap_policy: str = "bridge",
    return_stats: bool = False,
) -> pd.Series | pd.DataFrame:
    """Compute the mean length of uninterrupted runs of each cluster's label.

    An episode (run) is a maximal block of consecutive observations sharing the
    same label. Missing labels are handled according to `gap_policy`.

    Args:
        labels: Cluster label per observation, sorted by time.
        gap_policy: How missing labels affect run boundaries. ``"bridge"``
            drops missing labels and joins the observations on either side
            into a single run; ``"break"`` treats each missing label as a run
            boundary, ending the current run.
        return_stats: When True, also return the median length, the number of
            episodes, and the number of observed (non-missing) labels per
            cluster.

    Returns:
        A float Series named ``avg_episode`` indexed by cluster, or a
        DataFrame with columns ``mean``, ``median``, ``episodes``, and
        ``observations`` when `return_stats` is True. Both are empty when no
        labels are available.

    Raises:
        TypeError: If `labels` is not a pandas Series.
        ValueError: If `labels` is not sorted by time, its index contains
            duplicate timestamps, or `gap_policy` is not ``"bridge"`` or
            ``"break"``.

    Example:
        >>> labels = pd.Series([0, 0, 0, 1, 1])
        >>> avg_episode(labels).to_dict()
        {0: 3.0, 1: 2.0}
        >>> avg_episode(labels, return_stats=True)["episodes"].tolist()
        [1, 1]
    """
    labels = _validate_labels(labels)
    if gap_policy not in {"bridge", "break"}:
        raise ValueError("gap_policy must be 'bridge' or 'break'.")

    s = labels.dropna() if gap_policy == "bridge" else labels
    changed = (s.isna() | s.ne(s.shift())).fillna(True)  # fillna: nullable-dtype first row
    run = changed.cumsum().to_numpy()

    df = pd.DataFrame({"cluster": s.to_numpy(), "run": run}).dropna(subset=["cluster"])
    runs = df.groupby("run", sort=False).agg(
        cluster=("cluster", "first"), length=("cluster", "size")
    )
    if runs.empty:
        empty = pd.Series(dtype="float64", index=pd.Index([], name="cluster"), name="avg_episode")
        if not return_stats:
            return empty
        return pd.DataFrame(
            {"mean": empty, "median": empty,
             "episodes": pd.Series(dtype="int64"), "observations": pd.Series(dtype="int64")}
        )

    g = runs.groupby("cluster")["length"]
    if return_stats:
        return pd.DataFrame(
            {"mean": g.mean(), "median": g.median(),
             "episodes": g.size(), "observations": g.sum()}
        )
    out = g.mean()
    out.index.name, out.name = "cluster", "avg_episode"
    return out