from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def normalize(
    df: pd.DataFrame,
    scale: float = 100.0,
    *,
    base: pd.Series | None = None,
    return_base: bool = False,
    allow_zero_base: bool = False,
):
    """Rebase each column to `scale` at its first non-NA observation.

    out[t, c] = df[t, c] / base[c] * scale

    Args:
        df: Numeric frame; rows = time (assumed sorted), columns = series.
        scale: Index level assigned to the base observation. Finite, non-zero.
        base: Optional pre-computed divisor, indexed like `df.columns`. Pass the
            training-window base here so train and test share one scaling.
        return_base: Also return the divisor used, for reuse on other frames.
        allow_zero_base: If False (default), raise when a column's base is 0.

    Returns:
        A new frame with the same index/columns and NaNs preserved in place.
        Integer columns are promoted to float. If `return_base`, returns
        (frame, base).

    Raises:
        TypeError:  `df` is not a DataFrame, or a column is non-numeric.
        ValueError: `scale` is not finite and non-zero, `base` does not cover
            every column, or a base of 0 is found with allow_zero_base=False.

    Note:
        The divisor for a non-NA cell is that column's first valid value, which
        precedes or equals that cell, so no future information enters the
        output. Columns are rebased at *their own* first valid date, so levels
        are not comparable across columns with different base dates.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df).__name__}")
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("scale must be finite and non-zero.")

    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise TypeError(f"non-numeric columns cannot be normalized: {non_numeric[:5]}")

    if df.empty:
        out = df.copy()
        return (out, pd.Series(dtype="float64")) if return_base else out

    if base is None:
        # bfill() moves each column's first valid value to row 0.
        base = df.bfill().iloc[0]
    else:
        base = pd.Series(base).reindex(df.columns)
        if base.isna().any():
            raise ValueError("base is missing values for some columns.")

    zero = base == 0
    if zero.any() and not allow_zero_base:
        raise ValueError(
            f"zero base for columns {list(base.index[zero])}: normalization would "
            "produce inf. Rebase on a different date or set allow_zero_base=True."
        )
    if (base < 0).any():
        warnings.warn(
            f"negative base for columns {list(base.index[base < 0])}: the sign of "
            "the normalized series is flipped.",
            RuntimeWarning,
            stacklevel=2,
        )

    out = df.div(base, axis=1).mul(scale)
    return (out, base) if return_base else out