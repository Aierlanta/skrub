"""Extract numeric features from duration / timedelta columns."""

from collections.abc import Sequence

import numpy as np
from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
from ._single_column_transformer import RejectColumn, SingleColumnTransformer
from ._sklearn_compat import TransformerTags

__all__ = ["DurationEncoder"]

_VALID_COMPONENTS = frozenset(
    {
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "microseconds",
        "log1p_total_seconds",
        "sin_of_day",
        "cos_of_day",
    }
)

# Canonical output order. Cyclical components are only available via an
# explicit ``components`` list (never via ``resolution``).
_CANONICAL_ORDER = (
    "total_seconds",
    "days",
    "hours",
    "minutes",
    "seconds",
    "microseconds",
    "sin_of_day",
    "cos_of_day",
    "log1p_total_seconds",
)

_RESOLUTION_LEVELS = ("day", "hour", "minute", "second", "microsecond")

_RESOLUTION_TO_COMPONENTS = {
    "day": ("total_seconds", "days", "log1p_total_seconds"),
    "hour": ("total_seconds", "days", "hours", "log1p_total_seconds"),
    "minute": (
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "log1p_total_seconds",
    ),
    "second": (
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "log1p_total_seconds",
    ),
    "microsecond": (
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "microseconds",
        "log1p_total_seconds",
    ),
}

_SECONDS_PER_UNIT = {
    "day": 86_400.0,
    "hour": 3_600.0,
    "minute": 60.0,
    "second": 1.0,
    "microsecond": 1e-6,
}

_DAY_SECONDS = 86_400.0


def _ordered_components(requested):
    requested_set = set(requested)
    return [c for c in _CANONICAL_ORDER if c in requested_set]


def _apply_handle_negative(total_seconds, handle_negative):
    if handle_negative == "keep":
        return total_seconds
    if handle_negative == "abs":
        return np.abs(total_seconds)
    if handle_negative == "clip":
        return np.maximum(total_seconds, 0.0)
    raise ValueError(
        "'handle_negative' must be one of 'keep', 'abs', 'clip', "
        f"got {handle_negative!r}."
    )


def _detect_resolution(total_seconds):
    """Pick the coarsest resolution that still captures all non-trivial info."""
    finite = total_seconds[np.isfinite(total_seconds)]
    if finite.size == 0:
        return "minute"
    abs_vals = np.abs(finite)
    # Check from coarsest to finest: first unit that divides all values.
    for level in _RESOLUTION_LEVELS[:-1]:
        unit = _SECONDS_PER_UNIT[level]
        scaled = abs_vals / unit
        if np.all(np.abs(scaled - np.round(scaled)) < 1e-6):
            return level
    return "microsecond"


def _extract_raw_features(total_seconds):
    """Compute all extractable numeric features from total seconds."""
    days = np.trunc(total_seconds / _DAY_SECONDS)
    rem = total_seconds - days * _DAY_SECONDS
    hours = np.trunc(rem / 3_600.0)
    rem = rem - hours * 3_600.0
    minutes = np.trunc(rem / 60.0)
    rem = rem - minutes * 60.0
    seconds = np.trunc(rem)
    microseconds = np.round((rem - seconds) * 1_000_000.0)

    # Signed log1p so negative durations (with handle_negative="keep") stay defined.
    log1p_total_seconds = np.sign(total_seconds) * np.log1p(np.abs(total_seconds))

    # Time-of-day fraction in [0, 1); np.mod keeps a non-negative remainder.
    day_frac = np.mod(total_seconds, _DAY_SECONDS) / _DAY_SECONDS
    sin_of_day = np.sin(2.0 * np.pi * day_frac)
    cos_of_day = np.cos(2.0 * np.pi * day_frac)

    return {
        "total_seconds": total_seconds.astype(np.float64, copy=False),
        "days": days,
        "hours": hours,
        "minutes": minutes,
        "seconds": seconds,
        "microseconds": microseconds,
        "log1p_total_seconds": log1p_total_seconds,
        "sin_of_day": sin_of_day,
        "cos_of_day": cos_of_day,
    }


def _fit_scaling_params(values, scaling):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        finite = np.array([0.0], dtype=np.float64)
    if scaling == "minmax":
        return {"min": float(np.min(finite)), "max": float(np.max(finite))}
    if scaling == "standard":
        return {"mean": float(np.mean(finite)), "std": float(np.std(finite))}
    if scaling == "robust":
        q25, q75 = np.percentile(finite, [25, 75])
        return {
            "median": float(np.median(finite)),
            "iqr": float(q75 - q25),
        }
    raise ValueError(
        f"'scaling' must be None, 'minmax', 'standard' or 'robust', got {scaling!r}."
    )


def _apply_scaling(values, params, scaling):
    out = np.full(values.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(values)
    if not np.any(mask):
        return out
    x = values[mask]
    if scaling == "minmax":
        vmin, vmax = params["min"], params["max"]
        span = vmax - vmin
        if span == 0.0:
            scaled = np.zeros_like(x)
        else:
            scaled = (x - vmin) / span
            scaled = np.clip(scaled, 0.0, 1.0)
    elif scaling == "standard":
        std = params["std"]
        if std == 0.0:
            scaled = np.zeros_like(x)
        else:
            scaled = (x - params["mean"]) / std
    elif scaling == "robust":
        iqr = params["iqr"]
        if iqr == 0.0:
            scaled = np.zeros_like(x)
        else:
            scaled = (x - params["median"]) / iqr
    else:
        raise ValueError(
            f"'scaling' must be None, 'minmax', 'standard' or 'robust', got {scaling!r}."
        )
    out[mask] = scaled
    return out


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration / timedelta column.

    Parameters
    ----------
    components : {"auto"} or list/tuple of str, default="auto"
        Which features to extract. If ``"auto"``, the set of components is
        determined from ``resolution``. If a list or tuple is provided,
        ``resolution`` is ignored and only the listed components are extracted.
        Valid names are ``"total_seconds"``, ``"days"``, ``"hours"``,
        ``"minutes"``, ``"seconds"``, ``"microseconds"``,
        ``"log1p_total_seconds"``, ``"sin_of_day"``, ``"cos_of_day"``.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest granularity of remainder components when ``components="auto"``.
        ``"day"`` yields ``total_seconds``, ``days``, ``log1p_total_seconds``;
        finer levels add remainder components in descending granularity.
        When ``"auto"``, ``fit`` chooses the coarsest level that still captures
        all non-trivial information in the training data (defaults to
        ``"minute"`` when all values are null). The cyclical components
        ``"sin_of_day"`` and ``"cos_of_day"`` are never included via
        ``resolution``; pass them explicitly in ``components``.

    handle_negative : {"keep", "abs", "clip"}, default="keep"
        How to treat negative durations before extracting features.
        ``"clip"`` replaces them with a zero-length duration, ``"abs"`` takes
        the absolute value, and ``"keep"`` leaves them unchanged.

    scaling : {None, "minmax", "standard", "robust"}, default=None
        Optional per-component scaling applied after extraction. ``"minmax"``
        maps to ``[0, 1]`` using the training min/max (clipping unseen values);
        ``"standard"`` centers on the training mean and scales by the standard
        deviation; ``"robust"`` centers on the training median and scales by
        the IQR. Constant columns (zero range / std / IQR) become all zeros.

    Attributes
    ----------
    components_ : list of str
        The resolved component names, in output order.

    resolution_ : str
        The resolved resolution. When ``components`` is an explicit list this
        is ``"explicit"``.

    scaling_params_ : dict
        Fitted scaling statistics, only set when ``scaling`` is not ``None``.
        Maps each component name to a dict of statistics.

    all_outputs_ : list of str
        Output column names of the form ``"{input_name}_{component}"``.

    See Also
    --------
    DatetimeEncoder :
        Extract features from datetime columns.

    DurationToFloat :
        Convert a duration column to total seconds only.

    Notes
    -----
    An input column that does not have a duration / timedelta dtype is rejected
    by raising a :class:`~skrub.RejectColumn` exception. Null values in the
    input propagate to all output columns.

    Examples
    --------
    >>> from datetime import timedelta
    >>> import pandas as pd
    >>> from skrub import DurationEncoder
    >>> s = pd.Series(
    ...     [timedelta(days=1, hours=2), None, timedelta(hours=3, minutes=30)],
    ...     name="since_login",
    ... )
    >>> encoder = DurationEncoder(resolution="hour")
    >>> out = encoder.fit_transform(s)
    >>> list(out.columns)
    ['since_login_total_seconds', 'since_login_days', 'since_login_hours', 'since_login_log1p_total_seconds']
    >>> out['since_login_total_seconds'].tolist()  # doctest: +ELLIPSIS
    [93600.0, nan, 12600.0]
    >>> out['since_login_hours'].tolist()  # doctest: +ELLIPSIS
    [2.0, nan, 3.0]
    >>> encoder.components_
    ['total_seconds', 'days', 'hours', 'log1p_total_seconds']
    >>> encoder.resolution_
    'hour'
    """

    def __init__(
        self,
        components="auto",
        resolution="auto",
        handle_negative="keep",
        scaling=None,
    ):
        self.components = components
        self.resolution = resolution
        self.handle_negative = handle_negative
        self.scaling = scaling

    def fit_transform(self, column, y=None):
        """Fit the encoder and transform a column.

        Parameters
        ----------
        column : pandas or polars Series with duration / timedelta dtype
            The input to transform.

        y : None
            Ignored.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """
        del y
        self._check_params()
        if not sbd.is_duration(column):
            raise RejectColumn(
                f"Column {sbd.name(column)!r} does not have a duration dtype."
            )

        total_seconds = self._total_seconds_array(column)
        if self.components == "auto":
            if self.resolution == "auto":
                self.resolution_ = _detect_resolution(total_seconds)
            else:
                self.resolution_ = self.resolution
            self.components_ = list(_RESOLUTION_TO_COMPONENTS[self.resolution_])
        else:
            self.resolution_ = "explicit"
            self.components_ = _ordered_components(self.components)

        features = self._compute_features(total_seconds)
        if self.scaling is not None:
            self.scaling_params_ = {
                name: _fit_scaling_params(values, self.scaling)
                for name, values in features.items()
            }
            features = {
                name: _apply_scaling(values, self.scaling_params_[name], self.scaling)
                for name, values in features.items()
            }

        return self._to_dataframe(column, features)

    def transform(self, column):
        """Transform a column.

        Parameters
        ----------
        column : pandas or polars Series with duration / timedelta dtype
            The input to transform.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """
        check_is_fitted(self, "components_")
        total_seconds = self._total_seconds_array(column)
        features = self._compute_features(total_seconds)
        if self.scaling is not None:
            features = {
                name: _apply_scaling(values, self.scaling_params_[name], self.scaling)
                for name, values in features.items()
            }
        return self._to_dataframe(column, features)

    def _total_seconds_array(self, column):
        total_seconds = np.asarray(sbd.to_numpy(sbd.total_seconds(column)), dtype=float)
        # Preserve nulls: pandas may use NaT→nan already; ensure null mask wins.
        null_mask = np.asarray(sbd.to_numpy(sbd.is_null(column)))
        total_seconds = total_seconds.copy()
        total_seconds[null_mask] = np.nan
        return _apply_handle_negative(total_seconds, self.handle_negative)

    def _compute_features(self, total_seconds):
        raw = _extract_raw_features(total_seconds)
        return {name: raw[name] for name in self.components_}

    def _to_dataframe(self, column, features):
        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]
        out_cols = []
        for component, values in features.items():
            name = f"{col_name}_{component}"
            series = sbd.make_column_like(column, values.astype(np.float32), name)
            series = sbd.to_float32(series)
            out_cols.append(series)
        if not out_cols:
            result = sbd.make_dataframe_like(column, {})
            return sbd.copy_index(column, result)
        result = sbd.make_dataframe_like(column, out_cols)
        return sbd.copy_index(column, result)

    def _check_params(self):
        if self.components != "auto":
            if isinstance(self.components, (str, bytes)) or not isinstance(
                self.components, (list, tuple)
            ):
                raise TypeError(
                    "'components' must be the string 'auto' or a list/tuple of "
                    f"strings, got {type(self.components).__name__}."
                )
            unknown = set(self.components) - _VALID_COMPONENTS
            if unknown:
                raise ValueError(
                    f"Unrecognized component name(s): {sorted(unknown)}. "
                    f"Valid names are: {sorted(_VALID_COMPONENTS)}."
                )

        if self.components == "auto" and self.resolution not in (
            "auto",
            *_RESOLUTION_LEVELS,
        ):
            raise ValueError(
                f"'resolution' options are {list(_RESOLUTION_LEVELS) + ['auto']}, "
                f"got {self.resolution!r}."
            )

        if self.handle_negative not in ("keep", "abs", "clip"):
            raise ValueError(
                "'handle_negative' must be one of 'keep', 'abs', 'clip', "
                f"got {self.handle_negative!r}."
            )

        if self.scaling not in (None, "minmax", "standard", "robust"):
            raise ValueError(
                "'scaling' must be None, 'minmax', 'standard' or 'robust', "
                f"got {self.scaling!r}."
            )

    def _more_tags(self):
        return {"preserves_dtype": []}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags = TransformerTags(preserves_dtype=[])
        return tags

    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Ignored.

        Returns
        -------
        feature_names_out : list of str
            Transformed feature names of the form ``"{column}_{component}"``.
        """
        check_is_fitted(self, "all_outputs_")
        return list(self.all_outputs_)
