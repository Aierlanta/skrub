"""Extract numeric features from duration columns."""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
from ._dispatch import dispatch, raise_dispatch_unregistered_type
from ._single_column_transformer import RejectColumn, SingleColumnTransformer
from ._sklearn_compat import TransformerTags

__all__ = ["DurationEncoder"]


@dispatch
def _duration_total_seconds(col):
    """Return duration length in seconds as float64 (preserving sub-second info)."""
    raise_dispatch_unregistered_type(col, kind="Series")


@_duration_total_seconds.specialize("pandas", argument_type="Column")
def _duration_total_seconds_pandas(col):
    return np.asarray(col.dt.total_seconds(), dtype=np.float64)


@_duration_total_seconds.specialize("polars", argument_type="Column")
def _duration_total_seconds_polars(col):
    # total_nanoseconds keeps full resolution across polars versions.
    return np.asarray(col.dt.total_nanoseconds(), dtype=np.float64) * 1e-9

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

# Remainder components in descending granularity (used with resolution).
_REMAINDER_BY_RESOLUTION = {
    "day": [],
    "hour": ["hours"],
    "minute": ["hours", "minutes"],
    "second": ["hours", "minutes", "seconds"],
    "microsecond": ["hours", "minutes", "seconds", "microseconds"],
}

_RESOLUTIONS = ("day", "hour", "minute", "second", "microsecond")

# Units in seconds for auto-resolution detection (coarsest to finest, excluding day
# which is checked first via 86400).
_RESOLUTION_UNITS = (
    ("day", 86400.0),
    ("hour", 3600.0),
    ("minute", 60.0),
    ("second", 1.0),
)

_SECONDS_PER_DAY = 86400.0
_US_PER_DAY = 86_400_000_000
_US_PER_HOUR = 3_600_000_000
_US_PER_MINUTE = 60_000_000
_US_PER_SECOND = 1_000_000

_HANDLE_NEGATIVE = ("keep", "clip", "abs")
_SCALING = (None, "minmax", "standard", "robust")


def _components_for_resolution(resolution):
    """Build the auto component list for a resolved resolution."""
    remainders = _REMAINDER_BY_RESOLUTION[resolution]
    return ["total_seconds", "days", *remainders, "log1p_total_seconds"]


def _detect_resolution(total_seconds):
    """Detect the finest resolution that carries non-trivial information."""
    values = np.asarray(total_seconds, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return "minute"

    abs_values = np.abs(values)
    # Allow tiny floating-point noise relative to the unit.
    for name, unit in _RESOLUTION_UNITS:
        scaled = abs_values / unit
        if np.all(np.abs(scaled - np.round(scaled)) < 1e-6):
            return name
    return "microsecond"


def _apply_handle_negative(total_seconds, handle_negative):
    if handle_negative == "keep":
        return total_seconds
    if handle_negative == "clip":
        return np.maximum(total_seconds, 0.0)
    if handle_negative == "abs":
        return np.abs(total_seconds)
    raise ValueError(
        f"'handle_negative' options are {_HANDLE_NEGATIVE}, got {handle_negative!r}."
    )


def _extract_remainder_parts(total_seconds):
    """Split total seconds into timedelta-like day/hour/... remainders.

    Matches Python ``timedelta`` normalization: ``days`` may be negative while
    ``hours``, ``minutes``, ``seconds`` and ``microseconds`` are non-negative
    remainders.
    """
    total_seconds = np.asarray(total_seconds, dtype=np.float64)
    out = {
        "days": np.full(total_seconds.shape, np.nan, dtype=np.float64),
        "hours": np.full(total_seconds.shape, np.nan, dtype=np.float64),
        "minutes": np.full(total_seconds.shape, np.nan, dtype=np.float64),
        "seconds": np.full(total_seconds.shape, np.nan, dtype=np.float64),
        "microseconds": np.full(total_seconds.shape, np.nan, dtype=np.float64),
    }
    finite = np.isfinite(total_seconds)
    if not finite.any():
        return out

    # Round to the nearest microsecond, matching timedelta resolution.
    total_us = np.rint(total_seconds[finite] * _US_PER_SECOND).astype(np.int64)

    days, rem = np.divmod(total_us, _US_PER_DAY)
    hours, rem = np.divmod(rem, _US_PER_HOUR)
    minutes, rem = np.divmod(rem, _US_PER_MINUTE)
    seconds, microseconds = np.divmod(rem, _US_PER_SECOND)

    out["days"][finite] = days.astype(np.float64)
    out["hours"][finite] = hours.astype(np.float64)
    out["minutes"][finite] = minutes.astype(np.float64)
    out["seconds"][finite] = seconds.astype(np.float64)
    out["microseconds"][finite] = microseconds.astype(np.float64)
    return out


def _seconds_of_day(total_seconds):
    """Non-negative seconds within a 24h period (Python ``%`` semantics)."""
    total_seconds = np.asarray(total_seconds, dtype=np.float64)
    result = np.full(total_seconds.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(total_seconds)
    # numpy remainder matches Python for floats with this divisor.
    result[finite] = np.mod(total_seconds[finite], _SECONDS_PER_DAY)
    return result


def _compute_component(name, total_seconds, remainders):
    if name == "total_seconds":
        return np.asarray(total_seconds, dtype=np.float64)
    if name == "log1p_total_seconds":
        ts = np.asarray(total_seconds, dtype=np.float64)
        return np.sign(ts) * np.log1p(np.abs(ts))
    if name == "sin_of_day":
        sod = _seconds_of_day(total_seconds)
        return np.sin(2.0 * np.pi * sod / _SECONDS_PER_DAY)
    if name == "cos_of_day":
        sod = _seconds_of_day(total_seconds)
        return np.cos(2.0 * np.pi * sod / _SECONDS_PER_DAY)
    return remainders[name]


def _fit_scaling_params(values, method):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        if method == "minmax":
            return {"min": 0.0, "max": 0.0}
        if method == "standard":
            return {"mean": 0.0, "std": 0.0}
        return {"median": 0.0, "iqr": 0.0}

    if method == "minmax":
        return {"min": float(np.min(finite)), "max": float(np.max(finite))}
    if method == "standard":
        return {"mean": float(np.mean(finite)), "std": float(np.std(finite))}
    q25, q75 = np.percentile(finite, [25, 75])
    return {"median": float(np.median(finite)), "iqr": float(q75 - q25)}


def _apply_scaling(values, method, params):
    values = np.asarray(values, dtype=np.float64)
    out = values.copy()
    finite = np.isfinite(values)

    if method == "minmax":
        span = params["max"] - params["min"]
        if span == 0.0:
            out[finite] = 0.0
        else:
            scaled = (values[finite] - params["min"]) / span
            out[finite] = np.clip(scaled, 0.0, 1.0)
        return out

    if method == "standard":
        if params["std"] == 0.0:
            out[finite] = 0.0
        else:
            out[finite] = (values[finite] - params["mean"]) / params["std"]
        return out

    # robust
    if params["iqr"] == 0.0:
        out[finite] = 0.0
    else:
        out[finite] = (values[finite] - params["median"]) / params["iqr"]
    return out


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration column.

    ``DurationEncoder`` converts duration (timedelta) features to numerical
    features that can be used by learners. It can extract the total length in
    seconds, calendar-style remainder components (days, hours, …), a log-scaled
    length, and optional cyclical time-of-day features.

    Parameters
    ----------
    components : "auto" or list of str, default="auto"
        Which features to extract. If ``"auto"``, the component list is derived
        from ``resolution`` (see below). Otherwise, must be a list or tuple of
        component names. Valid names are ``"total_seconds"``, ``"days"``,
        ``"hours"``, ``"minutes"``, ``"seconds"``, ``"microseconds"``,
        ``"log1p_total_seconds"``, ``"sin_of_day"``, and ``"cos_of_day"``.
        When an explicit list is provided, ``resolution`` is ignored.
        ``"sin_of_day"`` and ``"cos_of_day"`` are only available via an explicit
        list.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest remainder granularity when ``components="auto"``. The output
        always starts with ``"total_seconds"`` and ``"days"``, then remainder
        components up to this resolution, then ``"log1p_total_seconds"``.
        When ``"auto"``, ``fit`` chooses the finest level that carries
        non-trivial information in the training data (defaulting to
        ``"minute"`` when all values are null).

    handle_negative : {"keep", "clip", "abs"}, default="keep"
        How to treat negative durations before extracting features:

        - ``"keep"``: leave negative values unchanged.
        - ``"clip"``: replace negatives with a zero-length duration.
        - ``"abs"``: take the absolute value.

    scaling : {"minmax", "standard", "robust"} or None, default=None
        Optional feature scaling applied after extraction:

        - ``None``: no scaling.
        - ``"minmax"``: scale to ``[0, 1]`` using the training min/max, clipping
          unseen values outside that range.
        - ``"standard"``: center on the training mean and scale by the standard
          deviation.
        - ``"robust"``: center on the training median and scale by the IQR
          (75th - 25th percentile).

        When the training range, standard deviation or IQR is zero (constant
        column), the corresponding output is all zeros.

    Attributes
    ----------
    components_ : list of str
        The resolved list of extracted components.

    resolution_ : str
        The resolved resolution. When ``components`` is an explicit list, this
        is set to the provided ``resolution`` (or ``"auto"``).

    scaling_params_ : dict
        Per-component fitted scaling statistics. Only set when ``scaling`` is
        not ``None``.

    all_outputs_ : list of str
        Output feature names of the form ``"{column_name}_{component}"``.

    See Also
    --------
    DurationToFloat :
        Convert a duration column to total seconds only.

    DatetimeEncoder :
        Extract features from datetime columns.

    Notes
    -----
    Null values in the input propagate to all output columns.

    An input column that does not have a duration dtype is rejected by raising
    a :class:`~skrub.core.RejectColumn` exception.

    Examples
    --------
    >>> import pandas as pd
    >>> from datetime import timedelta
    >>> from skrub import DurationEncoder
    >>> s = pd.Series(
    ...     [timedelta(days=1, hours=2), None, timedelta(hours=3)],
    ...     name="delay",
    ... )
    >>> DurationEncoder(resolution="hour").fit_transform(s)
       delay_total_seconds  delay_days  delay_hours  delay_log1p_total_seconds
    0              93600.0         1.0          2.0                  11.446...
    1                  NaN         NaN          NaN                        NaN
    2              10800.0         0.0          3.0                   9.287...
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
        column : pandas or polars Series with duration dtype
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
                f"Column {sbd.name(column)!r} does not have Duration dtype."
            )

        total_seconds = _apply_handle_negative(
            _duration_total_seconds(column), self.handle_negative
        )

        if self.components == "auto":
            if self.resolution == "auto":
                self.resolution_ = _detect_resolution(total_seconds)
            else:
                self.resolution_ = self.resolution
            self.components_ = _components_for_resolution(self.resolution_)
        else:
            self.resolution_ = self.resolution
            self.components_ = list(self.components)

        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]

        features = self._extract_features(total_seconds)

        if self.scaling is not None:
            self.scaling_params_ = {}
            for component, values in features.items():
                params = _fit_scaling_params(values, self.scaling)
                self.scaling_params_[component] = params
                features[component] = _apply_scaling(values, self.scaling, params)

        return self._to_dataframe(column, features)

    def transform(self, column):
        """Transform a column.

        Parameters
        ----------
        column : pandas or polars Series with duration dtype
            The input to transform.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """
        check_is_fitted(self, "components_")
        total_seconds = _apply_handle_negative(
            _duration_total_seconds(column), self.handle_negative
        )
        features = self._extract_features(total_seconds)

        if self.scaling is not None:
            for component, values in features.items():
                features[component] = _apply_scaling(
                    values, self.scaling, self.scaling_params_[component]
                )

        return self._to_dataframe(column, features)

    def _extract_features(self, total_seconds):
        need_remainders = any(
            c in {"days", "hours", "minutes", "seconds", "microseconds"}
            for c in self.components_
        )
        remainders = _extract_remainder_parts(total_seconds) if need_remainders else {}
        return {
            name: _compute_component(name, total_seconds, remainders)
            for name in self.components_
        }

    def _to_dataframe(self, column, features):
        cols = []
        for component, values in features.items():
            # Propagate nulls: duration_to_float already yields NaN for nulls,
            # and all derived features preserve NaN via finite masks / float ops.
            col = sbd.make_column_like(
                column, np.asarray(values, dtype=np.float32), f"{sbd.name(column)}_{component}"
            )
            col = sbd.copy_index(column, col)
            cols.append(col)
        return sbd.copy_index(column, sbd.make_dataframe_like(column, cols))

    def _check_params(self):
        if self.components == "auto":
            pass
        elif isinstance(self.components, (list, tuple)):
            invalid = [c for c in self.components if c not in _VALID_COMPONENTS]
            if invalid:
                raise ValueError(
                    f"Unrecognized component name(s): {invalid}. "
                    f"Valid names are: {sorted(_VALID_COMPONENTS)}."
                )
        else:
            raise TypeError(
                "'components' must be the string 'auto' or a list/tuple of "
                f"component names, got {type(self.components).__name__}."
            )

        if self.resolution not in _RESOLUTIONS and self.resolution != "auto":
            raise ValueError(
                f"'resolution' options are {list(_RESOLUTIONS) + ['auto']}, "
                f"got {self.resolution!r}."
            )

        if self.handle_negative not in _HANDLE_NEGATIVE:
            raise ValueError(
                f"'handle_negative' options are {_HANDLE_NEGATIVE}, "
                f"got {self.handle_negative!r}."
            )

        if self.scaling not in _SCALING:
            raise ValueError(
                f"'scaling' options are {_SCALING}, got {self.scaling!r}."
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
            Transformed feature names.
        """
        check_is_fitted(self, "all_outputs_")
        return self.all_outputs_
