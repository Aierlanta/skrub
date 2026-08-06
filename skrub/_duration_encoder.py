"""Extract numeric features from duration (timedelta) columns."""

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

# Canonical output order. Cyclical components are only available via an explicit
# ``components`` list; ``log1p_total_seconds`` is always last when present.
_COMPONENT_ORDER = [
    "total_seconds",
    "days",
    "hours",
    "minutes",
    "seconds",
    "microseconds",
    "sin_of_day",
    "cos_of_day",
    "log1p_total_seconds",
]

_VALID_RESOLUTIONS = ("day", "hour", "minute", "second", "microsecond")

_RESOLUTION_REMAINDERS = {
    "day": [],
    "hour": ["hours"],
    "minute": ["hours", "minutes"],
    "second": ["hours", "minutes", "seconds"],
    "microsecond": ["hours", "minutes", "seconds", "microseconds"],
}

_SECONDS_PER_DAY = 86_400.0
_SECONDS_PER_HOUR = 3_600.0
_SECONDS_PER_MINUTE = 60.0


def _components_for_resolution(resolution):
    return (
        ["total_seconds", "days"]
        + list(_RESOLUTION_REMAINDERS[resolution])
        + ["log1p_total_seconds"]
    )


def _has_nonzero_remainder(values, divisor, tol=1e-6):
    """Return True if any absolute value is not a whole multiple of ``divisor``."""
    rem = np.mod(np.abs(values), divisor)
    rem = np.minimum(rem, divisor - rem)
    return bool(np.any(rem > tol))


def _infer_resolution(total_seconds):
    """Choose the finest resolution that carries non-trivial information."""
    if total_seconds.size == 0:
        return "minute"
    if not _has_nonzero_remainder(total_seconds, _SECONDS_PER_DAY):
        return "day"
    if not _has_nonzero_remainder(total_seconds, _SECONDS_PER_HOUR):
        return "hour"
    if not _has_nonzero_remainder(total_seconds, _SECONDS_PER_MINUTE):
        return "minute"
    if not _has_nonzero_remainder(total_seconds, 1.0):
        return "second"
    return "microsecond"


def _handle_negative_values(total_seconds, handle_negative):
    if handle_negative == "keep":
        return total_seconds
    if handle_negative == "abs":
        return np.abs(total_seconds)
    if handle_negative == "clip":
        return np.maximum(total_seconds, 0.0)
    raise ValueError(
        "'handle_negative' options are 'keep', 'abs', 'clip', "
        f"got {handle_negative!r}."
    )


def _extract_component(total_seconds, component):
    """Extract one component from (possibly signed) total seconds."""
    if component == "total_seconds":
        return total_seconds.astype(np.float64, copy=False)
    if component == "log1p_total_seconds":
        return np.sign(total_seconds) * np.log1p(np.abs(total_seconds))
    if component == "sin_of_day":
        return np.sin(2.0 * np.pi * np.mod(total_seconds, _SECONDS_PER_DAY) / _SECONDS_PER_DAY)
    if component == "cos_of_day":
        return np.cos(2.0 * np.pi * np.mod(total_seconds, _SECONDS_PER_DAY) / _SECONDS_PER_DAY)

    rem = total_seconds
    days = np.trunc(rem / _SECONDS_PER_DAY)
    if component == "days":
        return days
    rem = rem - days * _SECONDS_PER_DAY
    hours = np.trunc(rem / _SECONDS_PER_HOUR)
    if component == "hours":
        return hours
    rem = rem - hours * _SECONDS_PER_HOUR
    minutes = np.trunc(rem / _SECONDS_PER_MINUTE)
    if component == "minutes":
        return minutes
    rem = rem - minutes * _SECONDS_PER_MINUTE
    seconds = np.trunc(rem)
    if component == "seconds":
        return seconds
    if component == "microseconds":
        return (rem - seconds) * 1e6
    raise ValueError(f"Unknown component {component!r}.")


def _fit_scaling_params(values, scaling):
    finite = values[np.isfinite(values)]
    if scaling == "minmax":
        if finite.size == 0:
            return {"min": 0.0, "max": 0.0}
        return {
            "min": float(np.min(finite)),
            "max": float(np.max(finite)),
        }
    if scaling == "standard":
        if finite.size == 0:
            return {"mean": 0.0, "std": 0.0}
        return {
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite)),
        }
    if scaling == "robust":
        if finite.size == 0:
            return {"median": 0.0, "iqr": 0.0}
        q25, median, q75 = np.percentile(finite, [25, 50, 75])
        return {
            "median": float(median),
            "iqr": float(q75 - q25),
        }
    raise ValueError(
        f"'scaling' options are None, 'minmax', 'standard', 'robust', got {scaling!r}."
    )


def _apply_scaling(values, scaling, params):
    out = values.astype(np.float64, copy=True)
    nan_mask = ~np.isfinite(out)

    if scaling == "minmax":
        data_min = params["min"]
        data_max = params["max"]
        span = data_max - data_min
        if span == 0.0:
            scaled = np.zeros_like(out)
        else:
            scaled = (out - data_min) / span
            scaled = np.clip(scaled, 0.0, 1.0)
    elif scaling == "standard":
        mean = params["mean"]
        std = params["std"]
        if std == 0.0:
            scaled = np.zeros_like(out)
        else:
            scaled = (out - mean) / std
    elif scaling == "robust":
        median = params["median"]
        iqr = params["iqr"]
        if iqr == 0.0:
            scaled = np.zeros_like(out)
        else:
            scaled = (out - median) / iqr
    else:
        raise ValueError(f"Unknown scaling {scaling!r}.")

    scaled[nan_mask] = np.nan
    return scaled


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration (timedelta) column.

    ``DurationEncoder`` turns pandas ``timedelta64`` / polars ``Duration``
    columns into numeric features that can be used by learners. By default it
    chooses a resolution automatically from the training data and extracts
    ``total_seconds``, calendar-style remainder components up to that
    resolution, and ``log1p_total_seconds``.

    Parameters
    ----------
    components : {"auto"} or list/tuple of str, default="auto"
        Which features to extract. If ``"auto"``, features are chosen from
        ``resolution`` (see below). If a list or tuple is given, only those
        components are extracted (reordered to the canonical order) and
        ``resolution`` is ignored.

        Valid component names are ``"total_seconds"``, ``"days"``, ``"hours"``
        (remainder after days), ``"minutes"`` (remainder after hours),
        ``"seconds"``, ``"microseconds"``, ``"log1p_total_seconds"``,
        ``"sin_of_day"`` and ``"cos_of_day"``.

        The cyclical features ``"sin_of_day"`` and ``"cos_of_day"`` are never
        included by ``resolution`` / ``"auto"``; they are only available when
        listed explicitly in ``components``.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest remainder granularity when ``components="auto"``. Ignored when
        ``components`` is an explicit list.

        Concrete feature sets:

        - ``"day"``: ``total_seconds``, ``days``, ``log1p_total_seconds``
        - ``"hour"``: adds ``hours``
        - ``"minute"``: adds ``minutes``
        - ``"second"``: adds ``seconds``
        - ``"microsecond"``: adds ``microseconds``

        When ``resolution="auto"``, ``fit`` inspects the non-null values and
        picks the finest level that carries non-trivial information (for
        example whole-day durations yield ``"day"``). If all values are null,
        the resolution defaults to ``"minute"``.

    handle_negative : {"keep", "abs", "clip"}, default="keep"
        How to treat negative durations before extracting features:

        - ``"keep"``: leave them unchanged
        - ``"abs"``: take the absolute value
        - ``"clip"``: replace them with a zero-length duration

    scaling : {None, "minmax", "standard", "robust"}, default=None
        Optional scaling applied after feature extraction:

        - ``None``: no scaling
        - ``"minmax"``: scale to ``[0, 1]`` using the training min/max, clipping
          unseen values outside that range
        - ``"standard"``: center on the training mean and scale by the training
          standard deviation
        - ``"robust"``: center on the training median and scale by the IQR
          (75th - 25th percentile)

        When the training range / std / IQR is zero (constant column), the
        corresponding output is all zeros. Nulls stay null.

    Attributes
    ----------
    components_ : list of str
        The resolved component names, in canonical output order.

    resolution_ : str
        The resolved resolution. When ``components`` is an explicit list this
        still stores the provided ``resolution`` value (which was ignored for
        choosing features).

    scaling_params_ : dict
        Per-component scaling statistics. Only set when ``scaling`` is not
        ``None``.

    all_outputs_ : list of str
        Output column names of the form ``"{column_name}_{component}"``.

    See Also
    --------
    DurationToFloat :
        Convert a duration column to total seconds as a single float column.

    DatetimeEncoder :
        Extract numeric features from datetime columns.

    TableVectorizer :
        Routes duration columns to ``DurationEncoder`` by default.

    Notes
    -----
    Output features are provided as float32 columns. Null values in the input
    propagate to all corresponding output rows.

    An input column that does not have a duration dtype is rejected by raising
    a :class:`~skrub.core.RejectColumn` exception.

    Examples
    --------
    >>> from datetime import timedelta
    >>> import pandas as pd
    >>> from skrub import DurationEncoder
    >>> s = pd.Series(
    ...     [timedelta(days=1, hours=2), None, timedelta(hours=3)],
    ...     name="delay",
    ... )
    >>> DurationEncoder(resolution="hour").fit_transform(s)  # doctest: +ELLIPSIS
       delay_total_seconds  delay_days  delay_hours  delay_log1p_total_seconds
    0              93600.0         1.0          2.0                  11.44...
    1                  NaN         NaN          NaN                        NaN
    2              10800.0         0.0          3.0                   9.28...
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
                f"Column {sbd.name(column)!r} does not have a duration dtype."
            )

        total_seconds = np.asarray(sbd.to_numpy(sbd.total_seconds(column)), dtype=np.float64)
        total_seconds = _handle_negative_values(total_seconds, self.handle_negative)

        if self.components == "auto":
            if self.resolution == "auto":
                not_null = total_seconds[np.isfinite(total_seconds)]
                self.resolution_ = _infer_resolution(not_null)
            else:
                self.resolution_ = self.resolution
            self.components_ = _components_for_resolution(self.resolution_)
        else:
            self.resolution_ = self.resolution
            requested = list(self.components)
            unknown = set(requested) - _VALID_COMPONENTS
            if unknown:
                raise ValueError(
                    f"Unrecognized component name(s): {sorted(unknown)}. "
                    f"Valid names are: {sorted(_VALID_COMPONENTS)}."
                )
            self.components_ = [c for c in _COMPONENT_ORDER if c in requested]

        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]

        extracted = {
            name: _extract_component(total_seconds, name) for name in self.components_
        }

        if self.scaling is not None:
            self.scaling_params_ = {
                name: _fit_scaling_params(values, self.scaling)
                for name, values in extracted.items()
            }
            extracted = {
                name: _apply_scaling(values, self.scaling, self.scaling_params_[name])
                for name, values in extracted.items()
            }

        return self._to_dataframe(column, extracted)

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
        total_seconds = np.asarray(sbd.to_numpy(sbd.total_seconds(column)), dtype=np.float64)
        total_seconds = _handle_negative_values(total_seconds, self.handle_negative)

        extracted = {
            name: _extract_component(total_seconds, name) for name in self.components_
        }
        if self.scaling is not None:
            extracted = {
                name: _apply_scaling(values, self.scaling, self.scaling_params_[name])
                for name, values in extracted.items()
            }
        return self._to_dataframe(column, extracted)

    def _to_dataframe(self, column, extracted):
        col_name = sbd.name(column)
        null_mask = sbd.is_null(column)
        columns = []
        for component, values in extracted.items():
            values = values.astype(np.float32, copy=False)
            # Propagate input nulls to every output column.
            values = values.copy()
            values[sbd.to_numpy(null_mask)] = np.nan
            columns.append(
                sbd.make_column_like(column, values, f"{col_name}_{component}")
            )
        result = sbd.make_dataframe_like(column, columns)
        return sbd.copy_index(column, result)

    def _check_params(self):
        if self.components != "auto" and not isinstance(self.components, (list, tuple)):
            raise TypeError(
                "'components' must be the string 'auto' or a list/tuple of strings, "
                f"got {type(self.components).__name__}."
            )
        if self.components == "auto":
            allowed_resolutions = list(_VALID_RESOLUTIONS) + ["auto"]
            if self.resolution not in allowed_resolutions:
                raise ValueError(
                    f"'resolution' options are {allowed_resolutions}, "
                    f"got {self.resolution!r}."
                )
        if self.handle_negative not in ("keep", "abs", "clip"):
            raise ValueError(
                "'handle_negative' options are 'keep', 'abs', 'clip', "
                f"got {self.handle_negative!r}."
            )
        if self.scaling not in (None, "minmax", "standard", "robust"):
            raise ValueError(
                "'scaling' options are None, 'minmax', 'standard', 'robust', "
                f"got {self.scaling!r}."
            )
        if isinstance(self.components, (list, tuple)):
            if not all(isinstance(c, str) for c in self.components):
                raise TypeError(
                    "When 'components' is a list/tuple, all entries must be strings."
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
        return self.all_outputs_
