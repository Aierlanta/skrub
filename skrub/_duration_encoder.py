"""Extract numeric features from duration (timedelta) columns."""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
from ._dispatch import dispatch, raise_dispatch_unregistered_type
from ._single_column_transformer import RejectColumn, SingleColumnTransformer
from ._sklearn_compat import TransformerTags

__all__ = ["DurationEncoder"]

_VALID_COMPONENTS = (
    "total_seconds",
    "days",
    "hours",
    "minutes",
    "seconds",
    "microseconds",
    "log1p_total_seconds",
    "sin_of_day",
    "cos_of_day",
)

# Canonical order for resolution-based component lists.
_RESOLUTION_LEVELS = ("day", "hour", "minute", "second", "microsecond")
_REMAINDER_BY_RESOLUTION = {
    "day": (),
    "hour": ("hours",),
    "minute": ("hours", "minutes"),
    "second": ("hours", "minutes", "seconds"),
    "microsecond": ("hours", "minutes", "seconds", "microseconds"),
}

_SECONDS_PER_DAY = 86400.0
_SECONDS_PER_HOUR = 3600.0
_SECONDS_PER_MINUTE = 60.0
_EPS = 1e-9


@dispatch
def _duration_total_seconds(col):
    raise_dispatch_unregistered_type(col, kind="Series")


@_duration_total_seconds.specialize("pandas", argument_type="Column")
def _duration_total_seconds_pandas(col):
    return np.asarray(col.dt.total_seconds(), dtype=np.float64)


@_duration_total_seconds.specialize("polars", argument_type="Column")
def _duration_total_seconds_polars(col):
    # total_nanoseconds keeps sub-second resolution across polars versions.
    return np.asarray(col.dt.total_nanoseconds() * 1e-9, dtype=np.float64)

def _components_for_resolution(resolution):
    remainders = _REMAINDER_BY_RESOLUTION[resolution]
    return ["total_seconds", "days", *remainders, "log1p_total_seconds"]


def _handle_negative_total_seconds(total_seconds, handle_negative):
    if handle_negative == "keep":
        return total_seconds
    if handle_negative == "clip":
        return np.maximum(total_seconds, 0.0)
    if handle_negative == "abs":
        return np.abs(total_seconds)
    raise ValueError(
        "'handle_negative' options are 'keep', 'clip', 'abs', "
        f"got {handle_negative!r}."
    )


def _decompose(total_seconds):
    """Decompose total seconds into pandas-style duration components.

    ``days`` uses floor division (can be negative). Remainder fields
    (hours, minutes, seconds, microseconds) are always in their natural
    non-negative ranges when ``total_seconds`` is finite.
    """
    total_seconds = np.asarray(total_seconds, dtype=np.float64)
    days = np.floor(total_seconds / _SECONDS_PER_DAY)
    remainder = total_seconds - days * _SECONDS_PER_DAY
    hours = np.floor(remainder / _SECONDS_PER_HOUR)
    remainder = remainder - hours * _SECONDS_PER_HOUR
    minutes = np.floor(remainder / _SECONDS_PER_MINUTE)
    remainder = remainder - minutes * _SECONDS_PER_MINUTE
    seconds = np.floor(remainder)
    microseconds = np.round((remainder - seconds) * 1e6)
    # Guard floating-point edge cases like 1e6 microseconds.
    roll = microseconds >= 1e6 - 0.5
    microseconds = np.where(roll, 0.0, microseconds)
    seconds = np.where(roll, seconds + 1.0, seconds)
    return {
        "total_seconds": total_seconds,
        "days": days,
        "hours": hours,
        "minutes": minutes,
        "seconds": seconds,
        "microseconds": microseconds,
    }


def _infer_resolution(total_seconds):
    finite = total_seconds[np.isfinite(total_seconds)]
    if finite.size == 0:
        return "minute"
    abs_secs = np.abs(finite)
    # Finest non-trivial granularity present in the data.
    if np.any(np.abs(abs_secs - np.round(abs_secs)) > _EPS):
        return "microsecond"
    if np.any(np.abs(abs_secs % _SECONDS_PER_MINUTE) > _EPS):
        return "second"
    if np.any(np.abs(abs_secs % _SECONDS_PER_HOUR) > _EPS):
        return "minute"
    if np.any(np.abs(abs_secs % _SECONDS_PER_DAY) > _EPS):
        return "hour"
    return "day"


def _extract_feature(name, parts):
    total = parts["total_seconds"]
    if name == "log1p_total_seconds":
        return np.log1p(total)
    if name == "sin_of_day":
        day_frac = (total % _SECONDS_PER_DAY) / _SECONDS_PER_DAY
        # Match floor-based remainder for negatives: Python % is fine for this.
        return np.sin(2.0 * np.pi * day_frac)
    if name == "cos_of_day":
        day_frac = (total % _SECONDS_PER_DAY) / _SECONDS_PER_DAY
        return np.cos(2.0 * np.pi * day_frac)
    return parts[name]


def _scale_values(values, kind, params):
    out = np.asarray(values, dtype=np.float64).copy()
    mask = np.isfinite(out)
    if not np.any(mask):
        return out

    if kind == "minmax":
        min_, max_ = params["min"], params["max"]
        span = max_ - min_
        if span == 0:
            out[mask] = 0.0
        else:
            scaled = (out[mask] - min_) / span
            out[mask] = np.clip(scaled, 0.0, 1.0)
        return out

    if kind == "standard":
        mean, std = params["mean"], params["std"]
        if std == 0:
            out[mask] = 0.0
        else:
            out[mask] = (out[mask] - mean) / std
        return out

    if kind == "robust":
        median, iqr = params["median"], params["iqr"]
        if iqr == 0:
            out[mask] = 0.0
        else:
            out[mask] = (out[mask] - median) / iqr
        return out

    raise ValueError(f"Unknown scaling {kind!r}.")


def _fit_scaling_params(values, kind):
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        finite = np.array([0.0])

    if kind == "minmax":
        return {"min": float(np.min(finite)), "max": float(np.max(finite))}
    if kind == "standard":
        return {"mean": float(np.mean(finite)), "std": float(np.std(finite))}
    if kind == "robust":
        q25, q75 = np.percentile(finite, [25, 75])
        return {"median": float(np.median(finite)), "iqr": float(q75 - q25)}
    raise ValueError(f"Unknown scaling {kind!r}.")


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration (timedelta) column.

    Parameters
    ----------
    components : {"auto"} or list/tuple of str, default="auto"
        Features to extract. If ``"auto"``, the features are chosen from
        ``resolution``. Valid names are ``"total_seconds"``, ``"days"``,
        ``"hours"``, ``"minutes"``, ``"seconds"``, ``"microseconds"``,
        ``"log1p_total_seconds"``, ``"sin_of_day"``, and ``"cos_of_day"``.
        When an explicit list is provided, ``resolution`` is ignored.
        ``"sin_of_day"`` and ``"cos_of_day"`` are only available through an
        explicit ``components`` list.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest remainder granularity when ``components="auto"``. With
        ``"auto"``, ``fit`` picks the finest level that carries non-trivial
        information in the training data (defaults to ``"minute"`` when all
        values are null).

    handle_negative : {"keep", "clip", "abs"}, default="keep"
        How to treat negative durations before extracting features.
        ``"clip"`` replaces them with a zero-length duration, ``"abs"`` takes
        the absolute value, and ``"keep"`` leaves them unchanged.

    scaling : {None, "minmax", "standard", "robust"}, default=None
        Optional per-feature scaling applied after extraction. ``"minmax"``
        scales to ``[0, 1]`` using the training min/max (clipping unseen
        values). ``"standard"`` centers on the training mean and scales by
        the training standard deviation. ``"robust"`` centers on the training
        median and scales by the interquartile range. When the training
        range/std/IQR is zero, the corresponding output is all zeros.

    Attributes
    ----------
    components_ : list of str
        The resolved list of extracted component names.

    resolution_ : str or None
        The resolved resolution when ``components="auto"``, otherwise
        ``None``.

    scaling_params_ : dict
        Per-component fitted scaling statistics. Only set when ``scaling`` is
        not ``None``.

    Notes
    -----
    Null values in the input propagate to all output columns.
    Non-duration columns are rejected with :class:`~skrub.core.RejectColumn`.

    Examples
    --------
    >>> from datetime import timedelta
    >>> import pandas as pd
    >>> from skrub import DurationEncoder
    >>> s = pd.Series(
    ...     [timedelta(days=1, hours=2), None, timedelta(minutes=90)],
    ...     name="delay",
    ... )
    >>> DurationEncoder(resolution="hour").fit_transform(s)  # doctest: +ELLIPSIS
       delay_total_seconds  delay_days  delay_hours  delay_log1p_total_seconds
    0              93600.0         1.0          2.0                  11.4467...
    1                  NaN         NaN          NaN                        NaN
    2               5400.0         0.0          1.0                   8.5943...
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

        total_seconds = _duration_total_seconds(column)
        total_seconds = _handle_negative_total_seconds(
            total_seconds, self.handle_negative
        )

        if self.components == "auto":
            if self.resolution == "auto":
                self.resolution_ = _infer_resolution(total_seconds)
            else:
                self.resolution_ = self.resolution
            self.components_ = _components_for_resolution(self.resolution_)
        else:
            self.resolution_ = None
            self.components_ = list(self.components)

        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]

        parts = _decompose(total_seconds)
        extracted = {
            name: _extract_feature(name, parts) for name in self.components_
        }

        if self.scaling is not None:
            self.scaling_params_ = {
                name: _fit_scaling_params(values, self.scaling)
                for name, values in extracted.items()
            }
            extracted = {
                name: _scale_values(values, self.scaling, self.scaling_params_[name])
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
        total_seconds = _duration_total_seconds(column)
        total_seconds = _handle_negative_total_seconds(
            total_seconds, self.handle_negative
        )
        parts = _decompose(total_seconds)
        extracted = {
            name: _extract_feature(name, parts) for name in self.components_
        }
        if self.scaling is not None:
            extracted = {
                name: _scale_values(values, self.scaling, self.scaling_params_[name])
                for name, values in extracted.items()
            }
        return self._to_dataframe(column, extracted)

    def _to_dataframe(self, column, extracted):
        col_name = sbd.name(column)
        series_list = []
        for name in self.components_:
            values = np.asarray(extracted[name], dtype=np.float32)
            out_name = f"{col_name}_{name}"
            series_list.append(
                sbd.rename(sbd.make_column_like(column, values, out_name), out_name)
            )
        result = sbd.make_dataframe_like(column, series_list)
        return sbd.copy_index(column, result)

    def _check_params(self):
        if self.components == "auto":
            pass
        elif isinstance(self.components, (list, tuple)):
            invalid = [c for c in self.components if c not in _VALID_COMPONENTS]
            if invalid:
                raise ValueError(
                    f"Unrecognized component names: {invalid}. "
                    f"Valid names are: {list(_VALID_COMPONENTS)}."
                )
        else:
            raise TypeError(
                "'components' must be the string 'auto' or a list/tuple of "
                f"strings, got {type(self.components).__name__}."
            )

        if self.resolution not in _RESOLUTION_LEVELS + ("auto",):
            raise ValueError(
                f"'resolution' options are {list(_RESOLUTION_LEVELS) + ['auto']}, "
                f"got {self.resolution!r}."
            )

        if self.handle_negative not in ("keep", "clip", "abs"):
            raise ValueError(
                "'handle_negative' options are 'keep', 'clip', 'abs', "
                f"got {self.handle_negative!r}."
            )

        if self.scaling not in (None, "minmax", "standard", "robust"):
            raise ValueError(
                "'scaling' options are None, 'minmax', 'standard', 'robust', "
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
            Transformed feature names.
        """
        del input_features
        check_is_fitted(self, "all_outputs_")
        return list(self.all_outputs_)
