"""Extract numeric features from duration columns."""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
from ._duration_to_float import duration_to_float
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

_RESOLUTION_LEVELS = ("day", "hour", "minute", "second", "microsecond")

_REMAINDERS_UP_TO = {
    "day": (),
    "hour": ("hours",),
    "minute": ("hours", "minutes"),
    "second": ("hours", "minutes", "seconds"),
    "microsecond": ("hours", "minutes", "seconds", "microseconds"),
}

_SECONDS_PER_DAY = 86_400.0
_SECONDS_PER_HOUR = 3_600.0
_SECONDS_PER_MINUTE = 60.0
_US_PER_SECOND = 1_000_000.0


def _components_for_resolution(resolution):
    return [
        "total_seconds",
        "days",
        *_REMAINDERS_UP_TO[resolution],
        "log1p_total_seconds",
    ]


def _infer_resolution(total_seconds):
    """Infer the finest resolution that carries non-trivial information."""
    finite = total_seconds[np.isfinite(total_seconds)]
    if finite.size == 0:
        return "minute"

    # Work in whole microseconds to avoid float noise.
    abs_us = np.round(np.abs(finite) * _US_PER_SECOND).astype(np.int64)
    if np.any(abs_us % 1_000_000 != 0):
        return "microsecond"
    if np.any(abs_us % 60_000_000 != 0):
        return "second"
    if np.any(abs_us % 3_600_000_000 != 0):
        return "minute"
    if np.any(abs_us % 86_400_000_000 != 0):
        return "hour"
    return "day"


def _apply_handle_negative(total_seconds, handle_negative):
    if handle_negative == "keep":
        return total_seconds
    if handle_negative == "clip":
        return np.where(
            np.isnan(total_seconds), total_seconds, np.maximum(total_seconds, 0.0)
        )
    if handle_negative == "abs":
        return np.abs(total_seconds)
    raise ValueError(
        f"'handle_negative' options are 'keep', 'clip', 'abs', got {handle_negative!r}."
    )


def _extract_component(total_seconds, component):
    if component == "total_seconds":
        return total_seconds.astype(np.float64, copy=False)

    if component == "log1p_total_seconds":
        return np.sign(total_seconds) * np.log1p(np.abs(total_seconds))

    if component in ("sin_of_day", "cos_of_day"):
        # np.mod matches Python's remainder for negatives (always non-negative).
        day_seconds = np.mod(total_seconds, _SECONDS_PER_DAY)
        angle = 2.0 * np.pi * day_seconds / _SECONDS_PER_DAY
        if component == "sin_of_day":
            return np.sin(angle)
        return np.cos(angle)

    days = np.trunc(total_seconds / _SECONDS_PER_DAY)
    if component == "days":
        return days

    rem = total_seconds - days * _SECONDS_PER_DAY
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
        return np.round((rem - seconds) * _US_PER_SECOND)

    raise ValueError(f"Unknown component {component!r}.")


def _fit_scaling_params(values, scaling):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        if scaling == "minmax":
            return {"min": 0.0, "max": 0.0}
        if scaling == "standard":
            return {"mean": 0.0, "std": 0.0}
        return {"median": 0.0, "iqr": 0.0}

    if scaling == "minmax":
        return {"min": float(np.min(finite)), "max": float(np.max(finite))}
    if scaling == "standard":
        return {
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite, ddof=0)),
        }
    # robust
    q25, q75 = np.percentile(finite, [25, 75])
    return {
        "median": float(np.median(finite)),
        "iqr": float(q75 - q25),
    }


def _apply_scaling(values, params, scaling):
    out = values.astype(np.float64, copy=True)
    mask = np.isfinite(out)
    if not np.any(mask):
        return out

    if scaling == "minmax":
        span = params["max"] - params["min"]
        if span == 0.0:
            out[mask] = 0.0
        else:
            scaled = (out[mask] - params["min"]) / span
            out[mask] = np.clip(scaled, 0.0, 1.0)
    elif scaling == "standard":
        if params["std"] == 0.0:
            out[mask] = 0.0
        else:
            out[mask] = (out[mask] - params["mean"]) / params["std"]
    else:  # robust
        if params["iqr"] == 0.0:
            out[mask] = 0.0
        else:
            out[mask] = (out[mask] - params["median"]) / params["iqr"]
    return out


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration column.

    The ``DurationEncoder`` converts duration (``timedelta64`` / ``Duration``)
    columns into numeric features suitable for machine learning. By default it
    chooses a temporal resolution from the data and extracts ``total_seconds``,
    ``days``, remainder components up to that resolution, and
    ``log1p_total_seconds``.

    Parameters
    ----------
    components : ``"auto"`` or list/tuple of str, default="auto"
        Features to extract. If ``"auto"``, features are chosen from
        ``resolution``. If a list or tuple is given, those components are
        extracted in the given order and ``resolution`` is ignored.
        Valid names are ``"total_seconds"``, ``"days"``, ``"hours"``,
        ``"minutes"``, ``"seconds"``, ``"microseconds"``,
        ``"log1p_total_seconds"``, ``"sin_of_day"``, and ``"cos_of_day"``.

    resolution : ``"auto"``, ``"day"``, ``"hour"``, ``"minute"``, ``"second"`` \
            or ``"microsecond"``, default="auto"
        Finest remainder granularity when ``components="auto"``. With
        ``"auto"``, ``fit`` inspects the data (defaulting to ``"minute"`` when
        all values are null). Ignored when ``components`` is an explicit list.

    handle_negative : ``"keep"``, ``"clip"`` or ``"abs"``, default="keep"
        How to treat negative durations before extraction. ``"clip"`` replaces
        them with a zero-length duration, ``"abs"`` takes the absolute value,
        and ``"keep"`` leaves them unchanged.

    scaling : ``None``, ``"minmax"``, ``"standard"`` or ``"robust"``, default=None
        Optional scaling applied after feature extraction. ``"minmax"`` scales
        to ``[0, 1]`` using training min/max (clipping out-of-range values).
        ``"standard"`` centers on the training mean and scales by the standard
        deviation. ``"robust"`` centers on the training median and scales by
        the IQR. Constant training columns become all zeros. ``None`` disables
        scaling.

    Attributes
    ----------
    components_ : list of str
        The resolved component names that are extracted.

    resolution_ : str or None
        The resolved resolution when ``components="auto"``, otherwise ``None``.

    scaling_params_ : dict
        Per-component fitted scaling statistics. Only set when ``scaling`` is
        not ``None``.

    all_outputs_ : list of str
        Output column names of the form ``"{column_name}_{component}"``.

    See Also
    --------
    DatetimeEncoder :
        Extract features from datetime columns.

    DurationToFloat :
        Convert a duration column to total seconds as a single float column.

    Notes
    -----
    All extracted features are provided as float32 columns. Null values in the
    input propagate to all output columns.

    Cyclical components ``"sin_of_day"`` and ``"cos_of_day"`` are never included
    by ``components="auto"``; pass them explicitly in ``components``.

    An input column that does not have a duration dtype is rejected by raising
    a :class:`~skrub.core.RejectColumn` exception.

    Examples
    --------
    >>> from datetime import timedelta
    >>> import pandas as pd
    >>> from skrub import DurationEncoder
    >>> s = pd.Series(
    ...     [timedelta(days=1, hours=2), None, timedelta(hours=3)],
    ...     name="since_login",
    ... )
    >>> DurationEncoder(resolution="hour").fit_transform(s)
       since_login_total_seconds  ...  since_login_log1p_total_seconds
    0                    93600.0  ...                        11.446...
    1                        NaN  ...                              NaN
    2                    10800.0  ...                         9.287...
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

        total_seconds = sbd.to_numpy(duration_to_float(column)).astype(
            np.float64, copy=False
        )
        total_seconds = _apply_handle_negative(total_seconds, self.handle_negative)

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

        features = {
            name: _extract_component(total_seconds, name) for name in self.components_
        }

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
        column : pandas or polars Series with duration dtype
            The input to transform.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """
        check_is_fitted(self, "components_")
        total_seconds = sbd.to_numpy(duration_to_float(column)).astype(
            np.float64, copy=False
        )
        total_seconds = _apply_handle_negative(total_seconds, self.handle_negative)

        features = {
            name: _extract_component(total_seconds, name) for name in self.components_
        }
        if self.scaling is not None:
            features = {
                name: _apply_scaling(values, self.scaling_params_[name], self.scaling)
                for name, values in features.items()
            }
        return self._to_dataframe(column, features)

    def _to_dataframe(self, column, features):
        series_list = []
        for out_name, component in zip(self.all_outputs_, self.components_):
            values = features[component]
            float_col = sbd.to_float32(
                sbd.make_column_like(column, values.astype(np.float32), out_name)
            )
            series_list.append(sbd.rename(float_col, out_name))
        return sbd.copy_index(column, sbd.make_dataframe_like(column, series_list))

    def _check_params(self):
        if self.components != "auto" and not isinstance(self.components, (list, tuple)):
            raise TypeError(
                "'components' must be 'auto' or a list/tuple of component names, "
                f"got {type(self.components).__name__}."
            )
        if self.components != "auto":
            if not all(isinstance(c, str) for c in self.components):
                raise TypeError(
                    "'components' must be a list/tuple of strings, "
                    "got non-string entries."
                )
            unknown = [c for c in self.components if c not in _VALID_COMPONENTS]
            if unknown:
                raise ValueError(
                    f"Unrecognized component name(s): {unknown}. "
                    f"Valid names are {sorted(_VALID_COMPONENTS)}."
                )

        if self.resolution not in _RESOLUTION_LEVELS and self.resolution != "auto":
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
            Transformed feature names of the form ``"{column}_{component}"``.
        """
        check_is_fitted(self, "all_outputs_")
        return self.all_outputs_
