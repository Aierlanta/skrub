"""Extract numeric features from duration / timedelta columns."""

from collections.abc import Sequence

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

_RESOLUTION_LEVELS = ("day", "hour", "minute", "second", "microsecond")

_REMAINDERS_FOR_RESOLUTION = {
    "day": (),
    "hour": ("hours",),
    "minute": ("hours", "minutes"),
    "second": ("hours", "minutes", "seconds"),
    "microsecond": ("hours", "minutes", "seconds", "microseconds"),
}

_SECONDS_PER_DAY = 86400.0
_SECONDS_PER_HOUR = 3600.0
_SECONDS_PER_MINUTE = 60.0
_MICROSECONDS_PER_SECOND = 1e6

# Half-microsecond tolerance for float resolution detection.
_RESOLUTION_TOL_SECONDS = 0.5e-6


@dispatch
def _duration_total_seconds(col):
    raise_dispatch_unregistered_type(col, kind="Series")


@_duration_total_seconds.specialize("pandas", argument_type="Column")
def _duration_total_seconds_pandas(col):
    return col.dt.total_seconds()


@_duration_total_seconds.specialize("polars", argument_type="Column")
def _duration_total_seconds_polars(col):
    # total_nanoseconds keeps full resolution on older polars versions.
    return col.dt.total_nanoseconds() / 1e9


def _components_for_resolution(resolution):
    return (
        ["total_seconds", "days"]
        + list(_REMAINDERS_FOR_RESOLUTION[resolution])
        + ["log1p_total_seconds"]
    )


def _decompose(total_seconds):
    """Decompose signed total seconds into calendar-like remainder parts.

    Remainders after each coarser unit keep the sign of ``total_seconds``
    (truncation toward zero).
    """
    days = np.trunc(total_seconds / _SECONDS_PER_DAY)
    rem = total_seconds - days * _SECONDS_PER_DAY
    hours = np.trunc(rem / _SECONDS_PER_HOUR)
    rem = rem - hours * _SECONDS_PER_HOUR
    minutes = np.trunc(rem / _SECONDS_PER_MINUTE)
    rem = rem - minutes * _SECONDS_PER_MINUTE
    seconds = np.trunc(rem)
    microseconds = (rem - seconds) * _MICROSECONDS_PER_SECOND
    return {
        "days": days,
        "hours": hours,
        "minutes": minutes,
        "seconds": seconds,
        "microseconds": microseconds,
    }


def _infer_resolution(total_seconds_arr):
    if total_seconds_arr.size == 0:
        return "minute"
    parts = _decompose(total_seconds_arr)
    if np.any(np.abs(parts["microseconds"]) > 0.5):
        return "microsecond"
    if np.any(np.abs(parts["seconds"]) > _RESOLUTION_TOL_SECONDS):
        return "second"
    if np.any(np.abs(parts["minutes"]) > _RESOLUTION_TOL_SECONDS):
        return "minute"
    if np.any(np.abs(parts["hours"]) > _RESOLUTION_TOL_SECONDS):
        return "hour"
    return "day"


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration / timedelta column.

    Parameters
    ----------
    components : "auto" or list/tuple of str, default="auto"
        Which features to extract. If ``"auto"``, the features are chosen from
        ``resolution`` (see below). Valid component names are
        ``"total_seconds"``, ``"days"``, ``"hours"``, ``"minutes"``,
        ``"seconds"``, ``"microseconds"``, ``"log1p_total_seconds"``,
        ``"sin_of_day"``, ``"cos_of_day"``.

        When ``components`` is an explicit list or tuple, ``resolution`` is
        ignored. ``"sin_of_day"`` and ``"cos_of_day"`` are never included by
        ``"auto"`` and must be requested explicitly.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest remainder granularity used when ``components="auto"``. With
        ``"auto"``, ``fit`` inspects the column and picks the finest level that
        carries non-trivial information. If all values are null, the default is
        ``"minute"``.

        Concrete auto component lists:

        - ``"day"``: ``total_seconds``, ``days``, ``log1p_total_seconds``
        - ``"hour"``: adds ``hours``
        - ``"minute"``: adds ``minutes``
        - ``"second"``: adds ``seconds``
        - ``"microsecond"``: adds ``microseconds``

    handle_negative : {"keep", "clip", "abs"}, default="keep"
        How to treat negative durations before feature extraction.

        - ``"keep"``: leave them unchanged
        - ``"clip"``: replace them with a zero-length duration
        - ``"abs"``: take the absolute value

    scaling : {None, "minmax", "standard", "robust"}, default=None
        Optional scaling applied after extraction.

        - ``None``: no scaling
        - ``"minmax"``: scale to ``[0, 1]`` using training min/max; values
          outside the training range are clipped
        - ``"standard"``: center on the training mean and scale by the
          training standard deviation
        - ``"robust"``: center on the training median and scale by the
          interquartile range (75th - 25th percentile)

        When the training range, standard deviation or IQR is zero (constant
        column), the scaled output is all zeros. Fitted statistics are stored
        in ``scaling_params_``.

    Attributes
    ----------
    components_ : list of str
        The resolved component names.

    resolution_ : str or None
        The resolved resolution when ``components="auto"``, otherwise ``None``.

    scaling_params_ : dict
        Per-component scaling statistics. Only set when ``scaling`` is not
        ``None``.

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
    An input column that does not have a duration / timedelta dtype is rejected
    by raising a :class:`~skrub.core.RejectColumn` exception. Null values
    propagate to all output columns.

    Examples
    --------
    >>> from datetime import timedelta
    >>> import pandas as pd
    >>> from skrub import DurationEncoder
    >>> s = pd.Series(
    ...     [timedelta(days=1, hours=2), None, timedelta(minutes=30)],
    ...     name="since_login",
    ... )
    >>> encoder = DurationEncoder(resolution="hour")
    >>> out = encoder.fit_transform(s)
    >>> list(out.columns)
    ['since_login_total_seconds', 'since_login_days', 'since_login_hours', 'since_login_log1p_total_seconds']
    >>> encoder.components_
    ['total_seconds', 'days', 'hours', 'log1p_total_seconds']
    >>> encoder.resolution_
    'hour'
    >>> out['since_login_total_seconds'].tolist()  # doctest: +ELLIPSIS
    [93600.0, nan, 1800.0]
    >>> out['since_login_days'].tolist()  # doctest: +ELLIPSIS
    [1.0, nan, 0.0]
    >>> out['since_login_hours'].tolist()  # doctest: +ELLIPSIS
    [2.0, nan, 0.0]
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
                f"Column {sbd.name(column)!r} does not have Duration dtype."
            )

        total_seconds = self._prepare_total_seconds(column)
        self._resolve_components(total_seconds)

        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]

        features = self._extract_features(total_seconds)
        if self.scaling is not None:
            self.scaling_params_ = {
                name: self._fit_scaling_params(feat)
                for name, feat in zip(self.components_, features)
            }
            features = [
                self._scale_feature(feat, self.scaling_params_[name])
                for name, feat in zip(self.components_, features)
            ]

        return self._assemble_output(column, features)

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
        total_seconds = self._prepare_total_seconds(column)
        features = self._extract_features(total_seconds)
        if self.scaling is not None:
            features = [
                self._scale_feature(feat, self.scaling_params_[name])
                for name, feat in zip(self.components_, features)
            ]
        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]
        return self._assemble_output(column, features)

    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Ignored.

        Returns
        -------
        feature_names_out : list of str
            Names of the form ``"{column_name}_{component}"``.
        """
        check_is_fitted(self, "all_outputs_")
        return self.all_outputs_

    def _check_params(self):
        if self.components == "auto":
            pass
        elif isinstance(self.components, (list, tuple)):
            if not all(isinstance(c, str) for c in self.components):
                raise TypeError(
                    "'components' must be the string 'auto' or a list/tuple of "
                    "strings."
                )
            invalid = [c for c in self.components if c not in _VALID_COMPONENTS]
            if invalid:
                raise ValueError(
                    f"Unrecognized component name(s): {invalid}. "
                    f"Valid names are: {list(_VALID_COMPONENTS)}."
                )
        elif isinstance(self.components, (str, bytes)) or not isinstance(
            self.components, Sequence
        ):
            raise TypeError(
                "'components' must be the string 'auto' or a list/tuple of "
                f"strings; got {type(self.components).__name__}."
            )
        else:
            # Other sequences (e.g. set) are rejected: only list/tuple are
            # accepted besides the string "auto".
            raise TypeError(
                "'components' must be the string 'auto' or a list/tuple of "
                f"strings; got {type(self.components).__name__}."
            )

        if self.components == "auto" and self.resolution not in (
            "auto",
            *_RESOLUTION_LEVELS,
        ):
            raise ValueError(
                f"'resolution' options are {['auto', *_RESOLUTION_LEVELS]}, "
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

    def _resolve_components(self, total_seconds):
        if self.components != "auto":
            self.resolution_ = None
            self.components_ = list(self.components)
            return

        if self.resolution == "auto":
            arr = sbd.to_numpy(sbd.drop_nulls(total_seconds))
            # drop_nulls may leave a float array; ensure 1-d ndarray
            arr = np.asarray(arr, dtype=np.float64)
            # pandas may yield object array with None already dropped
            if arr.dtype == object:
                arr = arr.astype(np.float64)
            self.resolution_ = _infer_resolution(arr)
        else:
            self.resolution_ = self.resolution
        self.components_ = _components_for_resolution(self.resolution_)

    def _prepare_total_seconds(self, column):
        total_seconds = _duration_total_seconds(column)
        total_seconds = sbd.copy_index(column, total_seconds)
        if self.handle_negative == "keep":
            return total_seconds

        values = np.asarray(sbd.to_numpy(total_seconds), dtype=np.float64)
        if self.handle_negative == "abs":
            values = np.abs(values)
        elif self.handle_negative == "clip":
            values = np.where(np.isnan(values), values, np.maximum(values, 0.0))
        return sbd.copy_index(
            column,
            sbd.make_column_like(column, values, sbd.name(column)),
        )

    def _extract_features(self, total_seconds):
        values = np.asarray(sbd.to_numpy(total_seconds), dtype=np.float64)
        parts = _decompose(values)
        seconds_of_day = np.mod(values, _SECONDS_PER_DAY)
        angle = 2.0 * np.pi * seconds_of_day / _SECONDS_PER_DAY

        extracted = {
            "total_seconds": values,
            "days": parts["days"],
            "hours": parts["hours"],
            "minutes": parts["minutes"],
            "seconds": parts["seconds"],
            "microseconds": parts["microseconds"],
            "log1p_total_seconds": np.log1p(values),
            "sin_of_day": np.sin(angle),
            "cos_of_day": np.cos(angle),
        }
        return [extracted[name] for name in self.components_]

    def _fit_scaling_params(self, values):
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            if self.scaling == "minmax":
                return {"min": 0.0, "max": 0.0}
            if self.scaling == "standard":
                return {"mean": 0.0, "std": 0.0}
            return {"median": 0.0, "iqr": 0.0}

        if self.scaling == "minmax":
            return {"min": float(np.min(finite)), "max": float(np.max(finite))}
        if self.scaling == "standard":
            return {"mean": float(np.mean(finite)), "std": float(np.std(finite))}
        q25, q75 = np.percentile(finite, [25, 75])
        return {
            "median": float(np.median(finite)),
            "iqr": float(q75 - q25),
        }

    def _scale_feature(self, values, params):
        out = np.array(values, dtype=np.float64, copy=True)
        mask = np.isfinite(out)
        if self.scaling == "minmax":
            span = params["max"] - params["min"]
            if span == 0:
                out[mask] = 0.0
            else:
                scaled = (out[mask] - params["min"]) / span
                out[mask] = np.clip(scaled, 0.0, 1.0)
        elif self.scaling == "standard":
            if params["std"] == 0:
                out[mask] = 0.0
            else:
                out[mask] = (out[mask] - params["mean"]) / params["std"]
        else:  # robust
            if params["iqr"] == 0:
                out[mask] = 0.0
            else:
                out[mask] = (out[mask] - params["median"]) / params["iqr"]
        return out

    def _assemble_output(self, column, features):
        if not features:
            return sbd.copy_index(column, sbd.make_dataframe_like(column, {}))

        not_nulls = ~sbd.is_null(column)
        cols = []
        for name, values in zip(self.all_outputs_, features):
            float_col = sbd.to_float32(
                sbd.make_column_like(column, values, name),
                strict=False,
            )
            float_col = sbd.rename(float_col, name)
            cols.append(float_col)

        X_out = sbd.copy_index(column, sbd.make_dataframe_like(column, cols))
        null_mask = sbd.copy_index(column, sbd.all_null_like(cols[0]))
        # Restore nulls for rows that were null in the input duration column.
        X_out = sbd.where_row(X_out, not_nulls, null_mask)
        return X_out

    def _more_tags(self):
        return {"preserves_dtype": []}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags = TransformerTags(preserves_dtype=[])
        return tags
