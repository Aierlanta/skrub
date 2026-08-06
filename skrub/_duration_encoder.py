"""Extract numeric features from duration (timedelta) columns."""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
from ._dispatch import dispatch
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

_RESOLUTIONS = ("day", "hour", "minute", "second", "microsecond")

_RESOLUTION_TO_COMPONENTS = {
    "day": ["total_seconds", "days", "log1p_total_seconds"],
    "hour": ["total_seconds", "days", "hours", "log1p_total_seconds"],
    "minute": [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "log1p_total_seconds",
    ],
    "second": [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "log1p_total_seconds",
    ],
    "microsecond": [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "microseconds",
        "log1p_total_seconds",
    ],
}


@dispatch
def _apply_handle_negative(col, how):
    from ._dispatch import raise_dispatch_unregistered_type

    raise_dispatch_unregistered_type(col, kind="Series")


@_apply_handle_negative.specialize("pandas", argument_type="Column")
def _apply_handle_negative_pandas(col, how):
    import pandas as pd

    if how == "keep":
        return col
    if how == "abs":
        return col.abs()
    zero = pd.Timedelta(0)
    return col.mask(col < zero, zero)


@_apply_handle_negative.specialize("polars", argument_type="Column")
def _apply_handle_negative_polars(col, how):
    import polars as pl

    if how == "keep":
        return col
    if how == "abs":
        return col.abs()
    zero = pl.duration(microseconds=0)
    return col.clip(lower_bound=zero)


@dispatch
def _total_microseconds(col):
    from ._dispatch import raise_dispatch_unregistered_type

    raise_dispatch_unregistered_type(col, kind="Series")


@_total_microseconds.specialize("pandas", argument_type="Column")
def _total_microseconds_pandas(col):
    # Use integer nanoseconds to avoid float64 rounding of sub-second remainders.
    values = col.to_numpy(dtype="timedelta64[ns]")
    as_int = values.view(np.int64)
    nat = np.iinfo(np.int64).min
    out = as_int.astype(np.float64) / 1000.0  # nanoseconds → microseconds
    out[as_int == nat] = np.nan
    return out


@_total_microseconds.specialize("polars", argument_type="Column")
def _total_microseconds_polars(col):
    return np.asarray(col.dt.total_microseconds(), dtype=np.float64)


_US_PER_DAY = 86_400_000_000
_US_PER_HOUR = 3_600_000_000
_US_PER_MINUTE = 60_000_000
_US_PER_SECOND = 1_000_000


def _signed_divmod(values, divisor):
    """Toward-zero integer divmod for float arrays that may contain NaN."""
    quot = np.trunc(values / divisor)
    rem = values - quot * divisor
    return quot, rem


def _components_from_total_microseconds(total_us, components):
    """Extract requested features from a float array of total microseconds."""
    us = np.asarray(total_us, dtype=np.float64)
    secs = us / 1e6
    out = {}

    if "total_seconds" in components:
        out["total_seconds"] = secs

    days, rem = _signed_divmod(us, _US_PER_DAY)
    if "days" in components:
        out["days"] = days

    hours, rem = _signed_divmod(rem, _US_PER_HOUR)
    if "hours" in components:
        out["hours"] = hours

    minutes, rem = _signed_divmod(rem, _US_PER_MINUTE)
    if "minutes" in components:
        out["minutes"] = minutes

    seconds, rem = _signed_divmod(rem, _US_PER_SECOND)
    if "seconds" in components:
        out["seconds"] = seconds

    if "microseconds" in components:
        out["microseconds"] = rem

    if "log1p_total_seconds" in components:
        out["log1p_total_seconds"] = np.sign(secs) * np.log1p(np.abs(secs))

    if "sin_of_day" in components or "cos_of_day" in components:
        # Non-negative microseconds within a day for a well-defined angle.
        us_of_day = np.mod(us, _US_PER_DAY)
        angle = 2.0 * np.pi * us_of_day / _US_PER_DAY
        if "sin_of_day" in components:
            out["sin_of_day"] = np.sin(angle)
        if "cos_of_day" in components:
            out["cos_of_day"] = np.cos(angle)

    return out


def _detect_resolution(total_us):
    """Return the finest resolution that carries non-trivial information."""
    us = np.asarray(total_us, dtype=np.float64)
    us = us[~np.isnan(us)]
    if us.size == 0:
        return "minute"

    abs_us = np.abs(np.rint(us)).astype(np.int64)

    if np.any(abs_us % _US_PER_SECOND != 0):
        return "microsecond"
    if np.any(abs_us % _US_PER_MINUTE != 0):
        return "second"
    if np.any(abs_us % _US_PER_HOUR != 0):
        return "minute"
    if np.any(abs_us % _US_PER_DAY != 0):
        return "hour"
    return "day"


def _fit_scaling_params(values, method):
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        # Degenerate: no observed values; treat as constant zero column.
        if method == "minmax":
            return {"min": 0.0, "max": 0.0, "scale": 0.0}
        if method == "standard":
            return {"mean": 0.0, "std": 0.0}
        return {"median": 0.0, "iqr": 0.0}

    if method == "minmax":
        vmin = float(np.min(valid))
        vmax = float(np.max(valid))
        return {"min": vmin, "max": vmax, "scale": vmax - vmin}
    if method == "standard":
        mean = float(np.mean(valid))
        std = float(np.std(valid, ddof=0))
        return {"mean": mean, "std": std}
    # robust
    q25, median, q75 = np.percentile(valid, [25, 50, 75])
    return {"median": float(median), "iqr": float(q75 - q25)}


def _apply_scaling(values, params, method):
    out = np.asarray(values, dtype=np.float64).copy()
    mask = np.isnan(out)

    if method == "minmax":
        scale = params["scale"]
        if scale == 0.0:
            out[:] = 0.0
        else:
            out = (out - params["min"]) / scale
            out = np.clip(out, 0.0, 1.0)
    elif method == "standard":
        std = params["std"]
        if std == 0.0:
            out[:] = 0.0
        else:
            out = (out - params["mean"]) / std
    else:  # robust
        iqr = params["iqr"]
        if iqr == 0.0:
            out[:] = 0.0
        else:
            out = (out - params["median"]) / iqr

    out[mask] = np.nan
    return out


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration (timedelta) column.

    The ``DurationEncoder`` converts duration / timedelta columns into numeric
    features that can be used by learners. It extracts totals and remainder
    components (days, hours, …), optional log transforms, and optional
    cyclical encodings of the time-of-day portion.

    Parameters
    ----------
    components : "auto" or list/tuple of str, default="auto"
        Which features to extract. If ``"auto"``, the feature list is derived
        from ``resolution`` (see below). Otherwise must be a list or tuple of
        component names. Valid names are ``"total_seconds"``, ``"days"``,
        ``"hours"``, ``"minutes"``, ``"seconds"``, ``"microseconds"``,
        ``"log1p_total_seconds"``, ``"sin_of_day"``, ``"cos_of_day"``.
        When an explicit list is provided, ``resolution`` is ignored.
        ``"sin_of_day"`` and ``"cos_of_day"`` are never included by
        ``resolution`` and must be requested explicitly.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest remainder granularity when ``components="auto"``. The output
        always starts with ``"total_seconds"`` and ``"days"``, then remainder
        components up to this resolution, then ``"log1p_total_seconds"``.

        - ``"day"`` → ``["total_seconds", "days", "log1p_total_seconds"]``
        - ``"hour"`` → adds ``"hours"``
        - ``"minute"`` → adds ``"minutes"``
        - ``"second"`` → adds ``"seconds"``
        - ``"microsecond"`` → adds ``"microseconds"``

        If ``"auto"``, ``fit`` inspects the data and chooses the finest level
        that carries non-trivial information (e.g. whole-day durations yield
        ``"day"``). If all values are null, the resolution defaults to
        ``"minute"``.

    handle_negative : {"keep", "clip", "abs"}, default="keep"
        How to treat negative durations before extraction:

        - ``"keep"``: leave them unchanged
        - ``"clip"``: replace them with a zero-length duration
        - ``"abs"``: take the absolute value

    scaling : {None, "minmax", "standard", "robust"}, default=None
        Optional scaling applied after feature extraction:

        - ``None``: no scaling
        - ``"minmax"``: scale to ``[0, 1]`` using training min/max; unseen
          values outside the range are clipped. Constant columns become 0.
        - ``"standard"``: center on training mean and scale by standard
          deviation. Constant columns become 0.
        - ``"robust"``: center on training median and scale by IQR
          (75th − 25th percentile). Constant columns become 0.

    Attributes
    ----------
    components_ : list of str
        The resolved list of extracted component names.

    resolution_ : str or None
        The resolved resolution when ``components="auto"``, otherwise
        ``None``.

    scaling_params_ : dict
        Per-component scaling statistics, only set when ``scaling`` is not
        ``None``.

    all_outputs_ : list of str
        Output feature names of the form ``"{column_name}_{component}"``.

    See Also
    --------
    DatetimeEncoder :
        Extract features from datetime columns.

    Notes
    -----
    All extracted features are provided as float32 columns.

    An input column that does not have a duration / timedelta dtype will be
    rejected by raising a ``RejectColumn`` exception. **Note:** the
    ``TableVectorizer`` only sends duration columns to its ``duration``
    encoder.

    Null values in the input propagate to all output columns.

    Examples
    --------
    >>> import pandas as pd
    >>> from skrub import DurationEncoder

    >>> overdue = pd.to_timedelta(
    ...     pd.Series(["1 days 02:30:00", None, "3 days 00:00:00"], name="overdue")
    ... )
    >>> encoder = DurationEncoder(resolution="hour")
    >>> out = encoder.fit_transform(overdue)
    >>> list(out.columns)
    ['overdue_total_seconds', 'overdue_days', 'overdue_hours', 'overdue_log1p_total_seconds']
    >>> out['overdue_total_seconds'].tolist()  # doctest: +ELLIPSIS
    [95400.0, nan, 259200.0]
    >>> out['overdue_days'].tolist()  # doctest: +ELLIPSIS
    [1.0, nan, 3.0]
    >>> out['overdue_hours'].tolist()  # doctest: +ELLIPSIS
    [2.0, nan, 0.0]
    >>> encoder.components_
    ['total_seconds', 'days', 'hours', 'log1p_total_seconds']
    >>> encoder.resolution_
    'hour'
    >>> encoder.get_feature_names_out()
    ['overdue_total_seconds', 'overdue_days', 'overdue_hours', 'overdue_log1p_total_seconds']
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
        column : pandas or polars Series with dtype timedelta / Duration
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
                f"Column {sbd.name(column)!r} does not have Duration / timedelta dtype."
            )

        column = _apply_handle_negative(column, self.handle_negative)
        total_us = np.asarray(_total_microseconds(column), dtype=np.float64)

        if self.components == "auto":
            if self.resolution == "auto":
                self.resolution_ = _detect_resolution(total_us)
            else:
                self.resolution_ = self.resolution
            self.components_ = list(_RESOLUTION_TO_COMPONENTS[self.resolution_])
        else:
            self.resolution_ = None
            self.components_ = list(self.components)

        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]

        extracted = _components_from_total_microseconds(total_us, self.components_)
        # Keep component order from components_
        ordered = {c: extracted[c] for c in self.components_}

        if self.scaling is not None:
            self.scaling_params_ = {}
            for component, values in ordered.items():
                params = _fit_scaling_params(values, self.scaling)
                self.scaling_params_[component] = params
                ordered[component] = _apply_scaling(values, params, self.scaling)

        return self._to_output_dataframe(column, ordered)

    def transform(self, column):
        """Transform a column.

        Parameters
        ----------
        column : pandas or polars Series with dtype timedelta / Duration
            The input to transform.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """
        check_is_fitted(self, "components_")
        column = _apply_handle_negative(column, self.handle_negative)
        total_us = np.asarray(_total_microseconds(column), dtype=np.float64)
        extracted = _components_from_total_microseconds(total_us, self.components_)
        ordered = {c: extracted[c] for c in self.components_}

        if self.scaling is not None:
            for component, values in ordered.items():
                ordered[component] = _apply_scaling(
                    values, self.scaling_params_[component], self.scaling
                )

        return self._to_output_dataframe(column, ordered)

    def _to_output_dataframe(self, column, ordered_features):
        col_name = sbd.name(column)
        not_nulls = ~sbd.is_null(column)

        feature_cols = []
        for component, values in ordered_features.items():
            values = np.asarray(values, dtype=np.float32)
            # Propagate input nulls to every output feature.
            values = values.copy()
            values[~np.asarray(sbd.to_numpy(not_nulls))] = np.nan
            feature_cols.append(
                sbd.make_column_like(column, values, f"{col_name}_{component}")
            )

        result = sbd.make_dataframe_like(column, feature_cols)
        return sbd.copy_index(column, result)

    def _check_params(self):
        if self.components != "auto":
            if not isinstance(self.components, (list, tuple)):
                raise TypeError(
                    "'components' must be 'auto' or a list/tuple of strings; "
                    f"got {type(self.components).__name__}."
                )
            if not all(isinstance(c, str) for c in self.components):
                raise TypeError(
                    "'components' must be 'auto' or a list/tuple of strings."
                )
            invalid = [c for c in self.components if c not in _VALID_COMPONENTS]
            if invalid:
                raise ValueError(
                    f"Unrecognized component name(s): {invalid}. "
                    f"Valid names are: {list(_VALID_COMPONENTS)}."
                )
        else:
            allowed_resolutions = list(_RESOLUTIONS) + ["auto"]
            if self.resolution not in allowed_resolutions:
                raise ValueError(
                    f"'resolution' options are {allowed_resolutions}, "
                    f"got {self.resolution!r}."
                )

        if self.handle_negative not in ("keep", "clip", "abs"):
            raise ValueError(
                "'handle_negative' must be one of 'keep', 'clip', 'abs'; "
                f"got {self.handle_negative!r}."
            )

        if self.scaling not in (None, "minmax", "standard", "robust"):
            raise ValueError(
                "'scaling' must be one of None, 'minmax', 'standard', 'robust'; "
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
        del input_features
        check_is_fitted(self, "all_outputs_")
        return self.all_outputs_
