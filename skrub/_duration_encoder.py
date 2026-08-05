"""Extract numeric features from duration columns."""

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

# Remainder components included for each resolution (after total_seconds / days).
_RESOLUTION_REMAINDERS = {
    "day": (),
    "hour": ("hours",),
    "minute": ("hours", "minutes"),
    "second": ("hours", "minutes", "seconds"),
    "microsecond": ("hours", "minutes", "seconds", "microseconds"),
}

_SECONDS_PER_DAY = 86400.0
_SECONDS_PER_HOUR = 3600.0
_SECONDS_PER_MINUTE = 60.0


def _components_for_resolution(resolution):
    remainders = _RESOLUTION_REMAINDERS[resolution]
    return ["total_seconds", "days", *remainders, "log1p_total_seconds"]


def _detect_resolution(total_seconds):
    """Return the finest resolution that carries non-trivial information."""
    vals = np.asarray(total_seconds, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return "minute"

    rem = np.abs(vals) % _SECONDS_PER_DAY
    if np.allclose(rem, 0.0, atol=1e-9, rtol=0.0):
        return "day"
    if np.allclose(rem % _SECONDS_PER_HOUR, 0.0, atol=1e-9, rtol=0.0):
        return "hour"
    if np.allclose(rem % _SECONDS_PER_MINUTE, 0.0, atol=1e-9, rtol=0.0):
        return "minute"
    if np.allclose(rem % 1.0, 0.0, atol=1e-9, rtol=0.0):
        return "second"
    return "microsecond"


@dispatch
def _handle_negative_durations(col, how):
    raise_dispatch_unregistered_type(col, kind="Series")


@_handle_negative_durations.specialize("pandas", argument_type="Column")
def _handle_negative_durations_pandas(col, how):
    import pandas as pd

    if how == "keep":
        return col
    total = col.dt.total_seconds()
    if how == "clip":
        total = total.clip(lower=0)
    else:  # abs
        total = total.abs()
    return pd.to_timedelta(total, unit="s")


@_handle_negative_durations.specialize("polars", argument_type="Column")
def _handle_negative_durations_polars(col, how):
    import polars as pl

    if how == "keep":
        return col
    total = col.dt.total_nanoseconds()
    if how == "clip":
        total = total.clip(lower_bound=0)
    else:  # abs
        total = total.abs()
    return total.cast(pl.Duration(time_unit="ns"))


@dispatch
def _duration_total_seconds(col):
    """Return total seconds as float64 (preserves sub-second resolution)."""
    raise_dispatch_unregistered_type(col, kind="Series")


@_duration_total_seconds.specialize("pandas", argument_type="Column")
def _duration_total_seconds_pandas(col):
    return col.dt.total_seconds().astype("float64")


@_duration_total_seconds.specialize("polars", argument_type="Column")
def _duration_total_seconds_polars(col):
    import polars as pl

    # total_nanoseconds keeps full resolution on older polars versions.
    return (col.dt.total_nanoseconds() * 1e-9).cast(pl.Float64)


def _extract_component_values(total_seconds, component):
    """Extract a component array from total seconds (float64 ndarray)."""
    ts = np.asarray(total_seconds, dtype=np.float64)

    if component == "total_seconds":
        return ts.astype(np.float32, copy=False)

    if component == "log1p_total_seconds":
        # Signed log1p so negative durations remain usable with handle_negative="keep".
        out = np.sign(ts) * np.log1p(np.abs(ts))
        return out.astype(np.float32, copy=False)

    if component == "sin_of_day":
        seconds_of_day = np.mod(ts, _SECONDS_PER_DAY)
        out = np.sin(2.0 * np.pi * seconds_of_day / _SECONDS_PER_DAY)
        return out.astype(np.float32, copy=False)

    if component == "cos_of_day":
        seconds_of_day = np.mod(ts, _SECONDS_PER_DAY)
        out = np.cos(2.0 * np.pi * seconds_of_day / _SECONDS_PER_DAY)
        return out.astype(np.float32, copy=False)

    # Truncating division toward zero so remainder signs follow the duration.
    days = np.trunc(ts / _SECONDS_PER_DAY)
    if component == "days":
        return days.astype(np.float32, copy=False)

    rem = ts - days * _SECONDS_PER_DAY
    hours = np.trunc(rem / _SECONDS_PER_HOUR)
    if component == "hours":
        return hours.astype(np.float32, copy=False)

    rem = rem - hours * _SECONDS_PER_HOUR
    minutes = np.trunc(rem / _SECONDS_PER_MINUTE)
    if component == "minutes":
        return minutes.astype(np.float32, copy=False)

    rem = rem - minutes * _SECONDS_PER_MINUTE
    seconds = np.trunc(rem)
    if component == "seconds":
        return seconds.astype(np.float32, copy=False)

    if component == "microseconds":
        # rint avoids float noise turning e.g. 5us into trunc(...)=4
        microseconds = np.rint((rem - seconds) * 1_000_000.0)
        return microseconds.astype(np.float32, copy=False)

    raise ValueError(f"Unknown component: {component!r}")


def _fit_scaling_params(values, scaling):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        finite = np.array([0.0], dtype=np.float64)

    if scaling == "minmax":
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        return {"min": vmin, "max": vmax, "range": vmax - vmin}

    if scaling == "standard":
        mean = float(np.mean(finite))
        std = float(np.std(finite))
        return {"mean": mean, "std": std}

    if scaling == "robust":
        q25, median, q75 = np.percentile(finite, [25.0, 50.0, 75.0])
        return {
            "median": float(median),
            "iqr": float(q75 - q25),
            "q25": float(q25),
            "q75": float(q75),
        }

    raise ValueError(f"Unknown scaling: {scaling!r}")


def _apply_scaling(values, params, scaling):
    out = values.astype(np.float64, copy=True)

    if scaling == "minmax":
        if params["range"] == 0.0:
            out[:] = 0.0
        else:
            out = (out - params["min"]) / params["range"]
            out = np.clip(out, 0.0, 1.0)
    elif scaling == "standard":
        if params["std"] == 0.0:
            out[:] = 0.0
        else:
            out = (out - params["mean"]) / params["std"]
    elif scaling == "robust":
        if params["iqr"] == 0.0:
            out[:] = 0.0
        else:
            out = (out - params["median"]) / params["iqr"]
    else:
        raise ValueError(f"Unknown scaling: {scaling!r}")

    # Preserve nulls
    out[~np.isfinite(values)] = np.nan
    return out.astype(np.float32, copy=False)


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration column.

    The ``DurationEncoder`` converts timedelta / duration columns into numeric
    features that can be used by learners. By default it extracts total seconds,
    calendar-style day and remainder components up to an inferred resolution, and
    a log1p transform of the total seconds.

    Parameters
    ----------
    components : {"auto"} or list/tuple of str, default="auto"
        Components to extract. If ``"auto"``, components are chosen from
        ``resolution``. Valid names are ``"total_seconds"``, ``"days"``,
        ``"hours"``, ``"minutes"``, ``"seconds"``, ``"microseconds"``,
        ``"log1p_total_seconds"``, ``"sin_of_day"``, and ``"cos_of_day"``.
        Cyclical components ``"sin_of_day"`` and ``"cos_of_day"`` are only
        available via an explicit list; they are never included by a resolution
        level. When ``components`` is an explicit list, ``resolution`` is
        ignored.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest remainder granularity when ``components="auto"``. With
        ``"auto"``, ``fit`` inspects the data and picks the finest level that
        carries non-trivial information. If all values are null, the resolution
        defaults to ``"minute"``.

        Concrete component lists for each resolution (always ending with
        ``log1p_total_seconds``):

        - ``"day"``: ``total_seconds``, ``days``, ``log1p_total_seconds``
        - ``"hour"``: adds ``hours``
        - ``"minute"``: adds ``minutes``
        - ``"second"``: adds ``seconds``
        - ``"microsecond"``: adds ``microseconds``

    handle_negative : {"keep", "clip", "abs"}, default="keep"
        How to treat negative durations before extraction:

        - ``"keep"``: leave them unchanged
        - ``"clip"``: replace them with a zero-length duration
        - ``"abs"``: take the absolute value

    scaling : {None, "minmax", "standard", "robust"}, default=None
        Optional scaling applied after extraction:

        - ``None``: no scaling
        - ``"minmax"``: scale to ``[0, 1]`` using training min/max (clip unseen
          values outside the range)
        - ``"standard"``: center on training mean and scale by standard deviation
        - ``"robust"``: center on training median and scale by IQR
          (75th - 25th percentile)

        When the training range / std / IQR is zero (constant column), the
        scaled output is all zeros.

    Attributes
    ----------
    components_ : list of str
        The resolved list of components that are extracted.

    resolution_ : str or None
        The resolved resolution when ``components="auto"``. When ``components``
        is an explicit list, this is ``None``.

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

    An input column that does not have a duration dtype is rejected by raising a
    :class:`~skrub.core.RejectColumn` exception.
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

        column = _handle_negative_durations(column, self.handle_negative)
        total_seconds = sbd.to_numpy(_duration_total_seconds(column))

        if self.components == "auto":
            if self.resolution == "auto":
                self.resolution_ = _detect_resolution(total_seconds)
            else:
                self.resolution_ = self.resolution
            self.components_ = _components_for_resolution(self.resolution_)
        else:
            self.resolution_ = None
            self.components_ = list(self.components)

        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]

        extracted = {
            c: _extract_component_values(total_seconds, c) for c in self.components_
        }

        if self.scaling is not None:
            self.scaling_params_ = {}
            for component, values in extracted.items():
                params = _fit_scaling_params(values, self.scaling)
                self.scaling_params_[component] = params
                extracted[component] = _apply_scaling(values, params, self.scaling)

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
        column = _handle_negative_durations(column, self.handle_negative)
        total_seconds = sbd.to_numpy(_duration_total_seconds(column))

        extracted = {
            c: _extract_component_values(total_seconds, c) for c in self.components_
        }
        if self.scaling is not None:
            for component, values in extracted.items():
                extracted[component] = _apply_scaling(
                    values, self.scaling_params_[component], self.scaling
                )

        return self._to_dataframe(column, extracted)

    def _to_dataframe(self, column, extracted):
        not_nulls = ~sbd.is_null(column)
        # Float32 all-null template; where_row broadcasts it row-wise.
        null_template = sbd.make_column_like(
            column, np.full(len(column), np.nan, dtype=np.float32), sbd.name(column)
        )
        null_mask = sbd.copy_index(column, null_template)

        cols = []
        col_name = sbd.name(column)
        for component in self.components_:
            values = extracted[component]
            series = sbd.make_column_like(column, values, f"{col_name}_{component}")
            series = sbd.copy_index(column, series)
            cols.append(series)

        X_out = sbd.copy_index(column, sbd.make_dataframe_like(column, cols))
        X_out = sbd.where_row(X_out, not_nulls, null_mask)
        return X_out

    def _check_params(self):
        if self.components == "auto":
            pass
        elif not isinstance(self.components, (list, tuple)):
            raise TypeError(
                "'components' must be the string 'auto' or a list/tuple of "
                f"strings; got {type(self.components).__name__}."
            )
        else:
            if not all(isinstance(c, str) for c in self.components):
                raise TypeError(
                    "'components' must be a list/tuple of strings; "
                    f"got {self.components!r}."
                )
            unknown = [c for c in self.components if c not in _VALID_COMPONENTS]
            if unknown:
                raise ValueError(
                    f"Unrecognized component name(s): {unknown}. "
                    f"Valid names are: {list(_VALID_COMPONENTS)}."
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
            Transformed feature names.
        """
        check_is_fitted(self, "all_outputs_")
        return self.all_outputs_
