"""Extract numeric features from duration (timedelta) columns."""

from collections.abc import Sequence

import numpy as np
from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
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

# Remainder components corresponding to each resolution level (inclusive).
_REMAINDER_BY_RESOLUTION = {
    "day": ("days",),
    "hour": ("days", "hours"),
    "minute": ("days", "hours", "minutes"),
    "second": ("days", "hours", "minutes", "seconds"),
    "microsecond": ("days", "hours", "minutes", "seconds", "microseconds"),
}

_SECONDS_PER_DAY = 86400.0
_SECONDS_PER_HOUR = 3600.0
_SECONDS_PER_MINUTE = 60.0
_RESOLUTION_UNITS = {
    "day": _SECONDS_PER_DAY,
    "hour": _SECONDS_PER_HOUR,
    "minute": _SECONDS_PER_MINUTE,
    "second": 1.0,
    "microsecond": 1e-6,
}

_HANDLE_NEGATIVE = ("keep", "clip", "abs")
_SCALING = (None, "minmax", "standard", "robust")


def _components_for_resolution(resolution):
    remainders = _REMAINDER_BY_RESOLUTION[resolution]
    return ["total_seconds", *remainders, "log1p_total_seconds"]


def _is_multiple_of(values, unit, rtol=1e-9, atol=1e-12):
    """Return True if every value is an integer multiple of ``unit``."""
    if values.size == 0:
        return True
    # np.mod gives a non-negative remainder in [0, unit).
    rem = np.mod(values, unit)
    dist = np.minimum(rem, np.abs(rem - unit))
    return bool(np.all(dist <= max(atol, rtol * abs(unit))))


def _detect_resolution(total_seconds):
    """Choose the finest resolution that carries non-trivial information."""
    finite = total_seconds[np.isfinite(total_seconds)]
    if finite.size == 0:
        return "minute"
    # Coarse to fine: the first unit that divides all values is the resolution.
    # Example: all whole days → "day"; whole hours but not days → "hour"; etc.
    for level in ("day", "hour", "minute", "second"):
        if _is_multiple_of(finite, _RESOLUTION_UNITS[level]):
            return level
    return "microsecond"


def _apply_handle_negative(total_seconds, handle_negative):
    if handle_negative == "keep":
        return total_seconds
    out = total_seconds.copy()
    mask = np.isfinite(out)
    if handle_negative == "clip":
        out[mask] = np.maximum(out[mask], 0.0)
    elif handle_negative == "abs":
        out[mask] = np.abs(out[mask])
    return out


def _extract_components(total_seconds, components):
    """Extract requested duration components from total seconds.

    Remainder components follow Python ``timedelta`` conventions: ``days`` may
    be negative while the within-day remainders (hours, minutes, seconds,
    microseconds) are always non-negative.
    """
    # Floor-divide toward -inf so the within-day remainder stays in [0, 86400).
    days = np.floor(total_seconds / _SECONDS_PER_DAY)
    day_rem = total_seconds - days * _SECONDS_PER_DAY
    hours = np.floor(day_rem / _SECONDS_PER_HOUR)
    hour_rem = day_rem - hours * _SECONDS_PER_HOUR
    minutes = np.floor(hour_rem / _SECONDS_PER_MINUTE)
    minute_rem = hour_rem - minutes * _SECONDS_PER_MINUTE
    seconds = np.floor(minute_rem)
    microseconds = (minute_rem - seconds) * 1e6

    # Preserve nulls: operations on NaN stay NaN.
    extracted = {}
    for name in components:
        if name == "total_seconds":
            extracted[name] = total_seconds.astype(np.float64, copy=False)
        elif name == "days":
            extracted[name] = days
        elif name == "hours":
            extracted[name] = hours
        elif name == "minutes":
            extracted[name] = minutes
        elif name == "seconds":
            extracted[name] = seconds
        elif name == "microseconds":
            extracted[name] = microseconds
        elif name == "log1p_total_seconds":
            extracted[name] = np.log1p(total_seconds)
        elif name == "sin_of_day":
            extracted[name] = np.sin(2.0 * np.pi * day_rem / _SECONDS_PER_DAY)
        elif name == "cos_of_day":
            extracted[name] = np.cos(2.0 * np.pi * day_rem / _SECONDS_PER_DAY)
        else:
            # Validated earlier; keep an assertion for safety.
            raise AssertionError(f"Unexpected component: {name!r}")
    return extracted


class DurationEncoder(SingleColumnTransformer):
    """Extract numeric features from a duration (timedelta) column.

    ``DurationEncoder`` turns duration columns (pandas ``timedelta64`` or polars
    ``Duration``) into numeric features that can be used by learners. By default
    it extracts total seconds, calendar-style remainder components up to an
    automatically detected resolution, and a log-transformed total.

    Parameters
    ----------
    components : "auto" or list/tuple of str, default="auto"
        Which features to extract. If ``"auto"``, the feature list is derived
        from ``resolution`` (see below). If a list or tuple is given, only those
        named components are extracted and ``resolution`` is ignored.

        Valid component names are ``"total_seconds"``, ``"days"``, ``"hours"``
        (remainder after days), ``"minutes"`` (remainder after hours),
        ``"seconds"`` (remainder seconds), ``"microseconds"``,
        ``"log1p_total_seconds"``, ``"sin_of_day"``, and ``"cos_of_day"``.

        The cyclical features ``"sin_of_day"`` and ``"cos_of_day"`` are never
        included by ``resolution``; they are only available via an explicit
        ``components`` list.

    resolution : {"auto", "day", "hour", "minute", "second", "microsecond"}, \
            default="auto"
        Finest granularity of remainder components when ``components="auto"``.
        Ignored when ``components`` is an explicit list.

        Concrete feature lists:

        - ``"day"``: ``total_seconds``, ``days``, ``log1p_total_seconds``
        - ``"hour"``: adds ``hours``
        - ``"minute"``: adds ``minutes``
        - ``"second"``: adds ``seconds``
        - ``"microsecond"``: adds ``microseconds``

        When ``resolution="auto"``, ``fit`` inspects the data and picks the
        finest level that carries non-trivial information (for example whole-day
        durations yield ``"day"``). If all values are null, the resolution
        defaults to ``"minute"``.

    handle_negative : {"keep", "clip", "abs"}, default="keep"
        How to treat negative durations before extracting features:

        - ``"keep"``: leave them unchanged
        - ``"clip"``: replace them with a zero-length duration
        - ``"abs"``: take the absolute value

    scaling : {None, "minmax", "standard", "robust"}, default=None
        Optional feature scaling applied after extraction:

        - ``None``: no scaling
        - ``"minmax"``: scale to ``[0, 1]`` using training min/max, clipping
          unseen values outside the range
        - ``"standard"``: center on training mean and scale by standard
          deviation
        - ``"robust"``: center on training median and scale by IQR
          (75th - 25th percentile)

        When the training range, standard deviation, or IQR is zero (constant
        column), the corresponding output is all zeros. Fitted statistics are
        stored in ``scaling_params_``.

    Attributes
    ----------
    components_ : list of str
        The resolved list of extracted component names.

    resolution_ : str or None
        The resolved resolution. ``None`` when ``components`` was given
        explicitly (resolution is ignored in that case).

    scaling_params_ : dict
        Per-component scaling statistics. Only set when ``scaling`` is not
        ``None``.

    all_outputs_ : list of str
        Output feature names of the form ``"{column_name}_{component}"``.

    See Also
    --------
    DatetimeEncoder :
        Extract features from datetime columns.

    Notes
    -----
    Null values in the input propagate to all output columns.

    An input column that does not have a duration dtype is rejected by raising
    a :class:`~skrub.core.RejectColumn` exception.

    Examples
    --------
    >>> from datetime import timedelta
    >>> import pandas as pd
    >>> from skrub import DurationEncoder
    >>> delays = pd.Series(
    ...     [timedelta(days=1, hours=2), None, timedelta(hours=3)],
    ...     name="delay",
    ... )
    >>> encoder = DurationEncoder(resolution="hour")
    >>> encoder.fit_transform(delays)  # doctest: +ELLIPSIS
       delay_total_seconds  delay_days  delay_hours  delay_log1p_total_seconds
    0              93600.0         1.0          2.0                  11.44...
    1                  NaN         NaN          NaN                        NaN
    2              10800.0         0.0          3.0                   9.28...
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
                f"Column {sbd.name(column)!r} does not have Duration dtype."
            )

        total_seconds = np.asarray(sbd.total_seconds(column), dtype=np.float64)
        total_seconds = _apply_handle_negative(total_seconds, self.handle_negative)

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

        extracted = _extract_components(total_seconds, self.components_)
        if self.scaling is not None:
            self.scaling_params_ = self._fit_scaling(extracted)
            extracted = self._apply_scaling(extracted)

        return self._to_dataframe(column, extracted)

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
        total_seconds = np.asarray(sbd.total_seconds(column), dtype=np.float64)
        total_seconds = _apply_handle_negative(total_seconds, self.handle_negative)
        extracted = _extract_components(total_seconds, self.components_)
        if self.scaling is not None:
            extracted = self._apply_scaling(extracted)
        # Keep output names aligned with the column passed to transform.
        col_name = sbd.name(column)
        self.all_outputs_ = [f"{col_name}_{c}" for c in self.components_]
        return self._to_dataframe(column, extracted)

    def _to_dataframe(self, column, extracted):
        cols = []
        for component, values in extracted.items():
            name = f"{sbd.name(column)}_{component}"
            series = sbd.make_column_like(
                column, np.asarray(values, dtype=np.float32), name
            )
            cols.append(sbd.copy_index(column, series))
        result = sbd.make_dataframe_like(column, cols)
        return sbd.copy_index(column, result)

    def _fit_scaling(self, extracted):
        params = {}
        for name, values in extracted.items():
            finite = values[np.isfinite(values)]
            if self.scaling == "minmax":
                if finite.size == 0:
                    vmin, vmax = 0.0, 0.0
                else:
                    vmin = float(np.min(finite))
                    vmax = float(np.max(finite))
                params[name] = {"min": vmin, "max": vmax}
            elif self.scaling == "standard":
                if finite.size == 0:
                    mean, std = 0.0, 0.0
                else:
                    mean = float(np.mean(finite))
                    std = float(np.std(finite, ddof=0))
                params[name] = {"mean": mean, "std": std}
            elif self.scaling == "robust":
                if finite.size == 0:
                    median, iqr = 0.0, 0.0
                else:
                    q25, median, q75 = np.percentile(finite, [25, 50, 75])
                    iqr = float(q75 - q25)
                    median = float(median)
                params[name] = {"median": median, "iqr": iqr}
        return params

    def _apply_scaling(self, extracted):
        scaled = {}
        for name, values in extracted.items():
            out = values.astype(np.float64, copy=True)
            mask = np.isfinite(out)
            params = self.scaling_params_[name]
            if self.scaling == "minmax":
                vmin, vmax = params["min"], params["max"]
                if vmax == vmin:
                    out[mask] = 0.0
                else:
                    out[mask] = (out[mask] - vmin) / (vmax - vmin)
                    out[mask] = np.clip(out[mask], 0.0, 1.0)
            elif self.scaling == "standard":
                mean, std = params["mean"], params["std"]
                if std == 0.0:
                    out[mask] = 0.0
                else:
                    out[mask] = (out[mask] - mean) / std
            elif self.scaling == "robust":
                median, iqr = params["median"], params["iqr"]
                if iqr == 0.0:
                    out[mask] = 0.0
                else:
                    out[mask] = (out[mask] - median) / iqr
            scaled[name] = out
        return scaled

    def _check_params(self):
        if self.components == "auto":
            pass
        elif isinstance(self.components, (list, tuple)):
            if not all(isinstance(c, str) for c in self.components):
                raise TypeError(
                    "'components' must be 'auto' or a list/tuple of strings; "
                    f"got {self.components!r}."
                )
            unknown = [c for c in self.components if c not in _VALID_COMPONENTS]
            if unknown:
                raise ValueError(
                    f"Unrecognized component name(s): {unknown!r}. "
                    f"Valid names are: {list(_VALID_COMPONENTS)}."
                )
        else:
            # Strings other than "auto", ints, etc.
            if isinstance(self.components, (str, bytes)) or not isinstance(
                self.components, Sequence
            ):
                raise TypeError(
                    "'components' must be 'auto' or a list/tuple of strings; "
                    f"got {type(self.components).__name__}."
                )
            raise TypeError(
                "'components' must be 'auto' or a list/tuple of strings; "
                f"got {type(self.components).__name__}."
            )

        allowed_resolution = list(_RESOLUTION_LEVELS) + ["auto"]
        if self.resolution not in allowed_resolution:
            raise ValueError(
                f"'resolution' options are {allowed_resolution}, "
                f"got {self.resolution!r}."
            )

        if self.handle_negative not in _HANDLE_NEGATIVE:
            raise ValueError(
                f"'handle_negative' options are {list(_HANDLE_NEGATIVE)}, "
                f"got {self.handle_negative!r}."
            )

        if self.scaling not in _SCALING:
            raise ValueError(
                f"'scaling' options are {list(_SCALING)}, got {self.scaling!r}."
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
