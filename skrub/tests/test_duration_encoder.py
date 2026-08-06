from datetime import timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrub import DurationEncoder
from skrub import _dataframe as sbd
from skrub.core import RejectColumn


def _duration_col(df_module, values, name="delay"):
    return df_module.make_column(name, values)


def test_resolution_day(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=2), timedelta(days=1, hours=3), None],
    )
    enc = DurationEncoder(resolution="day")
    out = enc.fit_transform(col)
    assert enc.components_ == ["total_seconds", "days", "log1p_total_seconds"]
    assert enc.resolution_ == "day"
    assert list(enc.get_feature_names_out()) == [
        "delay_total_seconds",
        "delay_days",
        "delay_log1p_total_seconds",
    ]
    assert sbd.column_names(out) == enc.get_feature_names_out()
    expected_total = np.array([2 * 86400, 86400 + 3 * 3600, np.nan], dtype=np.float32)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_total_seconds")), expected_total)
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_days")),
        np.array([2.0, 1.0, np.nan], dtype=np.float32),
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_log1p_total_seconds")),
        np.log1p(expected_total),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "resolution, components",
    [
        ("day", ["total_seconds", "days", "log1p_total_seconds"]),
        ("hour", ["total_seconds", "days", "hours", "log1p_total_seconds"]),
        (
            "minute",
            ["total_seconds", "days", "hours", "minutes", "log1p_total_seconds"],
        ),
        (
            "second",
            [
                "total_seconds",
                "days",
                "hours",
                "minutes",
                "seconds",
                "log1p_total_seconds",
            ],
        ),
        (
            "microsecond",
            [
                "total_seconds",
                "days",
                "hours",
                "minutes",
                "seconds",
                "microseconds",
                "log1p_total_seconds",
            ],
        ),
    ],
)
def test_resolution_component_lists(resolution, components):
    enc = DurationEncoder(resolution=resolution)
    col = __import__("pandas").Series([timedelta(days=1)], name="d")
    enc.fit(col)
    assert enc.components_ == components
    assert enc.resolution_ == resolution


def test_remainder_components(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5)],
    )
    out = DurationEncoder(resolution="microsecond").fit_transform(col)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_days")), [1.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_hours")), [2.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_minutes")), [3.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_seconds")), [4.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_microseconds")), [5.0])


@pytest.mark.parametrize(
    "values, expected_resolution",
    [
        ([timedelta(days=1), timedelta(days=2)], "day"),
        ([timedelta(hours=1), timedelta(hours=5)], "hour"),
        ([timedelta(minutes=30), timedelta(hours=1)], "minute"),
        ([timedelta(seconds=12), timedelta(minutes=1)], "second"),
        ([timedelta(microseconds=50), timedelta(seconds=1)], "microsecond"),
    ],
)
def test_auto_resolution(df_module, values, expected_resolution):
    col = _duration_col(df_module, values)
    enc = DurationEncoder(components="auto", resolution="auto")
    enc.fit(col)
    assert enc.resolution_ == expected_resolution
    assert enc.components_ == [
        "total_seconds",
        "days",
        *{
            "day": (),
            "hour": ("hours",),
            "minute": ("hours", "minutes"),
            "second": ("hours", "minutes", "seconds"),
            "microsecond": ("hours", "minutes", "seconds", "microseconds"),
        }[expected_resolution],
        "log1p_total_seconds",
    ]


def test_auto_resolution_all_null(df_module):
    if df_module.name == "pandas":
        col = df_module.module.Series(
            [df_module.module.NaT, df_module.module.NaT],
            dtype="timedelta64[ns]",
            name="delay",
        )
    else:
        import polars as pl

        col = pl.Series("delay", [None, None], dtype=pl.Duration)
    enc = DurationEncoder(components="auto", resolution="auto")
    enc.fit(col)
    assert enc.resolution_ == "minute"


def test_explicit_components_ignore_resolution(df_module):
    col = _duration_col(df_module, [timedelta(hours=5)])
    enc = DurationEncoder(
        components=["days", "sin_of_day", "cos_of_day"],
        resolution="microsecond",
    )
    out = enc.fit_transform(col)
    assert enc.resolution_ is None
    assert enc.components_ == ["days", "sin_of_day", "cos_of_day"]
    assert sbd.column_names(out) == [
        "delay_days",
        "delay_sin_of_day",
        "delay_cos_of_day",
    ]
    # 5 hours -> fraction of day = 5/24
    frac = 5 / 24
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_sin_of_day")),
        [np.sin(2 * np.pi * frac)],
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_cos_of_day")),
        [np.cos(2 * np.pi * frac)],
    )


def test_invalid_components_type():
    with pytest.raises(TypeError, match="must be the string 'auto' or a list/tuple"):
        DurationEncoder(components=3).fit(
            __import__("pandas").Series([timedelta(days=1)])
        )


def test_invalid_component_name():
    with pytest.raises(ValueError, match="Unrecognized component"):
        DurationEncoder(components=["total_seconds", "weeks"]).fit(
            __import__("pandas").Series([timedelta(days=1)])
        )


@pytest.mark.parametrize(
    "handle_negative, expected_total",
    [
        ("keep", -3600.0),
        ("clip", 0.0),
        ("abs", 3600.0),
    ],
)
def test_handle_negative(df_module, handle_negative, expected_total):
    col = _duration_col(df_module, [timedelta(hours=-1)])
    out = DurationEncoder(
        components=["total_seconds"], handle_negative=handle_negative
    ).fit_transform(col)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_total_seconds")), [expected_total])


def test_scaling_minmax(df_module):
    col = _duration_col(
        df_module, [timedelta(seconds=0), timedelta(seconds=100), timedelta(seconds=50)]
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="minmax")
    out = enc.fit_transform(col)
    assert hasattr(enc, "scaling_params_")
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
        [0.0, 1.0, 0.5],
    )
    # Unseen values are clipped.
    new = _duration_col(df_module, [timedelta(seconds=-50), timedelta(seconds=150)])
    transformed = enc.transform(new)
    assert_allclose(
        sbd.to_numpy(sbd.col(transformed, "delay_total_seconds")),
        [0.0, 1.0],
    )


def test_scaling_standard_and_robust_constant(df_module):
    col = _duration_col(df_module, [timedelta(seconds=5), timedelta(seconds=5)])
    for kind in ("standard", "robust", "minmax"):
        enc = DurationEncoder(components=["total_seconds"], scaling=kind)
        out = enc.fit_transform(col)
        assert_allclose(
            sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
            [0.0, 0.0],
        )


def test_scaling_standard(df_module):
    values = [timedelta(seconds=v) for v in (0.0, 2.0, 4.0)]
    col = _duration_col(df_module, values)
    enc = DurationEncoder(components=["total_seconds"], scaling="standard")
    out = enc.fit_transform(col)
    arr = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert_allclose(np.mean(arr), 0.0, atol=1e-6)
    assert_allclose(np.std(arr), 1.0, atol=1e-6)


def test_scaling_robust(df_module):
    values = [timedelta(seconds=v) for v in (0.0, 10.0, 20.0, 30.0, 40.0)]
    col = _duration_col(df_module, values)
    enc = DurationEncoder(components=["total_seconds"], scaling="robust")
    out = enc.fit_transform(col)
    assert "total_seconds" in enc.scaling_params_
    assert enc.scaling_params_["total_seconds"]["median"] == pytest.approx(20.0)
    assert enc.scaling_params_["total_seconds"]["iqr"] == pytest.approx(20.0)
    assert out is not None


def test_nulls_propagate(df_module):
    col = _duration_col(df_module, [timedelta(days=1), None, timedelta(hours=1)])
    out = DurationEncoder(resolution="hour").fit_transform(col)
    for name in sbd.column_names(out):
        assert np.isnan(sbd.to_numpy(sbd.col(out, name))[1])


def test_reject_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="does not have Duration dtype"):
        DurationEncoder().fit_transform(col)


def test_no_scaling_params_when_scaling_none(df_module):
    col = _duration_col(df_module, [timedelta(days=1)])
    enc = DurationEncoder(components=["total_seconds"], scaling=None)
    enc.fit(col)
    assert not hasattr(enc, "scaling_params_")


def test_fit_transform_equals_fit_then_transform(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=1, hours=2, minutes=3), None, timedelta(seconds=45)],
    )
    enc1 = DurationEncoder(resolution="second")
    enc2 = DurationEncoder(resolution="second")
    out1 = enc1.fit_transform(col)
    out2 = enc2.fit(col).transform(col)
    for name in sbd.column_names(out1):
        assert_allclose(
            sbd.to_numpy(sbd.col(out1, name)),
            sbd.to_numpy(sbd.col(out2, name)),
            equal_nan=True,
        )


def test_importable_from_skrub():
    import skrub

    assert skrub.DurationEncoder is DurationEncoder
