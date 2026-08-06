from datetime import timedelta

import numpy as np
import pytest

from skrub import DurationEncoder
from skrub import _dataframe as sbd
from skrub._single_column_transformer import RejectColumn


def _duration_col(df_module, name, values):
    return df_module.make_column(name, values)


def test_basic_extraction(df_module):
    col = _duration_col(
        df_module,
        "delay",
        [
            timedelta(days=1, hours=2, minutes=3, seconds=4),
            None,
            timedelta(hours=5),
        ],
    )
    enc = DurationEncoder(resolution="second")
    out = enc.fit_transform(col)
    assert enc.resolution_ == "second"
    assert enc.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "log1p_total_seconds",
    ]
    assert sbd.column_names(out) == [
        "delay_total_seconds",
        "delay_days",
        "delay_hours",
        "delay_minutes",
        "delay_seconds",
        "delay_log1p_total_seconds",
    ]
    assert list(enc.get_feature_names_out()) == sbd.column_names(out)

    total = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert total[0] == pytest.approx(93784.0)
    assert np.isnan(total[1])
    assert total[2] == pytest.approx(18000.0)

    days = sbd.to_numpy(sbd.col(out, "delay_days"))
    assert days[0] == pytest.approx(1.0)
    assert np.isnan(days[1])
    assert days[2] == pytest.approx(0.0)

    hours = sbd.to_numpy(sbd.col(out, "delay_hours"))
    assert hours[0] == pytest.approx(2.0)
    assert hours[2] == pytest.approx(5.0)


@pytest.mark.parametrize(
    "resolution, expected",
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
def test_resolution_component_lists(df_module, resolution, expected):
    col = _duration_col(df_module, "d", [timedelta(days=1, hours=2, minutes=3)])
    enc = DurationEncoder(resolution=resolution)
    enc.fit(col)
    assert enc.components_ == expected
    assert enc.resolution_ == resolution


def test_auto_resolution_whole_days(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(days=1), timedelta(days=3), timedelta(days=7)]
    )
    enc = DurationEncoder(components="auto", resolution="auto")
    enc.fit(col)
    assert enc.resolution_ == "day"
    assert enc.components_ == ["total_seconds", "days", "log1p_total_seconds"]


def test_auto_resolution_hours(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(hours=1), timedelta(hours=5), timedelta(days=1)]
    )
    enc = DurationEncoder()
    enc.fit(col)
    assert enc.resolution_ == "hour"


def test_auto_resolution_minutes(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(minutes=30), timedelta(hours=1, minutes=15)]
    )
    enc = DurationEncoder()
    enc.fit(col)
    assert enc.resolution_ == "minute"


def test_auto_resolution_seconds(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(seconds=45), timedelta(minutes=1, seconds=10)]
    )
    enc = DurationEncoder()
    enc.fit(col)
    assert enc.resolution_ == "second"


def test_auto_resolution_microseconds(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(microseconds=123), timedelta(seconds=1)]
    )
    enc = DurationEncoder()
    enc.fit(col)
    assert enc.resolution_ == "microsecond"


def test_auto_resolution_all_null(df_module):
    col = _duration_col(df_module, "d", [None, None, None])
    # Force a duration dtype with all-null values.
    if df_module.name == "pandas":
        col = col.astype("timedelta64[ns]")
    else:
        import polars as pl

        col = col.cast(pl.Duration)
    enc = DurationEncoder()
    enc.fit(col)
    assert enc.resolution_ == "minute"


def test_explicit_components_ignores_resolution(df_module):
    col = _duration_col(df_module, "d", [timedelta(hours=12)])
    enc = DurationEncoder(
        components=["sin_of_day", "cos_of_day", "total_seconds"],
        resolution="day",
    )
    out = enc.fit_transform(col)
    assert enc.resolution_ is None
    assert enc.components_ == ["sin_of_day", "cos_of_day", "total_seconds"]
    assert sbd.column_names(out) == [
        "d_sin_of_day",
        "d_cos_of_day",
        "d_total_seconds",
    ]
    sin_v = sbd.to_numpy(sbd.col(out, "d_sin_of_day"))[0]
    cos_v = sbd.to_numpy(sbd.col(out, "d_cos_of_day"))[0]
    assert sin_v == pytest.approx(0.0, abs=1e-5)
    assert cos_v == pytest.approx(-1.0, abs=1e-5)


def test_cyclical_not_in_auto(df_module):
    col = _duration_col(df_module, "d", [timedelta(hours=6)])
    enc = DurationEncoder(resolution="microsecond")
    enc.fit(col)
    assert "sin_of_day" not in enc.components_
    assert "cos_of_day" not in enc.components_


def test_invalid_components_type(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    with pytest.raises(TypeError, match="components"):
        DurationEncoder(components=3).fit(col)


def test_invalid_component_name(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    with pytest.raises(ValueError, match="Unrecognized"):
        DurationEncoder(components=["total_seconds", "weeks"]).fit(col)


def test_invalid_resolution(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    with pytest.raises(ValueError, match="resolution"):
        DurationEncoder(resolution="week").fit(col)


def test_rejects_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="Duration"):
        DurationEncoder().fit_transform(col)


@pytest.mark.parametrize(
    "handle_negative, expected_total",
    [
        ("keep", -3600.0),
        ("clip", 0.0),
        ("abs", 3600.0),
    ],
)
def test_handle_negative(df_module, handle_negative, expected_total):
    col = _duration_col(df_module, "d", [timedelta(hours=-1)])
    enc = DurationEncoder(
        components=["total_seconds"], handle_negative=handle_negative
    )
    out = enc.fit_transform(col)
    assert sbd.to_numpy(sbd.col(out, "d_total_seconds"))[0] == pytest.approx(
        expected_total
    )


def test_invalid_handle_negative(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    with pytest.raises(ValueError, match="handle_negative"):
        DurationEncoder(handle_negative="drop").fit(col)


def test_scaling_minmax(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(seconds=0), timedelta(seconds=100)]
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="minmax")
    out = enc.fit_transform(col)
    vals = sbd.to_numpy(sbd.col(out, "d_total_seconds"))
    assert vals[0] == pytest.approx(0.0)
    assert vals[1] == pytest.approx(1.0)
    assert "total_seconds" in enc.scaling_params_
    assert enc.scaling_params_["total_seconds"]["min"] == pytest.approx(0.0)
    assert enc.scaling_params_["total_seconds"]["max"] == pytest.approx(100.0)

    # Out-of-range values are clipped
    col2 = _duration_col(
        df_module, "d", [timedelta(seconds=-50), timedelta(seconds=150)]
    )
    out2 = enc.transform(col2)
    vals2 = sbd.to_numpy(sbd.col(out2, "d_total_seconds"))
    assert vals2[0] == pytest.approx(0.0)
    assert vals2[1] == pytest.approx(1.0)


def test_scaling_standard(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(seconds=0), timedelta(seconds=2)]
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="standard")
    out = enc.fit_transform(col)
    vals = sbd.to_numpy(sbd.col(out, "d_total_seconds"))
    assert vals[0] == pytest.approx(-1.0)
    assert vals[1] == pytest.approx(1.0)


def test_scaling_robust(df_module):
    col = _duration_col(
        df_module,
        "d",
        [
            timedelta(seconds=0),
            timedelta(seconds=25),
            timedelta(seconds=50),
            timedelta(seconds=75),
            timedelta(seconds=100),
        ],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="robust")
    out = enc.fit_transform(col)
    assert "total_seconds" in enc.scaling_params_
    assert enc.scaling_params_["total_seconds"]["iqr"] == pytest.approx(50.0)
    vals = sbd.to_numpy(sbd.col(out, "d_total_seconds"))
    # median is 50, IQR is 50 → values are (x - 50) / 50
    assert vals[2] == pytest.approx(0.0)


def test_scaling_constant_column(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(seconds=5), timedelta(seconds=5)]
    )
    for scaling in ("minmax", "standard", "robust"):
        enc = DurationEncoder(components=["total_seconds"], scaling=scaling)
        out = enc.fit_transform(col)
        vals = sbd.to_numpy(sbd.col(out, "d_total_seconds"))
        assert vals[0] == pytest.approx(0.0)
        assert vals[1] == pytest.approx(0.0)


def test_no_scaling_params_when_disabled(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    enc = DurationEncoder(components=["total_seconds"], scaling=None)
    enc.fit(col)
    assert not hasattr(enc, "scaling_params_")


def test_invalid_scaling(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    with pytest.raises(ValueError, match="scaling"):
        DurationEncoder(scaling="l2").fit(col)


def test_nulls_propagate(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1), None])
    enc = DurationEncoder(resolution="day")
    out = enc.fit_transform(col)
    for name in sbd.column_names(out):
        assert np.isnan(sbd.to_numpy(sbd.col(out, name))[1])


def test_log1p_total_seconds(df_module):
    col = _duration_col(df_module, "d", [timedelta(seconds=0), timedelta(seconds=99)])
    enc = DurationEncoder(components=["log1p_total_seconds"])
    out = enc.fit_transform(col)
    vals = sbd.to_numpy(sbd.col(out, "d_log1p_total_seconds"))
    assert vals[0] == pytest.approx(0.0)
    assert vals[1] == pytest.approx(np.log1p(99.0))


def test_fit_transform_equals_fit_then_transform(df_module):
    col = _duration_col(
        df_module,
        "d",
        [timedelta(days=1, hours=2), None, timedelta(minutes=30)],
    )
    enc1 = DurationEncoder(resolution="minute")
    out1 = enc1.fit_transform(col)
    enc2 = DurationEncoder(resolution="minute")
    out2 = enc2.fit(col).transform(col)
    df_module.assert_frame_equal(out1, out2)
