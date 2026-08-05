from datetime import timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skrub import DurationEncoder, TableVectorizer
from skrub import _dataframe as sbd
from skrub import selectors as s
from skrub._duration_encoder import _components_for_resolution, _detect_resolution
from skrub._single_column_transformer import RejectColumn
from skrub._to_float import ToFloat
from skrub._to_str import ToStr


def _duration_col(df_module, values, name="delay"):
    return df_module.make_column(name, values)


def test_import_from_skrub():
    import skrub

    assert skrub.DurationEncoder is DurationEncoder


def test_basic_extraction(df_module):
    col = _duration_col(
        df_module,
        [
            timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5),
            None,
            timedelta(hours=3),
        ],
    )
    enc = DurationEncoder(resolution="microsecond")
    out = enc.fit_transform(col)
    assert enc.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "microseconds",
        "log1p_total_seconds",
    ]
    assert enc.resolution_ == "microsecond"
    assert list(enc.get_feature_names_out()) == [
        f"delay_{c}" for c in enc.components_
    ]
    assert sbd.column_names(out) == list(enc.get_feature_names_out())

    total = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert_allclose(total[0], 93784.000005, rtol=1e-6)
    assert np.isnan(total[1])
    assert_allclose(total[2], 10800.0)

    days = sbd.to_numpy(sbd.col(out, "delay_days"))
    assert_allclose(days[0], 1.0)
    assert np.isnan(days[1])
    assert_allclose(days[2], 0.0)

    hours = sbd.to_numpy(sbd.col(out, "delay_hours"))
    assert_allclose(hours[0], 2.0)
    assert_allclose(hours[2], 3.0)

    minutes = sbd.to_numpy(sbd.col(out, "delay_minutes"))
    assert_allclose(minutes[0], 3.0)
    seconds = sbd.to_numpy(sbd.col(out, "delay_seconds"))
    assert_allclose(seconds[0], 4.0)
    microseconds = sbd.to_numpy(sbd.col(out, "delay_microseconds"))
    assert_allclose(microseconds[0], 5.0)

    # Nulls propagate to all output columns
    for name in enc.get_feature_names_out():
        assert np.isnan(sbd.to_numpy(sbd.col(out, name))[1])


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
def test_resolution_component_lists(resolution, expected):
    assert _components_for_resolution(resolution) == expected


def test_auto_resolution_whole_days(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=1), timedelta(days=2), timedelta(days=5)],
    )
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "day"
    assert enc.components_ == ["total_seconds", "days", "log1p_total_seconds"]


def test_auto_resolution_hours(df_module):
    col = _duration_col(
        df_module,
        [timedelta(hours=1), timedelta(hours=3), timedelta(days=1)],
    )
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "hour"


def test_auto_resolution_minutes(df_module):
    col = _duration_col(
        df_module,
        [timedelta(minutes=30), timedelta(hours=1, minutes=15)],
    )
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "minute"


def test_auto_resolution_seconds(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=1), timedelta(minutes=1, seconds=2)],
    )
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "second"


def test_auto_resolution_microseconds(df_module):
    col = _duration_col(
        df_module,
        [timedelta(microseconds=1), timedelta(seconds=1, microseconds=2)],
    )
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "microsecond"


def test_auto_resolution_all_null(df_module):
    col = _duration_col(df_module, [None, None])
    # Ensure duration dtype
    if df_module.name == "pandas":
        col = col.astype("timedelta64[ns]")
    else:
        import polars as pl

        col = col.cast(pl.Duration("us"))
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "minute"
    assert _detect_resolution(np.array([np.nan, np.nan])) == "minute"


def test_explicit_components_ignores_resolution(df_module):
    col = _duration_col(df_module, [timedelta(hours=5)])
    enc = DurationEncoder(
        components=["total_seconds", "sin_of_day", "cos_of_day"],
        resolution="day",
    )
    out = enc.fit_transform(col)
    assert enc.components_ == ["total_seconds", "sin_of_day", "cos_of_day"]
    assert sbd.column_names(out) == [
        "delay_total_seconds",
        "delay_sin_of_day",
        "delay_cos_of_day",
    ]
    sod = 5 * 3600
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_sin_of_day"))[0],
        np.sin(2 * np.pi * sod / 86400),
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_cos_of_day"))[0],
        np.cos(2 * np.pi * sod / 86400),
    )


def test_invalid_components_type():
    with pytest.raises(TypeError, match="list/tuple"):
        DurationEncoder(components=3).fit(
            __import__("pandas").Series([timedelta(days=1)])
        )


def test_invalid_component_name(df_module):
    col = _duration_col(df_module, [timedelta(days=1)])
    with pytest.raises(ValueError, match="Unrecognized component"):
        DurationEncoder(components=["total_seconds", "weeks"]).fit(col)


def test_reject_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="Duration"):
        DurationEncoder().fit_transform(col)


@pytest.mark.parametrize(
    "handle_negative, expected_total",
    [
        ("keep", -7200.0),
        ("clip", 0.0),
        ("abs", 7200.0),
    ],
)
def test_handle_negative(df_module, handle_negative, expected_total):
    col = _duration_col(df_module, [timedelta(hours=-2)])
    out = DurationEncoder(
        components=["total_seconds"], handle_negative=handle_negative
    ).fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds"))[0], expected_total
    )


def test_negative_remainder_components(df_module):
    # -26 hours == -2 days + 22 hours in timedelta normalization
    col = _duration_col(df_module, [timedelta(hours=-26)])
    out = DurationEncoder(
        components=["days", "hours"], handle_negative="keep"
    ).fit_transform(col)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_days"))[0], -2.0)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_hours"))[0], 22.0)


def test_scaling_minmax(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=10), timedelta(seconds=20), timedelta(seconds=30)],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="minmax")
    out = enc.fit_transform(col)
    assert hasattr(enc, "scaling_params_")
    assert "total_seconds" in enc.scaling_params_
    vals = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert_allclose(vals, [0.0, 0.5, 1.0])

    # Unseen values are clipped
    col2 = _duration_col(df_module, [timedelta(seconds=0), timedelta(seconds=40)])
    out2 = enc.transform(col2)
    vals2 = sbd.to_numpy(sbd.col(out2, "delay_total_seconds"))
    assert_allclose(vals2, [0.0, 1.0])


def test_scaling_standard(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=0), timedelta(seconds=2)],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="standard")
    out = enc.fit_transform(col)
    vals = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert_allclose(vals.mean(), 0.0, atol=1e-6)
    assert_allclose(vals.std(), 1.0, atol=1e-6)


def test_scaling_robust(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=s) for s in [0, 10, 20, 30, 40]],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="robust")
    out = enc.fit_transform(col)
    vals = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    # median is 20, IQR is 30-10=20 -> [-1, -0.5, 0, 0.5, 1]
    assert_allclose(vals, [-1.0, -0.5, 0.0, 0.5, 1.0])


def test_scaling_constant_column(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=5), timedelta(seconds=5)],
    )
    for method in ("minmax", "standard", "robust"):
        enc = DurationEncoder(components=["total_seconds"], scaling=method)
        out = enc.fit_transform(col)
        vals = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
        assert_array_equal(vals, np.zeros(2, dtype=np.float32))


def test_no_scaling_params_when_none(df_module):
    col = _duration_col(df_module, [timedelta(seconds=1)])
    enc = DurationEncoder(components=["total_seconds"], scaling=None).fit(col)
    assert not hasattr(enc, "scaling_params_")


def test_log1p_total_seconds(df_module):
    col = _duration_col(df_module, [timedelta(seconds=0), timedelta(seconds=np.e - 1)])
    out = DurationEncoder(components=["log1p_total_seconds"]).fit_transform(col)
    vals = sbd.to_numpy(sbd.col(out, "delay_log1p_total_seconds"))
    assert_allclose(vals[0], 0.0)
    assert_allclose(vals[1], 1.0, rtol=1e-5)


def test_to_float_rejects_duration(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)], name="s")
    with pytest.raises(RejectColumn):
        ToFloat().fit_transform(col)


def test_to_str_rejects_duration(df_module):
    col = _duration_col(df_module, [timedelta(days=1)], name="s")
    with pytest.raises(RejectColumn):
        ToStr().fit_transform(col)


def test_duration_selector(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [timedelta(hours=1), timedelta(days=2)],
            "value": [1.5, 2.5],
        }
    )
    assert s.duration().expand(df) == ["delay"]
    selected = s.select(df, s.duration())
    assert sbd.column_names(selected) == ["delay"]


def test_table_vectorizer_routes_duration(df_module):
    df = df_module.make_dataframe(
        {
            "duration": [
                timedelta(seconds=3600),
                timedelta(milliseconds=123),
                timedelta(days=1),
                timedelta(microseconds=456),
            ],
            "x": [1.0, 2.0, 3.0, 4.0],
        }
    )
    vectorizer = TableVectorizer()
    transformed = vectorizer.fit_transform(df)
    assert vectorizer.column_to_kind_["duration"] == "duration"
    assert isinstance(vectorizer.transformers_["duration"], DurationEncoder)
    assert "duration_total_seconds" in sbd.column_names(transformed)
    assert "x" in sbd.column_names(transformed)
    totals = sbd.to_numpy(sbd.col(transformed, "duration_total_seconds"))
    assert_allclose(totals, [3600.0, 0.123, 86400.0, 0.000456], rtol=1e-5)
