from datetime import timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrub import DurationEncoder, TableVectorizer
from skrub import _dataframe as sbd
from skrub import selectors as s
from skrub._single_column_transformer import RejectColumn
from skrub._to_float import ToFloat
from skrub._to_str import ToStr


def _duration_col(df_module, values, name="delay"):
    return df_module.make_column(name, values)


def test_importable_from_skrub():
    from skrub import DurationEncoder as DE

    assert DE is DurationEncoder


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

    values = {name: sbd.to_numpy(sbd.col(out, name)) for name in sbd.column_names(out)}
    assert_allclose(values["delay_total_seconds"][0], 93784.000005, rtol=1e-5)
    assert values["delay_total_seconds"][1] != values["delay_total_seconds"][1]  # nan
    assert_allclose(values["delay_days"][0], 1.0)
    assert_allclose(values["delay_hours"][0], 2.0)
    assert_allclose(values["delay_minutes"][0], 3.0)
    assert_allclose(values["delay_seconds"][0], 4.0)
    assert_allclose(values["delay_microseconds"][0], 5.0, atol=1e-3)
    assert_allclose(values["delay_hours"][2], 3.0)
    assert_allclose(values["delay_days"][2], 0.0)
    assert np.isnan(values["delay_days"][1])
    assert np.isnan(values["delay_log1p_total_seconds"][1])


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
def test_resolution_component_sets(resolution, expected, df_module):
    col = _duration_col(df_module, [timedelta(days=1, hours=2, minutes=3, seconds=4)])
    enc = DurationEncoder(resolution=resolution)
    enc.fit_transform(col)
    assert enc.components_ == expected
    assert enc.resolution_ == resolution


def test_auto_resolution_whole_days(df_module):
    col = _duration_col(
        df_module, [timedelta(days=1), timedelta(days=3), timedelta(days=7)]
    )
    enc = DurationEncoder(components="auto", resolution="auto")
    enc.fit_transform(col)
    assert enc.resolution_ == "day"
    assert enc.components_ == ["total_seconds", "days", "log1p_total_seconds"]


def test_auto_resolution_hours(df_module):
    col = _duration_col(
        df_module, [timedelta(hours=1), timedelta(hours=5), timedelta(days=1)]
    )
    enc = DurationEncoder(resolution="auto")
    enc.fit_transform(col)
    assert enc.resolution_ == "hour"


def test_auto_resolution_minutes(df_module):
    col = _duration_col(
        df_module, [timedelta(minutes=90), timedelta(minutes=15)]
    )
    enc = DurationEncoder(resolution="auto")
    enc.fit_transform(col)
    assert enc.resolution_ == "minute"


def test_auto_resolution_all_null(df_module):
    col = _duration_col(df_module, [None, None, None])
    # Ensure duration dtype even with all-null values
    if df_module.name == "pandas":
        import pandas as pd

        col = pd.Series([pd.NaT, pd.NaT, pd.NaT], name="delay", dtype="timedelta64[ns]")
    else:
        import polars as pl

        col = pl.Series("delay", [None, None, None], dtype=pl.Duration("us"))
    enc = DurationEncoder(resolution="auto")
    out = enc.fit_transform(col)
    assert enc.resolution_ == "minute"
    assert enc.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "log1p_total_seconds",
    ]
    for name in sbd.column_names(out):
        assert np.all(np.isnan(sbd.to_numpy(sbd.col(out, name))))


def test_explicit_components_ignores_resolution(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)])
    enc = DurationEncoder(
        components=["sin_of_day", "total_seconds", "cos_of_day"],
        resolution="day",
    )
    out = enc.fit_transform(col)
    assert enc.resolution_ == "explicit"
    # Canonical order, not the order passed in
    assert enc.components_ == ["total_seconds", "sin_of_day", "cos_of_day"]
    assert sbd.column_names(out) == [
        "delay_total_seconds",
        "delay_sin_of_day",
        "delay_cos_of_day",
    ]
    vals = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert_allclose(vals[0], 3600.0)
    sin_v = sbd.to_numpy(sbd.col(out, "delay_sin_of_day"))[0]
    cos_v = sbd.to_numpy(sbd.col(out, "delay_cos_of_day"))[0]
    assert_allclose(sin_v, np.sin(2 * np.pi * 3600 / 86400), rtol=1e-5)
    assert_allclose(cos_v, np.cos(2 * np.pi * 3600 / 86400), rtol=1e-5)


def test_components_type_errors(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)])
    with pytest.raises(TypeError, match="list/tuple"):
        DurationEncoder(components=3).fit_transform(col)
    with pytest.raises(ValueError, match="Unrecognized"):
        DurationEncoder(components=["total_seconds", "nope"]).fit_transform(col)


def test_reject_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="does not have a duration"):
        DurationEncoder().fit_transform(col)


@pytest.mark.parametrize(
    "handle_negative, expected_total",
    [
        ("keep", -7200.0),
        ("abs", 7200.0),
        ("clip", 0.0),
    ],
)
def test_handle_negative(handle_negative, expected_total, df_module):
    col = _duration_col(df_module, [timedelta(hours=-2)])
    out = DurationEncoder(
        components=["total_seconds"], handle_negative=handle_negative
    ).fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds"))[0], expected_total
    )


def test_scaling_minmax(df_module):
    col = _duration_col(
        df_module, [timedelta(seconds=0), timedelta(seconds=50), timedelta(seconds=100)]
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="minmax")
    out = enc.fit_transform(col)
    assert hasattr(enc, "scaling_params_")
    assert "total_seconds" in enc.scaling_params_
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds")), [0.0, 0.5, 1.0]
    )
    # Unseen outside range is clipped
    extra = _duration_col(df_module, [timedelta(seconds=-50), timedelta(seconds=150)])
    transformed = enc.transform(extra)
    assert_allclose(
        sbd.to_numpy(sbd.col(transformed, "delay_total_seconds")), [0.0, 1.0]
    )


def test_scaling_constant_column(df_module):
    col = _duration_col(
        df_module, [timedelta(seconds=5), timedelta(seconds=5), timedelta(seconds=5)]
    )
    for scaling in ("minmax", "standard", "robust"):
        enc = DurationEncoder(components=["total_seconds"], scaling=scaling)
        out = enc.fit_transform(col)
        assert_allclose(
            sbd.to_numpy(sbd.col(out, "delay_total_seconds")), [0.0, 0.0, 0.0]
        )


def test_scaling_standard_and_robust(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=s) for s in [10, 20, 30, 40]],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="standard")
    out = enc.fit_transform(col)
    vals = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert_allclose(np.mean(vals), 0.0, atol=1e-5)
    assert_allclose(np.std(vals), 1.0, atol=1e-5)

    enc = DurationEncoder(components=["total_seconds"], scaling="robust")
    out = enc.fit_transform(col)
    assert "iqr" in enc.scaling_params_["total_seconds"]
    assert "median" in enc.scaling_params_["total_seconds"]


def test_no_scaling_params_when_none(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)])
    enc = DurationEncoder(components=["total_seconds"], scaling=None)
    enc.fit_transform(col)
    assert not hasattr(enc, "scaling_params_")


def test_fit_transform_vs_fit_then_transform(df_module):
    col = _duration_col(
        df_module, [timedelta(days=1, minutes=30), None, timedelta(hours=2)]
    )
    enc1 = DurationEncoder(resolution="minute")
    out1 = enc1.fit_transform(col)
    enc2 = DurationEncoder(resolution="minute")
    out2 = enc2.fit(col).transform(col)
    for name in sbd.column_names(out1):
        assert_allclose(
            sbd.to_numpy(sbd.col(out1, name)),
            sbd.to_numpy(sbd.col(out2, name)),
            equal_nan=True,
        )


def test_duration_selector(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [timedelta(hours=1), timedelta(days=1)],
            "label": ["a", "b"],
            "n": [1.0, 2.0],
        }
    )
    assert s.duration().expand(df) == ["delay"]
    selected = s.select(df, s.duration())
    assert sbd.column_names(selected) == ["delay"]


def test_to_float_rejects_duration(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)], name="d")
    with pytest.raises(RejectColumn, match="Refusing to cast"):
        ToFloat().fit_transform(col)


def test_to_str_rejects_duration(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)], name="d")
    with pytest.raises(RejectColumn, match="Refusing to convert"):
        ToStr().fit_transform(col)


def test_table_vectorizer_duration(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [timedelta(days=1), timedelta(hours=2)],
            "label": ["a", "b"],
        }
    )
    tv = TableVectorizer()
    out = tv.fit_transform(df)
    assert tv.column_to_kind_["delay"] == "duration"
    assert "delay" in tv.kind_to_columns_["duration"]
    assert isinstance(tv.transformers_["delay"], DurationEncoder)
    delay_outs = tv.input_to_outputs_["delay"]
    assert delay_outs[0].startswith("delay_")
    for name in delay_outs:
        assert name in sbd.column_names(out)


def test_log1p_and_remainder_signs(df_module):
    col = _duration_col(df_module, [timedelta(days=1, hours=2, minutes=3)])
    out = DurationEncoder(resolution="minute").fit_transform(col)
    total = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))[0]
    logv = sbd.to_numpy(sbd.col(out, "delay_log1p_total_seconds"))[0]
    assert_allclose(logv, np.log1p(total), rtol=1e-5)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_days"))[0], 1.0)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_hours"))[0], 2.0)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_minutes"))[0], 3.0)
