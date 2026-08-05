from datetime import timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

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


def test_rejects_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="does not have Duration dtype"):
        DurationEncoder().fit_transform(col)


def test_default_auto_resolution_whole_days(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=1), timedelta(days=2), None],
    )
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "day"
    assert enc.components_ == ["total_seconds", "days", "log1p_total_seconds"]
    out = enc.transform(col)
    assert sbd.column_names(out) == [
        "delay_total_seconds",
        "delay_days",
        "delay_log1p_total_seconds",
    ]
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
        np.array([86400.0, 172800.0, np.nan]),
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_days")),
        np.array([1.0, 2.0, np.nan]),
        equal_nan=True,
    )


def test_resolution_levels(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5)],
    )
    expected = {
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
    for resolution, components in expected.items():
        enc = DurationEncoder(resolution=resolution).fit(col)
        assert enc.resolution_ == resolution
        assert enc.components_ == components


def test_auto_resolution_detects_finest(df_module):
    cases = [
        ([timedelta(hours=3)], "hour"),
        ([timedelta(minutes=15)], "minute"),
        ([timedelta(seconds=12)], "second"),
        ([timedelta(microseconds=7)], "microsecond"),
        ([timedelta(days=3)], "day"),
    ]
    for values, expected in cases:
        enc = DurationEncoder().fit(_duration_col(df_module, values))
        assert enc.resolution_ == expected


def test_auto_resolution_all_null_defaults_to_minute(df_module):
    col = _duration_col(df_module, [None, None])
    # Ensure duration dtype even when all values are null.
    if df_module.name == "pandas":
        col = col.astype("timedelta64[ns]")
    else:
        import polars as pl

        col = col.cast(pl.Duration)
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "minute"
    assert enc.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "log1p_total_seconds",
    ]


def test_explicit_components_ignore_resolution(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)])
    enc = DurationEncoder(
        components=["days", "sin_of_day", "cos_of_day"],
        resolution="microsecond",
    ).fit(col)
    assert enc.resolution_ is None
    assert enc.components_ == ["days", "sin_of_day", "cos_of_day"]
    out = enc.fit_transform(col)
    assert sbd.column_names(out) == [
        "delay_days",
        "delay_sin_of_day",
        "delay_cos_of_day",
    ]


def test_cyclical_not_in_auto(df_module):
    col = _duration_col(df_module, [timedelta(hours=6)])
    enc = DurationEncoder(resolution="microsecond").fit(col)
    assert "sin_of_day" not in enc.components_
    assert "cos_of_day" not in enc.components_


def test_remainder_components(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5)],
    )
    enc = DurationEncoder(resolution="microsecond")
    out = enc.fit_transform(col)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_days")), [1.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_hours")), [2.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_minutes")), [3.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_seconds")), [4.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_microseconds")), [5.0])
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
        [86400 + 2 * 3600 + 3 * 60 + 4 + 5e-6],
        rtol=1e-6,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_log1p_total_seconds")),
        [np.log1p(86400 + 2 * 3600 + 3 * 60 + 4 + 5e-6)],
        rtol=1e-5,
    )


def test_sin_cos_of_day(df_module):
    col = _duration_col(df_module, [timedelta(hours=6)])
    enc = DurationEncoder(components=["sin_of_day", "cos_of_day"])
    out = enc.fit_transform(col)
    # 6 hours is a quarter day: sin=1, cos=0
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_sin_of_day")), [1.0], atol=1e-6)
    assert_allclose(sbd.to_numpy(sbd.col(out, "delay_cos_of_day")), [0.0], atol=1e-6)


@pytest.mark.parametrize(
    "handle_negative, expected_total",
    [
        ("keep", -3600.0),
        ("abs", 3600.0),
        ("clip", 0.0),
    ],
)
def test_handle_negative(df_module, handle_negative, expected_total):
    col = _duration_col(df_module, [timedelta(hours=-1)])
    out = DurationEncoder(
        components=["total_seconds"],
        handle_negative=handle_negative,
    ).fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
        [expected_total],
    )


def test_nulls_propagate(df_module):
    col = _duration_col(df_module, [timedelta(days=1), None, timedelta(hours=2)])
    out = DurationEncoder(resolution="hour").fit_transform(col)
    for name in sbd.column_names(out):
        values = sbd.to_numpy(sbd.col(out, name))
        assert np.isnan(values[1])


def test_get_feature_names_out(df_module):
    col = _duration_col(df_module, [timedelta(days=1)], name="contract")
    enc = DurationEncoder(resolution="day").fit(col)
    assert enc.get_feature_names_out() == [
        "contract_total_seconds",
        "contract_days",
        "contract_log1p_total_seconds",
    ]


def test_components_type_errors():
    with pytest.raises(TypeError):
        DurationEncoder(components=3).fit(
            __import__("pandas").Series([timedelta(days=1)])
        )
    with pytest.raises(ValueError, match="Unrecognized"):
        DurationEncoder(components=["not_a_component"]).fit(
            __import__("pandas").Series([timedelta(days=1)])
        )


def test_scaling_minmax(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=0), timedelta(seconds=10), timedelta(seconds=20)],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="minmax")
    out = enc.fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
        [0.0, 0.5, 1.0],
    )
    assert "total_seconds" in enc.scaling_params_
    assert enc.scaling_params_["total_seconds"]["min"] == 0.0
    assert enc.scaling_params_["total_seconds"]["max"] == 20.0

    # Unseen values outside the training range are clipped.
    new = _duration_col(df_module, [timedelta(seconds=-5), timedelta(seconds=25)])
    transformed = enc.transform(new)
    assert_allclose(
        sbd.to_numpy(sbd.col(transformed, "delay_total_seconds")),
        [0.0, 1.0],
    )


def test_scaling_standard_and_robust_constant(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=5), timedelta(seconds=5), timedelta(seconds=5)],
    )
    for scaling in ("standard", "robust", "minmax"):
        enc = DurationEncoder(components=["total_seconds"], scaling=scaling)
        out = enc.fit_transform(col)
        assert_array_equal(
            sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )


def test_scaling_standard(df_module):
    col = _duration_col(
        df_module,
        [timedelta(seconds=0), timedelta(seconds=2)],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="standard")
    out = enc.fit_transform(col)
    values = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert_allclose(np.mean(values), 0.0, atol=1e-6)
    assert_allclose(np.std(values), 1.0, atol=1e-5)


def test_scaling_robust(df_module):
    col = _duration_col(
        df_module,
        [
            timedelta(seconds=0),
            timedelta(seconds=10),
            timedelta(seconds=20),
            timedelta(seconds=30),
        ],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="robust")
    out = enc.fit_transform(col)
    assert "iqr" in enc.scaling_params_["total_seconds"]
    assert enc.scaling_params_["total_seconds"]["iqr"] > 0
    values = sbd.to_numpy(sbd.col(out, "delay_total_seconds"))
    assert values.shape == (4,)


def test_duration_selector(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [timedelta(hours=1), timedelta(days=1)],
            "value": [1.0, 2.0],
        }
    )
    assert s.duration().expand(df) == ["delay"]


def test_to_float_rejects_duration(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)])
    with pytest.raises(RejectColumn, match="Refusing to cast"):
        ToFloat().fit_transform(col)


def test_to_str_rejects_duration(df_module):
    col = _duration_col(df_module, [timedelta(hours=1)])
    with pytest.raises(RejectColumn, match="Refusing to convert"):
        ToStr().fit_transform(col)


def test_table_vectorizer_routes_duration(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [timedelta(days=1, hours=2), timedelta(minutes=30)],
            "value": [1.0, 2.0],
        }
    )
    tv = TableVectorizer()
    out = tv.fit_transform(df)
    assert tv.column_to_kind_["delay"] == "duration"
    assert "delay" in tv.kind_to_columns_["duration"]
    names = sbd.column_names(out)
    assert "delay_total_seconds" in names
    assert "value" in names
    # Cleaner still leaves duration dtype unchanged.
    from skrub import Cleaner

    cleaned = Cleaner().fit_transform(df)
    assert sbd.is_duration(sbd.col(cleaned, "delay"))
