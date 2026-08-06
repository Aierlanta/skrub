import datetime

import numpy as np
import pytest

from skrub import DurationEncoder, TableVectorizer
from skrub import _dataframe as sbd
from skrub import selectors as s
from skrub._duration_encoder import _detect_resolution
from skrub._single_column_transformer import RejectColumn
from skrub._to_float import ToFloat
from skrub._to_str import ToStr


def _duration_col(df_module, values, name="delay"):
    return df_module.make_column(name, values)


def test_basic_extraction(df_module):
    col = _duration_col(
        df_module,
        [
            datetime.timedelta(days=1, hours=2, minutes=30),
            None,
            datetime.timedelta(days=3),
        ],
    )
    enc = DurationEncoder(resolution="minute")
    out = enc.fit_transform(col)
    assert enc.resolution_ == "minute"
    assert enc.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "log1p_total_seconds",
    ]
    assert list(enc.get_feature_names_out()) == [
        "delay_total_seconds",
        "delay_days",
        "delay_hours",
        "delay_minutes",
        "delay_log1p_total_seconds",
    ]
    assert sbd.column_names(out) == enc.all_outputs_

    total_seconds = sbd.to_list(sbd.col(out, "delay_total_seconds"))
    assert total_seconds[0] == pytest.approx(95400.0)
    assert np.isnan(total_seconds[1])
    assert total_seconds[2] == pytest.approx(259200.0)

    days = sbd.to_list(sbd.col(out, "delay_days"))
    assert days[0] == pytest.approx(1.0)
    assert np.isnan(days[1])
    assert days[2] == pytest.approx(3.0)

    hours = sbd.to_list(sbd.col(out, "delay_hours"))
    assert hours[0] == pytest.approx(2.0)
    assert hours[2] == pytest.approx(0.0)

    minutes = sbd.to_list(sbd.col(out, "delay_minutes"))
    assert minutes[0] == pytest.approx(30.0)
    assert minutes[2] == pytest.approx(0.0)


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
def test_resolution_components(df_module, resolution, expected):
    col = _duration_col(df_module, [datetime.timedelta(days=1, microseconds=5)])
    enc = DurationEncoder(resolution=resolution)
    enc.fit(col)
    assert enc.components_ == expected
    assert enc.resolution_ == resolution


def test_auto_resolution(df_module):
    whole_days = _duration_col(
        df_module, [datetime.timedelta(days=1), datetime.timedelta(days=2)]
    )
    enc = DurationEncoder(components="auto", resolution="auto")
    enc.fit(whole_days)
    assert enc.resolution_ == "day"
    assert enc.components_ == ["total_seconds", "days", "log1p_total_seconds"]

    with_hours = _duration_col(
        df_module, [datetime.timedelta(days=1, hours=3), datetime.timedelta(hours=5)]
    )
    enc = DurationEncoder().fit(with_hours)
    assert enc.resolution_ == "hour"

    with_minutes = _duration_col(df_module, [datetime.timedelta(minutes=15)])
    assert DurationEncoder().fit(with_minutes).resolution_ == "minute"

    with_seconds = _duration_col(df_module, [datetime.timedelta(seconds=12)])
    assert DurationEncoder().fit(with_seconds).resolution_ == "second"

    with_us = _duration_col(df_module, [datetime.timedelta(microseconds=250)])
    assert DurationEncoder().fit(with_us).resolution_ == "microsecond"


def test_auto_resolution_all_null(df_module):
    col = _duration_col(df_module, [None, None])
    # Ensure duration dtype even when all null
    if df_module.name == "pandas":
        col = col.astype("timedelta64[ns]")
    else:
        import polars as pl

        col = col.cast(pl.Duration("us"))
    enc = DurationEncoder().fit(col)
    assert enc.resolution_ == "minute"


def test_explicit_components_ignores_resolution(df_module):
    col = _duration_col(df_module, [datetime.timedelta(hours=5)])
    enc = DurationEncoder(
        components=["sin_of_day", "cos_of_day", "total_seconds"],
        resolution="day",
    )
    out = enc.fit_transform(col)
    assert enc.resolution_ is None
    assert enc.components_ == ["sin_of_day", "cos_of_day", "total_seconds"]
    assert sbd.column_names(out) == [
        "delay_sin_of_day",
        "delay_cos_of_day",
        "delay_total_seconds",
    ]
    # 5 hours → angle = 2π * 5/24
    sin_val = sbd.to_list(sbd.col(out, "delay_sin_of_day"))[0]
    cos_val = sbd.to_list(sbd.col(out, "delay_cos_of_day"))[0]
    angle = 2 * np.pi * 5 / 24
    assert sin_val == pytest.approx(np.sin(angle))
    assert cos_val == pytest.approx(np.cos(angle))


def test_cyclical_not_in_resolution(df_module):
    col = _duration_col(df_module, [datetime.timedelta(hours=1)])
    enc = DurationEncoder(resolution="microsecond").fit(col)
    assert "sin_of_day" not in enc.components_
    assert "cos_of_day" not in enc.components_


@pytest.mark.parametrize(
    "how, values, expected_seconds",
    [
        (
            "keep",
            [datetime.timedelta(hours=-2), datetime.timedelta(hours=3)],
            [-7200.0, 10800.0],
        ),
        (
            "clip",
            [datetime.timedelta(hours=-2), datetime.timedelta(hours=3)],
            [0.0, 10800.0],
        ),
        (
            "abs",
            [datetime.timedelta(hours=-2), datetime.timedelta(hours=3)],
            [7200.0, 10800.0],
        ),
    ],
)
def test_handle_negative(df_module, how, values, expected_seconds):
    col = _duration_col(df_module, values)
    out = DurationEncoder(
        components=["total_seconds"], handle_negative=how
    ).fit_transform(col)
    got = sbd.to_list(sbd.col(out, "delay_total_seconds"))
    assert got == pytest.approx(expected_seconds)


@pytest.mark.parametrize("scaling", ["minmax", "standard", "robust"])
def test_scaling(df_module, scaling):
    col = _duration_col(
        df_module,
        [
            datetime.timedelta(seconds=10),
            datetime.timedelta(seconds=20),
            datetime.timedelta(seconds=30),
        ],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling=scaling)
    out = enc.fit_transform(col)
    assert hasattr(enc, "scaling_params_")
    assert "total_seconds" in enc.scaling_params_
    values = np.asarray(sbd.to_list(sbd.col(out, "delay_total_seconds")), dtype=float)
    if scaling == "minmax":
        assert values[0] == pytest.approx(0.0)
        assert values[-1] == pytest.approx(1.0)
        assert enc.scaling_params_["total_seconds"]["min"] == pytest.approx(10.0)
        assert enc.scaling_params_["total_seconds"]["max"] == pytest.approx(30.0)
    elif scaling == "standard":
        assert values.mean() == pytest.approx(0.0, abs=1e-5)
    else:
        assert values[1] == pytest.approx(0.0)  # median centered


def test_scaling_constant_column(df_module):
    col = _duration_col(
        df_module,
        [datetime.timedelta(seconds=5), datetime.timedelta(seconds=5)],
    )
    for scaling in ("minmax", "standard", "robust"):
        out = DurationEncoder(components=["total_seconds"], scaling=scaling).fit_transform(
            col
        )
        values = sbd.to_list(sbd.col(out, "delay_total_seconds"))
        assert values == pytest.approx([0.0, 0.0])


def test_minmax_clips_unseen(df_module):
    train = _duration_col(
        df_module,
        [datetime.timedelta(seconds=10), datetime.timedelta(seconds=20)],
    )
    test = _duration_col(
        df_module,
        [datetime.timedelta(seconds=5), datetime.timedelta(seconds=30)],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="minmax")
    enc.fit(train)
    out = enc.transform(test)
    values = sbd.to_list(sbd.col(out, "delay_total_seconds"))
    assert values[0] == pytest.approx(0.0)
    assert values[1] == pytest.approx(1.0)


def test_no_scaling_params_when_none(df_module):
    col = _duration_col(df_module, [datetime.timedelta(days=1)])
    enc = DurationEncoder(components=["total_seconds"]).fit(col)
    assert not hasattr(enc, "scaling_params_")


def test_reject_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="Duration / timedelta"):
        DurationEncoder().fit_transform(col)


def test_nulls_propagate(df_module):
    col = _duration_col(df_module, [datetime.timedelta(hours=1), None])
    out = DurationEncoder(resolution="hour").fit_transform(col)
    for name in sbd.column_names(out):
        vals = sbd.to_list(sbd.col(out, name))
        assert np.isnan(vals[1])


def test_components_type_errors():
    with pytest.raises(TypeError, match="list/tuple"):
        DurationEncoder(components=3).fit(
            __import__("pandas").Series([datetime.timedelta(days=1)])
        )


def test_components_value_error(df_module):
    col = _duration_col(df_module, [datetime.timedelta(days=1)])
    with pytest.raises(ValueError, match="Unrecognized component"):
        DurationEncoder(components=["total_seconds", "not_a_feature"]).fit(col)


def test_invalid_resolution(df_module):
    col = _duration_col(df_module, [datetime.timedelta(days=1)])
    with pytest.raises(ValueError, match="resolution"):
        DurationEncoder(resolution="week").fit(col)


def test_invalid_handle_negative(df_module):
    col = _duration_col(df_module, [datetime.timedelta(days=1)])
    with pytest.raises(ValueError, match="handle_negative"):
        DurationEncoder(handle_negative="drop").fit(col)


def test_invalid_scaling(df_module):
    col = _duration_col(df_module, [datetime.timedelta(days=1)])
    with pytest.raises(ValueError, match="scaling"):
        DurationEncoder(scaling="maxabs").fit(col)


def test_detect_resolution_helper():
    assert _detect_resolution(np.array([86_400_000_000.0, 172_800_000_000.0])) == "day"
    assert _detect_resolution(np.array([3_600_000_000.0])) == "hour"
    assert _detect_resolution(np.array([120_000_000.0])) == "minute"  # 2 minutes
    assert _detect_resolution(np.array([90_000_000.0])) == "second"  # 90 seconds
    assert _detect_resolution(np.array([12_000_000.0])) == "second"
    assert _detect_resolution(np.array([500_000.0])) == "microsecond"
    assert _detect_resolution(np.array([np.nan, np.nan])) == "minute"


def test_import_from_skrub():
    import skrub

    assert skrub.DurationEncoder is DurationEncoder


def test_duration_selector(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [datetime.timedelta(days=1), datetime.timedelta(hours=2)],
            "value": [1.0, 2.0],
        }
    )
    assert s.duration().expand(df) == ["delay"]
    selected = s.select(df, s.duration())
    assert sbd.column_names(selected) == ["delay"]


def test_to_float_rejects_duration(df_module):
    col = _duration_col(df_module, [datetime.timedelta(days=1)])
    with pytest.raises(RejectColumn):
        ToFloat().fit_transform(col)


def test_to_str_rejects_duration(df_module):
    col = _duration_col(df_module, [datetime.timedelta(days=1)])
    with pytest.raises(RejectColumn):
        ToStr().fit_transform(col)


def test_table_vectorizer_routes_duration(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [datetime.timedelta(days=1, hours=2), datetime.timedelta(days=3)],
            "cat": ["a", "b"],
            "num": [1.5, 2.5],
        }
    )
    vectorizer = TableVectorizer()
    out = vectorizer.fit_transform(df)
    assert vectorizer.column_to_kind_["delay"] == "duration"
    assert isinstance(vectorizer.transformers_["delay"], DurationEncoder)
    assert "duration" in vectorizer.kind_to_columns_
    assert vectorizer.kind_to_columns_["duration"] == ["delay"]
    delay_outputs = vectorizer.input_to_outputs_["delay"]
    assert all(name.startswith("delay_") for name in delay_outputs)
    assert set(delay_outputs).issubset(set(sbd.column_names(out)))


def test_remainder_components(df_module):
    col = _duration_col(
        df_module,
        [datetime.timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5)],
    )
    out = DurationEncoder(resolution="microsecond").fit_transform(col)
    assert sbd.to_list(sbd.col(out, "delay_days"))[0] == pytest.approx(1.0)
    assert sbd.to_list(sbd.col(out, "delay_hours"))[0] == pytest.approx(2.0)
    assert sbd.to_list(sbd.col(out, "delay_minutes"))[0] == pytest.approx(3.0)
    assert sbd.to_list(sbd.col(out, "delay_seconds"))[0] == pytest.approx(4.0)
    assert sbd.to_list(sbd.col(out, "delay_microseconds"))[0] == pytest.approx(5.0)


def test_log1p_total_seconds(df_module):
    col = _duration_col(
        df_module,
        [datetime.timedelta(seconds=10), datetime.timedelta(seconds=-10)],
    )
    out = DurationEncoder(
        components=["log1p_total_seconds"], handle_negative="keep"
    ).fit_transform(col)
    vals = sbd.to_list(sbd.col(out, "delay_log1p_total_seconds"))
    assert vals[0] == pytest.approx(np.log1p(10.0))
    assert vals[1] == pytest.approx(-np.log1p(10.0))


def test_fit_transform_vs_transform(df_module):
    col = _duration_col(
        df_module,
        [datetime.timedelta(hours=1), None, datetime.timedelta(hours=2)],
    )
    enc = DurationEncoder(resolution="hour")
    out1 = enc.fit_transform(col)
    out2 = enc.transform(col)
    df_module.assert_frame_equal(out1, out2)
