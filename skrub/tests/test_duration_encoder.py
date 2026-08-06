from datetime import timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skrub import DurationEncoder
from skrub import _dataframe as sbd
from skrub._single_column_transformer import RejectColumn


def _duration_column(df_module, values, name="delay"):
    return df_module.make_column(name, values)


def test_import_from_skrub():
    import skrub

    assert skrub.DurationEncoder is DurationEncoder


def test_basic_extraction(df_module):
    col = _duration_column(
        df_module,
        [
            timedelta(days=1, hours=2, minutes=3, seconds=4),
            None,
            timedelta(hours=3),
        ],
    )
    encoder = DurationEncoder(resolution="second")
    out = encoder.fit_transform(col)
    assert encoder.resolution_ == "second"
    assert encoder.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "log1p_total_seconds",
    ]
    assert encoder.get_feature_names_out() == [
        "delay_total_seconds",
        "delay_days",
        "delay_hours",
        "delay_minutes",
        "delay_seconds",
        "delay_log1p_total_seconds",
    ]
    assert_allclose(
        sbd.to_numpy(out["delay_total_seconds"]),
        [86400 + 7200 + 180 + 4, np.nan, 10800],
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(out["delay_days"]), [1.0, np.nan, 0.0], equal_nan=True
    )
    assert_allclose(
        sbd.to_numpy(out["delay_hours"]), [2.0, np.nan, 3.0], equal_nan=True
    )
    assert_allclose(
        sbd.to_numpy(out["delay_minutes"]), [3.0, np.nan, 0.0], equal_nan=True
    )
    assert_allclose(
        sbd.to_numpy(out["delay_seconds"]), [4.0, np.nan, 0.0], equal_nan=True
    )
    # Nulls propagate to every output column.
    for name in encoder.get_feature_names_out():
        assert np.isnan(sbd.to_numpy(out[name])[1])


@pytest.mark.parametrize(
    "resolution, expected_components",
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
def test_resolution_component_sets(df_module, resolution, expected_components):
    col = _duration_column(df_module, [timedelta(days=1, microseconds=1)])
    encoder = DurationEncoder(resolution=resolution).fit(col)
    assert encoder.components_ == expected_components


def test_auto_resolution_whole_days(df_module):
    col = _duration_column(
        df_module, [timedelta(days=1), timedelta(days=3), timedelta(days=7)]
    )
    encoder = DurationEncoder().fit(col)
    assert encoder.resolution_ == "day"
    assert encoder.components_ == ["total_seconds", "days", "log1p_total_seconds"]


def test_auto_resolution_hours(df_module):
    col = _duration_column(
        df_module, [timedelta(days=1), timedelta(hours=3), timedelta(hours=12)]
    )
    encoder = DurationEncoder().fit(col)
    assert encoder.resolution_ == "hour"


def test_auto_resolution_minutes(df_module):
    col = _duration_column(df_module, [timedelta(hours=1), timedelta(minutes=30)])
    encoder = DurationEncoder().fit(col)
    assert encoder.resolution_ == "minute"


def test_auto_resolution_seconds(df_module):
    col = _duration_column(df_module, [timedelta(minutes=1), timedelta(seconds=15)])
    encoder = DurationEncoder().fit(col)
    assert encoder.resolution_ == "second"


def test_auto_resolution_microseconds(df_module):
    col = _duration_column(
        df_module, [timedelta(seconds=1), timedelta(microseconds=250)]
    )
    encoder = DurationEncoder().fit(col)
    assert encoder.resolution_ == "microsecond"


def test_auto_resolution_all_null(df_module):
    col = _duration_column(df_module, [None, None, None])
    # Force a duration dtype even when all values are null.
    if df_module.name == "pandas":
        col = col.astype("timedelta64[ns]")
    else:
        import polars as pl

        col = col.cast(pl.Duration)
    encoder = DurationEncoder().fit(col)
    assert encoder.resolution_ == "minute"


def test_explicit_components_ignores_resolution(df_module):
    col = _duration_column(df_module, [timedelta(hours=5)])
    encoder = DurationEncoder(
        components=["log1p_total_seconds", "hours", "total_seconds"],
        resolution="day",
    ).fit(col)
    # Canonical order, resolution ignored.
    assert encoder.components_ == ["total_seconds", "hours", "log1p_total_seconds"]
    assert encoder.resolution_ == "day"


def test_cyclical_only_via_explicit_components(df_module):
    col = _duration_column(df_module, [timedelta(hours=6)])
    encoder = DurationEncoder(
        components=["sin_of_day", "cos_of_day", "total_seconds"]
    ).fit(col)
    assert encoder.components_ == ["total_seconds", "sin_of_day", "cos_of_day"]
    out = encoder.transform(col)
    # 6 hours → quarter of a day → sin=1, cos=0
    assert_allclose(sbd.to_numpy(out["delay_sin_of_day"]), [1.0], atol=1e-6)
    assert_allclose(sbd.to_numpy(out["delay_cos_of_day"]), [0.0], atol=1e-6)


def test_invalid_components_type():
    with pytest.raises(TypeError, match="components"):
        DurationEncoder(components=3).fit(
            __import__("pandas").Series([timedelta(days=1)])
        )


def test_invalid_component_name(df_module):
    col = _duration_column(df_module, [timedelta(days=1)])
    with pytest.raises(ValueError, match="Unrecognized component"):
        DurationEncoder(components=["total_seconds", "not_a_feature"]).fit(col)


def test_rejects_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="duration"):
        DurationEncoder().fit_transform(col)


@pytest.mark.parametrize(
    "handle_negative, expected_total",
    [
        ("keep", -3600.0),
        ("abs", 3600.0),
        ("clip", 0.0),
    ],
)
def test_handle_negative(df_module, handle_negative, expected_total):
    col = _duration_column(df_module, [timedelta(hours=-1)])
    out = DurationEncoder(
        components=["total_seconds"], handle_negative=handle_negative
    ).fit_transform(col)
    assert_allclose(sbd.to_numpy(out["delay_total_seconds"]), [expected_total])


def test_scaling_minmax(df_module):
    col = _duration_column(
        df_module, [timedelta(hours=1), timedelta(hours=2), timedelta(hours=3)]
    )
    encoder = DurationEncoder(components=["total_seconds"], scaling="minmax")
    out = encoder.fit_transform(col)
    assert hasattr(encoder, "scaling_params_")
    assert_allclose(
        sbd.to_numpy(out["delay_total_seconds"]), [0.0, 0.5, 1.0], atol=1e-6
    )
    # Unseen values outside the training range are clipped.
    unseen = _duration_column(
        df_module, [timedelta(hours=0), timedelta(hours=10)], name="delay"
    )
    out_unseen = encoder.transform(unseen)
    assert_allclose(
        sbd.to_numpy(out_unseen["delay_total_seconds"]), [0.0, 1.0], atol=1e-6
    )


def test_scaling_standard(df_module):
    col = _duration_column(
        df_module, [timedelta(hours=1), timedelta(hours=2), timedelta(hours=3)]
    )
    encoder = DurationEncoder(components=["total_seconds"], scaling="standard")
    out = encoder.fit_transform(col)
    values = sbd.to_numpy(out["delay_total_seconds"])
    assert_allclose(np.mean(values), 0.0, atol=1e-5)
    assert_allclose(np.std(values), 1.0, atol=1e-5)


def test_scaling_robust(df_module):
    col = _duration_column(
        df_module,
        [
            timedelta(hours=1),
            timedelta(hours=2),
            timedelta(hours=3),
            timedelta(hours=4),
        ],
    )
    encoder = DurationEncoder(components=["total_seconds"], scaling="robust")
    out = encoder.fit_transform(col)
    assert "iqr" in encoder.scaling_params_["total_seconds"]
    assert np.isfinite(sbd.to_numpy(out["delay_total_seconds"])).all()


def test_scaling_constant_column_zeros(df_module):
    col = _duration_column(
        df_module, [timedelta(hours=2), timedelta(hours=2), timedelta(hours=2)]
    )
    for scaling in ("minmax", "standard", "robust"):
        out = DurationEncoder(components=["total_seconds"], scaling=scaling).fit_transform(
            col
        )
        assert_array_equal(sbd.to_numpy(out["delay_total_seconds"]), [0.0, 0.0, 0.0])


def test_no_scaling_params_when_scaling_none(df_module):
    col = _duration_column(df_module, [timedelta(hours=1)])
    encoder = DurationEncoder(components=["total_seconds"]).fit(col)
    assert not hasattr(encoder, "scaling_params_")


def test_microseconds_component(df_module):
    col = _duration_column(df_module, [timedelta(seconds=1, microseconds=250)])
    out = DurationEncoder(resolution="microsecond").fit_transform(col)
    assert_allclose(sbd.to_numpy(out["delay_microseconds"]), [250.0], atol=1e-3)
