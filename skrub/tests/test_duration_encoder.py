from datetime import timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skrub import DurationEncoder
from skrub import _dataframe as sbd
from skrub._single_column_transformer import RejectColumn


def _duration_col(df_module, values, name="duration"):
    return df_module.make_column(name, values)


def test_default_auto_resolution_minute(df_module):
    col = _duration_col(
        df_module,
        [timedelta(hours=1, minutes=30), None, timedelta(minutes=5)],
    )
    encoder = DurationEncoder()
    out = encoder.fit_transform(col)
    assert encoder.resolution_ == "minute"
    assert encoder.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "log1p_total_seconds",
    ]
    assert sbd.column_names(out) == [
        "duration_total_seconds",
        "duration_days",
        "duration_hours",
        "duration_minutes",
        "duration_log1p_total_seconds",
    ]
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "duration_total_seconds")),
        [5400.0, np.nan, 300.0],
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "duration_hours")),
        [1.0, np.nan, 0.0],
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "duration_minutes")),
        [30.0, np.nan, 5.0],
        equal_nan=True,
    )
    # Nulls propagate to all outputs
    for name in sbd.column_names(out):
        assert np.isnan(sbd.to_numpy(sbd.col(out, name))[1])


def test_resolution_day(df_module):
    col = _duration_col(df_module, [timedelta(days=1), timedelta(days=3)])
    encoder = DurationEncoder()
    encoder.fit(col)
    assert encoder.resolution_ == "day"
    assert encoder.components_ == ["total_seconds", "days", "log1p_total_seconds"]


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
def test_explicit_resolution_component_lists(df_module, resolution, expected):
    col = _duration_col(df_module, [timedelta(days=1, hours=2, minutes=3, seconds=4)])
    encoder = DurationEncoder(resolution=resolution)
    encoder.fit(col)
    assert encoder.resolution_ == resolution
    assert encoder.components_ == expected


def test_all_null_defaults_to_minute(df_module):
    if df_module.name == "pandas":
        col = df_module.module.Series(
            [None, None], dtype="timedelta64[ns]", name="duration"
        )
    else:
        import polars as pl

        col = pl.Series("duration", [None, None], dtype=pl.Duration("us"))
    encoder = DurationEncoder().fit(col)
    assert encoder.resolution_ == "minute"


def test_explicit_components_ignore_resolution(df_module):
    col = _duration_col(df_module, [timedelta(hours=12)])
    encoder = DurationEncoder(
        components=["sin_of_day", "cos_of_day", "total_seconds"],
        resolution="day",
    )
    out = encoder.fit_transform(col)
    assert encoder.resolution_ is None
    assert encoder.components_ == ["sin_of_day", "cos_of_day", "total_seconds"]
    assert sbd.column_names(out) == [
        "duration_sin_of_day",
        "duration_cos_of_day",
        "duration_total_seconds",
    ]
    sin_v = sbd.to_numpy(sbd.col(out, "duration_sin_of_day"))[0]
    cos_v = sbd.to_numpy(sbd.col(out, "duration_cos_of_day"))[0]
    assert_allclose(sin_v, 0.0, atol=1e-6)
    assert_allclose(cos_v, -1.0, atol=1e-6)


def test_remainder_components(df_module):
    col = _duration_col(
        df_module,
        [timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5)],
    )
    encoder = DurationEncoder(resolution="microsecond")
    out = encoder.fit_transform(col)
    assert_allclose(sbd.to_numpy(sbd.col(out, "duration_days")), [1.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "duration_hours")), [2.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "duration_minutes")), [3.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "duration_seconds")), [4.0])
    assert_allclose(sbd.to_numpy(sbd.col(out, "duration_microseconds")), [5.0])


@pytest.mark.parametrize(
    "handle_negative, expected_seconds",
    [
        ("keep", -7200.0),
        ("clip", 0.0),
        ("abs", 7200.0),
    ],
)
def test_handle_negative(df_module, handle_negative, expected_seconds):
    col = _duration_col(df_module, [timedelta(hours=-2)])
    out = DurationEncoder(
        components=["total_seconds"], handle_negative=handle_negative
    ).fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "duration_total_seconds")), [expected_seconds]
    )


@pytest.mark.parametrize("scaling", ["minmax", "standard", "robust"])
def test_scaling(df_module, scaling):
    col = _duration_col(
        df_module,
        [timedelta(seconds=10), timedelta(seconds=20), timedelta(seconds=30)],
    )
    encoder = DurationEncoder(components=["total_seconds"], scaling=scaling)
    out = encoder.fit_transform(col)
    assert hasattr(encoder, "scaling_params_")
    assert "total_seconds" in encoder.scaling_params_
    values = sbd.to_numpy(sbd.col(out, "duration_total_seconds"))
    if scaling == "minmax":
        assert_allclose(values, [0.0, 0.5, 1.0])
    elif scaling == "standard":
        assert_allclose(values.mean(), 0.0, atol=1e-6)
    else:
        assert_allclose(values[1], 0.0, atol=1e-6)


def test_scaling_constant_column_is_zero(df_module):
    col = _duration_col(df_module, [timedelta(seconds=5), timedelta(seconds=5)])
    for scaling in ["minmax", "standard", "robust"]:
        out = DurationEncoder(
            components=["total_seconds"], scaling=scaling
        ).fit_transform(col)
        assert_array_equal(
            sbd.to_numpy(sbd.col(out, "duration_total_seconds")), [0.0, 0.0]
        )


def test_scaling_minmax_clips_unseen(df_module):
    train = _duration_col(df_module, [timedelta(seconds=10), timedelta(seconds=20)])
    test = _duration_col(df_module, [timedelta(seconds=5), timedelta(seconds=25)])
    encoder = DurationEncoder(components=["total_seconds"], scaling="minmax")
    encoder.fit(train)
    out = encoder.transform(test)
    assert_allclose(sbd.to_numpy(sbd.col(out, "duration_total_seconds")), [0.0, 1.0])


def test_reject_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="does not have Duration dtype"):
        DurationEncoder().fit_transform(col)


def test_invalid_components_type():
    with pytest.raises(TypeError, match="components"):
        DurationEncoder(components=1)._check_params()
    with pytest.raises(TypeError, match="components"):
        DurationEncoder(components="days")._check_params()


def test_invalid_component_name():
    with pytest.raises(ValueError, match="Unrecognized component"):
        DurationEncoder(components=["total_seconds", "nope"])._check_params()


def test_invalid_resolution_handle_negative_scaling():
    with pytest.raises(ValueError, match="resolution"):
        DurationEncoder(resolution="week")._check_params()
    with pytest.raises(ValueError, match="handle_negative"):
        DurationEncoder(handle_negative="drop")._check_params()
    with pytest.raises(ValueError, match="scaling"):
        DurationEncoder(scaling="maxabs")._check_params()


def test_get_feature_names_out(df_module):
    col = _duration_col(df_module, [timedelta(days=1)])
    encoder = DurationEncoder(resolution="day").fit(col)
    assert encoder.get_feature_names_out() == [
        "duration_total_seconds",
        "duration_days",
        "duration_log1p_total_seconds",
    ]


def test_importable_from_skrub():
    import skrub

    assert skrub.DurationEncoder is DurationEncoder
