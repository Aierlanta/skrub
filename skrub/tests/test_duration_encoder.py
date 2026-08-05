from datetime import timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skrub import DurationEncoder, TableVectorizer
from skrub import _dataframe as sbd
from skrub import selectors as s
from skrub.core import RejectColumn


def _duration_col(df_module, name, values):
    return df_module.make_column(name, values)


def test_basic_extraction(df_module):
    col = _duration_col(
        df_module,
        "delay",
        [
            timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5),
            None,
            timedelta(hours=3, minutes=30),
        ],
    )
    enc = DurationEncoder(resolution="microsecond")
    out = enc.fit_transform(col)

    assert enc.resolution_ == "microsecond"
    assert enc.components_ == [
        "total_seconds",
        "days",
        "hours",
        "minutes",
        "seconds",
        "microseconds",
        "log1p_total_seconds",
    ]
    assert enc.get_feature_names_out() == [
        "delay_total_seconds",
        "delay_days",
        "delay_hours",
        "delay_minutes",
        "delay_seconds",
        "delay_microseconds",
        "delay_log1p_total_seconds",
    ]

    expected_total = np.array(
        [
            1 * 86400 + 2 * 3600 + 3 * 60 + 4 + 5e-6,
            np.nan,
            3 * 3600 + 30 * 60,
        ],
        dtype=np.float32,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_total_seconds")),
        expected_total,
        equal_nan=True,
        rtol=1e-6,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_days")),
        np.array([1.0, np.nan, 0.0], dtype=np.float32),
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_hours")),
        np.array([2.0, np.nan, 3.0], dtype=np.float32),
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_minutes")),
        np.array([3.0, np.nan, 30.0], dtype=np.float32),
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_seconds")),
        np.array([4.0, np.nan, 0.0], dtype=np.float32),
        equal_nan=True,
    )
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "delay_microseconds")),
        np.array([5.0, np.nan, 0.0], dtype=np.float32),
        equal_nan=True,
        atol=1e-3,
    )
    # Nulls propagate to every output column.
    nulls = sbd.to_numpy(sbd.is_null(sbd.col(out, "delay_total_seconds")))
    assert_array_equal(nulls, [False, True, False])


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
def test_resolution_component_lists(df_module, resolution, components):
    col = _duration_col(df_module, "d", [timedelta(days=1, hours=2)])
    enc = DurationEncoder(resolution=resolution).fit(col)
    assert enc.components_ == components
    assert enc.resolution_ == resolution


def test_auto_resolution(df_module):
    whole_days = _duration_col(
        df_module, "d", [timedelta(days=1), timedelta(days=2)]
    )
    assert DurationEncoder().fit(whole_days).resolution_ == "day"

    whole_hours = _duration_col(
        df_module, "d", [timedelta(hours=1), timedelta(hours=5)]
    )
    assert DurationEncoder().fit(whole_hours).resolution_ == "hour"

    whole_minutes = _duration_col(
        df_module, "d", [timedelta(minutes=1), timedelta(minutes=90)]
    )
    assert DurationEncoder().fit(whole_minutes).resolution_ == "minute"

    whole_seconds = _duration_col(
        df_module, "d", [timedelta(seconds=1), timedelta(seconds=90)]
    )
    assert DurationEncoder().fit(whole_seconds).resolution_ == "second"

    with_micros = _duration_col(
        df_module, "d", [timedelta(microseconds=1), timedelta(seconds=1)]
    )
    assert DurationEncoder().fit(with_micros).resolution_ == "microsecond"

    all_null = _duration_col(df_module, "d", [None, None])
    if df_module.name == "pandas":
        all_null = all_null.astype("timedelta64[ns]")
    else:
        import polars as pl

        all_null = all_null.cast(pl.Duration)
    assert DurationEncoder().fit(all_null).resolution_ == "minute"


def test_explicit_components_ignores_resolution(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1, hours=5)])
    enc = DurationEncoder(
        components=["days", "sin_of_day", "cos_of_day"],
        resolution="microsecond",
    ).fit(col)
    assert enc.resolution_ is None
    assert enc.components_ == ["days", "sin_of_day", "cos_of_day"]
    out = enc.transform(col)
    assert sbd.column_names(out) == ["d_days", "d_sin_of_day", "d_cos_of_day"]


def test_cyclical_not_in_auto(df_module):
    col = _duration_col(df_module, "d", [timedelta(hours=6)])
    enc = DurationEncoder(resolution="hour").fit(col)
    assert "sin_of_day" not in enc.components_
    assert "cos_of_day" not in enc.components_


def test_sin_cos_of_day(df_module):
    col = _duration_col(df_module, "d", [timedelta(hours=6)])
    enc = DurationEncoder(components=["sin_of_day", "cos_of_day"])
    out = enc.fit_transform(col)
    # 6 hours = quarter day → sin=1, cos=0
    assert_allclose(sbd.to_numpy(sbd.col(out, "d_sin_of_day")), [1.0], atol=1e-6)
    assert_allclose(sbd.to_numpy(sbd.col(out, "d_cos_of_day")), [0.0], atol=1e-6)


def test_handle_negative(df_module):
    col = _duration_col(df_module, "d", [timedelta(hours=-2), timedelta(hours=2)])

    keep = DurationEncoder(
        components=["total_seconds"], handle_negative="keep"
    ).fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(keep, "d_total_seconds")), [-7200.0, 7200.0]
    )

    clipped = DurationEncoder(
        components=["total_seconds"], handle_negative="clip"
    ).fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(clipped, "d_total_seconds")), [0.0, 7200.0]
    )

    absolute = DurationEncoder(
        components=["total_seconds"], handle_negative="abs"
    ).fit_transform(col)
    assert_allclose(
        sbd.to_numpy(sbd.col(absolute, "d_total_seconds")), [7200.0, 7200.0]
    )


def test_rejects_non_duration(df_module):
    col = df_module.make_column("x", [1, 2, 3])
    with pytest.raises(RejectColumn, match="does not have Duration dtype"):
        DurationEncoder().fit_transform(col)


def test_components_type_errors(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    with pytest.raises(TypeError, match="list/tuple of strings"):
        DurationEncoder(components=3).fit(col)


def test_components_value_error(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    with pytest.raises(ValueError, match="Unrecognized component"):
        DurationEncoder(components=["days", "not_a_component"]).fit(col)


@pytest.mark.parametrize("scaling", ["minmax", "standard", "robust"])
def test_scaling(df_module, scaling):
    col = _duration_col(
        df_module,
        "d",
        [timedelta(hours=1), timedelta(hours=2), timedelta(hours=3)],
    )
    enc = DurationEncoder(components=["total_seconds"], scaling=scaling)
    out = enc.fit_transform(col)
    assert hasattr(enc, "scaling_params_")
    assert "total_seconds" in enc.scaling_params_
    values = sbd.to_numpy(sbd.col(out, "d_total_seconds"))
    if scaling == "minmax":
        assert_allclose(values, [0.0, 0.5, 1.0], atol=1e-6)
    elif scaling == "standard":
        assert_allclose(values.mean(), 0.0, atol=1e-6)
        assert_allclose(values.std(), 1.0, atol=1e-6)
    elif scaling == "robust":
        # median of [3600,7200,10800] is 7200; IQR is 7200
        assert_allclose(values, [-0.5, 0.0, 0.5], atol=1e-6)


def test_scaling_constant_column(df_module):
    col = _duration_col(
        df_module, "d", [timedelta(hours=1), timedelta(hours=1)]
    )
    for scaling in ("minmax", "standard", "robust"):
        enc = DurationEncoder(components=["total_seconds"], scaling=scaling)
        out = enc.fit_transform(col)
        assert_allclose(
            sbd.to_numpy(sbd.col(out, "d_total_seconds")), [0.0, 0.0]
        )


def test_minmax_clips_unseen(df_module):
    train = _duration_col(
        df_module, "d", [timedelta(hours=1), timedelta(hours=2)]
    )
    test = _duration_col(
        df_module, "d", [timedelta(hours=0), timedelta(hours=3)]
    )
    enc = DurationEncoder(components=["total_seconds"], scaling="minmax")
    enc.fit(train)
    out = enc.transform(test)
    assert_allclose(
        sbd.to_numpy(sbd.col(out, "d_total_seconds")), [0.0, 1.0], atol=1e-6
    )


def test_no_scaling_params_by_default(df_module):
    col = _duration_col(df_module, "d", [timedelta(days=1)])
    enc = DurationEncoder(components=["total_seconds"]).fit(col)
    assert not hasattr(enc, "scaling_params_")


def test_duration_selector(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [timedelta(hours=1), timedelta(days=1)],
            "amount": [1.0, 2.0],
            "label": ["a", "b"],
        }
    )
    assert s.duration().expand(df) == ["delay"]
    assert sbd.column_names(s.select(df, s.duration())) == ["delay"]


def test_table_vectorizer_routes_duration(df_module):
    df = df_module.make_dataframe(
        {
            "delay": [
                timedelta(days=1, hours=2),
                timedelta(hours=3),
                timedelta(minutes=30),
                timedelta(seconds=10),
            ],
            "x": [1.0, 2.0, 3.0, 4.0],
        }
    )
    tv = TableVectorizer()
    out = tv.fit_transform(df)
    assert "delay" in tv.kind_to_columns_["duration"]
    assert isinstance(tv.transformers_["delay"], DurationEncoder)
    delay_outputs = tv.input_to_outputs_["delay"]
    assert any(name.endswith("_total_seconds") for name in delay_outputs)
    assert "x" in sbd.column_names(out)


def test_fit_transform_equiv(df_module, use_fit_transform):
    col = _duration_col(
        df_module,
        "d",
        [timedelta(days=1, hours=2), None, timedelta(minutes=30)],
    )
    enc = DurationEncoder(resolution="minute")
    if use_fit_transform:
        out = enc.fit_transform(col)
    else:
        out = enc.fit(col).transform(col)
    assert sbd.column_names(out) == enc.get_feature_names_out()


def test_importable_from_skrub():
    import skrub

    assert skrub.DurationEncoder is DurationEncoder
