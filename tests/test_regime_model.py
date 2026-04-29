import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_macro():
    np.random.seed(42)
    n = 120
    idx = pd.date_range("2010-01-31", periods=n, freq="ME")
    return pd.DataFrame({
        "UNRATE": np.random.uniform(3, 12, n),
        "CPIAUCSL": np.random.uniform(200, 310, n),
        "GDP": np.random.uniform(18000, 26000, n),
        "T10Y2Y": np.random.uniform(-1.5, 3.0, n),
        "VIXCLS": np.random.uniform(10, 60, n),
        "NAPM": np.random.uniform(40, 65, n),
    }, index=idx)


def test_build_features_drops_nans(synthetic_macro):
    from regime_model import build_features
    features = build_features(synthetic_macro)
    assert not features.isnull().any().any()
    assert "UNRATE" in features.columns
    assert "CPI_YOY" in features.columns
    assert "GDP_QOQ" in features.columns


def test_build_features_fewer_rows_than_input(synthetic_macro):
    from regime_model import build_features
    features = build_features(synthetic_macro)
    assert len(features) < len(synthetic_macro)


def test_fit_regime_model_returns_series(tmp_path, synthetic_macro):
    from regime_model import fit_regime_model
    result = fit_regime_model(synthetic_macro, model_dir=str(tmp_path))
    assert isinstance(result, pd.Series)
    assert result.name == "regime"


def test_fit_regime_model_three_unique_labels(tmp_path, synthetic_macro):
    from regime_model import fit_regime_model
    result = fit_regime_model(synthetic_macro, model_dir=str(tmp_path))
    unique = set(result.unique())
    assert unique == {0, 1, 2}


def test_fit_regime_model_integer_labels(tmp_path, synthetic_macro):
    from regime_model import fit_regime_model
    result = fit_regime_model(synthetic_macro, model_dir=str(tmp_path))
    assert result.dtype == int


def test_model_serializes_and_predicts_consistently(tmp_path, synthetic_macro):
    from regime_model import fit_regime_model, predict_regimes
    labels_fit = fit_regime_model(synthetic_macro, model_dir=str(tmp_path))
    labels_predict = predict_regimes(synthetic_macro, model_dir=str(tmp_path))
    pd.testing.assert_series_equal(labels_fit, labels_predict)


def test_predict_regimes_fits_if_no_model(tmp_path, synthetic_macro):
    from regime_model import predict_regimes
    result = predict_regimes(synthetic_macro, model_dir=str(tmp_path))
    assert isinstance(result, pd.Series)
    assert len(result) > 0
