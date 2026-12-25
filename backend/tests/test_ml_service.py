import numpy as np
import pytest
from app.services.ml_service import preprocess_trace, train_model, load_model


def test_preprocess_trace_returns_finite_dff():
    t = np.arange(0, 10, 0.1)
    y = np.ones_like(t) * 100
    y[(t >= 5) & (t <= 6)] += 20
    config = {"baseline_method": "pre_stimulus_mean", "pre_stimulus_s": 1.0,
              "baseline_percentile": 20, "baseline_window_s": 1.0,
              "detrend": False, "smoothing_window_frames": 1,
              "normalization": "none"}
    result = preprocess_trace(t, y, [{"start_s": 5.0}], config)
    assert np.isfinite(result).all()
    assert result.max() == pytest.approx(0.2, abs=1e-6)


def test_train_model_saves_group_aware_artifact(tmp_path):
    rows = []
    for trial in range(24):
        for roi in range(2):
            power = 1.0 + trial * 0.1
            freq = 5.0 + (trial % 7)
            rows.append({"wavelength_nm": 470.0, "power_mw": power,
                         "frequency_hz": freq, "pulse_width_ms": 5.0,
                         "duration_s": 1.0 + trial * 0.02,
                         "target_dff": 0.02 * power + 0.001 * freq + roi * 0.001,
                         "group_id": str(trial)})
    artifact = tmp_path / "model.joblib"
    metrics, observed, predicted, importances = train_model(
        rows, "random_forest", {"n_estimators": 20}, 0.2, 42, 3, artifact
    )
    model, features = load_model(artifact)
    assert artifact.exists()
    assert metrics["grouped_split"] is True
    assert "wavelength_nm" not in features  # constant covariate excluded
    assert len(observed) == len(predicted)
    assert model.predict([[2.0, 8.0, 1.2]])[0] == pytest.approx(model.predict([[2.0, 8.0, 1.2]])[0])


def test_train_model_rejects_insufficient_independent_features(tmp_path):
    rows = [{"wavelength_nm": 470, "power_mw": 1, "frequency_hz": 5,
             "pulse_width_ms": 5, "duration_s": 1, "target_dff": i * 0.01}
            for i in range(20)]
    with pytest.raises(ValueError, match="two stimulation parameters"):
        train_model(rows, "random_forest", {}, 0.2, 42, 3, tmp_path / "bad.joblib")

@pytest.mark.parametrize("algorithm", ["svr", "gradient_boosting"])
def test_other_regressors_train_and_predict(tmp_path, algorithm):
    rows = []
    for trial in range(24):
        for roi in range(2):
            p = 1 + trial * 0.1
            f = 3 + (trial % 8)
            rows.append({"wavelength_nm": 470.0, "power_mw": p,
                         "frequency_hz": f, "pulse_width_ms": 4.0,
                         "duration_s": 0.5 + trial * 0.03,
                         "target_dff": 0.01 * p + 0.002 * f + roi * 0.001,
                         "group_id": str(trial)})
    artifact = tmp_path / f"{algorithm}.joblib"
    train_model(rows, algorithm, {}, 0.2, 7, 3, artifact)
    model, features = load_model(artifact)
    assert len(features) == 3
    assert np.isfinite(model.predict([[1.5, 5.0, 0.8]])[0])
