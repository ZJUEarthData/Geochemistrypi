from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import StandardScaler

from geochemistrypi.data_mining.data import inference
from geochemistrypi.data_mining.data.feature_engineering import FeatureConstructor
from geochemistrypi.data_mining.data.imputation import imputer
from geochemistrypi.data_mining.model.classification import ClassificationWorkflowBase, MLPClassification, RandomForestClassification
from geochemistrypi.data_mining.model.regression import MLPRegression, PolynomialRegression, RandomForestRegression


@pytest.fixture(autouse=True)
def isolated_scope():
    token = inference._supervised_preprocessing.set(None)
    yield
    inference._supervised_preprocessing.reset(token)


@pytest.fixture
def training():
    rng = np.random.RandomState(6)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"], index=range(100, 140))
    y = pd.DataFrame({"target": X.a * 3 + X.b})
    X.loc[100, "a"] = np.nan
    config = {"SimpleImputer": SimpleImputer().get_params(), "StandardScaler": StandardScaler().get_params(), "SelectKBest": SelectKBest(f_regression, k=2).get_params()}
    return X, y, config


def test_imputation_config_collection_does_not_fit(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Configuration collection must not fit")

    monkeypatch.setattr(SimpleImputer, "fit_transform", forbidden)
    config, result = imputer(pd.DataFrame({"x": [1.0, np.nan]}), "Mean Value", fit=False)
    assert result is None
    assert config["SimpleImputer"]["strategy"] == "mean"


def test_imputer_scaler_selector_only_fit_training_rows(training, monkeypatch):
    X, y, config = training
    state = inference.set_supervised_preprocessing(config, X, y)
    seen = []
    original = SelectKBest.fit

    def record(self, features, target=None):
        seen.append((np.asarray(features).copy(), np.asarray(target).copy()))
        return original(self, features, target)

    monkeypatch.setattr(SelectKBest, "fit", record)
    pipeline = inference.fit_training_transform_pipeline(config, X, y)
    expected = X.fillna(X.mean())
    np.testing.assert_allclose(pipeline.named_steps["simpleimputer"].statistics_, X.mean())
    np.testing.assert_allclose(pipeline.named_steps["standardscaler"].mean_, expected.mean())
    np.testing.assert_allclose(seen[0][0].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_array_equal(seen[0][1], y)
    assert state["trace"][0]["rows"] == list(X.index)
    before = joblib.hash(pipeline)
    holdout = pd.DataFrame([[1e9, np.nan, -1e9]], columns=X.columns, index=[900])
    assert inference.transform_feature_frame(pipeline, holdout).shape == (1, 2)
    assert joblib.hash(pipeline) == before
    with pytest.raises(ValueError, match="schema"):
        inference.transform_feature_frame(pipeline, holdout[["b", "a", "c"]])


def test_cv_clones_preprocessing_inside_each_fold(training):
    X, y, config = training
    state = inference.set_supervised_preprocessing(config, X, y)
    fitted = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(fitted, X)
    estimator, raw, targets = inference.cross_validation_inputs(RandomForestRegressor(n_estimators=2, random_state=0), transformed, y)
    result = cross_validate(estimator, raw, targets.values.ravel(), cv=KFold(4), return_estimator=True, error_score="raise")
    split_indices = list(KFold(4).split(X))
    for fitted_fold, (train, valid) in zip(result["estimator"], split_indices):
        recorder = fitted_fold.named_steps["fit_scope"]
        assert recorder.fit_row_ids_ == list(X.iloc[train].index)
        assert set(recorder.fit_row_ids_).isdisjoint(X.iloc[valid].index)
        np.testing.assert_allclose(fitted_fold.named_steps["simpleimputer"].statistics_, X.iloc[train].mean())
    assert len([trace for trace in state["trace"] if trace["scope"] == "cv_training"]) == 4


def test_saved_application_pipeline_reuses_exact_fit(training, monkeypatch, tmp_path):
    X, y, config = training
    inference.set_supervised_preprocessing(config, X, y)
    fitted = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(fitted, X)
    monkeypatch.setattr(inference, "save_text", lambda *args: None)
    saved = []

    def save(model, *args):
        saved.append(model)
        joblib.dump(model, tmp_path / "pipeline.joblib")

    monkeypatch.setattr(inference, "save_model", save)

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must never refit")

    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    _, replay = inference.build_transform_pipeline(config, {}, {}, SimpleNamespace(transformer_config={}), transformed, y, prefitted_transform_pipeline=fitted, pipeline_input_example=X.iloc[:1])
    assert replay is fitted
    assert saved == [fitted]
    restored = joblib.load(tmp_path / "pipeline.joblib")
    np.testing.assert_allclose(inference.transform_feature_frame(restored, X), transformed)


def test_application_uses_the_local_fitted_model_without_mlflow(training, monkeypatch, tmp_path):
    X, y, config = training
    inference.set_supervised_preprocessing(config, X, y)
    pipeline = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(pipeline, X)
    model = RandomForestRegressor(n_estimators=3, random_state=0).fit(transformed, y.values.ravel())
    joblib.dump(model, tmp_path / "Random Forest.joblib")
    monkeypatch.setenv("GEOPI_OUTPUT_ARTIFACTS_MODEL_PATH", str(tmp_path))
    monkeypatch.setattr(inference, "save_data", lambda *args: None)

    def forbidden(*args, **kwargs):
        pytest.fail("Application must reuse the fitted local artifact")

    monkeypatch.setattr(inference.mlflow.sklearn, "load_model", forbidden)
    before = joblib.hash(pipeline)
    result = inference.model_inference(X.iloc[:2], pd.Series(["A", "B"]), True, SimpleNamespace(model_name="Random Forest"), config, pipeline)
    np.testing.assert_allclose(result.iloc[:, 0], model.predict(transformed.iloc[:2]))
    assert before == joblib.hash(pipeline)


@pytest.mark.parametrize("workflow,classification", [(MLPClassification(), True), (MLPRegression(), False)])
def test_mlp_fit_never_passes_outer_holdout_to_candidate_search(workflow, classification, training, monkeypatch):
    X, y, config = training
    if classification:
        y = pd.DataFrame({"target": np.arange(len(X)) % 2}, index=X.index)
    inference.set_supervised_preprocessing(config, X, y)
    fitted = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(fitted, X)
    seen = {}

    class FinalModel:
        def fit(self, features, target):
            seen["final_rows"] = list(features.index)

    def tune(inner_X, valid_X, inner_y, valid_y):
        seen["inner"] = list(inner_X.index)
        seen["valid"] = list(valid_X.index)
        workflow.ray_best_model = FinalModel()

    monkeypatch.setattr(workflow, "ray_tune", tune)
    workflow.X_test = pd.DataFrame([[1e30] * 3], columns=X.columns, index=[999])
    workflow.y_test = pd.DataFrame({"target": [-999]}, index=[999])
    workflow.fit(transformed, y, True)
    assert set(seen["inner"]).isdisjoint(seen["valid"])
    assert set(seen["inner"] + seen["valid"]) == set(X.index)
    assert seen["final_rows"] == list(X.index)
    assert 999 not in seen["inner"] + seen["valid"]


def test_polynomial_model_replays_fitted_expansion(training, monkeypatch):
    X, y, config = training
    inference.set_supervised_preprocessing(config, X, y)
    fitted = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(fitted, X)
    model = PolynomialRegression(degree=2)
    poly_config, expanded, _ = model.poly(transformed, transformed.iloc[:2])
    monkeypatch.setattr(inference, "save_text", lambda *args: None)
    monkeypatch.setattr(inference, "save_model", lambda *args: None)
    run = SimpleNamespace(transformer_config=poly_config, reg_workflow=model)
    _, replay = inference.build_transform_pipeline(config, {}, {}, run, transformed, y, prefitted_transform_pipeline=fitted, pipeline_input_example=X.iloc[:1])
    np.testing.assert_allclose(replay.transform(X), expanded)
    cv_model, raw, _ = inference.cross_validation_inputs(clone(model.model), expanded, y)
    assert "polynomialfeatures" in cv_model.named_steps
    assert raw is inference._supervised_preprocessing.get()["X"]


@pytest.mark.parametrize("expression", ["mean(self.data['a'])", "self.data['target'] + 1"])
def test_supervised_feature_expressions_reject_cohort_or_target_dependencies(expression):
    builder = FeatureConstructor(pd.DataFrame({"a": [1], "target": [2]}), "name")
    builder.config = {"derived": expression}
    with pytest.raises(ValueError):
        builder.validate_supervised_features(["derived"], ["target"])


def test_quantile_label_mapping_requires_training_partition():
    y = pd.DataFrame({"target": np.arange(20)})
    with pytest.raises(ValueError, match="training-partition"):
        ClassificationWorkflowBase.customize_label(y, label_mapping={"type": "quantile", "num_classes": 2}, interactive=False, return_config=True, require_training_partition=True)


def test_scope_resets_on_error(training):
    @inference.supervised_preprocessing_scope
    def broken():
        inference.set_supervised_preprocessing(training[2], training[0], training[1])
        raise RuntimeError("synthetic")

    with pytest.raises(RuntimeError):
        broken()
    assert inference._supervised_preprocessing.get() is None


@pytest.mark.parametrize("classification", [True, False])
def test_real_flaml_search_and_refit_are_training_only(training, classification):
    X, y, config = training
    if classification:
        y = pd.DataFrame({"target": np.arange(len(X)) % 2}, index=X.index)
    state = inference.set_supervised_preprocessing(config, X, y)
    pipeline = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(pipeline, X)
    workflow = RandomForestClassification() if classification else RandomForestRegression()
    workflow.automl_max_iterations = 1
    workflow.fit(transformed, y, True)
    assert workflow.predict(transformed.iloc[:2], True).shape == (2,)
    assert workflow.auto_model.n_features_in_ == transformed.shape[1]
    assert workflow.auto_best_config
    inner = [trace for trace in state["trace"] if trace["scope"] == "automl_inner_training"]
    assert len(inner) == 1
    assert len(inner[0]["rows"]) == 32
    assert set(inner[0]["rows"]) < set(X.index)


def test_multioutput_flaml_refits_each_target(training):
    X, y, config = training
    y["second"] = y["target"] * 2 + 1
    config.pop("SelectKBest")
    inference.set_supervised_preprocessing(config, X, y)
    pipeline = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(pipeline, X)
    workflow = RandomForestRegression()
    workflow.automl_max_iterations = 1
    workflow.fit(transformed, y, True)
    assert workflow.predict(transformed.iloc[:2], True).shape == (2, 2)
    assert len(workflow.auto_model.estimators_) == 2
    assert len(workflow.auto_best_config["best_config_per_output"]) == 2


@pytest.mark.parametrize("classification", [True, False])
def test_real_mlp_search_refits_all_outer_training_rows(training, classification):
    X, y, config = training
    if classification:
        y = pd.DataFrame({"target": np.arange(len(X)) % 2}, index=X.index)
    state = inference.set_supervised_preprocessing(config, X, y)
    pipeline = inference.fit_training_transform_pipeline(config, X, y)
    transformed = inference.transform_feature_frame(pipeline, X)
    workflow = MLPClassification() if classification else MLPRegression()
    workflow.fit(transformed, y, True)
    assert workflow.predict(transformed.iloc[:2], True).shape == (2,)
    assert workflow.ray_best_model.n_features_in_ == transformed.shape[1]
    assert any(item["scope"] == "automl_inner_training" for item in state["trace"])
