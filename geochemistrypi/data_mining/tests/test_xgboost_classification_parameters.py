import numpy as np
import pandas as pd
import pytest

from geochemistrypi.data_mining.model.classification import XGBoostClassification
from geochemistrypi.data_mining.model.func.algo_classification import _xgboost as prompts
from geochemistrypi.scientific_execution import ScientificExecutionContractError


def _answers(monkeypatch, values):
    monkeypatch.setattr(prompts, "num_input", lambda *_args: 3)
    monkeypatch.setattr(prompts, "float_input", lambda value, *_args: value)
    answers = iter(values)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))


@pytest.mark.parametrize("values,expected", [([""], {}), (["y", "", ""], {}), (["y", "0.2", ""], {"base_score": 0.2}), (["y", "", "2"], {"min_child_weight": 2.0})])
def test_classification_advanced_prompt_preserves_optional_semantics(monkeypatch, values, expected):
    _answers(monkeypatch, values)
    result = prompts.xgboost_manual_hyper_parameters(class_count=2)
    assert {name: result[name] for name in ("base_score", "min_child_weight") if name in result} == expected


def test_classification_binary_prompt_retries_invalid_values(monkeypatch):
    _answers(monkeypatch, ["invalid", "y", "nan", "1", "0", "0.2", "inf", "-1", "2"])
    result = prompts.xgboost_manual_hyper_parameters(class_count=2)
    assert result["base_score"] == 0.2
    assert result["min_child_weight"] == 2.0


def test_classification_structured_execution_adds_no_prompt(monkeypatch):
    _answers(monkeypatch, [])
    result = prompts.xgboost_manual_hyper_parameters(include_advanced=False)
    assert "base_score" not in result and "min_child_weight" not in result


@pytest.mark.parametrize("answers", [[""], ["y", "", ""], ["y", "0.2", ""], ["y", "", "2"]])
def test_optional_menu_values_reach_a_real_fitted_classifier(monkeypatch, answers):
    _answers(monkeypatch, answers)
    parameters = prompts.xgboost_manual_hyper_parameters(class_count=2)
    parameters["reg_alpha"] = parameters.pop("alpha")
    parameters["reg_lambda"] = parameters.pop("lambd")
    workflow = XGBoostClassification(n_jobs=1, **parameters)
    for name in ("base_score", "min_child_weight"):
        assert workflow.model.get_params()[name] == parameters.get(name)
    X = pd.DataFrame(np.random.RandomState(42).normal(size=(36, 3)))
    y = pd.DataFrame({"label": np.arange(len(X)) % 2})
    baseline_parameters = {name: value for name, value in parameters.items() if name not in ("base_score", "min_child_weight")}
    baseline = XGBoostClassification(n_jobs=1, **baseline_parameters)
    baseline.fit(X, y)
    workflow.fit(X, y)
    for name in ("base_score", "min_child_weight"):
        assert workflow.model.get_params()[name] == parameters.get(name, baseline.model.get_params()[name])
    if "base_score" not in parameters and "min_child_weight" not in parameters:
        np.testing.assert_array_equal(workflow.model.predict_proba(X), baseline.model.predict_proba(X))


@pytest.mark.parametrize("classes,base_score", [(2, 0.2), (3, -1.0), (3, 2.0)])
def test_real_classification_fit_uses_advanced_parameters(classes, base_score):
    X = pd.DataFrame(np.random.RandomState(42).normal(size=(36, 3)))
    y = pd.DataFrame({"label": np.arange(len(X)) % classes})
    workflow = XGBoostClassification(n_estimators=2, n_jobs=1, base_score=base_score, min_child_weight=2.0)
    workflow.fit(X, y)
    assert workflow.model.get_params()["base_score"] == base_score
    assert workflow.model.get_params()["min_child_weight"] == 2.0
    assert workflow.model.predict_proba(X).shape == (len(X), classes)


def test_invalid_binary_initial_score_is_rejected_before_fit(monkeypatch):
    workflow = XGBoostClassification(n_estimators=2, base_score=0.0)
    monkeypatch.setattr(workflow.model, "fit", lambda *_: pytest.fail("invalid parameters must not reach fit"))
    with pytest.raises(ScientificExecutionContractError, match="strictly between"):
        workflow.fit(pd.DataFrame({"x": range(8)}), pd.DataFrame({"y": [0, 1] * 4}))
