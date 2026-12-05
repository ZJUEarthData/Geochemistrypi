from __future__ import annotations

from geochemistrypi.data_mining.model.func.algo_regression import _xgboost as prompts
from geochemistrypi.data_mining.model.regression import XGBoostRegression
from geochemistrypi.data_mining.process.regress import _xgboost_constructor_parameters


def _mock_legacy_answers(monkeypatch) -> None:
    monkeypatch.setattr(prompts, "num_input", lambda *_args, **_kwargs: 890 if "Estimator" in _args[-1] else 19)
    monkeypatch.setattr(prompts, "float_input", lambda default, *_args, **_kwargs: default)


def test_advanced_cli_prompt_can_be_skipped_and_keeps_legacy_constructor_values(monkeypatch) -> None:
    _mock_legacy_answers(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "")

    answers = prompts.xgboost_manual_hyper_parameters()
    constructor = _xgboost_constructor_parameters(answers)

    assert set(answers) == {
        "n_estimators",
        "learning_rate",
        "max_depth",
        "subsample",
        "colsample_bytree",
        "alpha",
        "lambd",
    }
    assert "base_score" not in constructor
    assert "min_child_weight" not in constructor
    assert constructor["n_estimators"] == 890
    assert constructor["max_depth"] == 19
    model = XGBoostRegression(**constructor).model.get_params(deep=False)
    assert model["base_score"] is None
    assert model["min_child_weight"] is None


def test_advanced_cli_prompt_maps_paper_parameters_to_xgboost_constructor(monkeypatch) -> None:
    _mock_legacy_answers(monkeypatch)
    answers = iter(("y", "0.2", "130"))
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    parsed = prompts.xgboost_manual_hyper_parameters()
    constructor = _xgboost_constructor_parameters(parsed)
    estimator = XGBoostRegression(**constructor).model

    assert constructor["base_score"] == 0.2
    assert constructor["min_child_weight"] == 130.0
    assert estimator.get_params(deep=False)["base_score"] == 0.2
    assert estimator.get_params(deep=False)["min_child_weight"] == 130.0


def test_advanced_cli_prompt_rejects_nonfinite_base_score_and_negative_child_weight(monkeypatch) -> None:
    _mock_legacy_answers(monkeypatch)
    answers = iter(("y", "nan", "0.2", "-1", "130"))
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    parsed = prompts.xgboost_manual_hyper_parameters()
    constructor = _xgboost_constructor_parameters(parsed)

    assert constructor["base_score"] == 0.2
    assert constructor["min_child_weight"] == 130.0


def test_scientific_plan_prompt_suppression_preserves_existing_interaction_contract(monkeypatch) -> None:
    _mock_legacy_answers(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _prompt="": (_ for _ in ()).throw(AssertionError("MCP must not receive the new interactive prompt")))

    answers = prompts.xgboost_manual_hyper_parameters(include_advanced=False)

    assert "base_score" not in answers
    assert "min_child_weight" not in answers
