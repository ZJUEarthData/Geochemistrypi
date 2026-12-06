import json
import sys
from pathlib import Path

import pytest
from geochemistrypi_mcp.api.schemas import ClassificationRequest, XGBoostSettings
from geochemistrypi_mcp.planning.interaction_plan import AnalysisPlanCompiler, PlanCompilationError
from geochemistrypi_mcp.runtime.runs import _validation_request_value


def _request(tmp_path, classes=2, **model):
    path = tmp_path / "training.csv"
    path.write_text("ID,F1,F2,Label\n" + "".join(f"T{i},{i/10},{i%3},{i%classes}\n" for i in range(60)), encoding="utf-8")
    return ClassificationRequest(
        training_dataset_path=path, experiment_name="Advanced", run_name="XGB", identifier_column="ID", feature_columns=("F1", "F2"), target_column="Label", model={"type": "xgboost", **model}
    )


@pytest.mark.parametrize("classes,base_score", [(2, 0.2), (3, -1.0), (3, 2.0)])
def test_advanced_classification_parameters_bind_without_new_prompt(tmp_path, classes, base_score):
    request = _request(tmp_path, classes, base_score=base_score, minimum_child_weight=2.0)
    plan = AnalysisPlanCompiler().compile(request, Path(sys.executable))
    parameters = json.loads(plan.scientific_execution_contract_json)["model_parameters"]
    assert parameters["base_score"] == base_score
    assert parameters["min_child_weight"] == 2.0
    legacy = AnalysisPlanCompiler().compile(_request(tmp_path, classes), Path(sys.executable))
    assert plan.steps == legacy.steps


def test_omitted_fields_preserve_legacy_request_and_native_parameters(tmp_path):
    request = _request(tmp_path)
    value = _validation_request_value(request)
    assert "base_score" not in value["model"] and "minimum_child_weight" not in value["model"]
    restored = ClassificationRequest.model_validate(value)
    assert _validation_request_value(restored) == value
    plan = AnalysisPlanCompiler().compile(request, Path(sys.executable))
    parameters = json.loads(plan.scientific_execution_contract_json)["model_parameters"]
    assert "base_score" not in parameters and "min_child_weight" not in parameters


@pytest.mark.parametrize("value", [0.0, 1.0, -1.0, 2.0])
def test_automatic_binary_objective_rejects_invalid_initial_score_before_execution(tmp_path, value):
    with pytest.raises(PlanCompilationError, match="strictly between"):
        AnalysisPlanCompiler().compile(_request(tmp_path, base_score=value), Path(sys.executable))


@pytest.mark.parametrize("field,value", [("base_score", float("nan")), ("base_score", float("inf")), ("base_score", True), ("minimum_child_weight", -1.0), ("minimum_child_weight", float("inf"))])
def test_schema_rejects_invalid_advanced_values(field, value):
    with pytest.raises(ValueError):
        XGBoostSettings(**{field: value})


@pytest.mark.parametrize("field,value", [("base_score", 0.2), ("minimum_child_weight", 2.0)])
def test_automl_still_rejects_explicit_advanced_parameters(tmp_path, field, value):
    request = _request(tmp_path)
    with pytest.raises(ValueError, match="manual model settings are not used"):
        ClassificationRequest.model_validate({**request.model_dump(), "tuning": "automl", "model": {"type": "xgboost", field: value}})
