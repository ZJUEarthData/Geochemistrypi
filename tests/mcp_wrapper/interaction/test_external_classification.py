import json
import sys
from pathlib import Path

import pytest
from geochemistrypi_mcp.api.schemas import ClassificationRequest
from geochemistrypi_mcp.planning.interaction_plan import AnalysisPlanCompiler
from geochemistrypi_mcp.planning.scientific_contract import assess_scientific_compatibility, planned_artifact_requirements


def _request(tmp_path, classes, external=False):
    training = tmp_path / "training.csv"
    training.write_text("SampleID,F1,F2,Label\n" + "".join(f"T{i},{i+1},{i%3+0.5},{classes[i%len(classes)]}\n" for i in range(40)), encoding="utf-8")
    values = dict(
        training_dataset_path=training,
        experiment_name="External Classification",
        run_name="SVM",
        identifier_column="SampleID",
        feature_columns=("F1", "F2"),
        target_column="Label",
        model={"type": "support_vector_machine"},
    )
    if external:
        evaluation = tmp_path / "evaluation.csv"
        evaluation.write_text("SampleID,F1,F2,Label\n" + "".join(f"E{i},{i+1},{i%3+0.5},{classes[i%len(classes)]}\n" for i in range(12)), encoding="utf-8")
        values["evaluation"] = {"mode": "external_labeled", "evaluation_dataset_path": evaluation}
    return ClassificationRequest(**values)


@pytest.mark.parametrize("classes", [("A", "B"), ("A", "B", "C")])
def test_classification_artifact_requirements_follow_final_class_count(tmp_path, classes):
    request = _request(tmp_path, classes)
    plan = AnalysisPlanCompiler().compile(request, Path(sys.executable))
    paths = "\n".join(plan.expected_output_relative_paths)
    assert ("ROC Curve - Probabilities.xlsx" in paths) == (len(classes) == 2)
    assert ("Precision-Recall vs. Threshold" in paths) == (len(classes) == 2)
    assert ("Skipped Binary Plots" in paths) == (len(classes) > 2)
    assert "Confusion Matrix" in paths and "Y Test Predict Decoded" in paths
    if len(classes) > 2:
        notice = next(item for item in planned_artifact_requirements(request, plan) if "Skipped Binary Plots" in item.expected_relative_path)
        assert notice.media_types == ("text/plain",)


def test_external_classification_has_full_training_scope_and_explicit_evaluation(tmp_path):
    request = _request(tmp_path, ("A", "B", "C"), external=True)
    plan = AnalysisPlanCompiler().compile(request, Path(sys.executable))
    contract = json.loads(plan.scientific_execution_contract_json)
    assert contract["evaluation_mode"] == "external_labeled"
    assert contract["external_evaluation_target_columns"] == ["Label"]
    assert contract["split_seed"] is None and contract["split_strategy"] is None
    steps = {step.id for step in plan.steps}
    assert "default_test_ratio" not in steps
    assert "continue_after_external_training_scope" in steps
    paths = "\n".join(plan.expected_output_relative_paths)
    assert "External Evaluation Membership.xlsx" in paths
    assert "Cross Validation" not in paths
    assessment = assess_scientific_compatibility(request, plan, planned_artifact_requirements(request, plan))
    assert not assessment.blocking_issues


def test_external_classification_does_not_require_an_internal_stratified_split(tmp_path):
    request = _request(tmp_path, ("A", "B", "C"), external=True)
    request.training_dataset_path.write_text("SampleID,F1,F2,Label\nT1,1,2,A\nT2,2,3,B\nT3,3,4,C\n", encoding="utf-8")
    plan = AnalysisPlanCompiler().compile(request, Path(sys.executable))
    assert "default_test_ratio" not in {step.id for step in plan.steps}
    holdout = request.model_copy(update={"evaluation": request.evaluation.model_copy(update={"mode": "holdout", "evaluation_dataset_path": None})})
    from geochemistrypi_mcp.planning.interaction_plan import PlanCompilationError

    with pytest.raises(PlanCompilationError, match="at least 2"):
        AnalysisPlanCompiler().compile(holdout, Path(sys.executable))
