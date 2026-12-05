"""Guard empty imputation acknowledgements across eager and deferred CLI versions."""
import sys
from pathlib import Path

import pytest
from geochemistrypi_mcp import AnalysisPlanCompiler, ClassificationRequest, RegressionRequest


@pytest.mark.parametrize("request_type", [ClassificationRequest, RegressionRequest])
def test_imputation_acknowledgements_preserve_public_request_semantics(tmp_path, request_type):
    dataset = tmp_path / "synthetic.csv"
    dataset.write_text("SampleID,F1,F2,Target\n" + "\n".join(f"S-{i},{i},{'' if i == 2 else i + 1},{i % 2}" for i in range(20)) + "\n", encoding="utf-8")
    request = request_type(
        training_dataset_path=dataset,
        experiment_name="A03 Prompt Compatibility",
        run_name="Synthetic",
        identifier_column="SampleID",
        feature_columns=("F1", "F2"),
        target_column="Target",
        missing_values={"method": "impute", "strategy": "mean"},
    )
    plan = AnalysisPlanCompiler().compile(request, cli_executable=Path(sys.executable))
    steps = {step.id: step for step in plan.steps}
    for name in ("continue_after_imputation", "continue_after_imputation_statistics"):
        assert steps[name].response == ""
        assert len(steps[name].output_anchors) == 1
        assert "Press Enter" in steps[name].output_anchors[0]
    assert steps["imputation_method"].response == "1"
