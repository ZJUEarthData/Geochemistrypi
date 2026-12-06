import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from geochemistrypi.data_mining.model.classification import ClassificationWorkflowBase
from geochemistrypi.data_mining.model.func.algo_classification._traceability import encode_external_targets
from geochemistrypi.data_mining.plot import statistic_plot
from geochemistrypi.scientific_execution import ScientificExecutionContract, ScientificExecutionContractError


def test_log_histogram_preserves_input_and_handles_out_of_domain_columns(monkeypatch):
    data = pd.DataFrame({"mixed": [-2.0, -1.0, 0.0, 2.0], "invalid": [np.nan, np.inf, -np.inf, -3.0]})
    original = data.copy(deep=True)
    saved = {}
    monkeypatch.setattr(statistic_plot, "save_fig", lambda *args: None)
    monkeypatch.setattr(statistic_plot, "save_data", lambda frame, *args: saved.update(frame=frame.copy()))
    statistic_plot.log_distribution_plot(data.columns, data, "SampleID")
    pd.testing.assert_frame_equal(data, original)
    assert saved["frame"].mixed.iloc[:2].isna().all()
    np.testing.assert_allclose(saved["frame"].mixed.iloc[2:], np.log1p([0.0, 2.0]))
    assert saved["frame"].invalid.isna().all()
    statistic_plot.plt.close("all")


@pytest.mark.parametrize("mapping", [None, {"type": "dict", "mapping": {"a": "basalt", "b": "granite"}}, {"type": "interval", "bins": [-np.inf, 1.5, np.inf], "labels": ["low", "high"]}])
def test_external_labels_reuse_training_definition(mapping):
    raw = pd.DataFrame({"Label": [1, 2, 1, 2] if mapping is None or mapping["type"] == "interval" else ["a", "b", "a", "b"]})
    encoded, config = ClassificationWorkflowBase.customize_label(raw, label_mapping=mapping, interactive=False, return_config=True)
    actual = raw.iloc[[3, 0]].copy()
    result = encode_external_targets(actual, config)
    pd.testing.assert_frame_equal(result, encoded.iloc[[3, 0]])
    invalid = actual.copy()
    invalid.iloc[0, 0] = "unseen"
    if mapping is None or mapping["type"] == "dict":
        with pytest.raises(ValueError, match="training"):
            encode_external_targets(invalid, config)


def test_external_label_encoding_preserves_semantic_types():
    config = {
        "target_column": "Label",
        "strategy": "encode_original",
        "typed_label_records": [{"semantic_label": {"type": "integer", "value": 1}, "encoded_label": 0}, {"semantic_label": {"type": "string", "value": "1"}, "encoded_label": 1}],
    }
    result = encode_external_targets(pd.DataFrame({"Label": pd.Series([1, "1"], dtype=object)}), config)
    assert result.Label.tolist() == [0, 1]


def test_external_classification_contract_and_cv_scope(tmp_path, monkeypatch):
    from geochemistrypi.data_mining.model import classification

    value = {
        "schema_version": 4,
        "workflow_family": "supervised_learning",
        "workflow_mode": "classification",
        "method": "support_vector_machine",
        "split_seed": None,
        "split_strategy": None,
        "model_seed": 123,
        "cross_validation_folds": 10,
        "evaluation_mode": "external_labeled",
        "confusion_matrix_normalization": "true",
        "external_evaluation_identifier_column": "SampleID",
        "external_evaluation_target_columns": ["Label"],
        "target_transformations": {},
        "classification_metric_average": "weighted",
        "classification_positive_label": None,
        "model_parameters": {},
    }
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    contract = ScientificExecutionContract.load(path)
    assert contract.workflow_mode == "classification"
    from jsonschema import Draft202012Validator

    from geochemistrypi.scientific_config import scientific_execution_json_schema

    schema = Draft202012Validator(scientific_execution_json_schema())
    schema.validate(value)
    invalid_holdout = dict(value, evaluation_mode="internal_holdout", external_evaluation_target_columns=[], external_evaluation_identifier_column=None)
    assert not schema.is_valid(invalid_holdout)
    monkeypatch.setattr(classification, "active_scientific_execution", lambda: contract)
    monkeypatch.setattr(classification, "cross_validation", lambda *args, **kwargs: pytest.fail("External evaluation must not refit a CV diagnostic."))
    ClassificationWorkflowBase._cross_validation(SimpleNamespace(), pd.DataFrame(), pd.DataFrame(), "CV", "weighted", 10, "SVM", str(tmp_path))
    value["external_evaluation_target_columns"] = ["Label", "Other"]
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ScientificExecutionContractError, match="exactly one"):
        ScientificExecutionContract.load(path)
