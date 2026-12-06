# -*- coding: utf-8 -*-
import os
from typing import Any, Dict, Optional

import pandas as pd
from multipledispatch import dispatch

from ...scientific_execution import active_scientific_execution, resolve_classification_metric_configuration, save_scientific_execution_attestation
from ..constants import MLFLOW_ARTIFACT_DATA_PATH
from ..model.classification import (
    AdaBoostClassification,
    ClassificationWorkflowBase,
    DecisionTreeClassification,
    ExtraTreesClassification,
    GradientBoostingClassification,
    KNNClassification,
    LogisticRegressionClassification,
    MLPClassification,
    RandomForestClassification,
    SGDClassification,
    SVMClassification,
    XGBoostClassification,
)
from ..model.func.algo_classification._traceability import save_class_counts, save_decoded_predictions, save_target_transform_configuration
from ._base import ModelSelectionBase


class ClassificationModelSelection(ModelSelectionBase):
    """Simulate the normal way of training classification algorithms."""

    def __init__(
        self,
        model_name: str,
        transformer_config: Optional[Dict[str, Any]] = None,
        label_config: Optional[Dict[str, Any]] = None,
        labels_already_customized: bool = False,
        metric_average: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.clf_workflow = ClassificationWorkflowBase()
        self.transformer_config = transformer_config or {}
        self.label_config = label_config
        self.labels_already_customized = labels_already_customized
        self.metric_average = metric_average
        self.scientific_execution = active_scientific_execution()

    def _constructor_parameters(
        self,
        method: str,
        legacy: Dict[str, Any],
        *,
        class_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self.scientific_execution is None:
            return legacy
        return self.scientific_execution.constructor_parameters(
            method,
            legacy,
            workflow_family="supervised_learning",
            workflow_mode="classification",
            class_count=class_count,
        )

    def _attach_label_config(self) -> None:
        requested_average = self.metric_average or "auto"
        requested_positive_label = None
        if self.scientific_execution is not None:
            requested_average = self.scientific_execution.classification_metric_average
            requested_positive_label = self.scientific_execution.classification_positive_label
        self.metric_configuration = resolve_classification_metric_configuration(
            self.label_config or {},
            requested_average=requested_average,
            requested_positive_label=requested_positive_label,
        )
        self.clf_workflow.label_config = self.label_config
        self.clf_workflow.metric_average = self.metric_configuration["effective_average"]
        self.clf_workflow.metric_configuration = self.metric_configuration

    @dispatch(object, object, object, object, object, object, object, object, object)
    def activate(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.DataFrame,
        y_test: pd.DataFrame,
        name_train: pd.Series,
        name_test: pd.Series,
        name_all: pd.Series,
    ) -> None:
        """Train by Scikit-learn framework."""
        local_path = os.getenv("GEOPI_OUTPUT_ARTIFACTS_DATA_PATH") or "./output"
        mlflow_path = MLFLOW_ARTIFACT_DATA_PATH or "./mlflow_output"
        os.makedirs(local_path, exist_ok=True)
        os.makedirs(mlflow_path, exist_ok=True)

        self.clf_workflow.data_upload(X=X, y=y, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, name_train=name_train, name_test=name_test, name_all=name_all)

        if not self.labels_already_customized:
            label_mapping = self.transformer_config.get("label_mapping")
            interactive = self.transformer_config.get("interactive", False)
            result = self.clf_workflow.customize_label(
                y,
                y_train,
                y_test,
                name_all,
                name_train,
                name_test,
                local_path,
                mlflow_path,
                label_mapping=label_mapping,
                interactive=interactive,
                return_config=True,
            )
            y, y_train, y_test, self.label_config = result

        if self.model_name == "Support Vector Machine":
            hyper_parameters = SVMClassification.manual_hyper_parameters()
            self.clf_workflow = SVMClassification(
                **self._constructor_parameters(
                    "support_vector_machine",
                    {
                        "kernel": hyper_parameters["kernel"],
                        "degree": hyper_parameters["degree"],
                        "gamma": hyper_parameters["gamma"],
                        "C": hyper_parameters["C"],
                        "shrinking": hyper_parameters["shrinking"],
                    },
                )
            )
        elif self.model_name == "Decision Tree":
            hyper_parameters = DecisionTreeClassification.manual_hyper_parameters()
            self.clf_workflow = DecisionTreeClassification(
                **self._constructor_parameters(
                    "decision_tree",
                    {
                        "criterion": hyper_parameters["criterion"],
                        "max_depth": hyper_parameters["max_depth"],
                        "min_samples_split": hyper_parameters["min_samples_split"],
                        "min_samples_leaf": hyper_parameters["min_samples_leaf"],
                        "max_features": hyper_parameters["max_features"],
                    },
                )
            )
        elif self.model_name == "Random Forest":
            hyper_parameters = RandomForestClassification.manual_hyper_parameters()
            self.clf_workflow = RandomForestClassification(
                **self._constructor_parameters(
                    "random_forest",
                    {
                        "n_estimators": hyper_parameters["n_estimators"],
                        "max_depth": hyper_parameters["max_depth"],
                        "min_samples_split": hyper_parameters["min_samples_split"],
                        "min_samples_leaf": hyper_parameters["min_samples_leaf"],
                        "max_features": hyper_parameters["max_features"],
                        "bootstrap": hyper_parameters["bootstrap"],
                        "oob_score": hyper_parameters["oob_score"],
                        "max_samples": hyper_parameters["max_samples"],
                    },
                )
            )
        elif self.model_name == "XGBoost":
            hyper_parameters = XGBoostClassification.manual_hyper_parameters(class_count=int(y.iloc[:, 0].nunique()))
            self.clf_workflow = XGBoostClassification(
                **self._constructor_parameters(
                    "xgboost",
                    {
                        "n_estimators": hyper_parameters["n_estimators"],
                        "learning_rate": hyper_parameters["learning_rate"],
                        "max_depth": hyper_parameters["max_depth"],
                        "subsample": hyper_parameters["subsample"],
                        "colsample_bytree": hyper_parameters["colsample_bytree"],
                        "reg_alpha": hyper_parameters["alpha"],
                        "reg_lambda": hyper_parameters["lambd"],
                        **{name: hyper_parameters[name] for name in ("base_score", "min_child_weight") if name in hyper_parameters},
                    },
                    class_count=int(y.iloc[:, 0].nunique()),
                )
            )
        elif self.model_name == "Logistic Regression":
            hyper_parameters = LogisticRegressionClassification.manual_hyper_parameters()
            self.clf_workflow = LogisticRegressionClassification(
                **self._constructor_parameters(
                    "logistic_regression",
                    {
                        "penalty": hyper_parameters["penalty"],
                        "C": hyper_parameters["C"],
                        "solver": hyper_parameters["solver"],
                        "max_iter": hyper_parameters["max_iter"],
                        "class_weight": hyper_parameters["class_weight"],
                        "l1_ratio": hyper_parameters["l1_ratio"],
                    },
                )
            )
        elif self.model_name == "Multi-layer Perceptron":
            hyper_parameters = MLPClassification.manual_hyper_parameters()
            self.clf_workflow = MLPClassification(
                **self._constructor_parameters(
                    "multi_layer_perceptron",
                    {
                        "hidden_layer_sizes": hyper_parameters["hidden_layer_sizes"],
                        "activation": hyper_parameters["activation"],
                        "solver": hyper_parameters["solver"],
                        "alpha": hyper_parameters["alpha"],
                        "learning_rate": hyper_parameters["learning_rate"],
                        "max_iter": hyper_parameters["max_iter"],
                    },
                )
            )
        elif self.model_name == "Extra-Trees":
            hyper_parameters = ExtraTreesClassification.manual_hyper_parameters()
            self.clf_workflow = ExtraTreesClassification(
                **self._constructor_parameters(
                    "extra_trees",
                    {
                        "n_estimators": hyper_parameters["n_estimators"],
                        "max_depth": hyper_parameters["max_depth"],
                        "min_samples_split": hyper_parameters["min_samples_split"],
                        "min_samples_leaf": hyper_parameters["min_samples_leaf"],
                        "max_features": hyper_parameters["max_features"],
                        "bootstrap": hyper_parameters["bootstrap"],
                        "oob_score": hyper_parameters["oob_score"],
                        "max_samples": hyper_parameters["max_samples"],
                    },
                )
            )
        elif self.model_name == "Gradient Boosting":
            hyper_parameters = GradientBoostingClassification.manual_hyper_parameters()
            self.clf_workflow = GradientBoostingClassification(
                **self._constructor_parameters(
                    "gradient_boosting",
                    {
                        "n_estimators": hyper_parameters["n_estimators"],
                        "learning_rate": hyper_parameters["learning_rate"],
                        "max_depth": hyper_parameters["max_depth"],
                        "min_samples_split": hyper_parameters["min_samples_split"],
                        "min_samples_leaf": hyper_parameters["min_samples_leaf"],
                        "max_features": hyper_parameters["max_features"],
                        "subsample": hyper_parameters["subsample"],
                        "loss": hyper_parameters["loss"],
                    },
                )
            )
        elif self.model_name == "AdaBoost":
            hyper_parameters = AdaBoostClassification.manual_hyper_parameters()
            self.clf_workflow = AdaBoostClassification(
                **self._constructor_parameters(
                    "adaboost",
                    {
                        "n_estimators": hyper_parameters["n_estimators"],
                        "learning_rate": hyper_parameters["learning_rate"],
                        "max_depth": hyper_parameters["max_depth"],
                    },
                )
            )
        elif self.model_name == "K-Nearest Neighbors":
            hyper_parameters = KNNClassification.manual_hyper_parameters()
            self.clf_workflow = KNNClassification(
                **self._constructor_parameters(
                    "k_nearest_neighbors",
                    {
                        "n_neighbors": hyper_parameters["n_neighbors"],
                        "weights": hyper_parameters["weights"],
                        "algorithm": hyper_parameters["algorithm"],
                        "leaf_size": hyper_parameters["leaf_size"],
                        "p": hyper_parameters["p"],
                        "metric": hyper_parameters["metric"],
                    },
                )
            )
        elif self.model_name == "Stochastic Gradient Descent":
            hyper_parameters = SGDClassification.manual_hyper_parameters()
            self.clf_workflow = SGDClassification(
                **self._constructor_parameters(
                    "stochastic_gradient_descent",
                    {
                        "loss": hyper_parameters["loss"],
                        "penalty": hyper_parameters["penalty"],
                        "alpha": hyper_parameters["alpha"],
                        "l1_ratio": hyper_parameters["l1_ratio"],
                        "fit_intercept": hyper_parameters["fit_intercept"],
                        "max_iter": hyper_parameters["max_iter"],
                        "tol": hyper_parameters["tol"],
                        "shuffle": hyper_parameters["shuffle"],
                        "learning_rate": hyper_parameters["learning_rate"],
                        "eta0": hyper_parameters["eta0"],
                        "power_t": hyper_parameters["power_t"],
                        "early_stopping": hyper_parameters["early_stopping"],
                        "validation_fraction": hyper_parameters["validation_fraction"],
                        "n_iter_no_change": hyper_parameters["n_iter_no_change"],
                    },
                )
            )

        self._attach_label_config()
        self.clf_workflow.show_info()
        self.clf_workflow.fit(X_train, y_train)
        y_train_predict = self.clf_workflow.predict(X_train)
        y_train_predict = self.clf_workflow.np2pd(y_train_predict, y_train.columns)
        y_train_predict = y_train_predict.dropna()
        y_train_predict = y_train_predict.reset_index(drop=True)
        self.clf_workflow.data_upload(y_train_predict=y_train_predict)

        y_test_predict = self.clf_workflow.predict(X_test)
        y_test_predict = self.clf_workflow.np2pd(y_test_predict, y_test.columns)
        y_test_predict = y_test_predict.dropna()
        y_test_predict = y_test_predict.reset_index(drop=True)
        self.clf_workflow.data_upload(X=X, y=y, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, y_test_predict=y_test_predict)

        save_param_path = os.getenv("GEOPI_OUTPUT_PARAMETERS_PATH") or "./output"
        os.makedirs(save_param_path, exist_ok=True)
        effective_hyper_parameters = self.clf_workflow.model.get_params(deep=False) if self.scientific_execution is not None else hyper_parameters
        self.clf_workflow.save_hyper_parameters(
            effective_hyper_parameters,
            self.model_name,
            save_param_path,
        )

        save_target_transform_configuration(
            self.label_config,
            self.metric_average,
            local_path,
            mlflow_path,
            self.metric_configuration,
        )
        save_class_counts(y_train, y_test, local_path, mlflow_path)
        self.clf_workflow.common_components()
        save_scientific_execution_attestation(
            self.clf_workflow.model,
            os.getenv("GEOPI_OUTPUT_PARAMETERS_PATH"),
            self.metric_configuration,
        )
        self.clf_workflow.special_components()
        self.clf_workflow.data_save(y_train_predict, name_train, "Y Train Predict", local_path, mlflow_path, "Model Train Prediction")
        self.clf_workflow.data_save(y_test_predict, name_test, "Y Test Predict", local_path, mlflow_path, "Model Test Prediction")
        save_decoded_predictions(y_train_predict, name_train, self.label_config, "Y Train Predict Decoded", local_path, mlflow_path)
        save_decoded_predictions(y_test_predict, name_test, self.label_config, "Y Test Predict Decoded", local_path, mlflow_path)
        self.clf_workflow.model_save()

    @dispatch(object, object, object, object, object, object, object, object, object, bool)
    def activate(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.DataFrame,
        y_test: pd.DataFrame,
        name_train: pd.Series,
        name_test: pd.Series,
        name_all: pd.Series,
        is_automl: bool,
    ) -> None:
        """Train by FLAML framework + RAY framework."""
        local_path = os.getenv("GEOPI_OUTPUT_ARTIFACTS_DATA_PATH") or "./output"
        mlflow_path = MLFLOW_ARTIFACT_DATA_PATH or "./mlflow_output"
        os.makedirs(local_path, exist_ok=True)
        os.makedirs(mlflow_path, exist_ok=True)

        self.clf_workflow.data_upload(X=X, y=y, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, name_train=name_train, name_test=name_test, name_all=name_all)

        # Customize label
        if not self.labels_already_customized:
            label_mapping = self.transformer_config.get("label_mapping")
            interactive = self.transformer_config.get("interactive", False)
            result = self.clf_workflow.customize_label(
                y,
                y_train,
                y_test,
                name_all,
                name_train,
                name_test,
                local_path,
                mlflow_path,
                label_mapping=label_mapping,
                interactive=interactive,
                return_config=True,
            )
            y, y_train, y_test, self.label_config = result
        if self.model_name == "Support Vector Machine":
            self.clf_workflow = SVMClassification()
        elif self.model_name == "Decision Tree":
            self.clf_workflow = DecisionTreeClassification()
        elif self.model_name == "Random Forest":
            self.clf_workflow = RandomForestClassification()
        elif self.model_name == "XGBoost":
            self.clf_workflow = XGBoostClassification()
        elif self.model_name == "Logistic Regression":
            self.clf_workflow = LogisticRegressionClassification()
        elif self.model_name == "Multi-layer Perceptron":
            self.clf_workflow = MLPClassification()
        elif self.model_name == "Extra-Trees":
            self.clf_workflow = ExtraTreesClassification()
        elif self.model_name == "Gradient Boosting":
            self.clf_workflow = GradientBoostingClassification()
        elif self.model_name == "AdaBoost":
            self.clf_workflow = AdaBoostClassification()
        elif self.model_name == "K-Nearest Neighbors":
            self.clf_workflow = KNNClassification()
        elif self.model_name == "Stochastic Gradient Descent":
            self.clf_workflow = SGDClassification()

        self._attach_label_config()
        self.clf_workflow.show_info()

        # Use Scikit-learn style API to process input data
        self.clf_workflow.fit(X_train, y_train, is_automl)

        y_train_predict = self.clf_workflow.predict(X_train, is_automl)
        y_train_predict = self.clf_workflow.np2pd(y_train_predict, y_train.columns)
        y_train_predict = y_train_predict.dropna()
        y_train_predict = y_train_predict.reset_index(drop=True)
        self.clf_workflow.data_upload(y_train_predict=y_train_predict)

        y_test_predict = self.clf_workflow.predict(X_test, is_automl)
        y_test_predict = self.clf_workflow.np2pd(y_test_predict, y_test.columns)
        y_test_predict = y_test_predict.dropna()
        y_test_predict = y_test_predict.reset_index(drop=True)
        self.clf_workflow.data_upload(X=X, y=y, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, y_test_predict=y_test_predict)

        save_param_path = os.getenv("GEOPI_OUTPUT_PARAMETERS_PATH") or "./output"
        os.makedirs(save_param_path, exist_ok=True)
        if self.clf_workflow.ray_best_model is not None:
            self.clf_workflow.save_hyper_parameters(self.clf_workflow.ray_best_model.get_params(), self.model_name, save_param_path)
        else:
            self.clf_workflow.save_hyper_parameters(self.clf_workflow.automl.best_config, self.model_name, save_param_path)

        save_target_transform_configuration(
            self.label_config,
            self.metric_average,
            local_path,
            mlflow_path,
            self.metric_configuration,
        )
        save_class_counts(y_train, y_test, local_path, mlflow_path)
        self.clf_workflow.common_components(is_automl)
        self.clf_workflow.special_components(is_automl)
        self.clf_workflow.data_save(y_train_predict, name_train, "Y Train Predict", local_path, mlflow_path, "Model Train Prediction")
        self.clf_workflow.data_save(y_test_predict, name_test, "Y Test Predict", local_path, mlflow_path, "Model Test Prediction")
        save_decoded_predictions(y_train_predict, name_train, self.label_config, "Y Train Predict Decoded", local_path, mlflow_path)
        save_decoded_predictions(y_test_predict, name_test, self.label_config, "Y Test Predict Decoded", local_path, mlflow_path)
        self.clf_workflow.model_save(is_automl)
