import copy
import hashlib
import json
import os
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import mlflow
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import GenericUnivariateSelect, SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, PolynomialFeatures, StandardScaler

from ..constants import MLFLOW_ARTIFACT_DATA_PATH
from ..utils.base import save_data, save_fig, save_model, save_text
from .data_readiness import np2pd
from .preprocessing import MeanNormalScaler

_supervised_preprocessing = ContextVar("supervised_preprocessing", default=None)


def supervised_preprocessing_scope(function):
    """Keep raw training state local to a single CLI invocation."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        token = _supervised_preprocessing.set(None)
        try:
            return function(*args, **kwargs)
        finally:
            _supervised_preprocessing.reset(token)

    return wrapped


def set_supervised_preprocessing(config, X_train, y_train):
    """Retain the outer training partition for fold-local evaluation."""
    if not X_train.index.is_unique or X_train.empty:
        raise ValueError("Training row identities must be nonempty and unique.")
    if y_train.isnull().any().any():
        raise ValueError("Supervised targets contain missing labels. Drop or correct those rows before training.")
    if not X_train.index.equals(y_train.index):
        raise ValueError("Training features and targets must have identical row identities and order.")
    state = {"config": copy.deepcopy(config), "X": X_train.copy(), "y": y_train.copy(), "model_config": {}, "trace": []}
    _supervised_preprocessing.set(state)
    return state


def reset_model_preprocessing():
    state = _supervised_preprocessing.get()
    if state is not None:
        state["model_config"] = {}


class FitScopeRecorder(BaseEstimator, TransformerMixin):
    """Record observed fit rows without changing the feature matrix."""

    def __init__(self, scope="outer_training"):
        self.scope = scope

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame) or X.empty or not X.index.is_unique:
            raise ValueError("Preprocessing requires nonempty, uniquely identified training rows.")
        state = _supervised_preprocessing.get()
        if state is not None and not X.index.isin(state["X"].index).all():
            raise ValueError("Preprocessor fit rows escaped the outer training partition.")
        self.feature_names_in_ = X.columns.to_numpy()
        self.fit_row_ids_ = X.index.tolist()
        self.fit_row_sha256_ = hashlib.sha256(pd.util.hash_pandas_object(X.index).values.tobytes()).hexdigest()
        if state is not None:
            state["trace"].append({"scope": self.scope, "rows": self.fit_row_ids_, "row_sha256": self.fit_row_sha256_, "columns": list(X.columns)})
        return self

    def transform(self, X):
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Application feature schema differs from the fitted training schema.")
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def cross_validation_inputs(estimator, X_train, y_train):
    """Clone preprocessing together with the estimator for each CV fold."""
    state = _supervised_preprocessing.get()
    if state is None:
        return estimator, X_train, y_train
    config = {**state["config"], **state["model_config"]}
    pipeline = PipelineConstrutor().chain(config)
    pipeline.steps.insert(0, ("fit_scope", FitScopeRecorder("cv_training")))
    pipeline.steps.append(("estimator", clone(estimator)))
    return pipeline, state["X"], state["y"]


def automl_training_split(X, y, classification, random_state):
    """Select candidates using an inner holdout drawn only from outer training."""
    state = _supervised_preprocessing.get()
    source_X, source_y = (X, y) if state is None else (state["X"], state["y"])
    stratify = source_y.iloc[:, 0] if classification else None
    inner_X, valid_X, inner_y, valid_y = train_test_split(source_X, source_y, test_size=0.2, random_state=random_state, stratify=stratify)
    if state is not None:
        config = {**state["config"], **state["model_config"]}
        pipeline = PipelineConstrutor().chain(config)
        pipeline.steps.insert(0, ("fit_scope", FitScopeRecorder("automl_inner_training")))
        pipeline.fit(inner_X, inner_y)
        inner_X = transform_feature_frame(pipeline, inner_X)
        valid_X = transform_feature_frame(pipeline, valid_X)
    return inner_X, valid_X, inner_y, valid_y


class PipelineConstrutor:
    """Construct a sklearn pipeline from a dictionary of transformers."""

    @property
    def transformer_dict(self) -> Dict:
        """A dictionary of transformers. Need to be updated when new transformers in the customized automated ML pipeline is added."""
        return {
            "SimpleImputer": SimpleImputer,
            "MinMaxScaler": MinMaxScaler,
            "StandardScaler": StandardScaler,
            "MeanNormalScaler": MeanNormalScaler,
            "PolynomialFeatures": PolynomialFeatures,
            "RandomOverSampler": RandomOverSampler,
            "RandomUnderSampler": RandomUnderSampler,
            "GenericUnivariateSelect": GenericUnivariateSelect,
            "SelectKBest": SelectKBest,
        }

    def chain(self, transformer_config: Dict) -> object:
        """Chain transformers together into a sklearn pipeline.

        Parameters
        ----------
        transformer_config : Dict
            A dictionary of transformers and their parameters.

        Returns
        -------
        object
            A sklearn pipeline.
        """
        transformers = []
        for transformer_name, transformer_params in transformer_config.items():
            transformers.append(self.transformer_dict[transformer_name](**transformer_params))
        return make_pipeline(*transformers) if transformers else make_pipeline(FunctionTransformer())


def fit_training_transform_pipeline(
    transformer_config: Dict,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
) -> object:
    """Fit learned supervised preprocessing on the training partition only."""

    transform_pipeline = PipelineConstrutor().chain(transformer_config)
    transform_pipeline.steps.insert(0, ("fit_scope", FitScopeRecorder()))
    transform_pipeline.fit(X_train, y_train)
    return transform_pipeline


def transform_feature_frame(
    transform_pipeline: object,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Transform a feature frame while preserving index and feature identity."""

    transformed = transform_pipeline.transform(frame)
    try:
        columns = list(transform_pipeline.get_feature_names_out(frame.columns))
    except (AttributeError, TypeError, ValueError):
        if transformed.shape[1] != frame.shape[1]:
            raise ValueError("The fitted preprocessing pipeline changed the feature count " "without exposing transformed feature names.")
        columns = list(frame.columns)
    return pd.DataFrame(
        transformed,
        columns=columns,
        index=frame.index,
    )


def build_transform_pipeline(
    imputation_config: Dict,
    feature_scaling_config: Dict,
    feature_selection_config: Dict,
    run: object,
    X_train: pd.DataFrame,
    y_train: Optional[pd.DataFrame],
    prefitted_transform_pipeline: Optional[object] = None,
    pipeline_input_example: Optional[pd.DataFrame] = None,
) -> Tuple[Dict, object]:
    """Build the transform pipeline.

    Parameters
    ----------
    imputation_config : Dict
        The imputation configuration.

    feature_scaling_config : Dict
        The feature scaling configuration.

    feature_selection_config : Dict
        The feature selection configuration.

    run : object
        The model selection object.

    X_train : pd.DataFrame
        The training data.

    y_train : pd.DataFrame, optional
        The target data. Unsupervised workflows pass ``None``.

    prefitted_transform_pipeline : object, optional
        A transform pipeline already fitted on the training partition.

    pipeline_input_example : pd.DataFrame, optional
        Rows in the pipeline's original input schema. Use this when
        ``X_train`` has already been transformed by a prefitted pipeline.

    Returns
    -------
    Tuple[Dict, object]
        The transform pipeline configuration and the transform pipeline object.
    """
    print("Build the transform pipeline according to the previous operations.")

    # Aggregate transformer configuration
    transformer_config = {}
    transformer_config.update(imputation_config)
    transformer_config.update(feature_scaling_config)
    transformer_config.update(feature_selection_config)
    transformer_config.update(run.transformer_config)

    # =====================================================================
    # Multi-output Regression Handling:
    # Skip feature selection when y_train has multiple columns, because
    # univariate feature selection methods (GenericUnivariateSelect,
    # SelectKBest with f_regression) do not support multi-output targets.
    # =====================================================================
    if y_train is not None and y_train.shape[1] > 1:
        print(f"[Multi-output Regression] Detected {y_train.shape[1]} target columns. " "Skipping feature selection (GenericUnivariateSelect / SelectKBest) " "to avoid dimension mismatch.")
        # Remove feature selection transformers from configuration
        transformer_config = {k: v for k, v in transformer_config.items() if k not in ["GenericUnivariateSelect", "SelectKBest"]}
    # =====================================================================

    # Save transformer configuration as JSON for logging
    transformer_config_str = copy.deepcopy(transformer_config)
    for key, value in transformer_config_str.items():
        for k, v in value.items():
            if callable(v):
                transformer_config_str[key][k] = v.__name__
    transformer_config_str = json.dumps(transformer_config_str, indent=4)

    GEOPI_OUTPUT_ARTIFACTS_PATH = os.getenv("GEOPI_OUTPUT_ARTIFACTS_PATH")
    save_text(transformer_config_str, "Transform Pipeline Configuration", GEOPI_OUTPUT_ARTIFACTS_PATH, "root")

    # Supervised runs persist a replayable pipeline even when no preprocessing
    # was requested.  The identity transformer leaves the scientific data path
    # unchanged while keeping the fitted training/inference contract portable.
    if transformer_config or y_train is not None:
        # Create the transform pipeline
        transform_pipeline = prefitted_transform_pipeline
        if transform_pipeline is None:
            transform_pipeline = PipelineConstrutor().chain(transformer_config) if transformer_config else make_pipeline(FunctionTransformer())
            # Fit the transform pipeline with the training data
            transform_pipeline.fit(X_train, y_train)
        elif run.transformer_config:
            # Model-local expansions are already fitted during model training.
            fitted_model_transform = getattr(run.reg_workflow, "fitted_feature_transformer", None)
            if fitted_model_transform is None:
                raise ValueError("The model's fitted feature transformer is unavailable for replay.")
            transform_pipeline = make_pipeline(transform_pipeline, fitted_model_transform)

        # Save the transform pipeline
        GEOPI_OUTPUT_ARTIFACTS_MODEL_PATH = os.getenv("GEOPI_OUTPUT_ARTIFACTS_MODEL_PATH")
        input_example = X_train.iloc[[0]] if pipeline_input_example is None else pipeline_input_example
        save_model(transform_pipeline, "Transform Pipeline", input_example, GEOPI_OUTPUT_ARTIFACTS_MODEL_PATH)
        state = _supervised_preprocessing.get()
        if state is not None:
            save_text(json.dumps(state["trace"], indent=2), "Preprocessing Fit Scope", GEOPI_OUTPUT_ARTIFACTS_PATH, "root")
    else:
        transform_pipeline = None

    return transformer_config, transform_pipeline


def model_inference(
    inference_data: pd.DataFrame,
    inference_name_column: str,
    is_inference: bool,
    run: object,
    transformer_config: Dict,
    transform_pipeline: Optional[object] = None,
    y_columns: Optional[List[str]] = None,
):
    """Run the model inference.

    Parameters
    ----------
    inference_data : pd.DataFrame
        The inference data.

    inference_name_column: str
        The name of inference_data

    is_inference : bool
        Whether to run the model inference.

    run : object
        The model selection object.

    transformer_config : Dict
        The transformer configuration.

    transform_pipeline : Optional[object], optional
        The transform pipeline object. The default is None.

    y_columns : Optional[List[str]], optional
        The column names of the target variables. The default is None.
    """
    # If is_inference is True, then run the model inference.
    if is_inference is True:
        print("Use the trained model to make predictions on the application data.")

        # If transformer_config is not empty, transform the inference data
        if transformer_config:
            inference_data_transformed = transform_pipeline.transform(inference_data)
        else:
            inference_data_transformed = inference_data

        # Reuse the fitted model persisted by this run, including offline runs.
        model_directory = os.getenv("GEOPI_OUTPUT_ARTIFACTS_MODEL_PATH")
        local_model = Path(model_directory) / f"{run.model_name}.joblib" if model_directory else None
        if local_model is not None and local_model.is_file():
            loaded_model = joblib.load(local_model)
        else:
            loaded_model = mlflow.sklearn.load_model(f"runs:/{mlflow.active_run().info.run_id}/{run.model_name}")
        inference_data_predicted_np = loaded_model.predict(inference_data_transformed)

        # Support multi-output: generate column names based on the prediction shape
        if y_columns is not None and len(y_columns) > 0:
            prediction_width = 1 if inference_data_predicted_np.ndim == 1 else inference_data_predicted_np.shape[1]
            if len(y_columns) != prediction_width:
                raise ValueError("The number of regression target names does not match the model prediction width: " f"{len(y_columns)} names for {prediction_width} outputs.")
            # Use the original Y column names as the base
            predicted_columns = [f"Predicted_{col}" for col in y_columns]
        else:
            # Generate generic column names based on the prediction shape
            if inference_data_predicted_np.ndim == 1:
                predicted_columns = ["Predicted Value"]
            else:
                predicted_columns = [f"Predicted_Value_{i+1}" for i in range(inference_data_predicted_np.shape[1])]

        # Convert predictions to DataFrame and save
        inference_data_predicted = np2pd(inference_data_predicted_np, predicted_columns)
        GEOPI_OUTPUT_ARTIFACTS_DATA_PATH = os.getenv("GEOPI_OUTPUT_ARTIFACTS_DATA_PATH")
        save_data(inference_data_predicted, inference_name_column, "Application Data Predicted", GEOPI_OUTPUT_ARTIFACTS_DATA_PATH, MLFLOW_ARTIFACT_DATA_PATH)
        return inference_data_predicted
    return None


def save_external_regression_evaluation(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    identifiers: pd.Series,
    algorithm_name: str,
) -> None:
    """Save native metrics, joined predictions, and a figure for labeled unseen data."""

    from ..model.func.algo_regression._common import plot_predicted_vs_actual, score

    if actual.shape[1] != predicted.shape[1]:
        raise ValueError("External evaluation target width does not match prediction width.")
    actual_values = actual.reset_index(drop=True).copy()
    predicted_values = predicted.reset_index(drop=True).copy()
    predicted_values.columns = actual_values.columns
    metrics = score(actual_values, predicted_values)
    metrics_path = os.getenv("GEOPI_OUTPUT_METRICS_PATH")
    save_text(
        json.dumps(metrics, indent=4),
        f"External Evaluation Model Score - {algorithm_name}",
        metrics_path,
    )
    joined_predictions = pd.concat(
        [
            actual_values,
            predicted_values.rename(columns=lambda column: f"Predicted_{column}"),
        ],
        axis=1,
    )
    artifacts_path = os.getenv("GEOPI_OUTPUT_ARTIFACTS_DATA_PATH")
    save_data(
        joined_predictions,
        identifiers.reset_index(drop=True),
        f"External Evaluation Predictions - {algorithm_name}",
        artifacts_path,
        MLFLOW_ARTIFACT_DATA_PATH,
    )
    residuals = actual_values - predicted_values
    residuals.columns = [f"Residual_{column}" for column in actual_values.columns]
    save_data(
        residuals,
        identifiers.reset_index(drop=True),
        f"External Evaluation Residuals - {algorithm_name}",
        artifacts_path,
        MLFLOW_ARTIFACT_DATA_PATH,
    )
    if actual_values.shape[1] == 1:
        figure = plot_predicted_vs_actual(
            predicted_values,
            actual_values,
            algorithm_name,
        )
        image_path = os.getenv("GEOPI_OUTPUT_ARTIFACTS_IMAGE_MODEL_OUTPUT_PATH")
        save_fig(
            f"External Predicted vs. Actual - {algorithm_name}",
            image_path,
            "image/model_output",
            figure=figure,
        )
