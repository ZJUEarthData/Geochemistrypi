# -*- coding: utf-8 -*-
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from rich import print

from ....constants import SECTION
from ....data.data_readiness import float_input, num_input


def _optional_float_input(label: str, *, minimum: Optional[float] = None) -> Optional[float]:
    """Read one optional finite XGBoost value and enforce its CLI range."""
    while True:
        raw_value = input(f"({SECTION[2]}) ➜ {label} (press Enter to leave unset): ").strip()
        if not raw_value:
            return None
        try:
            value = float(raw_value)
        except ValueError:
            print("Caution: Please enter a numeric value or leave the field blank.")
            continue
        if not math.isfinite(value):
            print("Caution: Please enter a finite numeric value.")
            continue
        if minimum is not None and value < minimum:
            print(f"Caution: {label} must be greater than or equal to {minimum}.")
            continue
        return value


def xgboost_manual_hyper_parameters(*, include_advanced: bool = True) -> Dict:
    """Manually set hyperparameters.

    Returns
    -------
    hyper_parameters : dict
    """
    print("N Estimators: The number of trees in the forest.")
    print("Please specify the number of trees in the forest. A good starting range could be between 50 and 500, such as 100.")
    n_estimators = num_input(SECTION[2], "@N Estimators: ")
    print("Learning Rate: It controls the step-size in updating the weights. It shrinks the contribution of each tree by learning_rate. There is a trade-off between learning_rate and n_estimators.")
    print("Please specify the initial learning rate of Xgboost, such as 0.1.")
    learning_rate = float_input(0.01, SECTION[2], "@Learning Rate: ")
    print("Max Depth: The maximum depth of a tree. Increasing this value will make the model more complex and more likely to overfit.")
    print("Please specify the maximum depth of a tree. A good starting range could be between 3 and 15, such as 4.")
    max_depth = num_input(SECTION[2], "@Max Depth: ")
    print("Subsample: The fraction of samples to be used for fitting the individual base learners.")
    print("Please specify the fraction of samples to be used for fitting the individual base learners. A good starting range could be between 0.5 and 1.0, such as 0.8.")
    subsample = float_input(1, SECTION[2], "@Subsample: ")
    print("Colsample Bytree: The fraction of features to be used for fitting the individual base learners.")
    print("Please specify the fraction of features to be used for fitting the individual base learners. A good starting range could be between 0.5 and 1.0, such as 1.")
    colsample_bytree = float_input(1, SECTION[2], "@Colsample Bytree: ")
    print("Alpha: L1 regularization term on weights.")
    print("Please specify the L1 regularization term on weights. A good starting range could be between 0 and 1.0, such as 0.")
    alpha = float_input(0, SECTION[2], "@Alpha: ")
    print("Lambda: L2 regularization term on weights.")
    print("Please specify the L2 regularization term on weights. A good starting range could be between 0 and 1.0, such as 1.")
    lambd = float_input(1, SECTION[2], "@Lambda: ")
    hyper_parameters = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "alpha": alpha,
        "lambd": lambd,
    }
    if include_advanced:
        print("Optional advanced parameters can be left blank to retain the XGBoost default.")
        configure_advanced = input("Configure base_score and minimum_child_weight? [y/N]: ").strip().lower()
        while configure_advanced not in {"", "y", "yes", "n", "no"}:
            print("Caution: Enter y to configure the parameters or n to keep the defaults.")
            configure_advanced = input("Configure base_score and minimum_child_weight? [y/N]: ").strip().lower()
        if configure_advanced in {"y", "yes"}:
            base_score = _optional_float_input("base_score")
            minimum_child_weight = _optional_float_input("minimum_child_weight", minimum=0.0)
            if base_score is not None:
                hyper_parameters["base_score"] = base_score
            if minimum_child_weight is not None:
                hyper_parameters["min_child_weight"] = minimum_child_weight
    return hyper_parameters


def plot_feature_importance(columns_name: pd.Index, feature_importance: np.ndarray, image_config: Dict) -> None:
    """Plot the Feature Importance.

    Parameters
    ----------
    columns_name : pd.Index
        The input data.

    feature_importance : np.ndarray
        The feature importance value.
    """
    # print the feature importance value orderly
    for feature_name, score in zip(list(columns_name), feature_importance):
        print(feature_name, ":", score)
    plt.figure(figsize=(image_config["width"], image_config["height"]), dpi=image_config["dpi"])
    plt.bar(range(len(columns_name)), feature_importance, tick_label=columns_name)


# def histograms_feature_weights(X: pd.DataFrame, trained_model: object, image_config: dict) -> None:
#     """Plot the Feature Importance, histograms present feature weights for XGBoost predictions.

#     Parameters
#     ----------
#     X: pd.DataFrame (n_samples, n_components)
#         The input data.

#     trained_model : sklearn algorithm model
#         The sklearn algorithm model trained with X_train data.
#     """

#     # columns_name = X.columns
#     plt.rcParams["figure.figsize"] = (image_config["width"], image_config["height"])
#     xgboost.plot_importance(trained_model)
