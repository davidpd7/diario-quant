"""Define shared model-result storage and diagnostic and visualization interfaces.

Concrete diagnostics supply their own fit arguments and result dataclasses.
The interfaces do not fit estimators or render figures themselves.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ModelFitResult:
    """Store an estimator and its observation-level assignments.

    Attributes:
        model: Estimator associated with the predictions.
        labels: Predicted labels, conventionally shaped (n_samples,).
        probabilities: Assignment probabilities, conventionally shaped
            (n_samples, n_components). Array shapes are not validated.

    Example:
        >>> result = ModelFitResult(object(), np.array([0]), np.array([[1.0]]))
        >>> result.labels.tolist()
        [0]
    """

    model: object
    labels: np.ndarray
    probabilities: np.ndarray


class ModelFitDiagnostics(Protocol):
    """Describe a diagnostic wrapper that stores an estimator.

    Attributes:
        model: Estimator to be fitted by a concrete diagnostic implementation.

    Example:
        See KMeansFitDiagnostics and GmmFitDiagnostics for concrete wrappers.
    """

    def __init__(self, model: object) -> None:
        """Store the estimator without fitting it.

        Args:
            model: Estimator used by the concrete diagnostic implementation.
        """
        self.model = model

    def fit(self):
        """Declare the fitting hook; implementations define inputs and results.

        The base hook has no implementation. Concrete wrappers currently accept
        an observation matrix and return their own result dataclass.
        """
        ...


class ModelFitVisualizer(Protocol):
    """Describe a visualization wrapper storing a model fit result.

    Attributes:
        fit_result: Result available to a concrete visualization implementation.

    Example:
        See KMeansFitVisualizer and GmmFitVisualizer for placeholder wrappers.
    """

    def __init__(self, fit_result: ModelFitResult) -> None:
        """Store the result without rendering it.

        Args:
            fit_result: Fitted estimator and its observation-level assignments.
        """
        self.fit_result = fit_result

    def visualize(self) -> None:
        """Declare the visualization hook; the base implementation does nothing."""
        ...
