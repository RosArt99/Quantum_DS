"""common interface"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

IMAGE_SHAPE = (28, 28, 1)
Model = TypeVar("Model", bound="DigitClassificationInterface")


class DigitClassificationInterface(ABC):
    """Base class for all digit models.

    Subclasses implement `preprocess` and `_predict_preprocessed`.
    `predict` is the same for every model and should not be overridden.
    """

    def predict(self, image: np.ndarray) -> int:
        """Return the predicted digit for a 28x28x1 image."""
        if image.shape != IMAGE_SHAPE:
            raise ValueError(
                f"Expected image of shape {IMAGE_SHAPE}, got {image.shape}"
            )
        features = self.preprocess(image)
        return int(self._predict_preprocessed(features))

    def train(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Training is not implemented")

    @abstractmethod
    def preprocess(self, image: np.ndarray) -> Any:
        """Convert a 28x28x1 image to the model's own input format."""

    @abstractmethod
    def _predict_preprocessed(self, features: Any) -> int:
        """Predict a digit from the output of `preprocess`."""


MODEL_REGISTRY: dict[str, type[DigitClassificationInterface]] = {}


def register_model(name: str) -> Callable[[type[Model]], type[Model]]:
    """Class decorator: make a model available in DigitClassifier under `name`."""

    def decorator(cls: type[Model]) -> type[Model]:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model {name!r} is already registered")
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator
