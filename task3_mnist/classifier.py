"""DigitClassifier: one entry point for all digit models."""

from typing import Any

import numpy as np

import models  # noqa: F401  (importing the module registers the models)
from interface import MODEL_REGISTRY


class DigitClassifier:
    """Choose a model by name and predict with the same input and output for all of them."""

    def __init__(self, algorithm: str, **model_kwargs: Any) -> None:
        if algorithm not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown algorithm {algorithm!r}, choose from {sorted(MODEL_REGISTRY)}"
            )
        self.algorithm = algorithm
        self._model = MODEL_REGISTRY[algorithm](**model_kwargs)

    def predict(self, image: np.ndarray) -> int:
        """Return the predicted digit for a 28x28x1 image."""
        return self._model.predict(image)

    def train(self, *args: Any, **kwargs: Any) -> None:
        """Not implemented for any model yet: raises NotImplementedError."""
        self._model.train(*args, **kwargs)
