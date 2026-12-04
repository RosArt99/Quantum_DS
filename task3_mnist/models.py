import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from interface import DigitClassificationInterface, register_model


@register_model("rand")
class RandomModel(DigitClassificationInterface):
    """Baseline model that crops a 10x10 center patch and predicts a random digit."""

    CROP_SIZE = 10

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        h, w, _ = image.shape
        start_y = (h - self.CROP_SIZE) // 2  # 9 for 28
        start_x = (w - self.CROP_SIZE) // 2  # 9 for 28
        return image[
            start_y : start_y + self.CROP_SIZE,
            start_x : start_x + self.CROP_SIZE,
            0,
        ]

    def _predict_preprocessed(self, features: np.ndarray) -> int:
        return int(self._rng.integers(0, 10))


@register_model("rf")
class RandomForestModel(DigitClassificationInterface):
    """Random Forest on the flattened image (784 pixels).

    Pass a fitted `estimator` to use a real model. Without it, a placeholder
    forest is fitted on random data, so predictions are meaningless but the
    interface works (training is out of scope for this task).
    """

    N_PIXELS = 28 * 28

    def __init__(
        self, estimator: RandomForestClassifier | None = None, seed: int = 0
    ) -> None:
        if estimator is None:
            rng = np.random.default_rng(seed)
            X = rng.random((10, self.N_PIXELS))
            y = np.arange(10)
            estimator = RandomForestClassifier(n_estimators=10, random_state=seed)
            estimator.fit(X, y)
        self._estimator = estimator

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        return image.reshape(-1)

    def _predict_preprocessed(self, features: np.ndarray) -> int:
        # sklearn expects a batch: (n_samples, n_features)
        return self._estimator.predict(features.reshape(1, -1))[0]


# do not register, as it is not a user model
class SimpleCNN(nn.Module):
    """Two conv blocks and a linear layer: (N, 1, 28, 28) -> (N, 10) scores."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # -> (16, 28, 28)
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> (16, 14, 14)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # -> (32, 14, 14)
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> (32, 7, 7)
            nn.Flatten(),  # -> 1568
            nn.Linear(32 * 7 * 7, 10),  # -> 10 scores
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


@register_model("cnn")
class CnnModel(DigitClassificationInterface):
    """CNN on a (1, 1, 28, 28) tensor.

    Pass trained `weights` (a state_dict) to use a real model. Without them the
    network keeps its random initial weights (training is out of scope).
    """

    def __init__(self, weights: dict | None = None, seed: int = 0) -> None:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self._net = SimpleCNN()
        if weights is not None:
            self._net.load_state_dict(weights)
        self._net.eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image.astype(np.float32))  # (28, 28, 1)
        return tensor.permute(2, 0, 1).unsqueeze(0)  # -> (1, 1, 28, 28)

    def _predict_preprocessed(self, features: torch.Tensor) -> int:
        with torch.no_grad():
            scores = self._net(features)  # (1, 10)
        return scores.argmax(dim=1).item()
