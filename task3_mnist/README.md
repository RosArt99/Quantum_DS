# Task 3: MNIST classifier (OOP)

One entry point, `DigitClassifier`, for three digit models. The input is always a
28×28×1 image and the output is always one `int`, whatever model is chosen.

```python
import numpy as np
from classifier import DigitClassifier

image = np.zeros((28, 28, 1))
DigitClassifier("cnn").predict(image)  # -> int 0..9
DigitClassifier("rf").predict(image)
DigitClassifier("rand", seed=42).predict(image)
```

Training is out of scope: `train()` raises `NotImplementedError`.

## Files

| File | |
|---|---|
| `interface.py` | `DigitClassificationInterface` and the model registry |
| `models.py` | `RandomModel`, `RandomForestModel`, `CnnModel` |
| `classifier.py` | `DigitClassifier` |
| `test_digit_classifier.py` | tests |

## Models

| Name | Class | Model input |
|---|---|---|
| `cnn` | `CnnModel` | tensor `(1, 1, 28, 28)`: batch, channel, height, width |
| `rf` | `RandomForestModel` | 1-D array of 784 pixels |
| `rand` | `RandomModel` | 10×10 center crop |

The models are not trained, so their predictions are meaningless:
- `cnn` keeps random initial weights; pass `weights=` (a `state_dict`) to use a trained network;
- `rf` is fitted on 10 random images; pass `estimator=` to use a trained forest;
- `rand` returns a random digit; `seed=` makes it reproducible.

Extra arguments of `DigitClassifier` are passed to the model, e.g.
`DigitClassifier("cnn", weights=...)`.

## Design

- **Template method.** `predict()` is defined once in the interface: it checks the
  input shape, calls `preprocess()` and `_predict_preprocessed()`, and converts the result
  to `int`. Each model implements only these two steps, so it cannot skip the checks.
- **Registry.** Models register themselves with `@register_model("name")`.
  `DigitClassifier` looks the name up and only delegates, so it does not change when a
  model is added.
- **Composition.** `CnnModel` holds a `torch` network (`SimpleCNN`) instead of
  inheriting from `nn.Module`, so the two `train()` methods do not clash.

## Adding a model

Add a class to `models.py`:

```python
@register_model("svm")
class SvmModel(DigitClassificationInterface):
    def preprocess(self, image): ...
    def _predict_preprocessed(self, features): ...
```

If the class lives in another module, that module must be imported by `classifier.py`:
registration happens when the module is imported.

## How to run

From the repository root:

```bash
docker compose run --rm -T dev pytest task3_mnist -v
```

Or locally (Python 3.12, CPU-only PyTorch):

```bash
pip install -r task3_mnist/requirements.txt
cd task3_mnist && python -c "import numpy as np; from classifier import DigitClassifier; print(DigitClassifier('cnn').predict(np.zeros((28, 28, 1))))"
```
