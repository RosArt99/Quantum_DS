import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier

from classifier import DigitClassifier
from interface import MODEL_REGISTRY, DigitClassificationInterface, register_model
from models import CnnModel, RandomForestModel, RandomModel

ALGORITHMS = ["cnn", "rf", "rand"]


@pytest.fixture
def image():
    return np.random.default_rng(0).random((28, 28, 1))


@pytest.fixture
def clean_registry():
    """Restore the registry after a test that registers its own model."""
    saved = dict(MODEL_REGISTRY)
    yield
    MODEL_REGISTRY.clear()
    MODEL_REGISTRY.update(saved)


# DigitClassifier


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_returns_int_digit(algorithm, image):
    result = DigitClassifier(algorithm).predict(image)
    assert type(result) is int
    assert 0 <= result <= 9


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_accepts_uint8_image(algorithm):
    image = np.full((28, 28, 1), 255, dtype=np.uint8)
    assert 0 <= DigitClassifier(algorithm).predict(image) <= 9


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("shape", [(28, 28), (784,), (28, 28, 3), (1, 28, 28)])
def test_predict_rejects_wrong_shape(algorithm, shape):
    with pytest.raises(ValueError, match="Expected image of shape"):
        DigitClassifier(algorithm).predict(np.zeros(shape))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_train_not_implemented(algorithm):
    with pytest.raises(NotImplementedError):
        DigitClassifier(algorithm).train()


def test_unknown_algorithm():
    with pytest.raises(ValueError, match=r"choose from \['cnn', 'rand', 'rf'\]"):
        DigitClassifier("svm")


def test_model_kwargs_are_passed_to_the_model(image):
    classifier = DigitClassifier("rand", seed=7)
    model = RandomModel(seed=7)
    assert [classifier.predict(image) for _ in range(5)] == [
        model.predict(image) for _ in range(5)
    ]


# Interface and registry


def test_interface_cannot_be_instantiated():
    with pytest.raises(TypeError):
        DigitClassificationInterface()


def test_model_without_preprocess_cannot_be_instantiated():
    class Incomplete(DigitClassificationInterface):
        def _predict_preprocessed(self, features):
            return 0

    with pytest.raises(TypeError):
        Incomplete()


def test_new_model_works_without_changing_classifier(image, clean_registry):
    @register_model("const")
    class ConstantModel(DigitClassificationInterface):
        def preprocess(self, image):
            return image

        def _predict_preprocessed(self, features):
            return np.int64(5)

    assert DigitClassifier("const").predict(image) == 5


def test_register_same_name_twice_fails(clean_registry):
    with pytest.raises(ValueError, match="already registered"):

        @register_model("cnn")
        class AnotherCnn(CnnModel):
            pass


# Each model's own input format


def test_random_model_preprocess_is_center_crop():
    image = np.arange(784).reshape(28, 28, 1)
    crop = RandomModel().preprocess(image)
    assert crop.shape == (10, 10)
    assert crop[0, 0] == image[9, 9, 0]
    assert crop[-1, -1] == image[18, 18, 0]


def test_random_forest_preprocess_is_flat(image):
    features = RandomForestModel().preprocess(image)
    assert features.shape == (784,)
    assert np.array_equal(features, image.reshape(-1))


def test_cnn_preprocess_is_nchw_float_tensor(image):
    tensor = CnnModel().preprocess(image)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == torch.float32


# Reproducibility and plugging in real models


def test_random_model_same_seed_same_sequence(image):
    a, b = RandomModel(seed=1), RandomModel(seed=1)
    assert [a.predict(image) for _ in range(10)] == [
        b.predict(image) for _ in range(10)
    ]


@pytest.mark.parametrize("model_class", [RandomForestModel, CnnModel])
def test_deterministic_models(model_class, image):
    a, b = model_class(), model_class()
    assert a.predict(image) == a.predict(image) == b.predict(image)


def test_random_forest_uses_given_estimator(image):
    estimator = RandomForestClassifier(n_estimators=2, random_state=0)
    estimator.fit(np.zeros((2, 784)), [3, 3])
    assert RandomForestModel(estimator=estimator).predict(image) == 3


def test_cnn_uses_given_weights(image):
    source = CnnModel(seed=5)
    weights = source._net.state_dict()
    model = CnnModel(weights=weights, seed=0)
    for name, value in model._net.state_dict().items():
        assert torch.equal(value, weights[name])
    assert model.predict(image) == source.predict(image)


def test_cnn_does_not_change_global_torch_seed():
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    CnnModel(seed=0)
    assert torch.equal(torch.rand(1), expected)
