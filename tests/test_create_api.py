import runpy
import sys

import pytest

import pycaret.classification
import pycaret.datasets
import pycaret.regression

if sys.platform == "win32":
    pytest.skip("Skipping test module on Windows", allow_module_level=True)


def test_classification_create_api():
    # loading dataset
    data = pycaret.datasets.get_data("blood")

    # initialize setup
    pycaret.classification.setup(
        data,
        target="Class",
        html=False,
        n_jobs=1,
    )

    # train model
    lr = pycaret.classification.create_model("lr")

    # create api
    pycaret.classification.create_api(lr, "blood_api")
    namespace = runpy.run_path("blood_api.py")
    assert "/predict" in namespace["app"].openapi()["paths"]
    assert namespace["input_model"]() is not None
    assert namespace["output_model"]().prediction is not None


def test_regression_create_api():
    # loading dataset
    data = pycaret.datasets.get_data("boston")

    # initialize setup
    pycaret.regression.setup(
        data,
        target="medv",
        html=False,
        n_jobs=1,
    )

    # train model
    lr = pycaret.regression.create_model("lr")

    # create api
    pycaret.regression.create_api(lr, "boston_api")
    namespace = runpy.run_path("boston_api.py")
    assert "/predict" in namespace["app"].openapi()["paths"]
    assert namespace["input_model"]() is not None
    assert namespace["output_model"]().prediction is not None
