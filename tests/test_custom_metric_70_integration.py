"""Public PyCaret add_metric regression, model trained only on synthetic examples."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from pycaret.classification import ClassificationExperiment


@pytest.mark.parametrize("seed", [0, 7])
def test_add_metric_two_argument_callback(seed):
    X, y = make_classification(n_samples=90, n_features=4, random_state=seed)
    df = pd.DataFrame(X, columns=list("abcd"))
    df["y"] = y
    exp = ClassificationExperiment()
    exp.setup(
        df,
        target="y",
        session_id=seed,
        fold=3,
        n_jobs=1,
        memory=False,
        verbose=False,
        html=False,
    )

    def metric(y, p):
        return 1 + (np.asarray(y) == np.asarray(p)).mean()

    exp.add_metric("m", "M", metric)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        exp.create_model("lr", verbose=False)
    results = exp.pull()
    # Three positive fold scores, exactly one more than stock accuracy.
    fold_results = results.loc[[0, 1, 2]] if 0 in results.index else results.iloc[:3]
    np.testing.assert_allclose(
        fold_results["M"], 1 + fold_results["Accuracy"], atol=1e-4
    )
