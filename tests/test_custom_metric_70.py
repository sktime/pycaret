"""Regression tests for custom cross-validation scorers."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.exceptions import FitFailedWarning
from sklearn.metrics import accuracy_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from pycaret.internal.metrics import make_scorer_with_error_score


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("predict_method", ["predict", "predict_proba"])
@pytest.mark.parametrize("sign", [True, False])
def test_custom_metric_cross_validation(seed, predict_method, sign):
    X, y = make_classification(
        n_samples=60, n_features=5, n_informative=3, n_redundant=0, random_state=seed
    )

    def metric(y_true, y_pred):
        if predict_method == "predict_proba":
            y_pred = np.asarray(y_pred) >= 0.5
        return 3 + accuracy_score(y_true, y_pred)

    scorer = make_scorer_with_error_score(
        metric, response_method=predict_method, greater_is_better=sign, error_score=0
    )
    oracle = make_scorer(metric, response_method=predict_method, greater_is_better=sign)
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    estimator = DecisionTreeClassifier(max_depth=2, random_state=seed)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        actual = cross_val_score(estimator, X, y, scoring=scorer, cv=cv)
    expected = cross_val_score(estimator, X, y, scoring=oracle, cv=cv)
    assert np.array_equal(actual, expected)
    assert not any(issubclass(w.category, FitFailedWarning) for w in seen)


def test_explicit_weight_forwarded():
    model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
        [[0], [1], [2], [3]], [0, 1, 1, 1]
    )
    X = np.array([[0], [1], [2], [3]])
    y = np.array([0, 0, 1, 1])
    w = np.array([1, 5, 2, 3])

    def metric(y_true, y_pred, sample_weight=None):
        return accuracy_score(y_true, y_pred, sample_weight=sample_weight)

    scorer = make_scorer_with_error_score(metric, error_score=0)
    assert scorer(model, X, y, sample_weight=w) == metric(
        y, model.predict(X), sample_weight=w
    )


def test_error_score_contract_preserved():
    model = DecisionTreeClassifier(random_state=0).fit([[0], [1]], [0, 1])

    def invalid(y_true, y_pred):
        raise ValueError("real metric error")

    scorer = make_scorer_with_error_score(invalid, error_score=-123)
    with pytest.warns(FitFailedWarning, match="real metric error"):
        assert scorer(model, [[0], [1]], [0, 1]) == -123


def test_constant_custom_score_kwarg():
    model = DecisionTreeClassifier(random_state=0).fit([[0], [1]], [0, 1])

    def metric(y_true, y_pred, offset):
        return offset

    scorer = make_scorer_with_error_score(metric, error_score=0, offset=19)
    assert scorer(model, [[0], [1]], [0, 1]) == 19
