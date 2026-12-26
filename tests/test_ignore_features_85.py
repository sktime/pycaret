"""Regression tests for ignored features during prediction."""

import numpy as np
import pandas as pd
import pytest

from pycaret.anomaly import AnomalyExperiment
from pycaret.clustering import ClusteringExperiment


@pytest.mark.parametrize(
    "experiment, model_name, result_columns",
    [
        (AnomalyExperiment, "iforest", ["Anomaly", "Anomaly_Score"]),
        (ClusteringExperiment, "kmeans", ["Cluster"]),
    ],
)
@pytest.mark.parametrize("seed", [0, 31])
@pytest.mark.parametrize("ignored_kind", ["string", "number"])
def test_predict_ignored_feature(
    experiment, model_name, result_columns, seed, ignored_kind
):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        rng.normal(size=(40, 3)).astype(np.float32), columns=["a", "b", "c"]
    )
    data["row_id"] = (
        [f"row_{i}" for i in range(40)]
        if ignored_kind == "string"
        else 10000 + np.arange(40)
    )
    exp = experiment()
    exp.setup(
        data=data,
        ignore_features=["row_id"],
        normalize=True,
        n_jobs=1,
        session_id=seed,
        verbose=False,
        html=False,
        memory=False,
    )
    model = exp.create_model(model_name, verbose=False)
    query = data.iloc[:12].copy()
    expected = exp.predict_model(model, data=query.drop(columns="row_id"))
    actual = exp.predict_model(model, data=query)
    pd.testing.assert_frame_equal(actual[result_columns], expected[result_columns])
    assert query.equals(data.iloc[:12])


@pytest.mark.parametrize("seed", [3, 14])
@pytest.mark.parametrize("normalize", [True, False])
def test_prediction_ignores_multiple_columns(seed, normalize):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        rng.normal(size=(36, 3)).astype(np.float32), columns=["a", "b", "c"]
    )
    data["id"] = [f"id-{i}" for i in range(36)]
    data["note"] = np.arange(36)
    exp = AnomalyExperiment()
    exp.setup(
        data=data,
        ignore_features=["id", "note"],
        normalize=normalize,
        n_jobs=1,
        session_id=seed,
        verbose=False,
        html=False,
        memory=False,
    )
    model = exp.create_model("iforest", verbose=False)
    cols = ["Anomaly", "Anomaly_Score"]
    base_query = data.iloc[[0, 3, 4, 8, 9, 17]].drop(columns=["id", "note"])
    expected = exp.predict_model(model, data=base_query)
    for mask in range(4):
        for positions in ("first", "last", "middle"):
            query = base_query.copy()
            extras = []
            if mask & 1:
                query["id"] = "unseen-ID"
                extras.append("id")
            if mask & 2:
                query["note"] = np.nan
                extras.append("note")
            if positions == "first":
                query = query[extras + list(base_query.columns)]
            elif positions == "middle":
                query = query[["a"] + extras + ["b", "c"]]
            before = query.copy(deep=True)
            actual = exp.predict_model(model, data=query)
            pd.testing.assert_frame_equal(actual[cols], expected[cols])
            pd.testing.assert_frame_equal(query, before)
    # Preserve data=None path against clean training rows (all indices retained).
    pd.testing.assert_frame_equal(
        exp.predict_model(model, data=None)[cols],
        exp.predict_model(model, data=data.drop(columns=["id", "note"]))[cols],
    )
