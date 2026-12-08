"""Tests for the dataset construction. Run with:  pytest -q"""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from correlation_blind.data import (MAIN, RESID_COV, TARGET_CORR, corr3, generate,
                                    gaussian_bayes_accuracy, make_mix)

N_TRAIN, N_TEST = 4000, 20000


@pytest.fixture(scope="module")
def datasets():
    return {k: generate(f, N_TRAIN, N_TEST, seed=0) for k, f in MAIN.items()}


def test_target_matrix_is_feasible():
    # Residual covariance must be positive definite for the target to be reachable.
    assert np.all(np.linalg.eigvalsh(RESID_COV) > 0)
    assert np.all(np.linalg.eigvalsh(TARGET_CORR) > 0)


@pytest.mark.parametrize("name", list(MAIN))
def test_training_matrix_matches_target_exactly(datasets, name):
    Xtr, ytr, _, _ = datasets[name]
    assert np.abs(corr3(Xtr, ytr) - TARGET_CORR).max() < 1e-10


def test_all_datasets_share_one_matrix(datasets):
    mats = [corr3(d[0], d[1]) for d in datasets.values()]
    worst = max(np.abs(a - b).max() for a in mats for b in mats)
    assert worst < 1e-10


@pytest.mark.parametrize("name", list(MAIN))
def test_means_and_variances(datasets, name):
    Xtr = datasets[name][0]
    assert np.allclose(Xtr.mean(axis=0), 0, atol=1e-10)
    assert np.allclose(Xtr.var(axis=0, ddof=1), 1, atol=1e-10)


@pytest.mark.parametrize("name", list(MAIN))
def test_labels_binary_and_balanced(datasets, name):
    ytr, yte = datasets[name][1], datasets[name][3]
    for y in (ytr, yte):
        assert set(np.unique(y)) == {-1.0, 1.0}
        assert abs((y == 1).mean() - 0.5) < 1e-3


@pytest.mark.parametrize("name", list(MAIN))
def test_test_set_uses_frozen_transform(datasets, name):
    # A fresh test draw pushed through the frozen training transform matches only
    # approximately (sampling error), not exactly. Exact agreement would mean the
    # transform had been re-fitted on the test data.
    _, _, Xte, yte = datasets[name]
    dev = np.abs(corr3(Xte, yte) - TARGET_CORR).max()
    assert 1e-8 < dev < 0.10


def test_generation_is_deterministic():
    a = generate(MAIN["Rings"], 1000, 1000, seed=3)
    b = generate(MAIN["Rings"], 1000, 1000, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_different_seeds_give_different_data():
    a = generate(MAIN["Rings"], 1000, 1000, seed=3)[0]
    b = generate(MAIN["Rings"], 1000, 1000, seed=4)[0]
    assert not np.array_equal(a, b)


def test_hidden_structure_is_real(datasets):
    # Same correlations, but a nonlinear model finds far more signal than a linear one
    # on the XOR-like data, and not on the Gaussian data.
    def gap(name):
        Xtr, ytr, Xte, yte = datasets[name]
        lin = LogisticRegression().fit(Xtr, ytr).score(Xte, yte)
        tree = DecisionTreeClassifier(max_depth=8, random_state=0).fit(Xtr, ytr).score(Xte, yte)
        return tree - lin
    assert gap("XOR-like") > 0.25
    assert gap("Gaussian") < 0.05


def test_gaussian_bayes_ceiling():
    assert gaussian_bayes_accuracy() == pytest.approx(0.6628, abs=5e-4)


def test_mixing_parameter_keeps_correlations_matched():
    for alpha in (0.0, 0.5, 1.0):
        Xtr, ytr, _, _ = generate(make_mix(alpha), 2000, 2000, seed=0)
        assert np.abs(corr3(Xtr, ytr) - TARGET_CORR).max() < 1e-10
