import math

import numpy as np
import pandas as pd
import pytest

from app.core.exceptions import InfeasiblePortfolioError, OptimizationError, PortfolioError
from app.services.portfolio_optimizer import optimize_portfolio

TRADING_DAYS = 252


def _frame(columns: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(columns)


def _moments(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mu = frame.mean().to_numpy(dtype=float) * TRADING_DAYS
    cov = frame.cov().to_numpy(dtype=float) * TRADING_DAYS
    cov = (cov + cov.T) / 2.0
    return mu, cov


def _volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    variance = float(weights @ cov @ weights)
    return math.sqrt(max(variance, 0.0))


def _vector(result: dict[str, float], columns: list[str]) -> np.ndarray:
    return np.array([result[column] for column in columns], dtype=float)


def _assert_feasible(result: dict[str, float], frame: pd.DataFrame, risk_level: float, max_weight: float):
    assert list(result) == list(frame.columns)
    weights = _vector(result, list(frame.columns))
    assert np.all(weights >= -1e-8)
    assert np.all(weights <= max_weight + 1e-8)
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-6)
    _, cov = _moments(frame)
    assert _volatility(weights, cov) <= risk_level + 1e-5


def test_loose_risk_puts_full_weight_on_the_highest_return():
    rng = np.random.default_rng(1)
    frame = _frame(
        {
            "LOW": rng.normal(0.0001, 1e-5, 200),
            "HIGH": rng.normal(0.002, 1e-5, 200),
        }
    )

    result = optimize_portfolio(frame, risk_level=1.0, max_weight=1.0)

    _assert_feasible(result, frame, 1.0, 1.0)
    assert result["HIGH"] == pytest.approx(1.0, abs=1e-6)
    assert result["LOW"] == pytest.approx(0.0, abs=1e-6)


def test_weight_cap_fills_the_best_assets_first_when_risk_does_not_bind():
    rng = np.random.default_rng(2)
    frame = _frame(
        {
            "A": rng.normal(0.003, 1e-5, 180),
            "B": rng.normal(0.002, 1e-5, 180),
            "C": rng.normal(0.001, 1e-5, 180),
        }
    )

    result = optimize_portfolio(frame, risk_level=1.0, max_weight=0.4)

    _assert_feasible(result, frame, 1.0, 0.4)
    assert result["A"] == pytest.approx(0.4, abs=1e-6)
    assert result["B"] == pytest.approx(0.4, abs=1e-6)
    assert result["C"] == pytest.approx(0.2, abs=1e-6)


def test_binding_risk_matches_a_two_asset_grid():
    rng = np.random.default_rng(3)
    frame = _frame(
        {
            "H": rng.normal(0.004, 0.02, 1200),
            "L": rng.normal(0.0001, 0.001, 1200),
        }
    )
    mu, cov = _moments(frame)
    risk_level = 0.12
    result = optimize_portfolio(frame, risk_level=risk_level, max_weight=1.0)
    _assert_feasible(result, frame, risk_level, 1.0)

    best_return = -math.inf
    best_weight = None
    for weight in np.linspace(0.0, 1.0, 2001):
        candidate = np.array([weight, 1.0 - weight])
        if _volatility(candidate, cov) <= risk_level + 1e-5:
            expected = float(mu @ candidate)
            if expected > best_return:
                best_return = expected
                best_weight = weight

    assert best_weight is not None
    assert result["H"] == pytest.approx(best_weight, abs=0.01)
    assert result["H"] < 0.95


def test_binding_risk_beats_random_feasible_portfolios():
    rng = np.random.default_rng(4)
    frame = _frame(
        {
            "H": rng.normal(0.004, 0.02, 1500),
            "M": rng.normal(0.001, 0.01, 1500),
            "L": rng.normal(0.0, 0.001, 1500),
        }
    )
    mu, cov = _moments(frame)
    assert mu[0] > mu[1] > mu[2]
    risk_level = 0.12
    result = optimize_portfolio(frame, risk_level=risk_level, max_weight=1.0)
    _assert_feasible(result, frame, risk_level, 1.0)
    assert result["H"] < 0.95

    samples = rng.dirichlet(np.ones(3), size=500)
    vols = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", samples, cov, samples), 0.0))
    feasible = samples[vols <= risk_level + 1e-5]
    assert len(feasible) > 0
    best_sample = float(np.max(feasible @ mu))
    optimized = float(_vector(result, list(frame.columns)) @ mu)
    assert optimized >= best_sample - 1e-3


def test_rejects_concentration_that_cannot_sum_to_one():
    frame = _frame({"A": np.array([0.01, 0.02]), "B": np.array([0.0, 0.01]), "C": np.array([-0.01, 0.0])})

    with pytest.raises(InfeasiblePortfolioError, match="100%"):
        optimize_portfolio(frame, risk_level=1.0, max_weight=0.2)


def test_rejects_non_finite_and_insufficient_rows():
    frame = _frame({"A": np.array([0.01, np.nan, 0.02]), "B": np.array([0.0, 0.01, -0.01])})
    with pytest.raises(PortfolioError):
        optimize_portfolio(frame, risk_level=1.0, max_weight=1.0)

    short = frame.dropna().iloc[:1]
    with pytest.raises(PortfolioError, match="observaciones"):
        optimize_portfolio(short, risk_level=1.0, max_weight=1.0)


def test_reports_when_minimum_risk_exceeds_the_limit():
    rng = np.random.default_rng(5)
    frame = _frame(
        {
            "A": rng.normal(0.0, 0.04, 300),
            "B": rng.normal(0.0, 0.05, 300),
        }
    )

    with pytest.raises(InfeasiblePortfolioError, match="factible"):
        optimize_portfolio(frame, risk_level=0.01, max_weight=1.0)


def test_handles_duplicated_series_without_inventing_weights():
    rng = np.random.default_rng(6)
    base = rng.normal(0.0004, 0.01, 250)
    frame = _frame({"A": base, "COPY": base.copy(), "B": rng.normal(0.0001, 0.008, 250)})

    result = optimize_portfolio(frame, risk_level=1.0, max_weight=0.5)

    _assert_feasible(result, frame, 1.0, 0.5)


def test_single_asset_receives_full_weight_when_its_risk_fits():
    frame = _frame({"AAPL": np.array([0.01, -0.02, 0.004, 0.001, -0.003])})

    result = optimize_portfolio(frame, risk_level=1.0, max_weight=1.0)

    assert result == {"AAPL": 1.0}


def test_rejects_invalid_parameters_and_failed_solver(monkeypatch):
    frame = _frame({"A": np.array([0.01, 0.02, -0.01]), "B": np.array([0.0, 0.01, 0.02])})

    with pytest.raises(InfeasiblePortfolioError):
        optimize_portfolio(frame, risk_level=0.0, max_weight=1.0)
    with pytest.raises(InfeasiblePortfolioError):
        optimize_portfolio(frame, risk_level=1.0, max_weight=1.5)
    with pytest.raises(InfeasiblePortfolioError):
        optimize_portfolio(frame, risk_level=float("nan"), max_weight=0.5)

    def explode(*_args, **_kwargs):
        raise OptimizationError("fallo forzado")

    monkeypatch.setattr("app.services.portfolio_optimizer._solve", explode)
    noisy = _frame(
        {
            "H": np.random.default_rng(8).normal(0.01, 0.05, 80),
            "L": np.random.default_rng(8).normal(0.0, 0.001, 80),
        }
    )
    with pytest.raises(PortfolioError):
        optimize_portfolio(noisy, risk_level=0.05, max_weight=1.0)
