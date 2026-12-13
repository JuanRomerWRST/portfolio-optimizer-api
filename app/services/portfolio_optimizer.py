"""Optimización media-varianza de Markowitz con SLSQP.

Maximiza el retorno esperado anualizado sujeto a una volatilidad anualizada
máxima, pesos no negativos, un techo por activo y plena inversión.
"""

import logging
import math

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, minimize

from app.core.config import (
    BOUND_TOLERANCE,
    MIN_OBSERVATIONS,
    RISK_TOLERANCE,
    SOLVER_MAX_ITER,
    SUM_TOLERANCE,
    TRADING_DAYS_PER_YEAR,
    WEIGHT_DECIMALS,
)
from app.core.exceptions import InfeasiblePortfolioError, OptimizationError

logger = logging.getLogger(__name__)


def optimize_portfolio(
    returns: pd.DataFrame,
    risk_level: float,
    max_weight: float,
) -> dict[str, float]:
    """Calcula los pesos óptimos. Las claves son los tickers de entrada."""
    frame = _validate_returns(returns)
    risk_level = _as_risk_level(risk_level)
    max_weight = _as_max_weight(max_weight, n_assets=frame.shape[1])
    mu_annual, cov_annual = _annualized_moments(frame)

    starts = _candidate_starts(mu_annual, max_weight)
    w_min = _minimum_variance_portfolio(cov_annual, max_weight, starts)
    min_vol = _volatility(w_min, cov_annual)
    if min_vol > risk_level + RISK_TOLERANCE:
        raise InfeasiblePortfolioError(
            "No existe un portafolio factible para el riesgo solicitado. "
            f"La volatilidad anualizada mínima es {min_vol:.6f} y risk_level es {risk_level:.6f}."
        )

    greedy = _greedy_max_return(mu_annual, max_weight)
    if _volatility(greedy, cov_annual) <= risk_level + RISK_TOLERANCE:
        chosen = greedy
    else:
        chosen = _maximize_return(mu_annual, cov_annual, max_weight, risk_level, w_min, greedy)

    weights = _serialize(chosen, list(frame.columns), max_weight, cov_annual, risk_level)
    logger.info(
        "Portafolio optimizado: activos=%s observaciones=%s risk_level=%s max_weight=%s",
        frame.shape[1],
        frame.shape[0],
        risk_level,
        max_weight,
    )
    return weights


def _validate_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame):
        raise InfeasiblePortfolioError("Los retornos deben entregarse como una tabla de activos.")
    if returns.shape[1] < 1 or returns.shape[0] < MIN_OBSERVATIONS:
        raise InfeasiblePortfolioError(
            f"Se requieren al menos {MIN_OBSERVATIONS} observaciones y un activo para optimizar."
        )
    try:
        values = returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise InfeasiblePortfolioError("Los retornos deben ser numéricos.") from exc
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise InfeasiblePortfolioError("Los retornos contienen valores nulos o no finitos.")

    tickers = [str(column).strip() for column in returns.columns]
    if any(not ticker for ticker in tickers) or len(set(tickers)) != len(tickers):
        raise InfeasiblePortfolioError("Los tickers deben ser únicos y no vacíos.")
    return pd.DataFrame(values, columns=tickers)


def _as_risk_level(risk_level: object) -> float:
    number = _as_finite_number(risk_level, "risk_level")
    if number <= 0:
        raise InfeasiblePortfolioError(
            "risk_level debe ser mayor que cero. Representa la volatilidad anualizada máxima en decimal."
        )
    return number


def _as_max_weight(max_weight: object, n_assets: int) -> float:
    number = _as_finite_number(max_weight, "max_weight")
    if number <= 0 or number > 1:
        raise InfeasiblePortfolioError("max_weight debe ser mayor que cero y menor o igual a 1.")
    capacity = n_assets * number
    if capacity < 1.0 - 1e-9:
        raise InfeasiblePortfolioError(
            "No es posible invertir el 100% del capital: "
            f"{n_assets} activos con peso máximo {number:.6f} cubren como máximo {capacity:.6f}. "
            "El número de activos multiplicado por max_weight tiene que ser al menos 1."
        )
    return number


def _as_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InfeasiblePortfolioError(f"{name} debe ser numérico.")
    number = float(value)
    if not math.isfinite(number):
        raise InfeasiblePortfolioError(f"{name} debe ser un número finito.")
    return number


def _annualized_moments(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mu_annual = np.ascontiguousarray(frame.mean().to_numpy(dtype=float) * TRADING_DAYS_PER_YEAR)
    cov = np.atleast_2d(frame.cov().to_numpy(dtype=float))
    cov = (cov + cov.T) / 2.0
    cov_annual = np.ascontiguousarray(cov * TRADING_DAYS_PER_YEAR)
    n_assets = frame.shape[1]
    if cov_annual.shape != (n_assets, n_assets) or not np.all(np.isfinite(mu_annual)):
        raise InfeasiblePortfolioError("No se pudo estimar el retorno esperado.")
    if not np.all(np.isfinite(cov_annual)):
        raise InfeasiblePortfolioError("No se pudo estimar una covarianza utilizable.")
    return mu_annual, cov_annual


def _candidate_starts(mu_annual: np.ndarray, max_weight: float) -> list[np.ndarray]:
    n_assets = mu_annual.size
    starts = [_greedy_max_return(mu_annual, max_weight)]
    equal = _repair_weights(np.full(n_assets, 1.0 / n_assets), max_weight)
    starts.append(equal)
    for shift in range(min(n_assets, 3)):
        raw = np.zeros(n_assets)
        remaining = 1.0
        for offset in range(n_assets):
            if remaining <= 1e-15:
                break
            index = (offset + shift) % n_assets
            take = min(max_weight, remaining)
            raw[index] = take
            remaining -= take
        starts.append(_repair_weights(raw, max_weight))
    return starts


def _minimum_variance_portfolio(
    cov_annual: np.ndarray,
    max_weight: float,
    starts: list[np.ndarray],
) -> np.ndarray:
    n_assets = cov_annual.shape[0]
    bounds = Bounds(np.zeros(n_assets), np.full(n_assets, max_weight))
    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: float(np.sum(weights) - 1.0),
            "jac": lambda weights: np.ones(n_assets),
        }
    ]

    def objective(weights: np.ndarray) -> float:
        return float(weights @ cov_annual @ weights)

    def jacobian(weights: np.ndarray) -> np.ndarray:
        return 2.0 * (cov_annual @ weights)

    best: np.ndarray | None = None
    best_variance = math.inf
    for start in starts:
        result = _solve(objective, start, bounds, constraints, jacobian)
        candidate = _coerce_box(result.x if result.x is not None else None, max_weight)
        if candidate is None:
            continue
        variance = float(candidate @ cov_annual @ candidate)
        if variance < best_variance:
            best = candidate
            best_variance = variance

    if best is None:
        raise OptimizationError(
            "No fue posible calcular el portafolio de mínima varianza con los datos enviados."
        )
    return best


def _maximize_return(
    mu_annual: np.ndarray,
    cov_annual: np.ndarray,
    max_weight: float,
    risk_level: float,
    w_min: np.ndarray,
    greedy: np.ndarray,
) -> np.ndarray:
    n_assets = mu_annual.size
    risk_budget = risk_level**2
    bounds = Bounds(np.zeros(n_assets), np.full(n_assets, max_weight))
    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: float(np.sum(weights) - 1.0),
            "jac": lambda weights: np.ones(n_assets),
        },
        {
            "type": "ineq",
            "fun": lambda weights: float(risk_budget - weights @ cov_annual @ weights),
            "jac": lambda weights: -2.0 * (cov_annual @ weights),
        },
    ]

    def objective(weights: np.ndarray) -> float:
        return -float(mu_annual @ weights)

    def jacobian(weights: np.ndarray) -> np.ndarray:
        return -mu_annual

    boundary = _blend_until_feasible(greedy, w_min, cov_annual, risk_level, max_weight)
    starts = [boundary, w_min]
    generator = np.random.default_rng(0)
    for _ in range(3):
        shaken = _repair_weights(boundary + generator.normal(0.0, 0.02, size=n_assets), max_weight)
        starts.append(_blend_until_feasible(shaken, w_min, cov_annual, risk_level, max_weight))

    best: np.ndarray | None = None
    best_return = -math.inf

    def consider(candidate: np.ndarray | None) -> None:
        nonlocal best, best_return
        if candidate is None or not _respects_budget(candidate, max_weight, cov_annual, risk_level):
            return
        expected = float(mu_annual @ candidate)
        if expected > best_return:
            best = np.array(candidate, copy=True)
            best_return = expected

    # Piso: la proyección factible del vértice de máximo retorno. SLSQP puede mejorarla.
    consider(boundary)
    for start in starts:
        result = _solve(objective, start, bounds, constraints, jacobian)
        candidate = _coerce_box(result.x if result.x is not None else None, max_weight)
        if candidate is None or not _respects_budget(candidate, max_weight, cov_annual, risk_level):
            candidate = _blend_until_feasible(
                candidate if candidate is not None else start,
                w_min,
                cov_annual,
                risk_level,
                max_weight,
            )
        consider(candidate)

    if best is None:
        raise OptimizationError(
            "El optimizador no encontró un portafolio que cumpla el límite de riesgo y los pesos."
        )
    return best


def _solve(objective, start: np.ndarray, bounds: Bounds, constraints: list[dict], jacobian) -> object:
    options = {"maxiter": SOLVER_MAX_ITER, "ftol": 1e-12, "disp": False}
    with_gradient = minimize(
        objective,
        np.asarray(start, dtype=float),
        method="SLSQP",
        jac=jacobian,
        bounds=bounds,
        constraints=constraints,
        tol=1e-12,
        options=options,
    )
    if getattr(with_gradient, "success", False):
        return with_gradient
    return minimize(
        objective,
        np.asarray(start, dtype=float),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        tol=1e-12,
        options=options,
    )


def _greedy_max_return(mu_annual: np.ndarray, max_weight: float) -> np.ndarray:
    """Vértice óptimo del problema sin la restricción de riesgo.

    Con un objetivo lineal, el óptimo del politopo de pesos llena primero
    los activos de mayor retorno hasta max_weight.
    """
    order = np.argsort(-np.asarray(mu_annual, dtype=float), kind="mergesort")
    weights = np.zeros(mu_annual.shape[0], dtype=float)
    remaining = 1.0
    for index in order:
        if remaining <= 1e-15:
            break
        take = min(max_weight, remaining)
        weights[int(index)] = take
        remaining -= take
    return _repair_weights(weights, max_weight)


def _repair_weights(weights: np.ndarray, max_weight: float) -> np.ndarray:
    repaired = np.clip(np.asarray(weights, dtype=float), 0.0, max_weight)
    for _ in range(repaired.size + 5):
        gap = 1.0 - float(repaired.sum())
        if abs(gap) <= 1e-12:
            return repaired
        if gap < 0:
            positive = np.maximum(repaired, 0.0)
            positive_sum = float(positive.sum())
            if positive_sum <= 0:
                break
            repaired = np.clip(repaired + gap * (positive / positive_sum), 0.0, max_weight)
        else:
            room = np.maximum(max_weight - repaired, 0.0)
            room_sum = float(room.sum())
            if room_sum <= 1e-15:
                break
            repaired = np.clip(repaired + gap * (room / room_sum), 0.0, max_weight)
    return np.clip(repaired, 0.0, max_weight)


def _blend_until_feasible(
    preferred: np.ndarray,
    safe: np.ndarray,
    cov_annual: np.ndarray,
    risk_level: float,
    max_weight: float,
) -> np.ndarray:
    preferred = _repair_weights(preferred, max_weight)
    safe = _repair_weights(safe, max_weight)
    if _respects_budget(preferred, max_weight, cov_annual, risk_level):
        return preferred
    if not _respects_budget(safe, max_weight, cov_annual, risk_level):
        return safe

    best = safe
    low = 0.0
    high = 1.0
    for _ in range(40):
        mid = (low + high) / 2.0
        candidate = _repair_weights((1.0 - mid) * preferred + mid * safe, max_weight)
        if _respects_budget(candidate, max_weight, cov_annual, risk_level):
            best = candidate
            high = mid
        else:
            low = mid
    return best


def _coerce_box(weights: object, max_weight: float) -> np.ndarray | None:
    if weights is None:
        return None
    array = np.asarray(weights, dtype=float)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        return None
    array[np.abs(array) < 1e-12] = 0.0
    outside = np.any(array < -BOUND_TOLERANCE) or np.any(array > max_weight + BOUND_TOLERANCE)
    if outside or abs(float(array.sum()) - 1.0) > SUM_TOLERANCE:
        array = _repair_weights(array, max_weight)
    else:
        array = np.clip(array, 0.0, max_weight)
    if not np.all(np.isfinite(array)):
        return None
    return array


def _respects_budget(
    weights: np.ndarray,
    max_weight: float,
    cov_annual: np.ndarray,
    risk_level: float,
) -> bool:
    if weights.shape != (cov_annual.shape[0],) or not np.all(np.isfinite(weights)):
        return False
    if np.any(weights < -BOUND_TOLERANCE) or np.any(weights > max_weight + BOUND_TOLERANCE):
        return False
    if abs(float(weights.sum()) - 1.0) > SUM_TOLERANCE:
        return False
    return _volatility(weights, cov_annual) <= risk_level + RISK_TOLERANCE


def _volatility(weights: np.ndarray, cov_annual: np.ndarray) -> float:
    variance = float(weights @ cov_annual @ weights)
    if variance < 0.0:
        if variance < -1e-8:
            raise OptimizationError("La varianza del portafolio no es numéricamente válida.")
        variance = 0.0
    return math.sqrt(variance)


def _serialize(
    weights: np.ndarray,
    tickers: list[str],
    max_weight: float,
    cov_annual: np.ndarray,
    risk_level: float,
) -> dict[str, float]:
    for decimals in (WEIGHT_DECIMALS, 8, 10):
        quantized = _quantize(weights, decimals, max_weight)
        if quantized is not None and _respects_budget(quantized, max_weight, cov_annual, risk_level):
            return _as_mapping(quantized, tickers)
    if _respects_budget(weights, max_weight, cov_annual, risk_level):
        return _as_mapping(weights, tickers)
    raise OptimizationError("La solución dejó de cumplir las restricciones al preparar la respuesta.")


def _quantize(weights: np.ndarray, decimals: int, max_weight: float) -> np.ndarray | None:
    unit = 10.0 ** (-decimals)
    rounded = np.round(np.asarray(weights, dtype=float), decimals)
    rounded[np.abs(rounded) <= unit / 2.0] = 0.0
    rounded = np.clip(rounded, 0.0, max_weight)
    rounded = np.round(rounded, decimals)
    residual_units = int(round((1.0 - float(rounded.sum())) / unit))
    if residual_units == 0:
        return rounded
    if abs(residual_units) > 100_000:
        return None

    if residual_units > 0:
        room_units = np.floor((max_weight - rounded + 1e-12) / unit).astype(int)
        order = np.argsort(-room_units, kind="mergesort")
        for index in order:
            if residual_units <= 0:
                break
            give = min(int(room_units[index]), residual_units)
            if give <= 0:
                continue
            rounded[index] = round(float(rounded[index] + give * unit), decimals)
            residual_units -= give
    else:
        pending = -residual_units
        order = np.argsort(-rounded, kind="mergesort")
        for index in order:
            if pending <= 0:
                break
            available = int(round(float(rounded[index]) / unit))
            take = min(available, pending)
            if take <= 0:
                continue
            rounded[index] = round(float(rounded[index] - take * unit), decimals)
            pending -= take
        residual_units = -pending

    if residual_units != 0:
        return None
    return rounded


def _as_mapping(weights: np.ndarray, tickers: list[str]) -> dict[str, float]:
    mapping: dict[str, float] = {}
    for ticker, weight in zip(tickers, weights, strict=True):
        value = float(weight)
        mapping[ticker] = 0.0 if value == 0.0 else value
    return mapping
