"""Cálculos educativos para comparar apuestas combinadas y sencillas."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass


MAX_SELECTIONS = 15


@dataclass(frozen=True)
class BetSelection:
    probability: float
    decimal_odds: float


@dataclass(frozen=True)
class ParlayResult:
    combined_odds: float
    win_probability: float
    payout_if_won: float
    net_profit_if_won: float
    expected_value_ratio: float


@dataclass(frozen=True)
class SinglesResult:
    stake_per_bet: float
    average_odds: float
    probability_net_profit: float
    probability_lose_all: float
    max_payout: float
    expected_payout: float
    expected_net_profit: float
    expected_value_ratio: float


@dataclass(frozen=True)
class BettingSimulation:
    budget: float
    parlay: ParlayResult
    singles: SinglesResult


def simulate_betting_modes(
    selections: Sequence[BetSelection],
    budget: float,
) -> BettingSimulation:
    """Calcula ambos modos y escenarios sencillos exactos bajo independencia."""
    if not selections:
        raise ValueError("Selecciona al menos un partido para simular.")
    if len(selections) > MAX_SELECTIONS:
        raise ValueError(
            f"La simulación exacta permite hasta {MAX_SELECTIONS} partidos."
        )
    _validate_number(budget, "El presupuesto")
    if budget < 0:
        raise ValueError("El presupuesto no puede ser negativo.")

    for selection in selections:
        if not isinstance(selection, BetSelection):
            raise ValueError("Cada selección debe tener probabilidad y cuota decimal.")
        _validate_number(selection.probability, "La probabilidad del modelo")
        _validate_number(selection.decimal_odds, "La cuota decimal")
        if not 0 <= selection.probability <= 1:
            raise ValueError("La probabilidad debe estar entre 0 y 1.")
        if selection.decimal_odds <= 1:
            raise ValueError("La cuota decimal debe ser mayor que 1.")

    count = len(selections)
    combined_odds = math.prod(selection.decimal_odds for selection in selections)
    parlay_probability = math.prod(selection.probability for selection in selections)
    parlay_payout = budget * combined_odds
    parlay = ParlayResult(
        combined_odds=combined_odds,
        win_probability=parlay_probability,
        payout_if_won=parlay_payout,
        net_profit_if_won=parlay_payout - budget,
        expected_value_ratio=parlay_probability * combined_odds - 1,
    )

    stake_per_bet = budget / count
    average_odds = sum(selection.decimal_odds for selection in selections) / count
    max_payout = stake_per_bet * sum(
        selection.decimal_odds for selection in selections
    )
    expected_payout = stake_per_bet * sum(
        selection.probability * selection.decimal_odds
        for selection in selections
    )
    singles_ev = (
        sum(
            selection.probability * selection.decimal_odds
            for selection in selections
        )
        / count
        - 1
    )

    probability_net_profit = 0.0
    probability_lose_all = 0.0
    for scenario in itertools.product((False, True), repeat=count):
        scenario_probability = 1.0
        scenario_payout = 0.0
        wins = 0
        for selection, won in zip(selections, scenario):
            if won:
                scenario_probability *= selection.probability
                scenario_payout += stake_per_bet * selection.decimal_odds
                wins += 1
            else:
                scenario_probability *= 1 - selection.probability
        if wins == 0:
            probability_lose_all += scenario_probability
        if scenario_payout > budget and not math.isclose(
            scenario_payout, budget, rel_tol=1e-12, abs_tol=1e-9
        ):
            probability_net_profit += scenario_probability

    singles = SinglesResult(
        stake_per_bet=stake_per_bet,
        average_odds=average_odds,
        probability_net_profit=probability_net_profit,
        probability_lose_all=probability_lose_all,
        max_payout=max_payout,
        expected_payout=expected_payout,
        expected_net_profit=expected_payout - budget,
        expected_value_ratio=singles_ev,
    )
    return BettingSimulation(budget=budget, parlay=parlay, singles=singles)


def _validate_number(value: float, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} debe ser un número finito.")
