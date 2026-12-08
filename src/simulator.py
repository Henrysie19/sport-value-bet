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
    label: str = ""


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


@dataclass(frozen=True)
class LadderTicket:
    name: str
    selections: tuple[BetSelection, ...]
    probability: float
    combined_odds: float
    stake: float
    potential_payout: float


@dataclass(frozen=True)
class LadderScenario:
    label: str
    probability: float
    total_payout: float
    net_result: float


@dataclass(frozen=True)
class LadderSimulation:
    budget: float
    ordered_selections: tuple[BetSelection, ...]
    safe_ticket: LadderTicket
    medium_ticket: LadderTicket
    emerging_ticket: LadderTicket
    scenarios: tuple[LadderScenario, ...]
    safe_cap_applied: bool


def simulate_betting_modes(
    selections: Sequence[BetSelection],
    budget: float,
) -> BettingSimulation:
    """Calcula ambos modos y escenarios sencillos exactos bajo independencia."""
    selections = _validate_selections(selections, budget)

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


def simulate_ladder(
    selections: Sequence[BetSelection],
    budget: float,
) -> LadderSimulation:
    """Calcula una escalera de tres tickets y sus escenarios de retorno."""
    selections = tuple(
        sorted(
            _validate_selections(selections, budget),
            key=lambda selection: selection.probability,
            reverse=True,
        )
    )
    count = len(selections)
    safe_selection = selections[0]
    raw_safe_stake = budget / safe_selection.decimal_odds
    safe_cap_applied = False

    if count == 1:
        safe_stake = budget
    elif budget > 0 and raw_safe_stake >= 0.75 * budget:
        safe_stake = 0.75 * budget
        safe_cap_applied = True
    else:
        safe_stake = raw_safe_stake

    remainder = budget - safe_stake
    if count == 1:
        medium_stake = 0.0
        emerging_stake = 0.0
    elif count == 2:
        medium_stake = remainder
        emerging_stake = 0.0
    else:
        medium_stake = _round_to_hundred(remainder * 0.65)
        if medium_stake > remainder:
            medium_stake = math.floor(remainder / 100) * 100
        emerging_stake = budget - safe_stake - medium_stake

    safe_ticket = _make_ladder_ticket(
        "Apuesta Segura (Escudo)",
        selections[:1],
        safe_stake,
    )
    medium_ticket = _make_ladder_ticket(
        "Apuesta Mediana (Motor)",
        selections[:2] if count >= 2 else (),
        medium_stake,
    )
    emerging_ticket = _make_ladder_ticket(
        "Apuesta Emergente (Cohete)",
        selections if count >= 3 else (),
        emerging_stake,
    )
    scenarios = _ladder_scenarios(
        selections,
        safe_ticket,
        medium_ticket,
        emerging_ticket,
        budget,
    )
    return LadderSimulation(
        budget=budget,
        ordered_selections=selections,
        safe_ticket=safe_ticket,
        medium_ticket=medium_ticket,
        emerging_ticket=emerging_ticket,
        scenarios=scenarios,
        safe_cap_applied=safe_cap_applied,
    )


def _validate_selections(
    selections: Sequence[BetSelection],
    budget: float,
) -> tuple[BetSelection, ...]:
    validated = tuple(selections)
    if not validated:
        raise ValueError("Selecciona al menos un partido para simular.")
    if len(validated) > MAX_SELECTIONS:
        raise ValueError(
            f"La simulación exacta permite hasta {MAX_SELECTIONS} partidos."
        )
    _validate_number(budget, "El presupuesto")
    if budget < 0:
        raise ValueError("El presupuesto no puede ser negativo.")

    for selection in validated:
        if not isinstance(selection, BetSelection):
            raise ValueError("Cada selección debe tener probabilidad y cuota decimal.")
        _validate_number(selection.probability, "La probabilidad del modelo")
        _validate_number(selection.decimal_odds, "La cuota decimal")
        if not 0 <= selection.probability <= 1:
            raise ValueError("La probabilidad debe estar entre 0 y 1.")
        if selection.decimal_odds <= 1:
            raise ValueError("La cuota decimal debe ser mayor que 1.")
        if not isinstance(selection.label, str):
            raise ValueError("La descripción de la selección debe ser texto.")
    return validated


def _make_ladder_ticket(
    name: str,
    selections: Sequence[BetSelection],
    stake: float,
) -> LadderTicket:
    picks = tuple(selections)
    combined_odds = (
        math.prod(selection.decimal_odds for selection in picks) if picks else 0.0
    )
    probability = math.prod(selection.probability for selection in picks) if picks else 0.0
    return LadderTicket(
        name=name,
        selections=picks,
        probability=probability,
        combined_odds=combined_odds,
        stake=stake,
        potential_payout=stake * combined_odds,
    )


def _ladder_scenarios(
    selections: tuple[BetSelection, ...],
    safe_ticket: LadderTicket,
    medium_ticket: LadderTicket,
    emerging_ticket: LadderTicket,
    budget: float,
) -> tuple[LadderScenario, ...]:
    probabilities = tuple(selection.probability for selection in selections)
    safe_fails = _scenario(
        "Falla el partido base P1",
        1 - probabilities[0],
        0,
        budget,
    )
    if len(selections) == 1:
        return (
            safe_fails,
            _scenario(
                "Acierta el único partido P1",
                probabilities[0],
                safe_ticket.potential_payout,
                budget,
            ),
        )

    only_safe_hits = _scenario(
        "Solo acierta el partido base P1",
        probabilities[0] * (1 - probabilities[1]),
        safe_ticket.potential_payout,
        budget,
    )
    if len(selections) == 2:
        return (
            safe_fails,
            only_safe_hits,
            _scenario(
                "Acierta P1 y P2 (todos)",
                probabilities[0] * probabilities[1],
                safe_ticket.potential_payout + medium_ticket.potential_payout,
                budget,
            ),
        )

    all_remaining_hit_probability = math.prod(probabilities[2:])
    first_two_only = _scenario(
        "Acierta P1 y P2; falla algún restante",
        probabilities[0]
        * probabilities[1]
        * (1 - all_remaining_hit_probability),
        safe_ticket.potential_payout + medium_ticket.potential_payout,
        budget,
    )
    all_hit = _scenario(
        "Acierta todos los partidos",
        math.prod(probabilities),
        safe_ticket.potential_payout
        + medium_ticket.potential_payout
        + emerging_ticket.potential_payout,
        budget,
    )
    return safe_fails, only_safe_hits, first_two_only, all_hit


def _scenario(
    label: str,
    probability: float,
    payout: float,
    budget: float,
) -> LadderScenario:
    return LadderScenario(
        label=label,
        probability=probability,
        total_payout=payout,
        net_result=payout - budget,
    )


def _round_to_hundred(amount: float) -> float:
    return float(math.floor(amount / 100 + 0.5) * 100)


def _validate_number(value: float, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} debe ser un número finito.")
