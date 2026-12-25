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
    fixture_source_id: str | None = None
    outcome: str | None = None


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
    shield_selection: BetSelection | None = None,
    motor_selections: Sequence[BetSelection] | None = None,
    emerging_selections: Sequence[BetSelection] | None = None,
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
    if shield_selection is None:
        safe_selection = selections[0]
    else:
        safe_selection = _validate_selections((shield_selection,), budget)[0]
        selected_fixtures = {
            selection.fixture_source_id
            for selection in selections
            if selection.fixture_source_id is not None
        }
        if (
            safe_selection.fixture_source_id is not None
            and safe_selection.fixture_source_id not in selected_fixtures
        ):
            raise ValueError(
                "El partido del Escudo debe estar entre los partidos seleccionados."
            )
    separate_primary_bet = count == 1 and not any(
        selection.fixture_source_id == safe_selection.fixture_source_id
        and selection.outcome == safe_selection.outcome
        for selection in selections
    )
    raw_safe_stake = budget / safe_selection.decimal_odds
    safe_cap_applied = False

    if count == 1 and not separate_primary_bet:
        safe_stake = budget
    elif budget > 0 and raw_safe_stake >= 0.75 * budget:
        safe_stake = 0.75 * budget
        safe_cap_applied = True
    else:
        safe_stake = raw_safe_stake

    remainder = budget - safe_stake
    if count == 1:
        medium_stake = remainder if separate_primary_bet else 0.0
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
        (safe_selection,),
        safe_stake,
    )
    if count >= 2:
        default_motor_selections = selections[:2]
    elif separate_primary_bet:
        default_motor_selections = selections
    else:
        default_motor_selections = ()
    medium_selections = _validate_tier_selections(
        motor_selections,
        selections,
        default_motor_selections,
        "Motor",
    )
    default_emerging_selections = selections if count >= 3 else ()
    emerging_ticket_selections = _validate_tier_selections(
        emerging_selections,
        selections,
        default_emerging_selections,
        "Cohete",
    )
    medium_ticket = _make_ladder_ticket(
        "Apuesta Mediana (Motor)",
        medium_selections,
        medium_stake,
    )
    emerging_ticket = _make_ladder_ticket(
        "Apuesta Emergente (Cohete)",
        emerging_ticket_selections,
        emerging_stake,
    )
    if medium_ticket.stake > 0 and not medium_ticket.selections:
        raise ValueError("Motor necesita al menos una selección.")
    if emerging_ticket.stake > 0 and not emerging_ticket.selections:
        raise ValueError("Cohete necesita al menos una selección.")
    scenarios = _ladder_scenarios(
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


def _validate_tier_selections(
    requested: Sequence[BetSelection] | None,
    available: Sequence[BetSelection],
    defaults: Sequence[BetSelection],
    tier_name: str,
) -> tuple[BetSelection, ...]:
    if requested is None:
        return tuple(defaults)
    chosen = tuple(requested)
    if any(not isinstance(selection, BetSelection) for selection in chosen):
        raise ValueError(f"{tier_name} debe usar selecciones de apuestas válidas.")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"{tier_name} no puede repetir selecciones.")
    if any(selection not in available for selection in chosen):
        raise ValueError(
            f"{tier_name} solo puede usar las selecciones principales configuradas."
        )
    selected = set(chosen)
    return tuple(selection for selection in available if selection in selected)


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
        if selection.fixture_source_id is not None and (
            not isinstance(selection.fixture_source_id, str)
            or not selection.fixture_source_id
        ):
            raise ValueError("El ID del partido debe ser texto no vacío.")
        if (selection.fixture_source_id is None) != (selection.outcome is None):
            raise ValueError("El partido y resultado deben especificarse juntos.")
        if selection.outcome is not None and selection.outcome not in {"1", "X", "2"}:
            raise ValueError("El resultado debe ser '1', 'X' o '2'.")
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
    safe_ticket: LadderTicket,
    medium_ticket: LadderTicket,
    emerging_ticket: LadderTicket,
    budget: float,
) -> tuple[LadderScenario, ...]:
    tickets = (
        ("Escudo", safe_ticket),
        ("Motor", medium_ticket),
        ("Cohete", emerging_ticket),
    )
    selections = tuple(
        dict.fromkeys(
            selection
            for _, ticket in tickets
            for selection in ticket.selections
        )
    )
    group_for_selection: dict[BetSelection, tuple[str, str]] = {}
    group_outcomes: dict[tuple[str, str], dict[str, float]] = {}
    for index, selection in enumerate(selections):
        if selection.fixture_source_id is None:
            group = ("selection", str(index))
            outcome = "hit"
        else:
            group = ("fixture", selection.fixture_source_id)
            outcome = selection.outcome or ""
        group_for_selection[selection] = group
        outcomes = group_outcomes.setdefault(group, {})
        existing_probability = outcomes.get(outcome)
        if existing_probability is not None and not math.isclose(
            existing_probability,
            selection.probability,
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Las selecciones del mismo resultado deben tener la misma probabilidad."
            )
        outcomes[outcome] = selection.probability

    states_by_group: list[
        tuple[tuple[str | None, float], ...]
    ] = []
    for outcomes in group_outcomes.values():
        if "hit" in outcomes:
            probability = outcomes["hit"]
            states_by_group.append(
                (("hit", probability), (None, 1 - probability))
            )
            continue
        probability_sum = sum(outcomes.values())
        if probability_sum > 1 + 1e-12:
            raise ValueError(
                "Las probabilidades de resultados del mismo partido no pueden "
                "sumar más de 100%."
            )
        states = [(outcome, probability) for outcome, probability in outcomes.items()]
        remaining_probability = max(0.0, 1 - probability_sum)
        if remaining_probability > 1e-12:
            states.append((None, remaining_probability))
        states_by_group.append(tuple(states))

    group_keys = tuple(group_outcomes)
    probabilities_by_winners: dict[tuple[bool, ...], float] = {}
    for states in itertools.product(*states_by_group):
        scenario_probability = math.prod(state[1] for state in states)
        if scenario_probability <= 0:
            continue
        outcome_by_group = dict(zip(group_keys, (state[0] for state in states)))
        winners = tuple(
            bool(ticket.selections)
            and all(
                outcome_by_group[group_for_selection[selection]]
                == (
                    selection.outcome
                    if selection.fixture_source_id is not None
                    else "hit"
                )
                for selection in ticket.selections
            )
            for _, ticket in tickets
        )
        probabilities_by_winners[winners] = (
            probabilities_by_winners.get(winners, 0.0) + scenario_probability
        )

    scenarios: list[LadderScenario] = []
    for winners, probability in probabilities_by_winners.items():
        payout = sum(
            ticket.potential_payout
            for won, (_, ticket) in zip(winners, tickets)
            if won
        )
        labels = [
            f"{name} {'acierta' if won else 'falla'}"
            if ticket.selections
            else f"{name} no aplica"
            for won, (name, ticket) in zip(winners, tickets)
        ]
        scenarios.append(
            _scenario("; ".join(labels), probability, payout, budget)
        )
    return tuple(scenarios)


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
