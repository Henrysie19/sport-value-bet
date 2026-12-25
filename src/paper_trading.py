"""Persistencia y liquidación de portafolios simulados."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

import pandas as pd
from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection, Engine

from .database import (
    Fixture,
    MatchOutcome,
    SimulatedPortfolio,
    SimulatedPortfolioBenchmark,
    SimulatedTicket,
    SimulatedTicketLeg,
    get_engine,
)
from .simulator import LadderSimulation


TIER_NAMES = (
    "Segura (Escudo)",
    "Mediana (Motor)",
    "Emergente (Cohete)",
)
_CENT = Decimal("0.01")
_FOUR_DECIMALS = Decimal("0.0001")


@dataclass(frozen=True)
class PaperTradingSelection:
    fixture_source_id: str
    match_label: str
    bet_label: str
    kickoff_utc: datetime
    selection: str
    frozen_odds: float
    frozen_model_prob: float


def freeze_ladder_portfolio(
    simulation: LadderSimulation,
    selections: Sequence[PaperTradingSelection],
    *,
    notes: str | None = None,
    now_utc: datetime | None = None,
    engine: Engine | None = None,
) -> int:
    """Guarda el portafolio y sus tres tickets en una transacción."""
    now = _require_aware_utc(now_utc or datetime.now(timezone.utc), "now_utc")
    prepared = _validate_frozen_selections(simulation, selections, now)
    if notes is not None and not isinstance(notes, str):
        raise ValueError("La casa de apuestas debe ser texto.")
    normalized_notes = notes.strip() if notes and notes.strip() else None

    total_stake = _as_decimal(simulation.budget, "El presupuesto").quantize(
        _CENT, rounding=ROUND_HALF_UP
    )
    if total_stake <= 0:
        raise ValueError("El presupuesto debe ser mayor que cero para congelar.")
    ticket_stakes = [
        _as_decimal(ticket.stake, "Monto de ticket").quantize(
            _CENT, rounding=ROUND_HALF_UP
        )
        for ticket in (
            simulation.safe_ticket,
            simulation.medium_ticket,
            simulation.emerging_ticket,
        )
    ]
    allocated_stake = sum(ticket_stakes, start=Decimal("0"))
    if allocated_stake != total_stake:
        raise ValueError(
            "La suma de los montos de la escalera no coincide con el presupuesto."
        )
    prepared_by_bet_label = {
        selection.bet_label: selection for selection in prepared
    }

    engine = engine or get_engine()
    with engine.begin() as conn:
        fixture_ids = sorted(
            {selection.fixture_source_id for selection in prepared}
        )
        fixtures = conn.execute(
            select(Fixture.source_id, Fixture.commence_time)
            .where(Fixture.source_id.in_(fixture_ids))
            .with_for_update()
        ).all()
        kickoff_by_id = {
            source_id: _database_datetime_to_utc(commence_time)
            for source_id, commence_time in fixtures
        }
        missing_ids = sorted(set(fixture_ids) - set(kickoff_by_id))
        if missing_ids:
            raise ValueError(
                "No existen estos fixtures en la base de datos: "
                + ", ".join(missing_ids)
                + "."
            )
        started = [
            selection.match_label
            for selection in prepared
            if kickoff_by_id[selection.fixture_source_id] <= now
        ]
        if started:
            raise ValueError(
                "No se puede congelar: ya inició al menos un partido: "
                + "; ".join(started)
                + "."
            )

        portfolio_id = conn.execute(
            insert(SimulatedPortfolio)
            .values(
                created_at=now,
                strategy_type="escalera",
                total_stake_cop=total_stake,
                status="PENDING",
                notes=normalized_notes,
            )
            .returning(SimulatedPortfolio.id)
        ).scalar_one()

        tickets = (
            simulation.safe_ticket,
            simulation.medium_ticket,
            simulation.emerging_ticket,
        )
        for tier_name, ticket, stake in zip(TIER_NAMES, tickets, ticket_stakes):
            ticket_selections = [
                prepared_by_bet_label[selection.label]
                for selection in ticket.selections
            ]
            has_active_bet = stake > 0 and bool(ticket_selections)
            ticket_id = conn.execute(
                insert(SimulatedTicket)
                .values(
                    portfolio_id=portfolio_id,
                    tier_name=tier_name,
                    stake_cop=stake,
                    combined_odds=_as_decimal(
                        ticket.combined_odds, f"Cuota del ticket {tier_name}"
                    ),
                    model_prob=_as_decimal(
                        ticket.probability, f"Probabilidad del ticket {tier_name}"
                    ),
                    status="PENDING" if has_active_bet else "WON",
                    payout_cop=Decimal("0"),
                )
                .returning(SimulatedTicket.id)
            ).scalar_one()
            if ticket_selections:
                conn.execute(
                    insert(SimulatedTicketLeg),
                    [
                        {
                            "ticket_id": ticket_id,
                            "fixture_source_id": selection.fixture_source_id,
                            "match_label": selection.match_label,
                            "kickoff_utc": kickoff_by_id[
                                selection.fixture_source_id
                            ],
                            "selection": selection.selection,
                            "frozen_odds": _as_decimal(
                                selection.frozen_odds, "La cuota congelada"
                            ),
                            "frozen_model_prob": _as_decimal(
                                selection.frozen_model_prob,
                                "La probabilidad congelada",
                            ),
                            "leg_status": "PENDING",
                        }
                        for selection in ticket_selections
                    ],
                )
    return portfolio_id


def settle_pending_portfolios(conn: Connection) -> int:
    """Liquida patas y tickets con resultados disponibles; puede repetirse sin duplicar pagos."""
    pending_tickets = conn.execute(
        select(
            SimulatedTicket.id,
            SimulatedTicket.stake_cop,
            SimulatedTicket.combined_odds,
        )
        .where(SimulatedTicket.status == "PENDING")
        .with_for_update()
    ).all()
    settled_tickets = 0

    for ticket_id, stake_cop, combined_odds in pending_tickets:
        legs = conn.execute(
            select(
                SimulatedTicketLeg.id,
                SimulatedTicketLeg.fixture_source_id,
                SimulatedTicketLeg.selection,
            )
            .where(SimulatedTicketLeg.ticket_id == ticket_id)
            .with_for_update()
        ).all()
        if not legs:
            continue

        outcomes = conn.execute(
            select(
                MatchOutcome.source_id,
                MatchOutcome.actual_home_goals,
                MatchOutcome.actual_away_goals,
            ).where(
                MatchOutcome.source_id.in_(
                    {leg.fixture_source_id for leg in legs}
                )
            )
        ).all()
        result_by_fixture = {
            source_id: _selection_from_score(home_goals, away_goals)
            for source_id, home_goals, away_goals in outcomes
        }
        has_loss = False
        all_resolved = True
        for leg_id, fixture_source_id, selection in legs:
            actual_result = result_by_fixture.get(fixture_source_id)
            if actual_result is None:
                all_resolved = False
                continue
            leg_status = "WON" if actual_result == selection else "LOST"
            has_loss = has_loss or leg_status == "LOST"
            conn.execute(
                update(SimulatedTicketLeg)
                .where(SimulatedTicketLeg.id == leg_id)
                .values(leg_status=leg_status)
            )

        if has_loss:
            conn.execute(
                update(SimulatedTicket)
                .where(SimulatedTicket.id == ticket_id)
                .values(status="LOST", payout_cop=Decimal("0"))
            )
            settled_tickets += 1
        elif all_resolved:
            payout = (
                _as_decimal(stake_cop, "Monto del ticket")
                * _as_decimal(combined_odds, "Cuota combinada")
            ).quantize(_CENT, rounding=ROUND_HALF_UP)
            conn.execute(
                update(SimulatedTicket)
                .where(SimulatedTicket.id == ticket_id)
                .values(status="WON", payout_cop=payout)
            )
            settled_tickets += 1

    pending_leg_results = conn.execute(
        select(
            SimulatedTicketLeg.id,
            SimulatedTicketLeg.selection,
            MatchOutcome.actual_home_goals,
            MatchOutcome.actual_away_goals,
        )
        .join(
            MatchOutcome,
            MatchOutcome.source_id == SimulatedTicketLeg.fixture_source_id,
        )
        .where(SimulatedTicketLeg.leg_status == "PENDING")
    ).all()
    for leg_id, selection, home_goals, away_goals in pending_leg_results:
        actual_result = _selection_from_score(home_goals, away_goals)
        leg_status = "WON" if actual_result == selection else "LOST"
        conn.execute(
            update(SimulatedTicketLeg)
            .where(SimulatedTicketLeg.id == leg_id)
            .values(leg_status=leg_status)
        )

    unresolved_portfolios = conn.execute(
        select(
            SimulatedPortfolio.id,
            SimulatedPortfolio.total_stake_cop,
        )
        .where(SimulatedPortfolio.status.in_(("PENDING", "PARTIAL")))
        .with_for_update()
    ).all()
    now = datetime.now(timezone.utc)
    for portfolio_id, portfolio_stake in unresolved_portfolios:
        ticket_states = conn.execute(
            select(SimulatedTicket.status, SimulatedTicket.payout_cop)
            .where(SimulatedTicket.portfolio_id == portfolio_id)
        ).all()
        if not ticket_states:
            continue
        resolved = [status != "PENDING" for status, _ in ticket_states]
        if all(resolved):
            total_return = sum(
                (
                    _as_decimal(payout, "Retorno de ticket")
                    for status, payout in ticket_states
                    if status == "WON"
                ),
                start=Decimal("0"),
            ).quantize(_CENT, rounding=ROUND_HALF_UP)
            total_stake = _as_decimal(
                portfolio_stake, "Monto total del portafolio"
            )
            net_profit = total_return - total_stake
            roi_pct = (
                (net_profit / total_stake * Decimal("100")).quantize(
                    _FOUR_DECIMALS, rounding=ROUND_HALF_UP
                )
                if total_stake > 0
                else Decimal("0")
            )
            conn.execute(
                update(SimulatedPortfolio)
                .where(SimulatedPortfolio.id == portfolio_id)
                .values(
                    status="SETTLED",
                    settled_at=now,
                    total_return_cop=total_return,
                    net_profit_cop=net_profit,
                    roi_pct=roi_pct,
                )
            )
        else:
            status = "PARTIAL" if any(resolved) else "PENDING"
            conn.execute(
                update(SimulatedPortfolio)
                .where(SimulatedPortfolio.id == portfolio_id)
                .values(status=status)
            )

    settled_portfolios = conn.execute(
        select(SimulatedPortfolio.id, SimulatedPortfolio.total_stake_cop)
        .where(SimulatedPortfolio.status == "SETTLED")
        .with_for_update()
    ).all()
    for portfolio_id, total_stake in settled_portfolios:
        benchmark_exists = conn.execute(
            select(SimulatedPortfolioBenchmark.portfolio_id).where(
                SimulatedPortfolioBenchmark.portfolio_id == portfolio_id
            )
        ).scalar_one_or_none()
        if benchmark_exists is not None:
            continue
        portfolio_legs_query = (
            select(
                SimulatedTicketLeg.fixture_source_id,
                SimulatedTicketLeg.selection,
                SimulatedTicketLeg.frozen_odds,
                SimulatedTicketLeg.leg_status,
            )
            .join(
                SimulatedTicket,
                SimulatedTicket.id == SimulatedTicketLeg.ticket_id,
            )
            .where(SimulatedTicket.portfolio_id == portfolio_id)
        )
        portfolio_legs = conn.execute(
            portfolio_legs_query.where(SimulatedTicket.tier_name != TIER_NAMES[0])
        ).all()
        if not portfolio_legs:
            portfolio_legs = conn.execute(portfolio_legs_query).all()
        if not portfolio_legs or any(
            leg_status == "PENDING"
            for _, _, _, leg_status in portfolio_legs
        ):
            continue
        selections_by_fixture: dict[
            str, tuple[str, Decimal, str]
        ] = {}
        for source_id, selection, odds, leg_status in portfolio_legs:
            frozen_selection = (
                selection,
                _as_decimal(odds, "Cuota congelada"),
                leg_status,
            )
            existing = selections_by_fixture.get(source_id)
            if existing is not None and existing != frozen_selection:
                raise ValueError(
                    f"El portafolio {portfolio_id} contiene patas inconsistentes."
                )
            selections_by_fixture[source_id] = frozen_selection
        singles_return, parlay_return = _counterfactual_returns(
            _as_decimal(total_stake, "Monto del portafolio"),
            [
                selection
                for _, selection in sorted(selections_by_fixture.items())
            ],
        )
        conn.execute(
            insert(SimulatedPortfolioBenchmark).values(
                portfolio_id=portfolio_id,
                singles_return_cop=singles_return,
                singles_net_profit_cop=singles_return
                - _as_decimal(total_stake, "Monto del portafolio"),
                parlay_return_cop=parlay_return,
                parlay_net_profit_cop=parlay_return
                - _as_decimal(total_stake, "Monto del portafolio"),
                calculated_at=now,
            )
        )
    return settled_tickets


def read_paper_trading_records(
    engine: Engine | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lee portafolios, tickets, patas y benchmarks para las vistas de historial."""
    with (engine or get_engine()).connect() as conn:
        portfolios = pd.read_sql(
            select(SimulatedPortfolio).order_by(
                SimulatedPortfolio.created_at, SimulatedPortfolio.id
            ),
            conn,
        )
        tickets = pd.read_sql(
            select(SimulatedTicket).order_by(
                SimulatedTicket.portfolio_id, SimulatedTicket.id
            ),
            conn,
        )
        legs = pd.read_sql(
            select(SimulatedTicketLeg).order_by(
                SimulatedTicketLeg.ticket_id, SimulatedTicketLeg.id
            ),
            conn,
        )
        benchmarks = pd.read_sql(
            select(SimulatedPortfolioBenchmark).order_by(
                SimulatedPortfolioBenchmark.portfolio_id
            ),
            conn,
        )
    return portfolios, tickets, legs, benchmarks


def suggested_journey_stake(available_bankroll: float | Decimal) -> int:
    """Sugiere 5% de la banca actual, redondeado a COP 100 y con piso COP 5.000."""
    bankroll = _as_decimal(available_bankroll, "La banca disponible")
    rounded = (
        (bankroll * Decimal("0.05") / Decimal("100")).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
        * 100
    )
    return max(5_000, int(rounded))


def calculate_current_bankroll(
    portfolios: pd.DataFrame,
    starting_bankroll: float | Decimal,
) -> Decimal:
    """Devuelve el saldo disponible, descontando stakes aún no liquidados."""
    initial_balance = _as_decimal(starting_bankroll, "La banca inicial")
    if initial_balance < 0:
        raise ValueError("La banca inicial no puede ser negativa.")
    settled_net = sum(
        (
            _as_decimal(value, "Utilidad del portafolio")
            for value in portfolios.loc[
                portfolios["status"] == "SETTLED", "net_profit_cop"
            ].dropna()
        ),
        start=Decimal("0"),
    )
    reserved_stake = sum(
        (
            _as_decimal(value, "Monto pendiente")
            for value in portfolios.loc[
                portfolios["status"] != "SETTLED", "total_stake_cop"
            ]
        ),
        start=Decimal("0"),
    )
    return (initial_balance + settled_net - reserved_stake).quantize(
        _CENT, rounding=ROUND_HALF_UP
    )


def build_bankroll_curve(
    portfolios: pd.DataFrame,
    benchmarks: pd.DataFrame,
    starting_bankroll: float | Decimal,
    strategy: str,
) -> pd.DataFrame:
    """Construye el saldo acumulado al liquidarse cada jornada."""
    if strategy not in {"ladder", "singles", "parlay"}:
        raise ValueError("La estrategia debe ser ladder, singles o parlay.")
    initial_balance = _as_decimal(starting_bankroll, "La banca inicial")
    if initial_balance < 0:
        raise ValueError("La banca inicial no puede ser negativa.")

    events: dict[pd.Timestamp, Decimal] = {}
    created_times = [
        _timestamp_utc(value)
        for value in portfolios.get("created_at", pd.Series(dtype="object"))
    ]
    valid_created_times = [value for value in created_times if value is not None]
    initial_time = (
        min(valid_created_times) - pd.Timedelta(microseconds=1)
        if valid_created_times
        else pd.Timestamp.now(tz="UTC").normalize()
    )
    events[initial_time] = initial_balance

    if strategy == "ladder":
        settlement_rows = (
            portfolios.loc[portfolios["status"] == "SETTLED"]
            .loc[:, ["settled_at", "net_profit_cop"]]
            .itertuples(index=False)
        )
        for settled_at, net_profit in settlement_rows:
            timestamp = _timestamp_utc(settled_at)
            if timestamp is not None and pd.notna(net_profit):
                events[timestamp] = events.get(timestamp, Decimal("0")) + _as_decimal(
                    net_profit, "Utilidad de escalera"
                )
    else:
        net_column = (
            "singles_net_profit_cop"
            if strategy == "singles"
            else "parlay_net_profit_cop"
        )
        for calculated_at, net_profit in benchmarks.loc[
            :, ["calculated_at", net_column]
        ].itertuples(index=False):
            timestamp = _timestamp_utc(calculated_at)
            if timestamp is not None:
                events[timestamp] = events.get(timestamp, Decimal("0")) + _as_decimal(
                    net_profit, f"Utilidad de {strategy}"
                )

    balance = Decimal("0")
    rows: list[dict[str, object]] = []
    for timestamp, change in sorted(events.items()):
        balance += change
        rows.append(
            {
                "timestamp": timestamp,
                "bankroll_cop": float(balance),
            }
        )
    return pd.DataFrame(rows, columns=["timestamp", "bankroll_cop"])


def compare_settled_strategies(
    portfolios: pd.DataFrame,
    benchmarks: pd.DataFrame,
) -> pd.DataFrame:
    """Combina los resultados liquidados de las tres estrategias para mostrarlos."""
    settled = portfolios.loc[portfolios["status"] == "SETTLED"]
    comparison = settled.merge(
        benchmarks,
        how="inner",
        left_on="id",
        right_on="portfolio_id",
        validate="one_to_one",
    )
    if comparison.empty:
        return pd.DataFrame()
    comparison["ladder_return_cop"] = comparison["total_return_cop"].map(float)
    comparison["ladder_net_profit_cop"] = comparison["net_profit_cop"].map(float)
    return comparison.loc[
        :,
        [
            "id",
            "created_at",
            "ladder_return_cop",
            "ladder_net_profit_cop",
            "singles_return_cop",
            "singles_net_profit_cop",
            "parlay_return_cop",
            "parlay_net_profit_cop",
        ],
    ].rename(columns={"id": "portfolio_id"})


def _validate_frozen_selections(
    simulation: LadderSimulation,
    selections: Sequence[PaperTradingSelection],
    now: datetime,
) -> list[PaperTradingSelection]:
    by_label: dict[str, PaperTradingSelection] = {}
    for selection in selections:
        if not isinstance(selection, PaperTradingSelection):
            raise ValueError("Cada partido congelado debe incluir sus datos completos.")
        if (
            not isinstance(selection.fixture_source_id, str)
            or not selection.fixture_source_id
            or not isinstance(selection.match_label, str)
            or not selection.match_label
            or not isinstance(selection.bet_label, str)
            or not selection.bet_label
        ):
            raise ValueError("El partido congelado necesita ID y etiquetas válidas.")
        if selection.bet_label in by_label:
            raise ValueError("Las etiquetas de selección deben ser únicas.")
        if selection.selection not in {"1", "X", "2"}:
            raise ValueError("La selección debe ser '1', 'X' o '2'.")
        kickoff = _require_aware_utc(
            selection.kickoff_utc, "La fecha de inicio del partido"
        )
        if kickoff <= now:
            raise ValueError(
                f"No se puede congelar: ya inició el partido {selection.match_label}."
            )
        odds = _as_decimal(selection.frozen_odds, "La cuota congelada")
        probability = _as_decimal(
            selection.frozen_model_prob, "La probabilidad congelada"
        )
        if odds <= 1:
            raise ValueError("La cuota congelada debe ser mayor que 1.")
        if not 0 <= probability <= 1:
            raise ValueError("La probabilidad congelada debe estar entre 0 y 1.")
        by_label[selection.bet_label] = selection

    ordered = simulation.ordered_selections
    if len({selection.label for selection in ordered}) != len(ordered):
        raise ValueError("Las etiquetas de selección deben ser únicas.")
    simulated_by_label = {
        selection.label: selection
        for selection in (
            *ordered,
            *simulation.safe_ticket.selections,
        )
    }
    if len(simulated_by_label) != len(by_label):
        raise ValueError("Los partidos congelados no coinciden con la simulación.")
    prepared: list[PaperTradingSelection] = []
    for label, selection in simulated_by_label.items():
        frozen = by_label.get(label)
        if frozen is None:
            raise ValueError("Falta un partido seleccionado en los datos congelados.")
        if not math.isclose(
            float(selection.decimal_odds),
            float(frozen.frozen_odds),
            rel_tol=1e-10,
        ) or not math.isclose(
            float(selection.probability),
            float(frozen.frozen_model_prob),
            rel_tol=1e-10,
        ):
            raise ValueError(
                "Las cuotas o probabilidades congeladas no coinciden con la simulación."
            )
        prepared.append(frozen)
    return prepared


def _selection_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "1"
    if home_goals == away_goals:
        return "X"
    return "2"


def _as_decimal(value: object, description: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{description} inválido.")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{description} inválido.") from exc
    if not number.is_finite():
        raise ValueError(f"{description} inválido.")
    return number


def _require_aware_utc(value: datetime, description: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{description} debe incluir zona horaria.")
    return value.astimezone(timezone.utc)


def _database_datetime_to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _timestamp_utc(value: object) -> pd.Timestamp | None:
    timestamp = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(timestamp):
        return None
    return pd.Timestamp(timestamp)


def _equal_singles_return(
    total_stake: Decimal,
    selections: Sequence[tuple[Decimal, bool]],
) -> Decimal:
    if not selections:
        return Decimal("0")
    total_cents = int(
        (total_stake * 100).to_integral_value(rounding=ROUND_HALF_UP)
    )
    base_cents, extra_cents = divmod(total_cents, len(selections))
    returned = Decimal("0")
    for index, (odds, won) in enumerate(selections):
        stake = Decimal(base_cents + (index < extra_cents)) / 100
        if won:
            returned += (stake * odds).quantize(_CENT, rounding=ROUND_HALF_UP)
    return returned


def _counterfactual_returns(
    total_stake: Decimal,
    selections: Sequence[tuple[str, Decimal, str]],
) -> tuple[Decimal, Decimal]:
    single_selections: list[tuple[Decimal, bool]] = []
    combined_odds = Decimal("1")
    all_won = True
    for _, odds, status in selections:
        if odds <= 1 or status not in {"WON", "LOST"}:
            raise ValueError("La selección congelada tiene cuota o estado inválido.")
        won = status == "WON"
        single_selections.append((odds, won))
        combined_odds *= odds
        all_won = all_won and won

    singles_return = _equal_singles_return(total_stake, single_selections)
    parlay_return = (
        (total_stake * combined_odds).quantize(
            _CENT, rounding=ROUND_HALF_UP
        )
        if all_won
        else Decimal("0")
    )
    return singles_return, parlay_return
