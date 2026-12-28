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
    OddsSnapshot,
    SimulatedPortfolio,
    SimulatedPortfolioBenchmark,
    SimulatedTicket,
    SimulatedTicketLeg,
    StrategyRiskState,
    get_engine,
)
from .risk_management import (
    CircuitBreakerStatus,
    StatisticalSignificanceReport,
    calculate_clv,
    calculate_expected_value,
    evaluate_circuit_breaker,
    evaluate_statistical_significance,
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
    market_no_vig_prob: float | None = None
    frozen_ev_pct: float | None = None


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

        risk_row = conn.execute(
            select(StrategyRiskState.is_paused, StrategyRiskState.pause_reason)
            .where(StrategyRiskState.id == 1)
        ).first()
        if risk_row is not None and bool(risk_row[0]):
            reason = risk_row[1] or "Circuit breaker activo."
            raise ValueError(
                f"Estrategia pausada por gestión de riesgo: {reason} Reactívala manualmente en el panel de riesgo."
            )

        tickets = (
            simulation.safe_ticket,
            simulation.medium_ticket,
            simulation.emerging_ticket,
        )
        weighted_ev = Decimal("0")
        if total_stake > 0:
            for ticket, stake in zip(tickets, ticket_stakes):
                if stake > 0 and ticket.selections:
                    ev_ticket = Decimal(str(ticket.probability)) * Decimal(str(ticket.combined_odds)) - Decimal("1")
                    weighted_ev += (stake / total_stake) * ev_ticket

        portfolio_id = conn.execute(
            insert(SimulatedPortfolio)
            .values(
                created_at=now,
                strategy_type="escalera",
                total_stake_cop=total_stake,
                status="PENDING",
                notes=normalized_notes,
                expected_ev_pct=weighted_ev.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
                kelly_suggested_stake_cop=total_stake,
                strategy_paused=False,
            )
            .returning(SimulatedPortfolio.id)
        ).scalar_one()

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
                            "market_no_vig_prob": (
                                _as_decimal(selection.market_no_vig_prob, "Probabilidad justa mercado")
                                if selection.market_no_vig_prob is not None
                                else None
                            ),
                            "frozen_ev_pct": (
                                _as_decimal(selection.frozen_ev_pct, "EV congelado")
                                if selection.frozen_ev_pct is not None
                                else _as_decimal(
                                    calculate_expected_value(
                                        float(selection.frozen_model_prob),
                                        float(selection.frozen_odds),
                                    ),
                                    "EV calculado",
                                )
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
                SimulatedTicketLeg.frozen_odds,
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
        fixture_ids_set = {leg.fixture_source_id for leg in legs}
        snap_rows = conn.execute(
            select(
                OddsSnapshot.source_id,
                OddsSnapshot.home_team,
                OddsSnapshot.away_team,
                OddsSnapshot.outcome,
                OddsSnapshot.decimal_odds,
                OddsSnapshot.commence_time,
                OddsSnapshot.retrieved_at,
            )
            .where(
                OddsSnapshot.source_id.in_(fixture_ids_set),
                OddsSnapshot.market == "h2h",
            )
            .order_by(OddsSnapshot.retrieved_at.desc())
        ).all()
        closing_by_fixture: dict[str, dict[str, float]] = {}
        for sid, h_team, a_team, outcome, d_odds, c_time, r_time in snap_rows:
            if sid is None or d_odds is None:
                continue
            if c_time is not None and r_time is not None:
                if _database_datetime_to_utc(r_time) > _database_datetime_to_utc(c_time):
                    continue
            code = None
            if outcome == h_team or outcome == "1":
                code = "1"
            elif outcome == a_team or outcome == "2":
                code = "2"
            elif str(outcome).strip().lower() in {"draw", "empate", "x"}:
                code = "X"
            if code is None:
                continue
            bucket = closing_by_fixture.setdefault(sid, {})
            if code not in bucket:
                bucket[code] = float(d_odds)

        for leg_id, fixture_source_id, selection, frozen_odds in legs:
            actual_result = result_by_fixture.get(fixture_source_id)
            if actual_result is None:
                all_resolved = False
                continue
            leg_status = "WON" if actual_result == selection else "LOST"
            has_loss = has_loss or leg_status == "LOST"
            closing_val = closing_by_fixture.get(fixture_source_id, {}).get(selection)
            closing_dec = None
            clv_dec = None
            if closing_val is not None and float(closing_val) > 1.0:
                closing_dec = _as_decimal(closing_val, "Cuota de cierre").quantize(_FOUR_DECIMALS, rounding=ROUND_HALF_UP)
                clv_float = calculate_clv(float(frozen_odds), float(closing_val))
                clv_dec = _as_decimal(clv_float, "CLV").quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
            conn.execute(
                update(SimulatedTicketLeg)
                .where(SimulatedTicketLeg.id == leg_id)
                .values(
                    leg_status=leg_status,
                    closing_odds=closing_dec,
                    clv_pct=clv_dec,
                )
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
    if settled_tickets > 0:
        _sync_strategy_risk_state(conn, now)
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

def _sync_strategy_risk_state(conn: Connection, now: datetime) -> None:
    """Actualiza pico de banca, racha negativa y activa Circuit Breaker si aplica."""
    risk_row = conn.execute(
        select(
            StrategyRiskState.is_paused,
            StrategyRiskState.peak_bankroll_cop,
            StrategyRiskState.consecutive_losing_days,
            StrategyRiskState.updated_at,
        ).where(StrategyRiskState.id == 1)
    ).first()
    if risk_row is None:
        return

    already_paused = bool(risk_row[0])
    peak_bankroll = _as_decimal(risk_row[1], "Pico de banca")
    reset_anchor = risk_row[3]

    settled_query = (
        select(
            SimulatedPortfolio.net_profit_cop,
            SimulatedPortfolio.total_stake_cop,
            SimulatedPortfolio.expected_ev_pct,
            SimulatedPortfolio.settled_at,
        )
        .where(SimulatedPortfolio.status == "SETTLED")
        .order_by(SimulatedPortfolio.settled_at, SimulatedPortfolio.id)
    )
    all_settled_rows = conn.execute(settled_query).all()
    if reset_anchor is not None and not already_paused:
        anchor_utc = _database_datetime_to_utc(reset_anchor)
        settled_rows = [
            (np, st, ev)
            for np, st, ev, settled_at in all_settled_rows
            if settled_at is not None and _database_datetime_to_utc(settled_at) > anchor_utc
        ]
    else:
        settled_rows = [(np, st, ev) for np, st, ev, _ in all_settled_rows]

    total_hist_profit = sum((_as_decimal(np or 0, "Utilidad") for np, _, _, _ in all_settled_rows), Decimal("0"))
    current_total_bankroll = Decimal("200000") + total_hist_profit
    base_bankroll = current_total_bankroll - sum((_as_decimal(np or 0, "Utilidad") for np, _, _ in settled_rows), Decimal("0"))
    running_bankroll = base_bankroll
    streak = 0
    total_staked = Decimal("0")
    total_profit = Decimal("0")
    weighted_ev_sum = Decimal("0")

    for net_profit, stake, exp_ev in settled_rows:
        profit_dec = _as_decimal(net_profit or 0, "Utilidad")
        stake_dec = _as_decimal(stake or 0, "Stake")
        running_bankroll += profit_dec
        if running_bankroll > peak_bankroll:
            peak_bankroll = running_bankroll
        streak = (streak + 1) if profit_dec < 0 else 0
        total_staked += stake_dec
        total_profit += profit_dec
        if exp_ev is not None:
            weighted_ev_sum += stake_dec * _as_decimal(exp_ev, "EV esperado")

    settled_legs_rows = conn.execute(
        select(SimulatedTicketLeg.id).where(
            SimulatedTicketLeg.leg_status.in_(("WON", "LOST"))
        )
    ).all()
    settled_legs_count = len(settled_legs_rows)
    realized_roi = float(total_profit / total_staked) if total_staked > 0 else 0.0
    expected_ev = float(weighted_ev_sum / total_staked) if total_staked > 0 else 0.0

    cb = evaluate_circuit_breaker(
        current_bankroll_cop=running_bankroll,
        peak_bankroll_cop=peak_bankroll,
        consecutive_losing_days=streak,
        settled_bets_count=settled_legs_count,
        realized_roi_pct=realized_roi,
        expected_ev_pct=expected_ev,
    )

    values: dict[str, object] = {
        "peak_bankroll_cop": peak_bankroll.quantize(_CENT, rounding=ROUND_HALF_UP),
        "consecutive_losing_days": streak,
        "updated_at": now,
    }
    if cb.is_paused and not already_paused:
        values["is_paused"] = True
        values["pause_reason"] = cb.pause_reason
        values["paused_at"] = now

    conn.execute(
        update(StrategyRiskState)
        .where(StrategyRiskState.id == 1)
        .values(**values)
    )


def get_strategy_risk_status(
    starting_bankroll: float | Decimal = Decimal("200000"),
    engine: Engine | None = None,
) -> dict[str, object]:
    """Devuelve el estado consolidado del Circuit Breaker y salud de banca."""
    portfolios, _, legs, _ = read_paper_trading_records(engine)
    current_bankroll = calculate_current_bankroll(portfolios, starting_bankroll)
    peak_bankroll = _as_decimal(starting_bankroll, "Banca inicial")
    streak = 0
    db_paused = False
    db_reason: str | None = None

    with (engine or get_engine()).connect() as conn:
        reset_anchor = None
        row = conn.execute(
            select(
                StrategyRiskState.is_paused,
                StrategyRiskState.pause_reason,
                StrategyRiskState.peak_bankroll_cop,
                StrategyRiskState.consecutive_losing_days,
                StrategyRiskState.updated_at,
            ).where(StrategyRiskState.id == 1)
        ).first()
        if row is not None:
            db_paused = bool(row[0])
            db_reason = row[1]
            db_peak = _as_decimal(row[2], "Pico de banca")
            peak_bankroll = db_peak if db_peak > 0 else peak_bankroll
            streak = int(row[3] or 0)
            reset_anchor = row[4]

    if current_bankroll > peak_bankroll:
        peak_bankroll = current_bankroll

    settled_p = portfolios.loc[portfolios["status"] == "SETTLED"].copy() if not portfolios.empty else pd.DataFrame()
    settled_legs = legs.loc[legs["leg_status"].isin(["WON", "LOST"])].copy() if not legs.empty else pd.DataFrame()
    if reset_anchor is not None and not db_paused and not settled_p.empty and "settled_at" in settled_p:
        anchor_ts = pd.Timestamp(_database_datetime_to_utc(reset_anchor))
        settled_p = settled_p.loc[pd.to_datetime(settled_p["settled_at"], utc=True, errors="coerce") > anchor_ts]
        if not settled_legs.empty and "ticket_id" in settled_legs:
            valid_p_ids = set(settled_p["id"].tolist()) if "id" in settled_p else set()
            if "portfolio_id" in settled_legs:
                settled_legs = settled_legs.loc[settled_legs["portfolio_id"].isin(valid_p_ids)]
            elif settled_p.empty:
                settled_legs = settled_legs.iloc[0:0]

    total_staked = sum((_as_decimal(v, "Stake") for v in settled_p.get("total_stake_cop", [])), Decimal("0"))
    total_profit = sum((_as_decimal(v, "Utilidad") for v in settled_p.get("net_profit_cop", []).dropna()), Decimal("0"))
    realized_roi = float(total_profit / total_staked) if total_staked > 0 else 0.0

    exp_ev_series = settled_p["expected_ev_pct"].dropna() if "expected_ev_pct" in settled_p else pd.Series(dtype=float)
    expected_ev = float(exp_ev_series.astype(float).mean()) if not exp_ev_series.empty else 0.0

    cb = evaluate_circuit_breaker(
        current_bankroll_cop=current_bankroll,
        peak_bankroll_cop=peak_bankroll,
        consecutive_losing_days=streak,
        settled_bets_count=len(settled_legs),
        realized_roi_pct=realized_roi,
        expected_ev_pct=expected_ev,
    )
    return {
        "is_paused": db_paused or cb.is_paused,
        "pause_reason": db_reason or cb.pause_reason,
        "warning_reason": cb.warning_reason,
        "drawdown_pct": cb.drawdown_pct,
        "stake_multiplier": 0.0 if (db_paused or cb.is_paused) else cb.stake_multiplier,
        "current_bankroll_cop": float(current_bankroll),
        "peak_bankroll_cop": float(peak_bankroll),
        "consecutive_losing_days": streak,
        "settled_journeys": len(settled_p),
    }


def reset_circuit_breaker(
    starting_bankroll: float | Decimal = Decimal("200000"),
    engine: Engine | None = None,
) -> None:
    """Reactiva manualmente la estrategia tras revisar una pausa del Circuit Breaker."""
    target_engine = engine or get_engine()
    portfolios, _, _, _ = read_paper_trading_records(target_engine)
    current_bankroll = calculate_current_bankroll(portfolios, starting_bankroll)
    now = datetime.now(timezone.utc)
    with target_engine.begin() as conn:
        conn.execute(
            update(StrategyRiskState)
            .where(StrategyRiskState.id == 1)
            .values(
                is_paused=False,
                pause_reason=None,
                paused_at=None,
                peak_bankroll_cop=current_bankroll.quantize(_CENT, rounding=ROUND_HALF_UP),
                consecutive_losing_days=0,
                updated_at=now,
            )
        )


def build_weekly_audit_report(
    portfolios: pd.DataFrame,
    legs: pd.DataFrame,
    starting_bankroll: float | Decimal = Decimal("200000"),
) -> dict[str, object]:
    """Construye el reporte semanal anti-autoengaño con ROI vs EV, CLV y Z-score."""
    settled_p = (
        portfolios.loc[portfolios["status"] == "SETTLED"].copy()
        if not portfolios.empty and "status" in portfolios
        else pd.DataFrame()
    )
    settled_legs = (
        legs.loc[legs["leg_status"].isin(["WON", "LOST"])].copy()
        if not legs.empty and "leg_status" in legs
        else pd.DataFrame()
    )

    bet_returns: list[float] = []
    wins = 0
    for row in settled_legs.itertuples(index=False):
        won = getattr(row, "leg_status") == "WON"
        odds = float(getattr(row, "frozen_odds"))
        if won:
            wins += 1
            bet_returns.append(odds - 1.0)
        else:
            bet_returns.append(-1.0)

    sig: StatisticalSignificanceReport = evaluate_statistical_significance(bet_returns)
    win_rate = (wins / len(settled_legs)) if not settled_legs.empty else 0.0

    total_staked = sum((_as_decimal(v, "Stake") for v in settled_p.get("total_stake_cop", [])), Decimal("0"))
    total_profit = sum((_as_decimal(v, "Utilidad") for v in settled_p.get("net_profit_cop", []).dropna()), Decimal("0"))
    realized_roi = float(total_profit / total_staked) if total_staked > 0 else 0.0

    exp_ev_vals = settled_p["expected_ev_pct"].dropna().astype(float).tolist() if "expected_ev_pct" in settled_p else []
    expected_ev = float(sum(exp_ev_vals) / len(exp_ev_vals)) if exp_ev_vals else 0.0

    clv_vals = settled_legs["clv_pct"].dropna().astype(float).tolist() if "clv_pct" in settled_legs else []
    avg_clv = float(sum(clv_vals) / len(clv_vals)) if clv_vals else None

    current_bankroll = calculate_current_bankroll(portfolios, starting_bankroll)
    peak_bankroll = max(_as_decimal(starting_bankroll, "Banca"), current_bankroll)
    running = _as_decimal(starting_bankroll, "Banca")
    if not settled_p.empty and "net_profit_cop" in settled_p:
        for val in settled_p["net_profit_cop"].dropna():
            running += _as_decimal(val, "Utilidad")
            if running > peak_bankroll:
                peak_bankroll = running
    drawdown_pct = float(max(Decimal("0"), peak_bankroll - current_bankroll) / peak_bankroll) if peak_bankroll > 0 else 0.0

    return {
        "settled_journeys": len(settled_p),
        "settled_bets": len(settled_legs),
        "win_rate_pct": win_rate,
        "realized_roi_pct": realized_roi,
        "expected_ev_pct": expected_ev,
        "roi_vs_ev_diff_pct": realized_roi - expected_ev,
        "avg_clv_pct": avg_clv,
        "clv_samples": len(clv_vals),
        "drawdown_pct": drawdown_pct,
        "z_score": sig.z_score,
        "is_sufficient_sample": sig.is_sufficient_sample,
        "is_statistically_significant": sig.is_statistically_significant,
        "significance_verdict": sig.verdict,
    }
