"""Capa pura de gestión de riesgo, dimensionamiento Kelly, circuit breaker y estadística anti-autoengaño."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any

DEFAULT_SHRINKAGE_WEIGHT = 0.30
MAX_SINGLE_ODDS = 3.80
DEFAULT_KELLY_FRACTION = 0.25
MAX_SINGLE_STAKE_PCT = 0.03
MAX_JOURNEY_STAKE_PCT = 0.06
FLAT_AUDIT_STAKE_PCT = 0.05
AUDIT_JOURNEYS_THRESHOLD = 50

CRITICAL_DRAWDOWN_PCT = 0.15
WARNING_LOSING_STREAK = 3
CRITICAL_LOSING_STREAK = 5
SEVERE_EV_DEVIATION_PCT = -0.25
MIN_SAMPLE_FOR_EV_STOP = 30
MIN_SIGNIFICANT_SAMPLE = 100
Z_CRITICAL_95 = 1.96

MIN_ODDS_BY_TIER: dict[str, float] = {
    "single": 1.70,
    "escudo": 1.50,
    "motor": 1.70,
    "cohete": 2.10,
}

MIN_EV_BY_TIER: dict[str, float] = {
    "single": 0.06,
    "escudo": 0.04,
    "motor": 0.10,
    "cohete": 0.18,
}

MIN_EV_BY_COMPETITION: dict[str, float] = {
    "soccer_uefa_champs_league": 0.05,
    "soccer_colombia_primera_a": 0.08,
}


@dataclass(frozen=True)
class SelectionRiskEvaluation:
    adjusted_probability: float
    market_no_vig_probability: float
    odds: float
    expected_ev_pct: float
    min_required_ev_pct: float
    min_required_odds: float
    is_approved: bool
    rejection_reason: str | None
    full_kelly_fraction: float
    fractional_kelly_fraction: float
    suggested_stake_cop: Decimal


@dataclass(frozen=True)
class CircuitBreakerStatus:
    is_paused: bool
    pause_reason: str | None
    drawdown_pct: float
    stake_multiplier: float
    warning_reason: str | None


@dataclass(frozen=True)
class StatisticalSignificanceReport:
    sample_size: int
    mean_return_pct: float
    std_error_pct: float
    z_score: float
    is_statistically_significant: bool
    is_sufficient_sample: bool
    verdict: str


def compute_no_vig_probabilities(
    home_odds: float,
    draw_odds: float,
    away_odds: float,
) -> tuple[float, float, float]:
    """Elimina el margen (overround) de las cuotas 1X2 para obtener probabilidad justa."""
    if home_odds <= 1.0 or draw_odds <= 1.0 or away_odds <= 1.0:
        raise ValueError("Todas las cuotas 1X2 deben ser mayores a 1.0.")
    inv_h = 1.0 / float(home_odds)
    inv_d = 1.0 / float(draw_odds)
    inv_a = 1.0 / float(away_odds)
    overround = inv_h + inv_d + inv_a
    return inv_h / overround, inv_d / overround, inv_a / overround


def shrink_probability(
    model_prob: float,
    market_no_vig_prob: float,
    weight: float = DEFAULT_SHRINKAGE_WEIGHT,
) -> float:
    """Contrae la probabilidad del modelo hacia la probabilidad justa del mercado."""
    if not (0.0 < model_prob < 1.0) or not (0.0 < market_no_vig_prob < 1.0):
        raise ValueError("Las probabilidades deben estar estrictamente entre 0 y 1.")
    if not (0.0 <= weight <= 1.0):
        raise ValueError("El peso de shrinkage debe estar entre 0 y 1.")
    return float(weight * model_prob + (1.0 - weight) * market_no_vig_prob)


def calculate_expected_value(adjusted_prob: float, odds: float) -> float:
    """Calcula EV esperado: (P_ajustada * Cuota) - 1."""
    if odds <= 1.0:
        raise ValueError("La cuota debe ser mayor a 1.0.")
    return float(adjusted_prob * odds - 1.0)


def calculate_clv(frozen_odds: float, closing_odds: float) -> float:
    """Calcula Closing Line Value (CLV): (Cuota Congelada / Cuota Cierre) - 1."""
    if frozen_odds <= 1.0 or closing_odds <= 1.0:
        raise ValueError("Las cuotas congelada y de cierre deben ser mayores a 1.0.")
    return float((frozen_odds / closing_odds) - 1.0)


def _round_to_hundred_cop(amount: Decimal) -> Decimal:
    if amount <= Decimal("0"):
        return Decimal("0")
    return (amount / Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * Decimal("100")


def calculate_kelly_stake(
    adjusted_prob: float,
    odds: float,
    bankroll_cop: Decimal,
    kelly_fraction: float = DEFAULT_KELLY_FRACTION,
    max_single_pct: float = MAX_SINGLE_STAKE_PCT,
    settled_journeys_count: int = 0,
    audit_threshold: int = AUDIT_JOURNEYS_THRESHOLD,
    stake_multiplier: float = 1.0,
) -> tuple[float, float, Decimal]:
    """Calcula Kelly completo, Kelly fraccional y stake en COP respetando caps y modo auditoría."""
    if bankroll_cop <= Decimal("0") or odds <= 1.0:
        return 0.0, 0.0, Decimal("0")

    ev = calculate_expected_value(adjusted_prob, odds)
    if ev <= 0.0:
        return 0.0, 0.0, Decimal("0")

    full_kelly = ev / (odds - 1.0)
    frac_kelly = full_kelly * kelly_fraction

    if settled_journeys_count < audit_threshold:
        effective_pct = min(FLAT_AUDIT_STAKE_PCT, max_single_pct) * stake_multiplier
    else:
        effective_pct = min(frac_kelly, max_single_pct) * stake_multiplier

    raw_stake = bankroll_cop * Decimal(str(max(effective_pct, 0.0)))
    return float(full_kelly), float(frac_kelly), _round_to_hundred_cop(raw_stake)


def evaluate_selection_risk(
    model_prob: float,
    market_no_vig_prob: float,
    odds: float,
    bankroll_cop: Decimal,
    tier: str = "single",
    competition_key: str | None = None,
    shrinkage_weight: float = DEFAULT_SHRINKAGE_WEIGHT,
    settled_journeys_count: int = 0,
    stake_multiplier: float = 1.0,
) -> SelectionRiskEvaluation:
    """Evalúa cuota mínima, shrinkage y EV mínimo antes de aprobar una selección."""
    tier_key = tier.strip().lower()
    min_odds = MIN_ODDS_BY_TIER.get(tier_key, MIN_ODDS_BY_TIER["single"])
    min_ev = MIN_EV_BY_TIER.get(tier_key, MIN_EV_BY_TIER["single"])
    if competition_key and competition_key in MIN_EV_BY_COMPETITION:
        min_ev = max(min_ev, MIN_EV_BY_COMPETITION[competition_key])

    adj_prob = shrink_probability(model_prob, market_no_vig_prob, shrinkage_weight)
    ev = calculate_expected_value(adj_prob, odds)

    if odds > MAX_SINGLE_ODDS:
        return SelectionRiskEvaluation(
            adjusted_probability=0.0,
            market_no_vig_probability=market_no_vig_prob,
            odds=odds,
            expected_ev_pct=0.0,
            min_required_ev_pct=min_ev,
            min_required_odds=min_odds,
            is_approved=False,
            rejection_reason=f"Cuota {odds:.2f} supera el techo maximo ({MAX_SINGLE_ODDS:.2f}) para evitar longshots ruidosos.",
            full_kelly_fraction=0.0,
            fractional_kelly_fraction=0.0,
            suggested_stake_cop=Decimal("0"),
        )
    if odds < min_odds:
        return SelectionRiskEvaluation(
            adjusted_probability=adj_prob,
            market_no_vig_probability=market_no_vig_prob,
            odds=float(odds),
            expected_ev_pct=ev,
            min_required_ev_pct=min_ev,
            min_required_odds=min_odds,
            is_approved=False,
            rejection_reason=f"Cuota {odds:.2f} inferior al mínimo permitido ({min_odds:.2f}).",
            full_kelly_fraction=0.0,
            fractional_kelly_fraction=0.0,
            suggested_stake_cop=Decimal("0"),
        )

    if ev < min_ev:
        return SelectionRiskEvaluation(
            adjusted_probability=adj_prob,
            market_no_vig_probability=market_no_vig_prob,
            odds=float(odds),
            expected_ev_pct=ev,
            min_required_ev_pct=min_ev,
            min_required_odds=min_odds,
            is_approved=False,
            rejection_reason=f"EV ajustado ({ev:.1%}) inferior al umbral mínimo ({min_ev:.1%}).",
            full_kelly_fraction=0.0,
            fractional_kelly_fraction=0.0,
            suggested_stake_cop=Decimal("0"),
        )

    full_k, frac_k, stake_cop = calculate_kelly_stake(
        adjusted_prob=adj_prob,
        odds=odds,
        bankroll_cop=bankroll_cop,
        settled_journeys_count=settled_journeys_count,
        stake_multiplier=stake_multiplier,
    )
    return SelectionRiskEvaluation(
        adjusted_probability=adj_prob,
        market_no_vig_probability=market_no_vig_prob,
        odds=float(odds),
        expected_ev_pct=ev,
        min_required_ev_pct=min_ev,
        min_required_odds=min_odds,
        is_approved=True,
        rejection_reason=None,
        full_kelly_fraction=full_k,
        fractional_kelly_fraction=frac_k,
        suggested_stake_cop=stake_cop,
    )


def cap_journey_stakes(
    stakes_cop: list[Decimal],
    bankroll_cop: Decimal,
    max_journey_pct: float = MAX_JOURNEY_STAKE_PCT,
) -> list[Decimal]:
    """Escala proporcionalmente los stakes de una jornada si superan el tope del 6% de la banca."""
    if not stakes_cop or bankroll_cop <= Decimal("0"):
        return [Decimal("0") for _ in stakes_cop]
    max_total = bankroll_cop * Decimal(str(max_journey_pct))
    total = sum(stakes_cop, Decimal("0"))
    if total <= max_total or total <= Decimal("0"):
        return list(stakes_cop)
    ratio = max_total / total
    return [_round_to_hundred_cop(s * ratio) for s in stakes_cop]


def evaluate_circuit_breaker(
    current_bankroll_cop: Decimal,
    peak_bankroll_cop: Decimal,
    consecutive_losing_days: int = 0,
    settled_bets_count: int = 0,
    realized_roi_pct: float = 0.0,
    expected_ev_pct: float = 0.0,
) -> CircuitBreakerStatus:
    """Evalúa reglas automáticas de pausa por drawdown (15%), rachas y desviación de EV."""
    if peak_bankroll_cop <= Decimal("0"):
        drawdown_pct = 0.0
    else:
        drawdown_pct = float(
            max(Decimal("0"), peak_bankroll_cop - current_bankroll_cop) / peak_bankroll_cop
        )

    if drawdown_pct >= CRITICAL_DRAWDOWN_PCT:
        return CircuitBreakerStatus(
            is_paused=True,
            pause_reason=(
                f"Drawdown crítico alcanzado ({drawdown_pct:.1%} >= {CRITICAL_DRAWDOWN_PCT:.0%})."
            ),
            drawdown_pct=drawdown_pct,
            stake_multiplier=0.0,
            warning_reason=None,
        )

    if consecutive_losing_days >= CRITICAL_LOSING_STREAK:
        return CircuitBreakerStatus(
            is_paused=True,
            pause_reason=(
                f"Racha negativa crítica ({consecutive_losing_days} jornadas seguidas en pérdida)."
            ),
            drawdown_pct=drawdown_pct,
            stake_multiplier=0.0,
            warning_reason=None,
        )

    if (
        settled_bets_count >= MIN_SAMPLE_FOR_EV_STOP
        and (realized_roi_pct - expected_ev_pct) <= SEVERE_EV_DEVIATION_PCT
    ):
        return CircuitBreakerStatus(
            is_paused=True,
            pause_reason=(
                f"Desviación severa de EV ({realized_roi_pct - expected_ev_pct:.1%}) "
                f"tras {settled_bets_count} apuestas."
            ),
            drawdown_pct=drawdown_pct,
            stake_multiplier=0.0,
            warning_reason=None,
        )

    if consecutive_losing_days >= WARNING_LOSING_STREAK:
        return CircuitBreakerStatus(
            is_paused=False,
            pause_reason=None,
            drawdown_pct=drawdown_pct,
            stake_multiplier=0.5,
            warning_reason=(
                f"Racha preventiva ({consecutive_losing_days} jornadas en pérdida): stake reducido a 0.5x."
            ),
        )

    return CircuitBreakerStatus(
        is_paused=False,
        pause_reason=None,
        drawdown_pct=drawdown_pct,
        stake_multiplier=1.0,
        warning_reason=None,
    )


def evaluate_statistical_significance(
    bet_returns_pct: list[float],
    min_sample: int = MIN_SIGNIFICANT_SAMPLE,
    z_critical: float = Z_CRITICAL_95,
) -> StatisticalSignificanceReport:
    """Calcula Z-score y advierte cuando los resultados aún caen dentro del ruido estadístico."""
    n = len(bet_returns_pct)
    if n < 2:
        return StatisticalSignificanceReport(
            sample_size=n,
            mean_return_pct=float(bet_returns_pct[0]) if n == 1 else 0.0,
            std_error_pct=0.0,
            z_score=0.0,
            is_statistically_significant=False,
            is_sufficient_sample=False,
            verdict="Muestra insuficiente (< 2 apuestas) para evaluar significancia.",
        )

    mean_ret = sum(bet_returns_pct) / n
    variance = sum((r - mean_ret) ** 2 for r in bet_returns_pct) / (n - 1)
    std_dev = math.sqrt(max(variance, 0.0))
    std_error = std_dev / math.sqrt(n)
    z_score = mean_ret / std_error if std_error > 0.0 else 0.0

    sufficient = n >= min_sample
    significant = sufficient and abs(z_score) >= z_critical

    if not sufficient:
        verdict = (
            f"Rango de ruido: muestra de {n} apuestas (< {min_sample} requeridas). "
            f"Z = {z_score:.2f}."
        )
    elif abs(z_score) < z_critical:
        verdict = (
            f"Sin significancia estadística al 95% (|Z| = {abs(z_score):.2f} < {z_critical}). "
            "Los resultados aún pueden deberse a varianza."
        )
    elif z_score >= z_critical:
        verdict = f"Edge estadísticamente significativo positivo (Z = {z_score:.2f} >= {z_critical})."
    else:
        verdict = f"Deterioro estadísticamente significativo negativo (Z = {z_score:.2f})."

    return StatisticalSignificanceReport(
        sample_size=n,
        mean_return_pct=float(mean_ret),
        std_error_pct=float(std_error),
        z_score=float(z_score),
        is_statistically_significant=significant,
        is_sufficient_sample=sufficient,
        verdict=verdict,
    )
