"""Backtest historico de solo lectura con vinculacion ampliada y desglose de sesgos."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import pandas as pd
from sqlalchemy import text

from src.database import get_engine
from src.risk_management import (
    DEFAULT_SHRINKAGE_WEIGHT,
    calculate_clv,
    calculate_expected_value,
    calculate_kelly_stake,
    compute_no_vig_probabilities,
    evaluate_circuit_breaker,
    evaluate_statistical_significance,
    shrink_probability,
)


def _norm_team(name: str) -> str:
    txt = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    txt = re.sub(r"[^a-z0-9\s]", " ", txt.lower())
    tokens = [t for t in txt.split() if t not in {"fc", "cf", "sc", "ac", "cd", "club", "de", "la", "el", "the"}]
    return " ".join(tokens)


@dataclass
class ScenarioResult:
    name: str
    bets: int
    wins: int
    total_staked_cop: float
    net_profit_cop: float
    roi_pct: float
    expected_ev_pct: float
    avg_clv_pct: float | None
    max_drawdown_pct: float
    z_score: float
    significant: bool
    paused_by_cb: bool
    bet_logs: list[dict]


def load_backtest_dataset() -> pd.DataFrame:
    engine = get_engine()
    with engine.connect() as conn:
        counts = conn.execute(
            text(
                """
                SELECT
                    (SELECT COUNT(*) FROM fixtures) AS fixtures_cnt,
                    (SELECT COUNT(*) FROM forecasts) AS forecasts_cnt,
                    (SELECT COUNT(*) FROM match_outcomes) AS outcomes_cnt,
                    (SELECT COUNT(DISTINCT provider_event_id) FROM odds_snapshots WHERE market = 'h2h') AS odds_events_cnt
                """
            )
        ).one()
        print(
            f"\nInventario Supabase (solo lectura): fixtures={counts.fixtures_cnt}, "
            f"forecasts={counts.forecasts_cnt}, match_outcomes={counts.outcomes_cnt}, "
            f"eventos_cuotas_h2h={counts.odds_events_cnt}"
        )

        matches = pd.read_sql(
            text(
                """
                SELECT
                    f.source_id,
                    f.commence_time,
                    f.home_team,
                    f.away_team,
                    fc.home_win_probability,
                    fc.draw_probability,
                    fc.away_win_probability,
                    mo.actual_home_goals,
                    mo.actual_away_goals
                FROM fixtures f
                JOIN forecasts fc ON fc.source_id = f.source_id
                JOIN match_outcomes mo ON mo.source_id = f.source_id
                ORDER BY f.commence_time ASC, f.source_id ASC
                """
            ),
            conn,
        )
        snaps = pd.read_sql(
            text(
                """
                SELECT
                    source_id,
                    home_team,
                    away_team,
                    outcome,
                    decimal_odds,
                    commence_time,
                    retrieved_at
                FROM odds_snapshots
                WHERE market = 'h2h'
                ORDER BY retrieved_at ASC
                """
            ),
            conn,
        )

    if matches.empty or snaps.empty:
        return pd.DataFrame()

    by_sid_open: dict[tuple[str, str], float] = {}
    by_sid_close: dict[tuple[str, str], float] = {}
    by_teams_open: dict[tuple[str, str, str], float] = {}
    by_teams_close: dict[tuple[str, str, str], float] = {}

    for row in snaps.itertuples(index=False):
        if pd.notna(row.commence_time) and pd.notna(row.retrieved_at):
            if pd.Timestamp(row.retrieved_at) > pd.Timestamp(row.commence_time):
                continue
        out_str = str(row.outcome).strip()
        if out_str == row.home_team or out_str == "1":
            code = "1"
        elif out_str == row.away_team or out_str == "2":
            code = "2"
        elif out_str.lower() in {"draw", "empate", "x"}:
            code = "X"
        else:
            continue
        val = float(row.decimal_odds)
        if val <= 1.0:
            continue

        if pd.notna(row.source_id) and str(row.source_id):
            k_sid = (str(row.source_id), code)
            if k_sid not in by_sid_open:
                by_sid_open[k_sid] = val
            by_sid_close[k_sid] = val

        k_teams = (_norm_team(row.home_team), _norm_team(row.away_team), code)
        if k_teams not in by_teams_open:
            by_teams_open[k_teams] = val
        by_teams_close[k_teams] = val

    rows = []
    for m in matches.itertuples(index=False):
        sid = str(m.source_id)
        nh, na = _norm_team(m.home_team), _norm_team(m.away_team)

        o1 = by_sid_open.get((sid, "1")) or by_teams_open.get((nh, na, "1"))
        ox = by_sid_open.get((sid, "X")) or by_teams_open.get((nh, na, "X"))
        o2 = by_sid_open.get((sid, "2")) or by_teams_open.get((nh, na, "2"))
        if not (o1 and ox and o2):
            continue

        c1 = by_sid_close.get((sid, "1")) or by_teams_close.get((nh, na, "1")) or o1
        cx = by_sid_close.get((sid, "X")) or by_teams_close.get((nh, na, "X")) or ox
        c2 = by_sid_close.get((sid, "2")) or by_teams_close.get((nh, na, "2")) or o2

        nv1, nvx, nv2 = compute_no_vig_probabilities(o1, ox, o2)
        if m.actual_home_goals > m.actual_away_goals:
            actual = "1"
        elif m.actual_home_goals == m.actual_away_goals:
            actual = "X"
        else:
            actual = "2"

        rows.append(
            {
                "source_id": sid,
                "commence_time": m.commence_time,
                "match": f"{m.home_team} vs {m.away_team}",
                "score": f"{m.actual_home_goals}-{m.actual_away_goals}",
                "actual": actual,
                "p1": float(m.home_win_probability),
                "px": float(m.draw_probability),
                "p2": float(m.away_win_probability),
                "o1": o1,
                "ox": ox,
                "o2": o2,
                "nv1": nv1,
                "nvx": nvx,
                "nv2": nv2,
                "c1": c1,
                "cx": cx,
                "c2": c2,
            }
        )
    return pd.DataFrame(rows)

def run_scenario(
    df: pd.DataFrame,
    name: str,
    shrinkage_weight: float,
    use_circuit_breaker: bool,
    naive_favorite: bool = False,
    starting_bankroll: Decimal = Decimal("200000"),
) -> ScenarioResult:
    bankroll = starting_bankroll
    peak = starting_bankroll
    max_dd = 0.0
    streak = 0
    paused = False

    bets = 0
    wins = 0
    total_staked = Decimal("0")
    net_profit = Decimal("0")
    ev_weighted_sum = 0.0
    clv_list: list[float] = []
    returns_pct: list[float] = []
    bet_logs: list[dict] = []

    for row in df.itertuples(index=False):
        if use_circuit_breaker and paused:
            break

        candidates = [
            ("1", row.p1, row.nv1, row.o1, row.c1),
            ("X", row.px, row.nvx, row.ox, row.cx),
            ("2", row.p2, row.nv2, row.o2, row.c2),
        ]

        chosen = None
        if naive_favorite:
            valid = [c for c in candidates if c[3] >= 1.50]
            if valid:
                sel, mp, nvp, odds, close_o = min(valid, key=lambda x: x[3])
                adj_p = shrink_probability(mp, nvp, shrinkage_weight)
                ev = calculate_expected_value(adj_p, odds)
                chosen = (sel, mp, nvp, adj_p, odds, close_o, ev)
        else:
            best_ev = -1.0
            for sel, mp, nvp, odds, close_o in candidates:
                if odds < 1.70 or odds > 3.80:
                    continue
                adj_p = shrink_probability(mp, nvp, shrinkage_weight)
                ev = calculate_expected_value(adj_p, odds)
                if ev >= 0.05 and ev > best_ev:
                    best_ev = ev
                    chosen = (sel, mp, nvp, adj_p, odds, close_o, ev)

        if chosen is None:
            continue

        sel, mp, nvp, adj_p, odds, close_o, ev = chosen
        stake_mult = 0.5 if (use_circuit_breaker and streak >= 3) else 1.0
        _, _, stake = calculate_kelly_stake(
            adjusted_prob=adj_p,
            odds=odds,
            bankroll_cop=bankroll,
            settled_journeys_count=100,
            stake_multiplier=stake_mult,
        )
        if stake <= Decimal("0") or stake > bankroll:
            continue

        bets += 1
        won = sel == row.actual
        if won:
            wins += 1
            profit = (stake * Decimal(str(odds - 1.0))).quantize(Decimal("1"))
            returns_pct.append(odds - 1.0)
            streak = 0
        else:
            profit = -stake
            returns_pct.append(-1.0)
            streak += 1

        bankroll += profit
        total_staked += stake
        net_profit += profit
        ev_weighted_sum += float(stake) * ev
        clv_list.append(calculate_clv(odds, close_o))

        bet_logs.append(
            {
                "Partido": row.match[:34],
                "Marcador": row.score,
                "Real": row.actual,
                "Sel": sel,
                "Cuota": round(odds, 2),
                "P.Mod": f"{mp:.0%}",
                "P.Mkt": f"{nvp:.0%}",
                "P.Adj": f"{adj_p:.0%}",
                "EV": f"{ev:+.0%}",
                "Estado": "GANADA" if won else "PERDIDA",
                "PnL": f"{float(profit):+,.0f}",
            }
        )

        if bankroll > peak:
            peak = bankroll
        dd = float((peak - bankroll) / peak) if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

        if use_circuit_breaker:
            realized_roi_now = float(net_profit / total_staked) if total_staked > 0 else 0.0
            exp_ev_now = ev_weighted_sum / float(total_staked) if total_staked > 0 else 0.0
            cb = evaluate_circuit_breaker(
                current_bankroll_cop=bankroll,
                peak_bankroll_cop=peak,
                consecutive_losing_days=streak,
                settled_bets_count=bets,
                realized_roi_pct=realized_roi_now,
                expected_ev_pct=exp_ev_now,
            )
            if cb.is_paused:
                paused = True

    roi = float(net_profit / total_staked) if total_staked > 0 else 0.0
    exp_ev = (ev_weighted_sum / float(total_staked)) if total_staked > 0 else 0.0
    avg_clv = (sum(clv_list) / len(clv_list)) if clv_list else None
    sig = evaluate_statistical_significance(returns_pct)

    return ScenarioResult(
        name=name,
        bets=bets,
        wins=wins,
        total_staked_cop=float(total_staked),
        net_profit_cop=float(net_profit),
        roi_pct=roi,
        expected_ev_pct=exp_ev,
        avg_clv_pct=avg_clv,
        max_drawdown_pct=max_dd,
        z_score=sig.z_score,
        significant=sig.is_statistically_significant,
        paused_by_cb=paused,
        bet_logs=bet_logs,
    )


def main() -> None:
    df = load_backtest_dataset()
    print(f"Partidos cruzados (pronostico + cuotas h2h + resultado real): {len(df)}")
    if df.empty:
        return

    s_pure = run_scenario(df, "A. Modelo Puro (w=1.00)", shrinkage_weight=1.00, use_circuit_breaker=False)
    s_060 = run_scenario(df, "B. Shrinkage Anterior (w=0.60)", shrinkage_weight=0.60, use_circuit_breaker=False)
    s_030 = run_scenario(df, f"C. Nuevo Shrinkage (w={DEFAULT_SHRINKAGE_WEIGHT:.2f})", shrinkage_weight=DEFAULT_SHRINKAGE_WEIGHT, use_circuit_breaker=False)
    s_030_cb = run_scenario(df, f"D. Nuevo Shrinkage (w={DEFAULT_SHRINKAGE_WEIGHT:.2f}) + CB", shrinkage_weight=DEFAULT_SHRINKAGE_WEIGHT, use_circuit_breaker=True)
    s_fav = run_scenario(df, "E. Linea Base Favorito", shrinkage_weight=DEFAULT_SHRINKAGE_WEIGHT, use_circuit_breaker=False, naive_favorite=True)

    scenarios = [s_pure, s_060, s_030, s_030_cb, s_fav]
    summary = pd.DataFrame(
        [
            {
                "Escenario": s.name,
                "Apuestas": s.bets,
                "WinRate": f"{(s.wins / s.bets):.1%}" if s.bets else "0.0%",
                "Utilidad COP": f"{s.net_profit_cop:+,.0f}",
                "ROI Real": f"{s.roi_pct:+.1%}",
                "EV Esp.": f"{s.expected_ev_pct:+.1%}",
                "CLV Prom.": f"{s.avg_clv_pct:+.2%}" if s.avg_clv_pct is not None else "N/A",
                "Max DD": f"{s.max_drawdown_pct:.1%}",
                "Z-Score": f"{s.z_score:+.2f}",
                "Sig. 95%": "SI" if s.significant else "NO (<100 ap.)",
                "CB Activo": "PAUSADO" if s.paused_by_cb else "OK",
            }
            for s in scenarios
        ]
    )
    print("\n=== TABLA COMPARATIVA DE ESCENARIOS ===")
    print(summary.to_string(index=False))

    if s_030.bet_logs:
        logs_df = pd.DataFrame(s_030.bet_logs)
        print(f"\n=== DESGLOSE POR SELECCION (Escenario C: w={DEFAULT_SHRINKAGE_WEIGHT:.2f}) ===")
        by_sel = logs_df.groupby("Sel", as_index=False).agg(
            Apuestas=("Sel", "count"),
            Ganadas=("Estado", lambda x: (x == "GANADA").sum()),
            Cuota_Prom=("Cuota", "mean"),
        )
        by_sel["WinRate"] = (by_sel["Ganadas"] / by_sel["Apuestas"]).map(lambda v: f"{v:.1%}")
        by_sel["Cuota_Prom"] = by_sel["Cuota_Prom"].map(lambda v: f"{v:.2f}")
        print(by_sel.to_string(index=False))

        print(f"\n=== DETALLE PARTIDO POR PARTIDO (Escenario C: w={DEFAULT_SHRINKAGE_WEIGHT:.2f}) ===")
        print(logs_df.to_string(index=False))


if __name__ == "__main__":
    main()
