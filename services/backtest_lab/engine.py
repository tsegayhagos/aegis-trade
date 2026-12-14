from __future__ import annotations

from datetime import datetime
import random
from pydantic import BaseModel, Field

from packages.contracts.models import (
    AccountState,
    Candle,
    Direction,
    PropRuleProfile,
    Timeframe,
)
from services.risk_firewall.firewall import SYMBOL_SPECS, calculate_lot_size
from services.strategy_engine.base import BaseStrategy


class BacktestConfig(BaseModel):
    symbol: str = "XAUUSD"
    initial_balance: float = 100_000.0
    risk_per_trade_pct: float = 0.5
    spread_pips: float = 1.6
    slippage_pips: float = 0.2
    commission_per_lot_usd: float = 7.0
    partial_tp1_ratio: float = 0.5
    move_sl_to_be_at_tp1: bool = True
    walk_forward_train_ratio: float = 0.7


class SimulatedTrade(BaseModel):
    entry_time: datetime
    exit_time: datetime
    direction: Direction
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    lots: float
    r_multiple: float
    pnl_usd: float
    exit_reason: str
    is_out_of_sample: bool = False


class BacktestResult(BaseModel):
    strategy_id: str
    symbol: str
    total_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    net_pnl_usd: float
    return_pct: float
    max_drawdown_pct: float
    in_sample_return_pct: float
    out_of_sample_return_pct: float
    equity_curve: list[float] = Field(default_factory=list)
    trades: list[SimulatedTrade] = Field(default_factory=list)


class MonteCarloResult(BaseModel):
    profile_name: str
    simulations: int
    risk_per_trade_pct: float
    pass_probability_pct: float
    daily_dd_breach_pct: float
    max_dd_breach_pct: float
    median_trades_to_pass: int | None
    p95_worst_drawdown_pct: float
    recommended_safe_risk_pct: float


class BacktestEngine:
    """Zero-lookahead event-driven backtester with spread, slippage, commissions & Walk-Forward split."""

    def run(
        self,
        strategy: BaseStrategy,
        mtf_candles: dict[Timeframe, list[Candle]],
        config: BacktestConfig | None = None,
    ) -> BacktestResult:
        cfg = config or BacktestConfig()
        m15 = mtf_candles.get(Timeframe.M15, [])
        h1_all = mtf_candles.get(Timeframe.H1, [])
        h4_all = mtf_candles.get(Timeframe.H4, [])
        spec = SYMBOL_SPECS.get(cfg.symbol.upper(), SYMBOL_SPECS["EURUSD"])
        cost_price = (cfg.spread_pips + cfg.slippage_pips) * spec.pip_size

        balance = cfg.initial_balance
        peak = balance
        max_dd_pct = 0.0
        equity_curve = [round(balance, 2)]
        trades: list[SimulatedTrade] = []

        split_idx = int(len(m15) * cfg.walk_forward_train_ratio)
        in_sample_end_balance = balance

        open_trade: dict | None = None
        h1_ptr = 0
        h4_ptr = 0

        for i in range(45, len(m15)):
            bar = m15[i]
            while h1_ptr < len(h1_all) and h1_all[h1_ptr].timestamp <= bar.timestamp:
                h1_ptr += 1
            while h4_ptr < len(h4_all) and h4_all[h4_ptr].timestamp <= bar.timestamp:
                h4_ptr += 1

            # 1. Manage open position conservatively (check SL before TP inside bar)
            if open_trade is not None:
                closed = self._step_open_trade(
                    open_trade, bar, spec.contract_size, cfg
                )
                if closed is not None:
                    balance += closed.pnl_usd
                    peak = max(peak, balance)
                    dd = ((peak - balance) / peak) * 100.0 if peak > 0 else 0.0
                    max_dd_pct = max(max_dd_pct, dd)
                    equity_curve.append(round(balance, 2))
                    trades.append(closed)
                    open_trade = None
                if i == split_idx:
                    in_sample_end_balance = balance
                continue

            if i == split_idx:
                in_sample_end_balance = balance

            # 2. Evaluate strategy strictly on bars [:i+1]
            sub_mtf = {
                Timeframe.M15: m15[: i + 1],
                Timeframe.H1: h1_all[:h1_ptr],
                Timeframe.H4: h4_all[:h4_ptr],
            }
            acct_snap = AccountState(
                account_id="bt_sim",
                initial_balance=cfg.initial_balance,
                balance=balance,
                equity=balance,
                day_start_balance=balance,
                day_start_equity=balance,
                high_water_mark=peak,
            )
            sig = strategy.evaluate(cfg.symbol, sub_mtf, acct_snap)
            if sig is None:
                continue

            entry = (
                sig.entry_price + cost_price * 0.5
                if sig.direction == Direction.BUY
                else sig.entry_price - cost_price * 0.5
            )
            lots = calculate_lot_size(
                balance, cfg.risk_per_trade_pct, entry, sig.stop_loss, cfg.symbol
            )
            if lots <= 0:
                continue

            open_trade = {
                "entry_time": bar.timestamp,
                "direction": sig.direction,
                "entry_price": entry,
                "stop_loss": sig.stop_loss,
                "initial_sl": sig.stop_loss,
                "tp1": sig.take_profits[0],
                "tp2": sig.take_profits[-1],
                "initial_lots": lots,
                "remaining_lots": lots,
                "realized_partial_pnl": -lots * cfg.commission_per_lot_usd,
                "tp1_hit": False,
                "is_oos": i >= split_idx,
            }

        wins = [t for t in trades if t.pnl_usd > 0]
        losses = [t for t in trades if t.pnl_usd <= 0]
        gross_profit = sum(t.pnl_usd for t in wins)
        gross_loss = abs(sum(t.pnl_usd for t in losses))
        pf = (
            round(gross_profit / gross_loss, 2)
            if gross_loss > 0
            else (99.0 if gross_profit > 0 else 0.0)
        )
        win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
        exp_r = (sum(t.r_multiple for t in trades) / len(trades)) if trades else 0.0
        net_pnl = balance - cfg.initial_balance
        ret_pct = (net_pnl / cfg.initial_balance) * 100.0
        is_ret = ((in_sample_end_balance - cfg.initial_balance) / cfg.initial_balance) * 100.0
        oos_ret = ((balance - in_sample_end_balance) / max(in_sample_end_balance, 1.0)) * 100.0

        return BacktestResult(
            strategy_id=strategy.strategy_id,
            symbol=cfg.symbol,
            total_trades=len(trades),
            wins=len(wins),
            losses=len(losses),
            win_rate_pct=round(win_rate, 2),
            profit_factor=pf,
            expectancy_r=round(exp_r, 3),
            net_pnl_usd=round(net_pnl, 2),
            return_pct=round(ret_pct, 2),
            max_drawdown_pct=round(max_dd_pct, 2),
            in_sample_return_pct=round(is_ret, 2),
            out_of_sample_return_pct=round(oos_ret, 2),
            equity_curve=equity_curve,
            trades=trades,
        )

    @staticmethod
    def _step_open_trade(
        trade: dict,
        bar: Candle,
        contract_size: float,
        cfg: BacktestConfig,
    ) -> SimulatedTrade | None:
        is_buy = trade["direction"] == Direction.BUY
        sl = trade["stop_loss"]
        tp1 = trade["tp1"]
        tp2 = trade["tp2"]
        entry = trade["entry_price"]
        risk_dist = abs(entry - trade["initial_sl"])

        def build_close(exit_px: float, reason: str) -> SimulatedTrade:
            rem_pnl = (
                (exit_px - entry if is_buy else entry - exit_px)
                * trade["remaining_lots"]
                * contract_size
            )
            total_pnl = trade["realized_partial_pnl"] + rem_pnl
            unit_risk = risk_dist * trade["initial_lots"] * contract_size
            r_mult = (total_pnl / unit_risk) if unit_risk > 0 else 0.0
            return SimulatedTrade(
                entry_time=trade["entry_time"],
                exit_time=bar.timestamp,
                direction=trade["direction"],
                entry_price=round(entry, 5),
                exit_price=round(exit_px, 5),
                stop_loss=round(trade["initial_sl"], 5),
                take_profit=round(tp2, 5),
                lots=trade["initial_lots"],
                r_multiple=round(r_mult, 2),
                pnl_usd=round(total_pnl, 2),
                exit_reason=reason,
                is_out_of_sample=trade["is_oos"],
            )

        # Conservative order: check Stop Loss first
        if (is_buy and bar.low <= sl) or (not is_buy and bar.high >= sl):
            return build_close(sl, "BREAKEVEN_SL" if trade["tp1_hit"] else "STOP_LOSS")

        # Partial TP1
        if not trade["tp1_hit"] and (
            (is_buy and bar.high >= tp1) or (not is_buy and bar.low <= tp1)
        ):
            close_lots = round(trade["initial_lots"] * cfg.partial_tp1_ratio, 2)
            if 0 < close_lots < trade["remaining_lots"]:
                part_pnl = (
                    (tp1 - entry if is_buy else entry - tp1)
                    * close_lots
                    * contract_size
                )
                trade["realized_partial_pnl"] += part_pnl
                trade["remaining_lots"] = round(trade["remaining_lots"] - close_lots, 2)
                trade["tp1_hit"] = True
                if cfg.move_sl_to_be_at_tp1:
                    trade["stop_loss"] = entry

        # Full TP2
        if (is_buy and bar.high >= tp2) or (not is_buy and bar.low <= tp2):
            return build_close(tp2, "TAKE_PROFIT_2")

        return None


class MonteCarloSimulator:
    """Bootstraps trade R-multiples to measure exact Prop Firm Challenge pass probability."""

    def simulate_prop_challenge(
        self,
        r_multiples: list[float],
        profile: PropRuleProfile,
        risk_per_trade_pct: float = 0.5,
        simulations: int = 1000,
        max_trades_horizon: int = 120,
        trades_per_day: int = 2,
        seed: int = 1337,
    ) -> MonteCarloResult:
        if not r_multiples:
            return MonteCarloResult(
                profile_name=profile.profile_name,
                simulations=simulations,
                risk_per_trade_pct=risk_per_trade_pct,
                pass_probability_pct=0.0,
                daily_dd_breach_pct=0.0,
                max_dd_breach_pct=0.0,
                median_trades_to_pass=None,
                p95_worst_drawdown_pct=0.0,
                recommended_safe_risk_pct=0.25,
            )

        rng = random.Random(seed)
        passes = 0
        daily_breaches = 0
        max_breaches = 0
        pass_trade_counts: list[int] = []
        worst_dds: list[float] = []

        target_equity = 100.0 + profile.profit_target_pct

        for _ in range(simulations):
            equity = 100.0
            hwm = 100.0
            day_ref = 100.0
            sim_worst_dd = 0.0
            outcome = "OPEN"

            for t_idx in range(1, max_trades_horizon + 1):
                if t_idx > 1 and (t_idx - 1) % max(trades_per_day, 1) == 0:
                    day_ref = equity

                r = rng.choice(r_multiples)
                equity += risk_per_trade_pct * r
                hwm = max(hwm, equity)

                daily_dd = max(0.0, ((day_ref - equity) / max(day_ref, 1e-6)) * 100.0)
                ref_total = hwm if profile.trailing_drawdown else 100.0
                total_dd = max(0.0, ((ref_total - equity) / max(ref_total, 1e-6)) * 100.0)
                sim_worst_dd = max(sim_worst_dd, total_dd)

                if daily_dd >= profile.max_daily_loss_pct:
                    daily_breaches += 1
                    outcome = "DAILY_BREACH"
                    break
                if total_dd >= profile.max_total_loss_pct:
                    max_breaches += 1
                    outcome = "MAX_BREACH"
                    break
                if profile.profit_target_pct > 0 and equity >= target_equity:
                    passes += 1
                    pass_trade_counts.append(t_idx)
                    outcome = "PASS"
                    break

            worst_dds.append(sim_worst_dd)

        worst_dds.sort()
        p95_idx = min(len(worst_dds) - 1, int(0.95 * len(worst_dds)))
        pass_trade_counts.sort()
        median_pass = (
            pass_trade_counts[len(pass_trade_counts) // 2]
            if pass_trade_counts
            else None
        )
        total_breach_pct = ((daily_breaches + max_breaches) / simulations) * 100.0
        safe_risk = (
            round(max(0.2, risk_per_trade_pct * 0.5), 2)
            if total_breach_pct > 15.0
            else risk_per_trade_pct
        )

        return MonteCarloResult(
            profile_name=profile.profile_name,
            simulations=simulations,
            risk_per_trade_pct=risk_per_trade_pct,
            pass_probability_pct=round((passes / simulations) * 100.0, 2),
            daily_dd_breach_pct=round((daily_breaches / simulations) * 100.0, 2),
            max_dd_breach_pct=round((max_breaches / simulations) * 100.0, 2),
            median_trades_to_pass=median_pass,
            p95_worst_drawdown_pct=round(worst_dds[p95_idx], 2),
            recommended_safe_risk_pct=safe_risk,
        )
