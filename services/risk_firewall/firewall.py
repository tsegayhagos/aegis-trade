from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from packages.contracts.models import (
    AccountState,
    Direction,
    EconomicEvent,
    PropRuleProfile,
    SignalProposal,
    TradeIntent,
)
from packages.contracts.security import AuditLedger, IntentCrypto


@dataclass(frozen=True)
class SymbolSpec:
    contract_size: float
    pip_size: float
    point_size: float
    min_lot: float = 0.01
    max_lot: float = 50.0


SYMBOL_SPECS: dict[str, SymbolSpec] = {
    "XAUUSD": SymbolSpec(contract_size=100.0, pip_size=0.1, point_size=0.01),
    "XAGUSD": SymbolSpec(contract_size=5000.0, pip_size=0.01, point_size=0.001),
    "EURUSD": SymbolSpec(contract_size=100_000.0, pip_size=0.0001, point_size=0.00001),
    "GBPUSD": SymbolSpec(contract_size=100_000.0, pip_size=0.0001, point_size=0.00001),
    "USDJPY": SymbolSpec(contract_size=100_000.0, pip_size=0.01, point_size=0.001),
    "GBPJPY": SymbolSpec(contract_size=100_000.0, pip_size=0.01, point_size=0.001),
    "EURJPY": SymbolSpec(contract_size=100_000.0, pip_size=0.01, point_size=0.001),
    "US30": SymbolSpec(contract_size=1.0, pip_size=1.0, point_size=0.1),
    "NAS100": SymbolSpec(contract_size=1.0, pip_size=1.0, point_size=0.1),
}


def get_symbol_currencies(symbol: str) -> set[str]:
    clean = symbol.upper()
    if clean == "XAUUSD":
        return {"XAU", "USD"}
    if clean in ("US30", "NAS100"):
        return {"USD"}
    if len(clean) == 6:
        return {clean[:3], clean[3:]}
    return {"USD"}


def _usd_directional_bias(symbol: str, direction: Direction) -> str:
    clean = symbol.upper().rstrip("M")
    if clean.endswith("USD"):
        return "SHORT_USD" if direction == Direction.BUY else "LONG_USD"
    if clean.startswith("USD"):
        return "LONG_USD" if direction == Direction.BUY else "SHORT_USD"
    return "NONE"


def calculate_lot_size(
    equity: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    symbol: str,
    max_lot_cap: float = 10.0,
) -> float:
    """Deterministic position sizer: AI never guesses lot size."""
    clean=symbol.upper().rstrip("M.RI");
    if clean not in SYMBOL_SPECS: return 0.0
    spec = SYMBOL_SPECS[clean]
    stop_dist = abs(entry_price - stop_loss)
    if equity <= 0 or risk_pct <= 0 or stop_dist <= 0:
        return 0.0
    risk_amount = equity * (risk_pct / 100.0)
    loss_per_lot = stop_dist * spec.contract_size
    if loss_per_lot <= 0:
        return 0.0
    raw_lots = risk_amount / loss_per_lot
    stepped = int(raw_lots / 0.01) * 0.01
    if stepped < spec.min_lot:
        return 0.0
    return round(min(stepped, spec.max_lot, max_lot_cap), 2)


@dataclass
class FirewallDecision:
    allowed: bool
    kill_switch_triggered: bool = False
    reasons: list[str] = field(default_factory=list)
    adjusted_risk_pct: float = 0.0
    calculated_lots: float = 0.0
    daily_drawdown_pct: float = 0.0
    total_drawdown_pct: float = 0.0
    tilt_active: bool = False


class RiskFirewall:
    """
    Non-bypassable deterministic Prop-Firm Shield & Live Risk Firewall.
    Validates drawdown limits, red news lockouts, spread anomalies,
    exposure correlation, opposing conflicts, and signs approved TradeIntents.
    """

    def __init__(
        self,
        crypto: IntentCrypto | None = None,
        audit: AuditLedger | None = None,
    ) -> None:
        self.crypto = crypto or IntentCrypto()
        self.audit = audit or AuditLedger()

    @staticmethod
    def compute_drawdowns(account: AccountState) -> tuple[float, float]:
        day_ref = max(account.day_start_balance, account.day_start_equity, 1e-6)
        daily_dd = max(0.0, ((day_ref - account.equity) / day_ref) * 100.0)

        rules: PropRuleProfile = account.prop_rules
        total_ref = (
            max(account.high_water_mark, account.initial_balance, 1e-6)
            if rules.trailing_drawdown
            else max(account.initial_balance, 1e-6)
        )
        total_dd = max(0.0, ((total_ref - account.equity) / total_ref) * 100.0)
        return round(daily_dd, 3), round(total_dd, 3)

    def evaluate(
        self,
        account: AccountState,
        signal: SignalProposal,
        requested_risk_pct: float = 0.5,
        events: list[EconomicEvent] | None = None,
        current_spread_points: float = 0.0,
        now: datetime | None = None,
    ) -> FirewallDecision:
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        rules = account.prop_rules
        reasons: list[str] = []
        if account.last_trade_at and account.last_trade_at.astimezone(timezone.utc).date() < now.date():
            account.daily_trades_count = 0; account.consecutive_wins = 0; account.consecutive_losses = 0
            account.day_start_balance = account.balance; account.day_start_equity = account.equity
        daily_dd, total_dd = self.compute_drawdowns(account)

        # 1. Hard Equity Kill-Switch (must trigger BEFORE Prop Firm violation)
        if daily_dd >= rules.hard_daily_kill_pct:
            reasons.append(
                f"HARD_KILL_SWITCH: Daily DD {daily_dd:.2f}% >= kill threshold {rules.hard_daily_kill_pct:.2f}%"
            )
            self.audit.record(
                "risk_firewall", "KILL_SWITCH", account.account_id, {"reasons": reasons}
            )
            return FirewallDecision(
                allowed=False,
                kill_switch_triggered=True,
                reasons=reasons,
                daily_drawdown_pct=daily_dd,
                total_drawdown_pct=total_dd,
            )

        if total_dd >= max(rules.max_total_loss_pct - 0.8, 0.5):
            reasons.append(
                f"HARD_KILL_SWITCH: Total DD {total_dd:.2f}% near max limit {rules.max_total_loss_pct:.2f}%"
            )
            self.audit.record(
                "risk_firewall", "KILL_SWITCH", account.account_id, {"reasons": reasons}
            )
            return FirewallDecision(
                allowed=False,
                kill_switch_triggered=True,
                reasons=reasons,
                daily_drawdown_pct=daily_dd,
                total_drawdown_pct=total_dd,
            )

        # 2. Soft Daily Lock
        if daily_dd >= rules.soft_daily_lock_pct:
            reasons.append(
                f"SOFT_DAILY_LOCK: Daily DD {daily_dd:.2f}% >= soft lock {rules.soft_daily_lock_pct:.2f}%"
            )

        # 3. Mandatory Stop Loss & Directional Sanity
        if signal.direction == Direction.BUY and signal.stop_loss >= signal.entry_price:
            reasons.append("INVALID_SL: BUY Stop Loss must be strictly below entry")
        if signal.direction == Direction.SELL and signal.stop_loss <= signal.entry_price:
            reasons.append("INVALID_SL: SELL Stop Loss must be strictly above entry")
        if not signal.take_profits:
            reasons.append("INVALID_TP: At least one Take Profit target is required")

        # 4. High-Impact Red News Lockout
        if not rules.allow_news_trading and events and rules.news_lock_minutes > 0:
            pair_ccys = get_symbol_currencies(signal.symbol)
            lock_sec = rules.news_lock_minutes * 60
            for ev in events:
                if ev.impact.upper() == "HIGH" and ev.currency.upper() in pair_ccys:
                    diff_sec = abs((now - ev.scheduled_at.astimezone(timezone.utc)).total_seconds())
                    if diff_sec <= lock_sec:
                        reasons.append(
                            f"RED_NEWS_LOCK: '{ev.title}' ({ev.currency}) within ±{rules.news_lock_minutes}m"
                        )
                        break

        # 5. Weekend Rule (Prop non-swing accounts)
        if not rules.allow_weekend_hold:
            if (now.weekday() == 4 and now.hour >= 20) or now.weekday() in (5, 6):
                reasons.append("WEEKEND_HOLD_BLOCKED: Non-swing prop profile forbids weekend holding")

        # 6. Spread Anomaly Guard
        spec = SYMBOL_SPECS.get(signal.symbol.upper(), SYMBOL_SPECS["EURUSD"])
        spread_pips = (current_spread_points * spec.point_size) / spec.pip_size
        if spread_pips > rules.max_spread_pips:
            reasons.append(
                f"SPREAD_SPIKE: {spread_pips:.2f} pips exceeds max {rules.max_spread_pips:.2f} pips"
            )

        # 7. Trade Cooldown & Daily Discipline Limits (NLM Module 13)
        if account.last_trade_at is not None:
            elapsed = (now - account.last_trade_at.astimezone(timezone.utc)).total_seconds()
            if elapsed < rules.min_trade_interval_seconds:
                reasons.append(
                    f"COOLDOWN_ACTIVE: Wait {int(rules.min_trade_interval_seconds - elapsed)}s before next order"
                )
        if rules.max_trades_per_day > 0 and account.daily_trades_count >= rules.max_trades_per_day:
            reasons.append(
                f"NLM_DAILY_TRADE_CAP: {account.daily_trades_count}/{rules.max_trades_per_day} daily trades reached"
            )
        if rules.win_streak_step_away and account.consecutive_wins >= rules.win_streak_step_away:
            reasons.append(
                f"NLM_WIN_STEP_AWAY: {account.consecutive_wins} consecutive wins reached — protect capital"
            )

        # 8. Concurrency, Conflict Arbitrator & Exposure Guard
        if len(account.open_positions) >= rules.max_concurrent_trades:
            reasons.append(
                f"MAX_CONCURRENT_TRADES: Already {len(account.open_positions)}/{rules.max_concurrent_trades} open"
            )

        for pos in account.open_positions:
            if pos.symbol == signal.symbol and pos.direction != signal.direction:
                reasons.append(
                    f"CONFLICT_OPPOSING_TRADE: Open {pos.direction.value} on {pos.symbol} conflicts with {signal.direction.value}"
                )
            if pos.symbol == signal.symbol and pos.strategy_id == signal.strategy_id:
                reasons.append(
                    f"DUPLICATE_STRATEGY_POSITION: {signal.strategy_id} already holds {pos.symbol}"
                )

        # Correlated USD Directional Bucket Guard (e.g., BUY XAUUSD + BUY EURUSD + BUY GBPUSD = 3x Short USD)
        sig_usd_bias = _usd_directional_bias(signal.symbol, signal.direction)
        if sig_usd_bias != "NONE":
            corr_risk = sum(
                p.risk_pct
                for p in account.open_positions
                if _usd_directional_bias(p.symbol, p.direction) == sig_usd_bias
            )
            if corr_risk + min(requested_risk_pct, rules.max_risk_per_trade_pct) > rules.max_total_open_risk_pct:
                reasons.append(
                    f"CORRELATED_USD_EXPOSURE: Open {sig_usd_bias} exposure ({corr_risk:.2f}%) exceeds cap {rules.max_total_open_risk_pct:.2f}%"
                )

        # 9. Tilt Protection & Risk Sizing
        tilt_active = account.consecutive_losses >= rules.tilt_loss_streak_limit
        capped_risk = min(requested_risk_pct, rules.max_risk_per_trade_pct)
        if tilt_active:
            capped_risk = round(capped_risk * rules.tilt_risk_multiplier, 3)

        open_risk = sum(p.risk_pct for p in account.open_positions)
        if open_risk + capped_risk > rules.max_total_open_risk_pct:
            remaining = max(0.0, rules.max_total_open_risk_pct - open_risk)
            if remaining < 0.1:
                reasons.append(
                    f"MAX_OPEN_RISK: Open risk {open_risk:.2f}% + {capped_risk:.2f}% > cap {rules.max_total_open_risk_pct:.2f}%"
                )
            else:
                capped_risk = round(remaining, 3)

        lots = calculate_lot_size(
            equity=account.equity,
            risk_pct=capped_risk,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            symbol=signal.symbol,
        )
        if lots <= 0 and not reasons:
            reasons.append("LOT_SIZE_TOO_SMALL: Risk budget too small for SL distance (below 0.01 lot)")

        allowed = len(reasons) == 0
        self.audit.record(
            "risk_firewall",
            "EVALUATE_PASS" if allowed else "EVALUATE_BLOCK",
            signal.signal_id,
            {
                "account_id": account.account_id,
                "allowed": allowed,
                "reasons": reasons,
                "lots": lots,
                "risk_pct": capped_risk,
                "daily_dd": daily_dd,
            },
        )
        return FirewallDecision(
            allowed=allowed,
            kill_switch_triggered=False,
            reasons=reasons,
            adjusted_risk_pct=capped_risk,
            calculated_lots=lots,
            daily_drawdown_pct=daily_dd,
            total_drawdown_pct=total_dd,
            tilt_active=tilt_active,
        )

    def build_signed_intent(
        self,
        proposal_id: str,
        account: AccountState,
        signal: SignalProposal,
        volume_lots: float,
        ttl_seconds: int = 60,
        magic_number: int = 7701,
    ) -> TradeIntent:
        """Mint an Ed25519-signed TradeIntent with nonce and short expiry."""
        now = datetime.now(timezone.utc)
        intent = TradeIntent(
            proposal_id=proposal_id,
            account_id=account.account_id,
            strategy_id=signal.strategy_id,
            symbol=signal.symbol,
            direction=signal.direction,
            order_type=signal.entry_type,
            volume_lots=volume_lots,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profits[0],
            magic_number=magic_number,
            issued_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
            max_lot_bound=round(max(volume_lots * 1.25, 0.5), 2),
        )
        signed = self.crypto.sign_intent(intent)
        self.audit.record(
            "risk_firewall",
            "SIGN_INTENT",
            signed.intent_id,
            {"proposal_id": proposal_id, "lots": volume_lots, "symbol": signal.symbol},
        )
        return signed
