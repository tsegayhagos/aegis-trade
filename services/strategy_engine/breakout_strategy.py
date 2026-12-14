from __future__ import annotations

from packages.contracts.models import (
    AccountState,
    Candle,
    Direction,
    SignalProposal,
    Timeframe,
)
from services.strategy_engine.base import BaseStrategy
from services.strategy_engine.features import (
    compute_atr,
    compute_ema,
    detect_killzone,
)


class SessionBreakoutStrategy(BaseStrategy):
    """Secondary pluggable strategy for testing multi-strategy switching & conflict resolution."""

    strategy_id = "session_breakout_v1"
    version = "1.0.0"
    name = "London/NY Session Range Breakout (EMA Filtered)"
    description = (
        "Detects Asian-session range breakouts during London/NY open aligned with EMA50 trend."
    )
    supported_symbols = ("XAUUSD", "EURUSD", "GBPUSD")

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        m15 = mtf_candles.get(Timeframe.M15, [])
        if len(m15) < 60:
            return None
        last = m15[-1]
        kz = detect_killzone(last.timestamp)
        if kz not in ("LONDON_OPEN", "NY_OPEN"):
            return None

        atr = compute_atr(m15, 14)
        ema50 = compute_ema(m15, 50)[-1]
        lookback = m15[-21:-1]
        range_high = max(c.high for c in lookback)
        range_low = min(c.low for c in lookback)

        if last.close > range_high and last.close > ema50:
            sl = round(min(last.low, range_high - atr * 0.8), 5)
            risk = last.close - sl
            if risk <= 0:
                return None
            return SignalProposal(
                strategy_id=self.strategy_id,
                strategy_version=self.version,
                symbol=symbol,
                direction=Direction.BUY,
                entry_price=round(last.close, 5),
                stop_loss=sl,
                take_profits=[round(last.close + risk * 1.5, 5), round(last.close + risk * 2.5, 5)],
                invalidation_rule=f"Close below breakout level {range_high:.2f}",
                confidence_score=0.71,
                regime_tag=f"{kz}_BREAKOUT",
                reason_tags=[f"KILLZONE_{kz}", "RANGE_HIGH_BREAKOUT", "ABOVE_EMA50"],
            )
        if last.close < range_low and last.close < ema50:
            sl = round(max(last.high, range_low + atr * 0.8), 5)
            risk = sl - last.close
            if risk <= 0:
                return None
            return SignalProposal(
                strategy_id=self.strategy_id,
                strategy_version=self.version,
                symbol=symbol,
                direction=Direction.SELL,
                entry_price=round(last.close, 5),
                stop_loss=sl,
                take_profits=[round(last.close - risk * 1.5, 5), round(last.close - risk * 2.5, 5)],
                invalidation_rule=f"Close above breakout level {range_low:.2f}",
                confidence_score=0.71,
                regime_tag=f"{kz}_BREAKOUT",
                reason_tags=[f"KILLZONE_{kz}", "RANGE_LOW_BREAKOUT", "BELOW_EMA50"],
            )
        return None
