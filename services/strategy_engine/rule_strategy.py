from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

from packages.contracts.models import (
    AccountState,
    Candle,
    Direction,
    SignalProposal,
    Timeframe,
)
from services.strategy_engine.base import BaseStrategy
from services.strategy_engine.features import compute_ema
from services.strategy_engine.smc_strategy import InstitutionalSMCStrategy, SMCConfig


class VisualStrategySpec(BaseModel):
    """Declarative No-Code Block Specification compiled into a live Strategy Plugin."""

    strategy_id: str
    name: str
    description: str = "Visual No-Code Block Strategy"
    symbols: list[str] = Field(default_factory=lambda: ["XAUUSD", "EURUSD", "GBPUSD"])
    killzone_filter: Literal["LONDON_NY", "ANY_SESSION"] = "LONDON_NY"
    htf_bias_mode: Literal["STRICT_ALIGNED", "OPTIONAL"] = "STRICT_ALIGNED"
    entry_model: Literal["SWEEP_BOS_FVG", "BOS_FVG_NO_SWEEP", "EMA_PULLBACK"] = "SWEEP_BOS_FVG"
    zone_filter: Literal["PREMIUM_DISCOUNT", "ANY_ZONE"] = "PREMIUM_DISCOUNT"
    ema_trend_filter: bool = True
    atr_sl_buffer: float = Field(default=0.25, ge=0.05, le=2.0)
    tp1_rr: float = Field(default=1.5, ge=1.0, le=5.0)
    tp2_rr: float = Field(default=3.0, ge=1.5, le=10.0)


class ConfigurableRuleStrategy(BaseStrategy):
    """Executes any Visual No-Code Strategy Spec deterministically (zero arbitrary code)."""

    version = "1.0.0"

    def __init__(self, spec: VisualStrategySpec) -> None:
        self.spec = spec
        self.strategy_id = spec.strategy_id
        self.name = spec.name
        self.description = spec.description
        self.supported_symbols = tuple(spec.symbols)
        self._smc_delegate = InstitutionalSMCStrategy(
            SMCConfig(
                require_killzone=(spec.killzone_filter == "LONDON_NY"),
                require_htf_alignment=(spec.htf_bias_mode == "STRICT_ALIGNED"),
                require_premium_discount=(spec.zone_filter == "PREMIUM_DISCOUNT"),
                require_liquidity_sweep=(spec.entry_model == "SWEEP_BOS_FVG"),
                atr_sl_buffer=spec.atr_sl_buffer,
                tp1_rr=spec.tp1_rr,
                tp2_rr=spec.tp2_rr,
                min_rr=min(1.5, spec.tp2_rr),
            )
        )

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        if symbol.upper() not in [s.upper() for s in self.supported_symbols]:
            return None

        sig = self._smc_delegate.evaluate(symbol, mtf_candles, account)
        if sig is None:
            return None

        m15 = mtf_candles.get(Timeframe.M15, [])
        if self.spec.ema_trend_filter and len(m15) >= 50:
            ema50 = compute_ema(m15, 50)[-1]
            last_close = m15[-1].close
            if sig.direction == Direction.BUY and last_close < ema50:
                return None
            if sig.direction == Direction.SELL and last_close > ema50:
                return None
            sig.reason_tags.append("EMA50_ALIGNED")

        sig.strategy_id = self.strategy_id
        sig.reason_tags.append("VISUAL_NOCODE_BLOCK")
        return sig
