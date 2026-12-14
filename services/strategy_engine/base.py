from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
import math
import random

from packages.contracts.models import AccountState, Candle, SignalProposal, Timeframe


class BaseStrategy(ABC):
    """Unified plugin contract: SMC, Breakout, Indicator, or ML strategies implement this."""

    strategy_id: str
    version: str = "1.0.0"
    name: str = "Base Strategy"
    description: str = ""
    supported_symbols: tuple[str, ...] = ("XAUUSD", "EURUSD", "GBPUSD")

    @abstractmethod
    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        """Evaluate current market snapshot (strictly no lookahead) and emit SignalProposal."""


class StrategyRegistry:
    """Thread-safe registry for swapping, enabling, and licensing modular strategies."""

    def __init__(self) -> None:
        self._strategies: dict[str, BaseStrategy] = {}

    def register(self, strategy: BaseStrategy) -> None:
        self._strategies[strategy.strategy_id] = strategy

    def get(self, strategy_id: str) -> BaseStrategy:
        if strategy_id not in self._strategies:
            raise KeyError(f"Strategy '{strategy_id}' is not registered")
        return self._strategies[strategy_id]

    def list_all(self) -> list[dict[str, object]]:
        return [
            {
                "strategy_id": s.strategy_id,
                "version": s.version,
                "name": s.name,
                "description": s.description,
                "supported_symbols": list(s.supported_symbols),
            }
            for s in self._strategies.values()
        ]


def generate_smc_sample_data(
    symbol: str = "XAUUSD",
    bars_m15: int = 400,
    seed: int = 42,
    inject_bullish_setup_at_end: bool = True,
) -> dict[Timeframe, list[Candle]]:
    """Generate realistic multi-timeframe candles for backtesting and live demo simulation."""
    rng = random.Random(seed)
    base_price = 2620.0 if symbol == "XAUUSD" else 1.0850
    pip_scale = 1.0 if symbol == "XAUUSD" else 0.0001
    start = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)

    m15: list[Candle] = []
    price = base_price
    for i in range(bars_m15):
        ts = start + timedelta(minutes=15 * i)
        # Create structured swings and macro waves instead of pure noise
        wave = math.sin(i / 14.0) * (3.2 * pip_scale) + math.cos(i / 37.0) * (2.0 * pip_scale)
        drift = 0.08 * pip_scale if i > bars_m15 // 3 else -0.04 * pip_scale
        noise = rng.uniform(-1.4, 1.4) * pip_scale
        open_p = price
        close_p = open_p + wave * 0.25 + drift + noise
        wick_up = abs(rng.uniform(0.4, 2.2)) * pip_scale
        wick_dn = abs(rng.uniform(0.4, 2.2)) * pip_scale
        high_p = max(open_p, close_p) + wick_up
        low_p = min(open_p, close_p) - wick_dn
        m15.append(
            Candle(
                timestamp=ts,
                open=round(open_p, 5),
                high=round(high_p, 5),
                low=round(low_p, 5),
                close=round(close_p, 5),
                volume=float(rng.randint(800, 3500)),
                spread_points=18.0 if symbol == "XAUUSD" else 1.2,
            )
        )
        price = close_p

    if inject_bullish_setup_at_end and len(m15) >= 35:
        # Carve an unambiguous London Killzone SSL Sweep inside Discount -> Bullish BOS -> FVG pullback
        base_idx = len(m15) - 18
        recent_hi = max(c.high for c in m15[:base_idx])
        recent_lo = min(c.low for c in m15[:base_idx])
        # Anchor cleanly in the lower 30% (Discount zone) of the dealing range
        anchor = recent_lo + (recent_hi - recent_lo) * 0.28
        killzone_start = datetime(2026, 1, 9, 8, 0, tzinfo=timezone.utc)
        pattern_deltas = [
            # Build swing low & swing high inside discount
            (0.0, -2.0, 0.5, -2.4),
            (-2.0, -3.5, -1.5, -3.8),  # Swing low around anchor - 3.8
            (-3.5, -1.0, -0.5, -3.6),
            (-1.0, 2.5, 3.0, -1.2),    # Local swing high around anchor + 3.0
            (2.5, 1.2, 2.8, 0.8),
            (1.2, -0.8, 1.5, -1.1),
            (-0.8, -2.5, -0.5, -2.7),
            (-2.5, -3.2, -2.2, -3.4),
            # SSL Liquidity Sweep candle: pierces anchor - 3.8 down to -5.4, closes back above -3.1
            (-3.2, -2.9, -2.4, -5.4),
            # Displacement candle 1 (Origin / Order Block base)
            (-2.9, -0.2, 0.1, -3.1),
            # Displacement candle 2 (Huge bullish body leaving Fair Value Gap above candle 9 high = +0.1)
            (-0.2, 5.2, 5.6, -0.3),
            # Displacement candle 3 (Low = +2.6 -> FVG exists between +0.1 and +2.6, breaks swing high +3.0 -> BOS!)
            (5.2, 6.8, 7.2, 2.6),
            # Controlled pullback into FVG zone (0.1..2.6) without breaking below OB
            (6.8, 4.9, 6.9, 4.4),
            (4.9, 3.4, 5.1, 3.1),
            (3.4, 2.1, 3.6, 1.8),
            # Bullish reaction off the FVG midpoint
            (2.1, 2.5, 2.8, 1.4),
            (2.5, 2.3, 2.7, 1.9),
            (2.3, 2.9, 3.1, 2.0),
        ]
        for offset, (d_o, d_c, d_h, d_l) in enumerate(pattern_deltas):
            idx = base_idx + offset
            m15[idx] = Candle(
                timestamp=killzone_start + timedelta(minutes=15 * offset),
                open=round(anchor + d_o * pip_scale, 5),
                high=round(anchor + d_h * pip_scale, 5),
                low=round(anchor + d_l * pip_scale, 5),
                close=round(anchor + d_c * pip_scale, 5),
                volume=2800.0,
                spread_points=16.0 if symbol == "XAUUSD" else 1.1,
            )

    h1 = _resample_candles(m15, 4)
    h4 = _resample_candles(m15, 16)
    return {Timeframe.M15: m15, Timeframe.H1: h1, Timeframe.H4: h4}


def _resample_candles(candles: list[Candle], factor: int) -> list[Candle]:
    out: list[Candle] = []
    for i in range(0, len(candles) - factor + 1, factor):
        chunk = candles[i : i + factor]
        out.append(
            Candle(
                timestamp=chunk[0].timestamp,
                open=chunk[0].open,
                high=max(c.high for c in chunk),
                low=min(c.low for c in chunk),
                close=chunk[-1].close,
                volume=sum(c.volume for c in chunk),
                spread_points=chunk[-1].spread_points,
            )
        )
    return out
