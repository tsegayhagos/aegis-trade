from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from packages.contracts.models import Candle


@dataclass(frozen=True)
class SwingPoint:
    idx: int
    confirmed_idx: int
    timestamp: datetime
    price: float
    kind: Literal["HIGH", "LOW"]


@dataclass(frozen=True)
class StructureBreak:
    idx: int
    timestamp: datetime
    direction: Literal["BULLISH", "BEARISH"]
    break_type: Literal["BOS", "CHoCH"]
    broken_level: float
    swing_idx: int


@dataclass(frozen=True)
class LiquiditySweep:
    idx: int
    timestamp: datetime
    side: Literal["BSL", "SSL"]  # Buy-Side Liquidity (high swept) | Sell-Side (low swept)
    swept_level: float
    extreme_price: float
    equal_pool: bool = False


@dataclass
class FairValueGap:
    created_idx: int
    timestamp: datetime
    direction: Literal["BULLISH", "BEARISH"]
    bottom: float
    top: float
    midpoint: float
    tapped: bool = False
    mitigated: bool = False


@dataclass
class OrderBlock:
    created_idx: int
    timestamp: datetime
    direction: Literal["BULLISH", "BEARISH"]
    low: float
    high: float
    mitigated: bool = False


@dataclass(frozen=True)
class DealingRange:
    high: float
    low: float
    equilibrium: float
    zone: Literal["PREMIUM", "DISCOUNT"]
    position_pct: float


def compute_atr(candles: list[Candle], period: int = 14) -> float:
    if len(candles) < 2:
        return abs(candles[-1].high - candles[-1].low) if candles else 0.0
    trs: list[float] = []
    start = max(1, len(candles) - period)
    for i in range(start, len(candles)):
        cur, prev = candles[i], candles[i - 1]
        tr = max(
            cur.high - cur.low,
            abs(cur.high - prev.close),
            abs(cur.low - prev.close),
        )
        trs.append(tr)
    return sum(trs) / len(trs) if trs else 0.0


def compute_ema(candles: list[Candle], period: int = 20) -> list[float]:
    if not candles:
        return []
    k = 2.0 / (period + 1)
    emas = [candles[0].close]
    for c in candles[1:]:
        emas.append(c.close * k + emas[-1] * (1.0 - k))
    return emas


def detect_killzone(ts: datetime) -> str:
    """Identify institutional trading session window in UTC."""
    utc_ts = ts.astimezone(timezone.utc)
    hour = utc_ts.hour + utc_ts.minute / 60.0
    if 7.0 <= hour < 10.5:
        return "LONDON_OPEN"
    if 12.0 <= hour < 15.0:
        return "NY_OPEN"
    if 15.0 <= hour < 16.5:
        return "LONDON_NY_CLOSE_OVERLAP"
    if 0.0 <= hour < 5.0:
        return "ASIA"
    return "OFF_SESSION"


def detect_swings(
    candles: list[Candle],
    left: int = 3,
    right: int = 2,
) -> list[SwingPoint]:
    """Detect swing highs/lows with strict right-bar confirmation (zero lookahead)."""
    swings: list[SwingPoint] = []
    n = len(candles)
    if n < left + right + 1:
        return swings

    for i in range(left, n - right):
        window = candles[i - left : i + right + 1]
        cur_high = candles[i].high
        cur_low = candles[i].low
        if cur_high == max(c.high for c in window) and all(
            candles[j].high < cur_high for j in range(i - left, i)
        ):
            swings.append(
                SwingPoint(
                    idx=i,
                    confirmed_idx=i + right,
                    timestamp=candles[i].timestamp,
                    price=cur_high,
                    kind="HIGH",
                )
            )
        if cur_low == min(c.low for c in window) and all(
            candles[j].low > cur_low for j in range(i - left, i)
        ):
            swings.append(
                SwingPoint(
                    idx=i,
                    confirmed_idx=i + right,
                    timestamp=candles[i].timestamp,
                    price=cur_low,
                    kind="LOW",
                )
            )
    return swings


def detect_market_structure(
    candles: list[Candle],
    swings: list[SwingPoint],
) -> tuple[str, list[StructureBreak]]:
    """Track BOS and CHoCH chronologically using only confirmed swings."""
    breaks: list[StructureBreak] = []
    trend: str = "NEUTRAL"
    last_high: SwingPoint | None = None
    last_low: SwingPoint | None = None
    broken_high_ids: set[int] = set()
    broken_low_ids: set[int] = set()

    swing_by_confirm: dict[int, list[SwingPoint]] = {}
    for s in swings:
        swing_by_confirm.setdefault(s.confirmed_idx, []).append(s)

    for i, c in enumerate(candles):
        for s in swing_by_confirm.get(i, []):
            if s.kind == "HIGH":
                last_high = s
            else:
                last_low = s

        if last_high and last_high.idx not in broken_high_ids and c.close > last_high.price:
            b_type: Literal["BOS", "CHoCH"] = (
                "CHoCH" if trend == "BEARISH" else "BOS"
            )
            trend = "BULLISH"
            broken_high_ids.add(last_high.idx)
            breaks.append(
                StructureBreak(
                    idx=i,
                    timestamp=c.timestamp,
                    direction="BULLISH",
                    break_type=b_type,
                    broken_level=last_high.price,
                    swing_idx=last_high.idx,
                )
            )
        elif last_low and last_low.idx not in broken_low_ids and c.close < last_low.price:
            b_type = "CHoCH" if trend == "BULLISH" else "BOS"
            trend = "BEARISH"
            broken_low_ids.add(last_low.idx)
            breaks.append(
                StructureBreak(
                    idx=i,
                    timestamp=c.timestamp,
                    direction="BEARISH",
                    break_type=b_type,
                    broken_level=last_low.price,
                    swing_idx=last_low.idx,
                )
            )

    return trend, breaks


def detect_liquidity_sweeps(
    candles: list[Candle],
    swings: list[SwingPoint],
    atr: float,
    lookback_bars: int = 35,
) -> list[LiquiditySweep]:
    """Identify stop-runs where price pierces a confirmed un-swept swing and closes back inside."""
    sweeps: list[LiquiditySweep] = []
    if not candles or not swings:
        return sweeps

    start_idx = max(0, len(candles) - lookback_bars)
    eq_tol = max(atr * 0.2, 1e-6)
    highs = [s for s in swings if s.kind == "HIGH"]
    lows = [s for s in swings if s.kind == "LOW"]
    consumed_lows: set[int] = set()
    consumed_highs: set[int] = set()

    for i in range(start_idx, len(candles)):
        c = candles[i]
        # Sell-Side Liquidity sweep: pierces below an un-swept confirmed swing low, closes above
        eligible_lows = [
            s
            for s in lows
            if s.confirmed_idx < i and (i - s.idx) <= 60 and s.idx not in consumed_lows
        ]
        swept_lows = [s for s in eligible_lows if c.low < s.price and c.close > s.price]
        if swept_lows:
            target = min(swept_lows, key=lambda s: s.price)
            for s in swept_lows:
                consumed_lows.add(s.idx)
            eq = any(
                abs(other.price - target.price) <= eq_tol and other.idx != target.idx
                for other in eligible_lows
            )
            sweeps.append(
                LiquiditySweep(
                    idx=i,
                    timestamp=c.timestamp,
                    side="SSL",
                    swept_level=target.price,
                    extreme_price=c.low,
                    equal_pool=eq,
                )
            )
        else:
            # Mark lows broken with full body close as consumed
            for s in eligible_lows:
                if c.close < s.price:
                    consumed_lows.add(s.idx)

        # Buy-Side Liquidity sweep: pierces above an un-swept confirmed swing high, closes below
        eligible_highs = [
            s
            for s in highs
            if s.confirmed_idx < i and (i - s.idx) <= 60 and s.idx not in consumed_highs
        ]
        swept_highs = [s for s in eligible_highs if c.high > s.price and c.close < s.price]
        if swept_highs:
            target = max(swept_highs, key=lambda s: s.price)
            for s in swept_highs:
                consumed_highs.add(s.idx)
            eq = any(
                abs(other.price - target.price) <= eq_tol and other.idx != target.idx
                for other in eligible_highs
            )
            sweeps.append(
                LiquiditySweep(
                    idx=i,
                    timestamp=c.timestamp,
                    side="BSL",
                    swept_level=target.price,
                    extreme_price=c.high,
                    equal_pool=eq,
                )
            )
        else:
            for s in eligible_highs:
                if c.close > s.price:
                    consumed_highs.add(s.idx)
    return sweeps


def detect_fvgs(candles: list[Candle], min_gap_atr_ratio: float = 0.08) -> list[FairValueGap]:
    """Detect 3-candle Fair Value Gaps (imbalances) and track taps/mitigation."""
    fvgs: list[FairValueGap] = []
    if len(candles) < 3:
        return fvgs
    atr = compute_atr(candles, 14)
    min_gap = atr * min_gap_atr_ratio

    for i in range(2, len(candles)):
        c0, c1, c2 = candles[i - 2], candles[i - 1], candles[i]
        # Bullish FVG: c2.low > c0.high with bullish displacement middle candle
        if c2.low > c0.high and c1.close > c1.open and (c2.low - c0.high) >= min_gap:
            fvgs.append(
                FairValueGap(
                    created_idx=i,
                    timestamp=c2.timestamp,
                    direction="BULLISH",
                    bottom=c0.high,
                    top=c2.low,
                    midpoint=(c0.high + c2.low) / 2.0,
                )
            )
        # Bearish FVG: c2.high < c0.low with bearish displacement middle candle
        elif c2.high < c0.low and c1.close < c1.open and (c0.low - c2.high) >= min_gap:
            fvgs.append(
                FairValueGap(
                    created_idx=i,
                    timestamp=c2.timestamp,
                    direction="BEARISH",
                    bottom=c2.high,
                    top=c0.low,
                    midpoint=(c2.high + c0.low) / 2.0,
                )
            )

    # Update tap/mitigation strictly on subsequent candles
    for fvg in fvgs:
        for j in range(fvg.created_idx + 1, len(candles)):
            bar = candles[j]
            if fvg.direction == "BULLISH":
                if bar.low <= fvg.top and bar.high >= fvg.bottom:
                    fvg.tapped = True
                if bar.close < fvg.bottom:
                    fvg.mitigated = True
                    break
            else:
                if bar.high >= fvg.bottom and bar.low <= fvg.top:
                    fvg.tapped = True
                if bar.close > fvg.top:
                    fvg.mitigated = True
                    break
    return fvgs


def detect_order_blocks(
    candles: list[Candle],
    breaks: list[StructureBreak],
) -> list[OrderBlock]:
    """Identify the origin institutional Order Block candle preceding each BOS/CHoCH."""
    obs: list[OrderBlock] = []
    for brk in breaks:
        origin_idx = None
        for idx in range(brk.idx - 1, max(-1, brk.idx - 9), -1):
            c = candles[idx]
            if brk.direction == "BULLISH" and c.close < c.open:
                origin_idx = idx
                break
            if brk.direction == "BEARISH" and c.close > c.open:
                origin_idx = idx
                break
        if origin_idx is None:
            continue
        ob_candle = candles[origin_idx]
        ob = OrderBlock(
            created_idx=origin_idx,
            timestamp=ob_candle.timestamp,
            direction=brk.direction,
            low=ob_candle.low,
            high=ob_candle.high,
        )
        for j in range(brk.idx + 1, len(candles)):
            bar = candles[j]
            if ob.direction == "BULLISH" and bar.close < ob.low:
                ob.mitigated = True
                break
            if ob.direction == "BEARISH" and bar.close > ob.high:
                ob.mitigated = True
                break
        obs.append(ob)
    return obs


def compute_premium_discount(
    swings: list[SwingPoint],
    current_price: float,
) -> DealingRange | None:
    """Compute Fibonacci 50% equilibrium dealing range from confirmed swings."""
    highs = [s for s in swings if s.kind == "HIGH"]
    lows = [s for s in swings if s.kind == "LOW"]
    if not highs or not lows:
        return None
    range_high = max(highs[-4:], key=lambda s: s.price).price
    range_low = min(lows[-4:], key=lambda s: s.price).price
    if range_high <= range_low:
        return None
    eq = (range_high + range_low) / 2.0
    pos_pct = ((current_price - range_low) / (range_high - range_low)) * 100.0
    zone: Literal["PREMIUM", "DISCOUNT"] = (
        "DISCOUNT" if current_price <= eq else "PREMIUM"
    )
    return DealingRange(
        high=range_high,
        low=range_low,
        equilibrium=eq,
        zone=zone,
        position_pct=round(pos_pct, 2),
    )
