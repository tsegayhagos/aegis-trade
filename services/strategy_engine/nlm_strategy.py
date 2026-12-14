from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel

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
    compute_premium_discount,
    detect_fvgs,
    detect_killzone,
    detect_liquidity_sweeps,
    detect_market_structure,
    detect_swings,
)


class NLMConfig(BaseModel):
    """Nexus Liquidity Matrix (NLM) configuration aligned with Trade Insight Module 13."""

    require_active_session: bool = True
    require_momentum_alignment: bool = True
    tp1_rr: float = 2.0
    tp2_rr: float = 5.0  # Trade Insight Module 13 minimum 1:5 R:R target
    min_rr: float = 3.0
    atr_sl_buffer: float = 0.25
    h4_zone_lookback: int = 80
    zone_tolerance_atr: float = 0.5


@dataclass
class H4KeyZone:
    """Supply / Demand key area derived from H4 structure with touch & flip tracking."""

    zone_type: Literal["SUPPLY", "DEMAND"]
    original_type: Literal["SUPPLY", "DEMAND"]
    bottom: float
    top: float
    midpoint: float
    created_idx: int
    timestamp: datetime
    touches: int = 1
    flipped: bool = False


def detect_nlm_session(ts: datetime) -> str:
    """Map UTC timestamp to Trade Insight Morning (Asia/London) vs Afternoon (Overlap/NY) windows."""
    utc_ts = ts.astimezone(timezone.utc)
    hour = utc_ts.hour + utc_ts.minute / 60.0
    if 12.0 <= hour < 16.5:
        return "AFTERNOON_LONDON_NY_OVERLAP"
    if 7.0 <= hour < 12.0:
        return "MORNING_LONDON"
    if 16.5 <= hour < 20.0:
        return "AFTERNOON_NY"
    if 0.0 <= hour < 7.0:
        return "MORNING_ASIA"
    return "OFF_SESSION"


def detect_h4_key_zones(h4_candles: list[Candle], atr_h4: float) -> list[H4KeyZone]:
    """
    Identify H4 Supply & Demand Key Levels, track zone touch counts (1 / 2 / 3+),
    and mark SnD / DnS flips when price decisively closes through a zone.
    """
    if len(h4_candles) < 12 or atr_h4 <= 0:
        return []

    swings = detect_swings(h4_candles, left=2, right=2)
    zones: list[H4KeyZone] = []

    for sw in swings:
        origin = h4_candles[sw.idx]
        pad = max(abs(origin.high - origin.low) * 0.45, atr_h4 * 0.25)
        if sw.kind == "HIGH":
            top = sw.price
            bottom = max(origin.low, top - pad)
            zones.append(
                H4KeyZone(
                    zone_type="SUPPLY",
                    original_type="SUPPLY",
                    bottom=round(bottom, 5),
                    top=round(top, 5),
                    midpoint=round((bottom + top) / 2.0, 5),
                    created_idx=sw.idx,
                    timestamp=sw.timestamp,
                )
            )
        else:
            bottom = sw.price
            top = min(origin.high, bottom + pad)
            zones.append(
                H4KeyZone(
                    zone_type="DEMAND",
                    original_type="DEMAND",
                    bottom=round(bottom, 5),
                    top=round(top, 5),
                    midpoint=round((bottom + top) / 2.0, 5),
                    created_idx=sw.idx,
                    timestamp=sw.timestamp,
                )
            )

    # Walk forward from creation to count touches and role reversals (SnD / DnS Flip)
    for z in zones:
        for bar in h4_candles[z.created_idx + 3 :]:
            tapped = bar.low <= z.top and bar.high >= z.bottom
            if tapped:
                z.touches += 1
            if not z.flipped:
                if z.zone_type == "SUPPLY" and bar.close > z.top:
                    z.zone_type = "DEMAND"
                    z.flipped = True
                elif z.zone_type == "DEMAND" and bar.close < z.bottom:
                    z.zone_type = "SUPPLY"
                    z.flipped = True

    return zones[-8:]


def get_nlm_daily_plan_context(symbol: str, mtf_candles: dict[Timeframe, list[Candle]]) -> dict:
    """Summarize live H4 Key Zones, 50% equilibrium, and Trade Insight session context."""
    h4 = mtf_candles.get(Timeframe.H4) or mtf_candles.get(Timeframe.H1) or []
    m15 = mtf_candles.get(Timeframe.M15, [])
    atr_h4 = compute_atr(h4, 14) if h4 else 0.0
    zones = detect_h4_key_zones(h4, atr_h4)
    last_bar = m15[-1] if m15 else (h4[-1] if h4 else None)
    price = last_bar.close if last_bar else 0.0
    session = detect_nlm_session(last_bar.timestamp) if last_bar else "UNKNOWN"
    kz = detect_killzone(last_bar.timestamp) if last_bar else "UNKNOWN"

    h4_swings = detect_swings(h4, left=2, right=2)
    h4_trend, _ = detect_market_structure(h4, h4_swings)
    dealing = compute_premium_discount(h4_swings, price) if price else None

    return {
        "symbol": symbol,
        "current_price": price,
        "nlm_session": session,
        "killzone": kz,
        "h4_trend": h4_trend,
        "dealing_zone": dealing.zone if dealing else "NEUTRAL",
        "equilibrium_50pct": round(dealing.equilibrium, 5) if dealing else None,
        "h4_key_zones": [
            {
                "zone_type": z.zone_type,
                "flipped": z.flipped,
                "bottom": z.bottom,
                "top": z.top,
                "midpoint": z.midpoint,
                "touches": z.touches,
            }
            for z in zones[-5:]
        ],
        "module13_rules": {
            "target_min_rr": "1:5",
            "max_trades_per_day": 3,
            "daily_stop_consecutive_losses": 3,
            "win_streak_step_away": 3,
            "review_cycle_trades": 20,
        },
    }


def _nearest_active_zone(
    zones: list[H4KeyZone],
    bar: Candle,
    tolerance: float,
    require_flipped: bool | None = None,
) -> H4KeyZone | None:
    candidates = [
        z
        for z in zones
        if bar.low <= z.top + tolerance
        and bar.high >= z.bottom - tolerance
        and (require_flipped is None or z.flipped is require_flipped)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda z: abs(bar.close - z.midpoint))


class _BaseNLMStrategy(BaseStrategy):
    """Shared foundation for Trade Insight Nexus Liquidity Matrix (NLM) entry models."""

    supported_symbols = ("XAUUSD", "XAGUSD", "EURUSD", "GBPUSD")

    def __init__(self, config: NLMConfig | None = None) -> None:
        self.config = config or NLMConfig()

    def _prepare_context(
        self, mtf_candles: dict[Timeframe, list[Candle]]
    ) -> tuple[list[Candle], list[Candle], float, float, list[H4KeyZone], str] | None:
        m15 = mtf_candles.get(Timeframe.M15, [])
        if len(m15) < 55:
            return None
        h4 = mtf_candles.get(Timeframe.H4) or []
        if len(h4) < 12:
            h4 = mtf_candles.get(Timeframe.H1) or m15
        last_bar = m15[-1]
        session = detect_nlm_session(last_bar.timestamp)
        if self.config.require_active_session and session in ("OFF_SESSION", "MORNING_ASIA"):
            return None

        atr_m15 = compute_atr(m15, 14)
        atr_h4 = compute_atr(h4, 14)
        if atr_m15 <= 0 or atr_h4 <= 0:
            return None

        zones = detect_h4_key_zones(h4, atr_h4)
        if not zones:
            return None
        return m15, h4, atr_m15, atr_h4, zones, session

    def _momentum_ok(self, m15: list[Candle], direction: Direction) -> bool:
        if not self.config.require_momentum_alignment:
            return True
        ema20 = compute_ema(m15, 20)[-1]
        last = m15[-1]
        if direction == Direction.BUY:
            return last.close > last.open and last.close >= ema20
        return last.close < last.open and last.close <= ema20

    def _build_proposal(
        self,
        symbol: str,
        direction: Direction,
        entry: float,
        stop_loss: float,
        confidence: float,
        session: str,
        model_tag: str,
        invalidation_rule: str,
        extra_tags: list[str],
    ) -> SignalProposal | None:
        risk = abs(entry - stop_loss)
        if risk <= 0:
            return None
        sign = 1.0 if direction == Direction.BUY else -1.0
        tp1 = round(entry + sign * risk * self.config.tp1_rr, 5)
        tp2 = round(entry + sign * risk * self.config.tp2_rr, 5)
        return SignalProposal(
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            symbol=symbol,
            direction=direction,
            entry_price=round(entry, 5),
            stop_loss=round(stop_loss, 5),
            take_profits=[tp1, tp2],
            invalidation_rule=invalidation_rule,
            confidence_score=round(min(max(confidence, 0.5), 0.96), 3),
            regime_tag=f"{session}_{model_tag}",
            reason_tags=[
                "TRADE_INSIGHT_NLM",
                model_tag,
                session,
                f"NLM_TARGET_{int(self.config.tp2_rr)}R",
                *extra_tags,
            ],
        )


class NLMSnDFlipStrategy(_BaseNLMStrategy):
    """
    NLM Model 1 — SnD / DnS Flip (Zone Role Reversal):
    Detects flipped H4 Supply <-> Demand key levels and enters on M15 retest + momentum.
    """

    strategy_id = "nlm_snd_flip_v1"
    version = "1.0.0"
    name = "NLM Model 1: SnD / DnS Flip (1:5 R:R)"
    description = (
        "Trade Insight NLM Model 1: H4 Supply/Demand break & role reversal retest on M15 with 1:5 R:R target."
    )

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        ctx = self._prepare_context(mtf_candles)
        if ctx is None:
            return None
        m15, _, atr_m15, _, zones, session = ctx
        last = m15[-1]

        flipped = _nearest_active_zone(
            zones, last, tolerance=atr_m15 * 0.9, require_flipped=True
        )
        if flipped is None:
            return None

        direction = Direction.BUY if flipped.zone_type == "DEMAND" else Direction.SELL
        if not self._momentum_ok(m15, direction):
            return None

        buf = atr_m15 * self.config.atr_sl_buffer
        if direction == Direction.BUY:
            sl = min(flipped.bottom, min(c.low for c in m15[-4:])) - buf
        else:
            sl = max(flipped.top, max(c.high for c in m15[-4:])) + buf

        return self._build_proposal(
            symbol=symbol,
            direction=direction,
            entry=last.close,
            stop_loss=sl,
            confidence=0.80,
            session=session,
            model_tag="NLM_SND_FLIP",
            invalidation_rule=f"H4 flipped {flipped.zone_type} {flipped.bottom:.2f}-{flipped.top:.2f} invalidated",
            extra_tags=[f"H4_{flipped.zone_type}_FLIPPED", f"TOUCH_{min(flipped.touches, 3)}"],
        )


class NLMFakeoutStrategy(_BaseNLMStrategy):
    """
    NLM Model 2 — Fakeout (The Liquidity Hunt / Sweep Trap):
    Detects false breakout / liquidity sweep beyond an H4 key level followed by M15 reclaim inside.
    """

    strategy_id = "nlm_fakeout_v1"
    version = "1.0.0"
    name = "NLM Model 2: Fakeout Liquidity Trap (1:5 R:R)"
    description = (
        "Trade Insight NLM Model 2: Sweeps stops past H4 Key Level or Equal High/Low and reclaims with body closure."
    )

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        ctx = self._prepare_context(mtf_candles)
        if ctx is None:
            return None
        m15, _, atr_m15, _, zones, session = ctx
        last = m15[-1]
        prev = m15[-2]

        zone = _nearest_active_zone(zones, last, tolerance=atr_m15 * 1.4, require_flipped=None)
        if zone is None:
            return None

        # Check fakeout over recent 2 bars against the H4 key zone
        buf = atr_m15 * self.config.atr_sl_buffer
        if zone.zone_type == "DEMAND":
            swept_low = min(prev.low, last.low)
            fakeout_ok = swept_low < zone.bottom and last.close > zone.bottom
            if not fakeout_ok or not self._momentum_ok(m15, Direction.BUY):
                return None
            return self._build_proposal(
                symbol=symbol,
                direction=Direction.BUY,
                entry=last.close,
                stop_loss=swept_low - buf,
                confidence=0.82,
                session=session,
                model_tag="NLM_FAKEOUT",
                invalidation_rule=f"Close below fakeout sweep low {swept_low:.2f}",
                extra_tags=["H4_DEMAND_FAKEOUT", f"TOUCH_{min(zone.touches, 3)}"],
            )
        else:
            swept_high = max(prev.high, last.high)
            fakeout_ok = swept_high > zone.top and last.close < zone.top
            if not fakeout_ok or not self._momentum_ok(m15, Direction.SELL):
                return None
            return self._build_proposal(
                symbol=symbol,
                direction=Direction.SELL,
                entry=last.close,
                stop_loss=swept_high + buf,
                confidence=0.82,
                session=session,
                model_tag="NLM_FAKEOUT",
                invalidation_rule=f"Close above fakeout sweep high {swept_high:.2f}",
                extra_tags=["H4_SUPPLY_FAKEOUT", f"TOUCH_{min(zone.touches, 3)}"],
            )


class NLMOrderflowShiftStrategy(_BaseNLMStrategy):
    """
    NLM Model 3 — Orderflow Shift + 50% Midrange Equilibrium:
    Detects M15 structural Orderflow Shift aligned with an H4 key area and pullback into 50% equilibrium/FVG.
    """

    strategy_id = "nlm_orderflow_shift_v1"
    version = "1.0.0"
    name = "NLM Model 3: Orderflow Shift + 50% Midrange (1:5 R:R)"
    description = (
        "Trade Insight NLM Model 3: M15 Orderflow Shift with Liquidity Clearance & 50% Midrange equilibrium entry."
    )

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        ctx = self._prepare_context(mtf_candles)
        if ctx is None:
            return None
        m15, h4, atr_m15, _, zones, session = ctx
        last = m15[-1]

        ltf_swings = detect_swings(m15, left=3, right=2)
        _, breaks = detect_market_structure(m15, ltf_swings)
        n = len(m15)
        recent_breaks = [b for b in breaks if (n - 1 - b.idx) <= 12]
        if not recent_breaks:
            return None
        latest_break = recent_breaks[-1]
        direction = Direction.BUY if latest_break.direction == "BULLISH" else Direction.SELL
        if not self._momentum_ok(m15, direction):
            return None

        # Confirm 50% equilibrium alignment or active FVG mitigation
        h4_swings = detect_swings(h4, left=2, right=2)
        dealing = compute_premium_discount(h4_swings, last.close)
        if dealing is not None:
            if direction == Direction.BUY and dealing.zone != "DISCOUNT":
                return None
            if direction == Direction.SELL and dealing.zone != "PREMIUM":
                return None

        sweeps = detect_liquidity_sweeps(m15, ltf_swings, atr_m15, lookback_bars=24)
        fvgs = [f for f in detect_fvgs(m15) if not f.mitigated and f.direction == latest_break.direction]
        has_fvg_pullback = any(
            last.low <= f.top + atr_m15 * 0.4 and last.high >= f.bottom - atr_m15 * 0.4
            for f in fvgs[-3:]
        )
        zone = _nearest_active_zone(zones, last, tolerance=atr_m15 * 2.0)
        if not has_fvg_pullback and zone is None:
            return None

        buf = atr_m15 * self.config.atr_sl_buffer
        if direction == Direction.BUY:
            sl_base = min([s.extreme_price for s in sweeps[-2:]] + [c.low for c in m15[-6:]])
            sl = sl_base - buf
        else:
            sl_base = max([s.extreme_price for s in sweeps[-2:]] + [c.high for c in m15[-6:]])
            sl = sl_base + buf

        return self._build_proposal(
            symbol=symbol,
            direction=direction,
            entry=last.close,
            stop_loss=sl,
            confidence=0.81 if sweeps else 0.75,
            session=session,
            model_tag="NLM_ORDERFLOW_SHIFT",
            invalidation_rule=f"Orderflow Shift invalidated past {sl:.2f}",
            extra_tags=[latest_break.break_type, "50PCT_EQUILIBRIUM", "LIQUIDITY_CLEARED" if sweeps else "IMBALANCE"],
        )


class NLMInsideBarFailureStrategy(_BaseNLMStrategy):
    """
    NLM Model 4 — Inside Bar Failure (Inside Bar Science / Spring Loading):
    Identifies Volatility Contraction (Mother Bar -> Inside Bar) near an H4 level or swing,
    a failed inducement poke on one side, and strong opposite body closure failure.
    """

    strategy_id = "nlm_inside_bar_failure_v1"
    version = "1.0.0"
    name = "NLM Model 4: Inside Bar Failure (1:5 R:R)"
    description = (
        "Trade Insight NLM Model 4: Inside Bar Trap inducement followed by Momentum Exhaustion & Body Closure reversal."
    )

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        ctx = self._prepare_context(mtf_candles)
        if ctx is None:
            return None
        m15, _, atr_m15, _, zones, session = ctx

        mother = m15[-4]
        inside = m15[-3]
        trap = m15[-2]
        trigger = m15[-1]

        # Volatility contraction: bar [-3] contained inside mother bar [-4]
        is_inside = inside.high <= mother.high and inside.low >= mother.low
        if not is_inside:
            # Also support tighter 3-bar Inside Bar Failure: [-3] mother, [-2] inside, [-1] failure
            mother = m15[-3]
            inside = m15[-2]
            trap = inside
            trigger = m15[-1]
            if not (inside.high <= mother.high and inside.low >= mother.low):
                return None

        zone = _nearest_active_zone(zones, trigger, tolerance=atr_m15 * 2.2)
        buf = atr_m15 * self.config.atr_sl_buffer

        # Bullish Inside Bar Failure: trap/trigger swept below mother low, then trigger closes strongly above mother/inside mid
        swept_low = min(trap.low, trigger.low) < mother.low or trap.low <= inside.low
        bull_reversal = (
            swept_low
            and trigger.close > trigger.open
            and trigger.close > inside.high
            and (trigger.close - trigger.open) >= atr_m15 * 0.25
        )
        if bull_reversal and self._momentum_ok(m15, Direction.BUY):
            sl = min(mother.low, trap.low, trigger.low) - buf
            return self._build_proposal(
                symbol=symbol,
                direction=Direction.BUY,
                entry=trigger.close,
                stop_loss=sl,
                confidence=0.85 if zone is not None else 0.77,
                session=session,
                model_tag="NLM_INSIDE_BAR_FAILURE",
                invalidation_rule=f"Close below Inside Bar Failure low {sl:.2f}",
                extra_tags=["INSIDE_BAR_TRAP", "BODY_CLOSURE", "AT_H4_ZONE" if zone else "SWING_REVERSAL"],
            )

        # Bearish Inside Bar Failure: trap/trigger poked above mother high, then closes decisively below inside low
        swept_high = max(trap.high, trigger.high) > mother.high or trap.high >= inside.high
        bear_reversal = (
            swept_high
            and trigger.close < trigger.open
            and trigger.close < inside.low
            and (trigger.open - trigger.close) >= atr_m15 * 0.25
        )
        if bear_reversal and self._momentum_ok(m15, Direction.SELL):
            sl = max(mother.high, trap.high, trigger.high) + buf
            return self._build_proposal(
                symbol=symbol,
                direction=Direction.SELL,
                entry=trigger.close,
                stop_loss=sl,
                confidence=0.85 if zone is not None else 0.77,
                session=session,
                model_tag="NLM_INSIDE_BAR_FAILURE",
                invalidation_rule=f"Close above Inside Bar Failure high {sl:.2f}",
                extra_tags=["INSIDE_BAR_TRAP", "BODY_CLOSURE", "AT_H4_ZONE" if zone else "SWING_REVERSAL"],
            )

        return None
