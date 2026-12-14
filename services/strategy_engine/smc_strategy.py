from __future__ import annotations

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
    compute_premium_discount,
    detect_fvgs,
    detect_killzone,
    detect_liquidity_sweeps,
    detect_market_structure,
    detect_order_blocks,
    detect_swings,
)


class SMCConfig(BaseModel):
    """Customizable SMC parameters (also enables per-user anti-footprint variation)."""

    require_killzone: bool = True
    require_htf_alignment: bool = True
    require_premium_discount: bool = True
    require_liquidity_sweep: bool = True
    min_rr: float = 2.0
    tp1_rr: float = 1.5
    tp2_rr: float = 3.0
    atr_sl_buffer: float = 0.25
    sweep_lookback_bars: int = 20
    break_lookback_bars: int = 15
    fvg_lookback_bars: int = 18


class InstitutionalSMCStrategy(BaseStrategy):
    """
    Multi-Timeframe Smart Money Concepts (SMC) Engine:
      1. H4/H1 Bias + Dealing Range (Premium vs Discount)
      2. Session Killzone Filter (London / NY Open)
      3. M15 Liquidity Sweep (SSL/BSL) + Structural Shift (CHoCH/BOS)
      4. Unmitigated Fair Value Gap (FVG) or Order Block Entry Retest
      5. Structural Stop Loss beyond Liquidity Sweep + Multi-Target TP (1.5R & 3.0R)
    """

    strategy_id = "smc_institutional_v1"
    version = "1.0.0"
    name = "Institutional SMC (Liquidity + BOS + FVG/OB)"
    description = (
        "Multi-timeframe Smart Money Concepts engine combining HTF Premium/Discount bias, "
        "Killzone timing, M15 Liquidity Sweeps, BOS/CHoCH displacement, and FVG/OB retest."
    )
    supported_symbols = ("XAUUSD", "EURUSD", "GBPUSD", "US30", "NAS100")

    def __init__(self, config: SMCConfig | None = None) -> None:
        self.config = config or SMCConfig()

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        m15 = mtf_candles.get(Timeframe.M15, [])
        if len(m15) < 40:
            return None

        h4 = mtf_candles.get(Timeframe.H4) or mtf_candles.get(Timeframe.H1) or m15
        last_bar = m15[-1]
        killzone = detect_killzone(last_bar.timestamp)
        if self.config.require_killzone and killzone in ("ASIA", "OFF_SESSION"):
            return None

        atr_m15 = compute_atr(m15, 14)
        if atr_m15 <= 0:
            return None

        # 1. HTF Market Structure & Dealing Range
        htf_swings = detect_swings(h4, left=2, right=2)
        htf_trend, _ = detect_market_structure(h4, htf_swings)
        dealing_range = compute_premium_discount(htf_swings, last_bar.close)

        # 2. LTF (M15) Structure, Sweeps, FVGs & Order Blocks
        ltf_swings = detect_swings(m15, left=3, right=2)
        ltf_trend, ltf_breaks = detect_market_structure(m15, ltf_swings)
        sweeps = detect_liquidity_sweeps(
            m15, ltf_swings, atr_m15, lookback_bars=self.config.sweep_lookback_bars
        )
        fvgs = detect_fvgs(m15)
        obs = detect_order_blocks(m15, ltf_breaks)

        n = len(m15)
        recent_breaks = [
            b for b in ltf_breaks if (n - 1 - b.idx) <= self.config.break_lookback_bars
        ]
        if not recent_breaks:
            return None
        latest_break = recent_breaks[-1]

        # Try bullish or bearish institutional alignment matching the latest M15 shift
        target_dir = latest_break.direction  # BULLISH | BEARISH

        # HTF Bias Alignment check (unless explicit CHoCH reversal is strong)
        if self.config.require_htf_alignment and htf_trend != "NEUTRAL":
            if htf_trend != target_dir and latest_break.break_type != "CHoCH":
                return None

        # Premium / Discount check
        if self.config.require_premium_discount and dealing_range is not None:
            if target_dir == "BULLISH" and dealing_range.zone != "DISCOUNT":
                return None
            if target_dir == "BEARISH" and dealing_range.zone != "PREMIUM":
                return None

        # Liquidity Sweep check before or around the displacement break
        expected_sweep = "SSL" if target_dir == "BULLISH" else "BSL"
        matching_sweeps = [
            s
            for s in sweeps
            if s.side == expected_sweep and s.idx <= latest_break.idx
        ]
        if self.config.require_liquidity_sweep and not matching_sweeps:
            return None
        sweep = matching_sweeps[-1] if matching_sweeps else None

        # Entry POI: Active unmitigated FVG or Order Block in price proximity
        active_fvgs = [
            f
            for f in fvgs
            if f.direction == target_dir
            and not f.mitigated
            and (n - 1 - f.created_idx) <= self.config.fvg_lookback_bars
        ]
        active_obs = [
            o
            for o in obs
            if o.direction == target_dir
            and not o.mitigated
            and (n - 1 - o.created_idx) <= self.config.fvg_lookback_bars + 6
        ]

        poi_type = ""
        poi_low = 0.0
        poi_high = 0.0
        tolerance = atr_m15 * 0.45

        if active_fvgs:
            fvg = active_fvgs[-1]
            # Confirm price pulled back into or near the FVG & shows reaction
            in_or_near = (
                last_bar.low <= fvg.top + tolerance
                and last_bar.high >= fvg.bottom - tolerance
            )
            if in_or_near:
                poi_type = "FVG"
                poi_low, poi_high = fvg.bottom, fvg.top

        if not poi_type and active_obs:
            ob = active_obs[-1]
            in_or_near = (
                last_bar.low <= ob.high + tolerance
                and last_bar.high >= ob.low - tolerance
            )
            if in_or_near:
                poi_type = "ORDER_BLOCK"
                poi_low, poi_high = ob.low, ob.high

        if not poi_type:
            return None

        # Directional candle confirmation (displacement / rejection off POI)
        if target_dir == "BULLISH" and last_bar.close <= last_bar.open:
            return None
        if target_dir == "BEARISH" and last_bar.close >= last_bar.open:
            return None

        entry = last_bar.close
        sl_buffer = atr_m15 * self.config.atr_sl_buffer
        if target_dir == "BULLISH":
            structural_low = (
                min(sweep.extreme_price, poi_low) if sweep else poi_low
            )
            stop_loss = round(structural_low - sl_buffer, 5)
            risk_dist = entry - stop_loss
            if risk_dist <= atr_m15 * 0.15:
                return None
            tp1 = round(entry + risk_dist * self.config.tp1_rr, 5)
            tp2 = round(entry + risk_dist * self.config.tp2_rr, 5)
            direction = Direction.BUY
            invalidation = f"M15 close below {stop_loss:.2f} invalidates bullish OB/FVG"
        else:
            structural_high = (
                max(sweep.extreme_price, poi_high) if sweep else poi_high
            )
            stop_loss = round(structural_high + sl_buffer, 5)
            risk_dist = stop_loss - entry
            if risk_dist <= atr_m15 * 0.15:
                return None
            tp1 = round(entry - risk_dist * self.config.tp1_rr, 5)
            tp2 = round(entry - risk_dist * self.config.tp2_rr, 5)
            direction = Direction.SELL
            invalidation = f"M15 close above {stop_loss:.2f} invalidates bearish OB/FVG"

        rr = abs(tp2 - entry) / risk_dist
        if rr < self.config.min_rr:
            return None

        # Deterministic Confluence Scoring (0.55..0.95)
        score = 0.62
        tags = [
            f"KILLZONE_{killzone}",
            f"M15_{latest_break.break_type}_{target_dir}",
            f"POI_{poi_type}",
        ]
        if sweep:
            score += 0.12
            tags.append(f"SWEEP_{sweep.side}" + ("_EQ" if sweep.equal_pool else ""))
        if htf_trend == target_dir:
            score += 0.10
            tags.append(f"HTF_ALIGNED_{htf_trend}")
        if dealing_range is not None:
            score += 0.06
            tags.append(f"ZONE_{dealing_range.zone}")
        if poi_type == "FVG" and active_obs:
            score += 0.05
            tags.append("FVG_OB_CONFLUENCE")

        return SignalProposal(
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            symbol=symbol,
            direction=direction,
            entry_type="MARKET",
            entry_price=round(entry, 5),
            stop_loss=stop_loss,
            take_profits=[tp1, tp2],
            invalidation_rule=invalidation,
            confidence_score=round(min(score, 0.96), 3),
            regime_tag=f"{killzone}_{htf_trend}",
            reason_tags=tags,
            metadata={
                "killzone": killzone,
                "htf_trend": htf_trend,
                "ltf_trend": ltf_trend,
                "break_type": latest_break.break_type,
                "broken_level": latest_break.broken_level,
                "sweep_level": sweep.swept_level if sweep else None,
                "sweep_extreme": sweep.extreme_price if sweep else None,
                "poi_type": poi_type,
                "poi_low": poi_low,
                "poi_high": poi_high,
                "dealing_zone": dealing_range.zone if dealing_range else None,
                "atr_m15": round(atr_m15, 5),
                "rr_tp2": round(rr, 2),
            },
        )
