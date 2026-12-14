from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from pydantic import BaseModel, Field

from packages.contracts.models import Candle, SignalProposal
from services.strategy_engine.features import compute_atr, compute_ema


class FeatureContribution(BaseModel):
    feature: str
    value: float
    impact_pct: float
    direction: str  # POSITIVE | NEGATIVE | NEUTRAL
    explanation: str


class XAIExplanation(BaseModel):
    regime: str
    regime_confidence: float
    win_probability_pct: float
    meta_verdict: str  # HIGH_EDGE | MODERATE_EDGE | LOW_EDGE
    top_drivers: list[FeatureContribution] = Field(default_factory=list)
    summary_en: str
    summary_am: str


def classify_market_regime(candles: list[Candle]) -> tuple[str, float]:
    """
    Classify current market structure into:
      TRENDING_EXPANSION | CLEAN_RANGE | CHOPPY_LOW_EDGE | HIGH_VOL_NEWS_SHOCK
    using Efficiency Ratio (Kaufman ER), EMA slope, and ATR expansion ratio.
    """
    if len(candles) < 30:
        return "CLEAN_RANGE", 0.55

    closes = np.array([c.close for c in candles[-30:]], dtype=float)
    net_move = abs(closes[-1] - closes[0])
    path_len = float(np.sum(np.abs(np.diff(closes))))
    efficiency_ratio = (net_move / path_len) if path_len > 1e-9 else 0.0

    atr_short = compute_atr(candles[-15:], period=7)
    atr_long = compute_atr(candles[-40:], period=21) if len(candles) >= 40 else atr_short
    vol_ratio = (atr_short / atr_long) if atr_long > 1e-9 else 1.0

    emas = compute_ema(candles[-35:], period=20)
    slope = abs(emas[-1] - emas[-5]) / max(atr_short, 1e-9) if len(emas) >= 5 else 0.0

    if vol_ratio >= 1.85:
        return "HIGH_VOL_NEWS_SHOCK", round(min(0.95, 0.65 + (vol_ratio - 1.8) * 0.25), 3)
    if efficiency_ratio >= 0.34 or slope >= 0.9:
        conf = min(0.95, 0.60 + efficiency_ratio * 0.65)
        return "TRENDING_EXPANSION", round(conf, 3)
    if efficiency_ratio <= 0.14 and vol_ratio < 0.85:
        return "CHOPPY_LOW_EDGE", round(0.68, 3)
    return "CLEAN_RANGE", 0.71


@dataclass
class _FeatureSpec:
    name: str
    weight: float
    baseline: float
    pos_text: str
    neg_text: str


class MetaLabelingXAIEngine:
    """
    Pure-NumPy Meta-Labeling & Explainable AI (XAI) Engine.
    Can train/calibrate weights from multi-year historical trade feature matrices
    and decomposes every prediction into additive log-odds -> percentage feature attributions.
    """

    FEATURE_SPECS: tuple[_FeatureSpec, ...] = (
        _FeatureSpec("htf_aligned", 0.72, 0.5, "HTF bias aligned with entry", "Counter-trend against HTF bias"),
        _FeatureSpec("liquidity_sweep", 0.68, 0.5, "Institutional liquidity sweep confirmed", "No stop-run sweep prior to break"),
        _FeatureSpec("fvg_ob_confluence", 0.54, 0.3, "FVG + Order Block overlap", "Single POI without OB/FVG confluence"),
        _FeatureSpec("killzone_quality", 0.48, 0.5, "Inside London/NY high-liquidity killzone", "Outside peak killzone hours"),
        _FeatureSpec("zone_discount_premium", 0.42, 0.5, "Entry inside favorable Premium/Discount zone", "Suboptimal dealing range location"),
        _FeatureSpec("rr_quality", 0.35, 0.5, "Strong asymmetric Risk:Reward (>= 2.5R)", "Lower Risk:Reward buffer"),
        _FeatureSpec("spread_penalty", -0.60, 0.2, "Tight institutional spread", "Elevated spread reducing edge"),
        _FeatureSpec("news_proximity_penalty", -0.75, 0.0, "Clean macro calendar window", "Upcoming high-impact news volatility risk"),
        _FeatureSpec("regime_fit", 0.58, 0.5, "Strategy matches current market regime", "Strategy fighting choppy/shock regime"),
    )

    def __init__(self) -> None:
        self.bias: float = 0.08
        self.weights: np.ndarray = np.array([f.weight for f in self.FEATURE_SPECS], dtype=float)

    def fit_from_backtest_samples(
        self,
        feature_rows: list[list[float]],
        labels: list[int],
        epochs: int = 120,
        lr: float = 0.08,
        l2_reg: float = 0.05,
    ) -> dict[str, float]:
        """Calibrate meta-labeling logistic weights on historical backtest trade outcomes (1=win, 0=loss)."""
        if len(feature_rows) < 6 or len(set(labels)) < 2:
            return {"samples": float(len(feature_rows)), "calibrated": 0.0}

        x = np.array(feature_rows, dtype=float)
        y = np.array(labels, dtype=float)
        w = self.weights.copy()
        b = self.bias

        for _ in range(epochs):
            logits = x @ w + b
            preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))
            err = preds - y
            grad_w = (x.T @ err) / len(y) + l2_reg * (w - self.weights)
            grad_b = float(np.mean(err))
            w -= lr * grad_w
            b -= lr * grad_b

        self.weights = w
        self.bias = b
        acc = float(np.mean((1.0 / (1.0 + np.exp(-(x @ w + b))) >= 0.5) == (y == 1.0)))
        return {"samples": float(len(feature_rows)), "calibrated": 1.0, "train_accuracy": round(acc, 3)}

    def extract_features(
        self,
        signal: SignalProposal,
        regime: str,
        spread_pips: float = 1.6,
        minutes_to_high_news: float | None = None,
    ) -> dict[str, float]:
        tags = set(signal.reason_tags)
        meta = signal.metadata
        rr = float(meta.get("rr_tp2", 2.0))
        kz = str(meta.get("killzone", ""))

        return {
            "htf_aligned": 1.0 if any("HTF_ALIGNED" in t for t in tags) else 0.0,
            "liquidity_sweep": 1.0 if any("SWEEP_" in t for t in tags) else 0.0,
            "fvg_ob_confluence": 1.0 if "FVG_OB_CONFLUENCE" in tags else 0.35,
            "killzone_quality": 1.0 if kz in ("LONDON_OPEN", "NY_OPEN") else 0.25,
            "zone_discount_premium": 1.0 if any("ZONE_" in t for t in tags) else 0.4,
            "rr_quality": min(1.0, max(0.0, (rr - 1.2) / 2.3)),
            "spread_penalty": min(1.0, max(0.0, (spread_pips - 1.5) / 3.5)),
            "news_proximity_penalty": (
                1.0
                if (minutes_to_high_news is not None and abs(minutes_to_high_news) <= 30.0)
                else 0.0
            ),
            "regime_fit": (
                1.0
                if regime == "TRENDING_EXPANSION"
                else (0.65 if regime == "CLEAN_RANGE" else 0.15)
            ),
        }

    def explain_signal(
        self,
        signal: SignalProposal,
        candles: list[Candle],
        spread_pips: float = 1.6,
        minutes_to_high_news: float | None = None,
    ) -> XAIExplanation:
        regime, regime_conf = classify_market_regime(candles)
        feat_map = self.extract_features(signal, regime, spread_pips, minutes_to_high_news)
        x = np.array([feat_map[f.name] for f in self.FEATURE_SPECS], dtype=float)
        baselines = np.array([f.baseline for f in self.FEATURE_SPECS], dtype=float)

        logit = float(np.dot(self.weights, x) + self.bias)
        prob = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, logit))))
        prob_pct = round(prob * 100.0, 1)

        # Additive SHAP-style marginal probability attribution around baseline
        raw_contribs = self.weights * (x - baselines)
        total_abs = float(np.sum(np.abs(raw_contribs))) or 1.0
        scale = 38.0 / total_abs if total_abs > 0 else 1.0

        drivers: list[FeatureContribution] = []
        for spec, val, delta in zip(self.FEATURE_SPECS, x, raw_contribs):
            impact = round(float(delta) * scale, 1)
            direction = (
                "POSITIVE" if impact > 0.5 else ("NEGATIVE" if impact < -0.5 else "NEUTRAL")
            )
            text = spec.pos_text if delta >= 0 else spec.neg_text
            drivers.append(
                FeatureContribution(
                    feature=spec.name,
                    value=round(float(val), 2),
                    impact_pct=impact,
                    direction=direction,
                    explanation=text,
                )
            )

        drivers.sort(key=lambda d: abs(d.impact_pct), reverse=True)
        top = drivers[:5]
        verdict = (
            "HIGH_EDGE" if prob_pct >= 65.0 else ("MODERATE_EDGE" if prob_pct >= 50.0 else "LOW_EDGE")
        )

        pos_txt = ", ".join(f"+{d.impact_pct}% {d.feature}" for d in top if d.impact_pct > 0)[:140]
        neg_txt = ", ".join(f"{d.impact_pct}% {d.feature}" for d in top if d.impact_pct < 0)[:140]
        summary_en = (
            f"XAI Meta-Score {prob_pct}% ({verdict}) in {regime}. "
            f"Drivers: {pos_txt or 'Baseline'}" + (f" | Drag: {neg_txt}" if neg_txt else "")
        )
        summary_am = (
            f"የXAI የማሸነፍ ግምት {prob_pct}% ({verdict}) — የገበያ ሁኔታ {regime}። "
            f"ዋና ደጋፊዎች: {pos_txt or 'መደበኛ'}" + (f" | ቀናሽ: {neg_txt}" if neg_txt else "")
        )

        return XAIExplanation(
            regime=regime,
            regime_confidence=regime_conf,
            win_probability_pct=prob_pct,
            meta_verdict=verdict,
            top_drivers=top,
            summary_en=summary_en,
            summary_am=summary_am,
        )
