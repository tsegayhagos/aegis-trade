from __future__ import annotations

from datetime import datetime, timedelta, timezone
import html
import re
from typing import Any

import httpx

from packages.contracts.models import (
    AccountState,
    AgentReport,
    Candle,
    Direction,
    EconomicEvent,
    JournalEntry,
    ProposalStatus,
    SignalProposal,
    TradeProposal,
)
from services.ai_copilot.rl_allocator import ContextualBanditAllocator
from services.ai_copilot.xai_engine import MetaLabelingXAIEngine
from services.risk_firewall.firewall import RiskFirewall, SYMBOL_SPECS
from services.strategy_engine.smc_strategy import SMCConfig


def render_trade_chart_svg(
    candles: list[Candle],
    signal: SignalProposal,
    width: int = 720,
    height: int = 320,
) -> str:
    """Render a clean annotated SVG candlestick chart with FVG/POI, Entry, SL, and TP lines."""
    window = candles[-45:] if len(candles) > 45 else candles
    if not window:
        return ""

    pad_l, pad_r, pad_t, pad_b = 14, 74, 24, 24
    prices = [c.high for c in window] + [c.low for c in window]
    prices.extend([signal.entry_price, signal.stop_loss, *signal.take_profits])
    p_min = min(prices)
    p_max = max(prices)
    span = max(p_max - p_min, 1e-5)
    p_min -= span * 0.06
    p_max += span * 0.06
    span = p_max - p_min

    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def y_of(px: float) -> float:
        return pad_t + (p_max - px) / span * plot_h

    step_x = plot_w / max(len(window), 1)
    candle_w = max(3.0, step_x * 0.62)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="background:#0b1020;border-radius:12px;font-family:Inter,system-ui,sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0b1020" rx="12"/>',
    ]

    # Optional FVG / OB POI box
    poi_low = signal.metadata.get("poi_low")
    poi_high = signal.metadata.get("poi_high")
    if isinstance(poi_low, (int, float)) and isinstance(poi_high, (int, float)):
        y1 = y_of(max(poi_low, poi_high))
        y2 = y_of(min(poi_low, poi_high))
        poi_h = max(3.0, y2 - y1)
        fill = "rgba(56,189,248,0.16)" if signal.direction == Direction.BUY else "rgba(251,146,60,0.16)"
        parts.append(
            f'<rect x="{pad_l}" y="{y1:.1f}" width="{plot_w}" height="{poi_h:.1f}" fill="{fill}" stroke="rgba(56,189,248,0.45)" stroke-dasharray="3,3"/>'
        )

    # Candlesticks
    for idx, c in enumerate(window):
        cx = pad_l + (idx + 0.5) * step_x
        bull = c.close >= c.open
        color = "#10b981" if bull else "#ef4444"
        y_hi, y_lo = y_of(c.high), y_of(c.low)
        y_op, y_cl = y_of(c.open), y_of(c.close)
        body_y = min(y_op, y_cl)
        body_h = max(1.8, abs(y_op - y_cl))
        parts.append(
            f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<rect x="{cx - candle_w/2:.1f}" y="{body_y:.1f}" width="{candle_w:.1f}" height="{body_h:.1f}" fill="{color}" rx="1"/>'
        )

    # Entry, SL, TP lines
    def hline(px: float, color: str, label: str, dash: str = "") -> None:
        y = y_of(px)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="{color}" stroke-width="1.4"{d_attr}/>'
        )
        parts.append(
            f'<rect x="{width - pad_r + 3}" y="{y - 9:.1f}" width="68" height="18" rx="4" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{width - pad_r + 7}" y="{y + 3:.1f}" fill="#090d16" font-size="9.5" font-weight="700">{html.escape(label)}</text>'
        )

    hline(signal.entry_price, "#38bdf8", f"EN {signal.entry_price:.2f}")
    hline(signal.stop_loss, "#f43f5e", f"SL {signal.stop_loss:.2f}", "4,3")
    for idx, tp in enumerate(signal.take_profits[:2], start=1):
        hline(tp, "#22c55e", f"TP{idx} {tp:.2f}", "4,2")

    title = f"{signal.symbol} {signal.direction.value} | SMC {signal.confidence_score:.0%} | {signal.regime_tag}"
    parts.append(
        f'<text x="{pad_l}" y="15" fill="#e2e8f0" font-size="11" font-weight="700">{html.escape(title)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def compile_nl_to_smc_config(prompt_text: str) -> dict[str, Any]:
    """
    Deterministic Natural-Language -> SMCConfig compiler (EN/Amharic keywords),
    with transparent rules preview before backtesting.
    """
    txt = prompt_text.lower()
    cfg = SMCConfig()
    if "any session" in txt or "24/7" in txt or "no killzone" in txt or "ሁሉም ሰዓት" in txt:
        cfg.require_killzone = False
    if "no sweep" in txt or "without sweep" in txt:
        cfg.require_liquidity_sweep = False
    if "no htf" in txt or "ltf only" in txt:
        cfg.require_htf_alignment = False
    if "any zone" in txt or "ignore discount" in txt:
        cfg.require_premium_discount = False

    rr_match = re.search(r"1\s*[:/]\s*(\d+(?:\.\d+)?)", txt)
    if rr_match:
        rr_val = float(rr_match.group(1))
        if 1.2 <= rr_val <= 10.0:
            cfg.tp2_rr = rr_val
            cfg.min_rr = min(cfg.min_rr, rr_val)

    return {
        "compiled_config": cfg.model_dump(),
        "parsed_summary": (
            f"Killzone={'Required' if cfg.require_killzone else 'Off'}, "
            f"LiquiditySweep={'Required' if cfg.require_liquidity_sweep else 'Off'}, "
            f"HTF_Bias={'Aligned' if cfg.require_htf_alignment else 'Optional'}, "
            f"TP2={cfg.tp2_rr}R"
        ),
    }


class AgenticCoPilot:
    """
    4-Agent Orchestrated Co-Pilot Pipeline:
      1. StructureAgent (SMC Setup & Confluence Quality)
      2. MacroNewsAgent (Economic Calendar & Liquidity Session)
      3. BehavioralCoachAgent (Drawdown, Tilt Streak & RAG Journal Memory)
      4. DecisionSynthesizer (Produces Approval Card + Optional Live LLM Reasoning)
    """

    def __init__(
        self,
        firewall: RiskFirewall | None = None,
        xai: MetaLabelingXAIEngine | None = None,
        rl_allocator: ContextualBanditAllocator | None = None,
    ) -> None:
        self.firewall = firewall or RiskFirewall()
        self.xai = xai or MetaLabelingXAIEngine()
        self.rl_allocator = rl_allocator or ContextualBanditAllocator()

    def build_proposal(
        self,
        account: AccountState,
        signal: SignalProposal,
        m15_candles: list[Candle],
        events: list[EconomicEvent] | None = None,
        journal_history: list[JournalEntry] | None = None,
        requested_risk_pct: float | None = None,
        current_spread_points: float = 16.0,
        now: datetime | None = None,
        llm_api_key: str | None = None,
        llm_provider: str = "gemini",
        lang: str = "en",
    ) -> TradeProposal:
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        events = events or []
        journal_history = journal_history or []

        spec = SYMBOL_SPECS.get(signal.symbol.upper(), SYMBOL_SPECS["EURUSD"])
        spread_pips = (current_spread_points * spec.point_size) / spec.pip_size
        nearest_news_min = _nearest_high_news_minutes(events, now)

        # 1. Explainable AI (XAI) Meta-Labeling & Regime Classification
        xai_exp = self.xai.explain_signal(
            signal=signal,
            candles=m15_candles,
            spread_pips=spread_pips,
            minutes_to_high_news=nearest_news_min,
        )

        # 2. Reinforcement Learning (Contextual Bandit) Dynamic Risk Allocation
        daily_dd, _ = RiskFirewall.compute_drawdowns(account)
        rl_dec = self.rl_allocator.recommend_risk(
            strategy_id=signal.strategy_id,
            regime=xai_exp.regime,
            max_allowed_risk_pct=account.prop_rules.max_risk_per_trade_pct,
            daily_drawdown_pct=daily_dd,
            soft_daily_lock_pct=account.prop_rules.soft_daily_lock_pct,
        )
        effective_risk = (
            requested_risk_pct if requested_risk_pct is not None else rl_dec.selected_risk_pct
        )

        # 3. 4-Analyst Agent Team (Structure + Vision + Macro + Behavioral)
        struct_report = self._run_structure_agent(signal)
        vision_report = self._run_vision_chart_agent(signal, m15_candles)
        macro_report = self._run_macro_agent(signal, events, account, now)
        behav_report = self._run_behavioral_agent(account, signal, journal_history)
        reports = [struct_report, vision_report, macro_report, behav_report]

        # 4. Deterministic Hard Risk Firewall check (non-bypassable)
        fw_decision = self.firewall.evaluate(
            account=account,
            signal=signal,
            requested_risk_pct=effective_risk,
            events=events,
            current_spread_points=current_spread_points,
            now=now,
        )

        combined_score = round(
            (
                struct_report.score * 0.30
                + vision_report.score * 0.15
                + (xai_exp.win_probability_pct / 100.0) * 0.25
                + macro_report.score * 0.15
                + behav_report.score * 0.15
            ),
            3,
        )

        any_veto = any(r.verdict == "VETO" for r in reports)
        status = ProposalStatus.PENDING
        block_reason: str | None = None

        if not fw_decision.allowed:
            status = ProposalStatus.BLOCKED
            block_reason = "; ".join(fw_decision.reasons)
        elif any_veto:
            status = ProposalStatus.BLOCKED
            vetoes = [f"{r.agent_name}: {r.summary}" for r in reports if r.verdict == "VETO"]
            block_reason = "; ".join(vetoes)

        decision_why = [
            f"1. Market Structure (SMC): {', '.join(signal.reason_tags)}",
            f"2. XAI Meta-Model: {xai_exp.summary_am if lang == 'am' else xai_exp.summary_en}",
            f"3. RL Bandit Allocator: {rl_dec.explanation_am if lang == 'am' else rl_dec.explanation_en}",
            f"4. Macro & News: {macro_report.summary}",
            f"5. Prop Risk Firewall: {'PASSED (' + str(fw_decision.calculated_lots) + ' lots)' if fw_decision.allowed else 'BLOCKED — ' + '; '.join(fw_decision.reasons)}",
        ]

        chart_svg = render_trade_chart_svg(m15_candles, signal)
        narrative = self._synthesize_narrative(
            signal=signal,
            reports=reports,
            fw_allowed=fw_decision.allowed,
            fw_reasons=fw_decision.reasons,
            risk_pct=fw_decision.adjusted_risk_pct,
            lots=fw_decision.calculated_lots,
            lang=lang,
            llm_api_key=llm_api_key,
            llm_provider=llm_provider,
            xai_summary=xai_exp.summary_am if lang == "am" else xai_exp.summary_en,
            rl_summary=rl_dec.explanation_am if lang == "am" else rl_dec.explanation_en,
        )

        return TradeProposal(
            account_id=account.account_id,
            signal=signal,
            agent_reports=reports,
            combined_score=combined_score,
            recommended_risk_pct=fw_decision.adjusted_risk_pct,
            calculated_lots=fw_decision.calculated_lots,
            status=status,
            block_reason=block_reason,
            ai_narrative=narrative,
            xai_explanation=xai_exp.model_dump(mode="json"),
            rl_decision=rl_dec.model_dump(mode="json"),
            decision_why=decision_why,
            chart_svg=chart_svg,
            created_at=now,
            expires_at=now + timedelta(minutes=15),
        )

    @staticmethod
    def _run_vision_chart_agent(
        signal: SignalProposal,
        candles: list[Candle],
    ) -> AgentReport:
        """Inspect visual candlestick displacement quality, wick rejections & chop cleanliness."""
        recent = candles[-12:] if len(candles) >= 12 else candles
        if not recent:
            return AgentReport(
                agent_name="VisionChartAgent",
                verdict="CAUTION",
                score=0.60,
                summary="Insufficient bars for visual price-action inspection.",
                flags=["LOW_BAR_COUNT"],
            )
        body_ratios = [
            abs(c.close - c.open) / max(c.high - c.low, 1e-6) for c in recent
        ]
        avg_body = sum(body_ratios) / len(body_ratios)
        last = recent[-1]
        last_range = max(last.high - last.low, 1e-6)
        last_body = abs(last.close - last.open) / last_range

        # Detect doji/chop cluster vs crisp institutional displacement
        flags: list[str] = []
        score = 0.65 + min(0.25, avg_body * 0.35)
        if last_body >= 0.45:
            score += 0.05
            flags.append("CLEAN_TRIGGER_CANDLE")
        if avg_body < 0.28:
            score -= 0.18
            flags.append("CHOPPY_WICK_HEAVY_PA")
        verdict = "PASS" if score >= 0.68 else "CAUTION"
        return AgentReport(
            agent_name="VisionChartAgent",
            verdict=verdict,
            score=round(max(0.2, min(0.95, score)), 2),
            summary=(
                f"Visual candle quality: avg body ratio {avg_body:.0%}, "
                f"trigger body {last_body:.0%} ({'Clean displacement' if verdict == 'PASS' else 'Wick-heavy chop'})."
            ),
            flags=flags,
        )

    @staticmethod
    def _run_structure_agent(signal: SignalProposal) -> AgentReport:
        score = signal.confidence_score
        flags = list(signal.reason_tags)
        rr = signal.metadata.get("rr_tp2", 2.0)
        verdict = "PASS" if score >= 0.68 else "CAUTION"
        summary = (
            f"SMC {signal.direction.value} setup on {signal.symbol} ({signal.metadata.get('poi_type', 'POI')}, "
            f"R:R 1:{rr}, Killzone {signal.metadata.get('killzone', 'N/A')})."
        )
        return AgentReport(
            agent_name="StructureAgent",
            verdict=verdict,
            score=score,
            summary=summary,
            flags=flags,
        )

    @staticmethod
    def _run_macro_agent(
        signal: SignalProposal,
        events: list[EconomicEvent],
        account: AccountState,
        now: datetime,
    ) -> AgentReport:
        upcoming_high = [
            ev
            for ev in events
            if ev.impact.upper() == "HIGH"
            and 0 <= (ev.scheduled_at.astimezone(timezone.utc) - now).total_seconds() <= 3600
        ]
        if upcoming_high and not account.prop_rules.allow_news_trading:
            names = ", ".join(e.title for e in upcoming_high[:2])
            return AgentReport(
                agent_name="MacroNewsAgent",
                verdict="CAUTION",
                score=0.55,
                summary=f"High-impact news within 60m ({names}). Watch execution window.",
                flags=["UPCOMING_RED_NEWS"],
            )
        return AgentReport(
            agent_name="MacroNewsAgent",
            verdict="PASS",
            score=0.88,
            summary="No conflicting high-impact macro releases inside the next 60 minutes.",
            flags=["CLEAN_MACRO_WINDOW"],
        )

    @staticmethod
    def _run_behavioral_agent(
        account: AccountState,
        signal: SignalProposal,
        journal_history: list[JournalEntry],
    ) -> AgentReport:
        flags: list[str] = []
        score = 0.90
        verdict = "PASS"

        if account.consecutive_losses >= account.prop_rules.tilt_loss_streak_limit:
            score -= 0.25
            verdict = "CAUTION"
            flags.append(f"TILT_GUARD_ACTIVE_{account.consecutive_losses}_LOSSES")

        # RAG-style historical leak lookup on same symbol
        same_sym = [j for j in journal_history if j.symbol == signal.symbol]
        recent_same = same_sym[-5:]
        losses_recent = sum(1 for j in recent_same if j.pnl < 0)
        if len(recent_same) >= 3 and losses_recent >= 3:
            score -= 0.15
            verdict = "CAUTION"
            flags.append("SYMBOL_COLD_STREAK")

        daily_dd, _ = RiskFirewall.compute_drawdowns(account)
        if daily_dd >= account.prop_rules.soft_daily_lock_pct * 0.75:
            score -= 0.15
            verdict = "CAUTION"
            flags.append("APPROACHING_SOFT_DAILY_LOCK")

        summary = (
            f"Account DD {daily_dd:.2f}%/{account.prop_rules.max_daily_loss_pct:.1f}%. "
            f"Consecutive losses: {account.consecutive_losses}."
        )
        return AgentReport(
            agent_name="BehavioralCoachAgent",
            verdict=verdict,
            score=round(max(0.1, score), 2),
            summary=summary,
            flags=flags,
        )

    @staticmethod
    def _synthesize_narrative(
        signal: SignalProposal,
        reports: list[AgentReport],
        fw_allowed: bool,
        fw_reasons: list[str],
        risk_pct: float,
        lots: float,
        lang: str,
        llm_api_key: str | None,
        llm_provider: str,
        xai_summary: str = "",
        rl_summary: str = "",
    ) -> str:
        if llm_api_key:
            live_text = _try_live_llm_brief(
                signal, reports, fw_allowed, fw_reasons, risk_pct, lots, lang, llm_api_key, llm_provider
            )
            if live_text:
                return live_text

        status_line = (
            f"APPROVED BY FIREWALL -> Ready for execution ({lots} lots @ {risk_pct}% risk)."
            if fw_allowed
            else f"BLOCKED BY PROP SHIELD -> {'; '.join(fw_reasons)}"
        )
        if lang == "am":
            am_status = (
                f"በRisk Firewall ጸድቋል → ለትዕዛዝ ዝግጁ ({lots} lots በ {risk_pct}% አደጋ)።"
                if fw_allowed
                else f"በProp Shield ታግዷል → {'; '.join(fw_reasons)}"
            )
            return (
                f"📊 {signal.symbol} {signal.direction.value} | Entry {signal.entry_price:.2f} | "
                f"SL {signal.stop_loss:.2f} | TP1 {signal.take_profits[0]:.2f}\n"
                f"• ስትራቴጂ: {', '.join(signal.reason_tags)}\n"
                f"• XAI: {xai_summary}\n"
                f"• RL Sizing: {rl_summary}\n"
                f"• ውሳኔ: {am_status}"
            )

        return (
            f"{signal.symbol} {signal.direction.value} @ {signal.entry_price:.2f} | "
            f"SL {signal.stop_loss:.2f} | TP1 {signal.take_profits[0]:.2f}. "
            f"{xai_summary}. {rl_summary}. {status_line}"
        )


def _nearest_high_news_minutes(events: list[EconomicEvent], now: datetime) -> float | None:
    high = [
        (ev.scheduled_at.astimezone(timezone.utc) - now).total_seconds() / 60.0
        for ev in events
        if ev.impact.upper() == "HIGH"
    ]
    if not high:
        return None
    return min(high, key=lambda m: abs(m))


def _try_live_llm_brief(
    signal: SignalProposal,
    reports: list[AgentReport],
    fw_allowed: bool,
    fw_reasons: list[str],
    risk_pct: float,
    lots: float,
    lang: str,
    api_key: str,
    provider: str,
) -> str | None:
    """Optional live LLM call (Gemini / OpenAI) for richer trader briefing."""
    prompt = (
        f"Summarize this Forex SMC trade proposal concisely in {'Amharic' if lang == 'am' else 'English'} "
        f"(max 4 bullet points, never invent numbers):\n"
        f"Symbol={signal.symbol}, Dir={signal.direction.value}, Entry={signal.entry_price}, "
        f"SL={signal.stop_loss}, TP={signal.take_profits}, Lots={lots}, Risk={risk_pct}%, "
        f"FirewallAllowed={fw_allowed}, BlockReasons={fw_reasons}, "
        f"Agents={[r.model_dump() for r in reports]}"
    )
    try:
        with httpx.Client(timeout=8.0) as client:
            if provider == "gemini":
                resp = client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}",
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            if provider == "openai":
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "gpt-4.1-mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 220,
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    return None
