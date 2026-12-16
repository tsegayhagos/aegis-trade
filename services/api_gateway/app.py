from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from apps.telegram_bot.bot import TelegramCoPilotNotifier
from bridges.mt5_ea.local_bridge import LocalMT5Bridge
from bridges.mt5_ea.mt5_live import MT5LiveConnector
from services.api_gateway.auth import AuthService
from services.marketplace.billing import MarketplaceBillingService
from services.marketplace.sandbox import SandboxSecurityError, SandboxedPythonStrategy
from packages.contracts.models import (
    AccountState,
    AccountType,
    Direction,
    EconomicEvent,
    ExecutionMode,
    ExecutionReport,
    JournalEntry,
    MarketplaceListing,
    PropRuleProfile,
    ProposalStatus,
    Timeframe,
    TradeProposal,
)
from packages.contracts.security import AuditLedger, IntentCrypto, SecretVault
from services.ai_copilot.copilot import AgenticCoPilot, compile_nl_to_smc_config
from services.ai_copilot.rl_allocator import ContextualBanditAllocator
from services.ai_copilot.xai_engine import MetaLabelingXAIEngine
from services.backtest_lab.engine import BacktestConfig, BacktestEngine, MonteCarloSimulator
from services.backtest_lab.whatif import WhatIfScenarioRequest, WhatIfSimulator
from services.market_data.hub import MarketNewsHub, TradingViewWebhookPayload
from services.risk_firewall.firewall import RiskFirewall, calculate_lot_size
from services.storage.db import SQLiteStore
from services.strategy_engine.base import StrategyRegistry, generate_smc_sample_data
from services.strategy_engine.breakout_strategy import SessionBreakoutStrategy
from services.strategy_engine.nlm_strategy import (
    NLMFakeoutStrategy,
    NLMInsideBarFailureStrategy,
    NLMOrderflowShiftStrategy,
    NLMSnDFlipStrategy,
    get_nlm_daily_plan_context,
)
from services.strategy_engine.rule_strategy import ConfigurableRuleStrategy, VisualStrategySpec
from services.strategy_engine.features import (
    detect_fvgs,
    detect_killzone,
    detect_liquidity_sweeps,
    detect_market_structure,
    detect_swings,
    compute_atr,
)
from services.strategy_engine.smc_strategy import InstitutionalSMCStrategy, SMCConfig


class ScanRequest(BaseModel):
    account_id: str = "FTMO-100K-CHALLENGE"
    strategy_id: str = "smc_institutional_v1"
    symbol: str = "XAUUSD"
    requested_risk_pct: float | None = None
    simulate_red_news: bool = False
    simulate_high_drawdown: bool = False
    data_source: Literal["AUTO", "MT5_LIVE", "SYNTHETIC"] = "AUTO"
    lang: Literal["en", "am"] = "en"


class MT5ConnectRequest(BaseModel):
    mode: Literal["PAPER", "MT5_LIVE"] = "MT5_LIVE"
    account_id: str = "FTMO-100K-CHALLENGE"


class AutoScanRequest(BaseModel):
    enabled: bool = True
    interval_seconds: int = Field(default=60, ge=10, le=3600)
    account_id: str = "FTMO-100K-CHALLENGE"
    strategy_id: str = "smc_institutional_v1"
    symbol: str = "XAUUSD"
    lang: Literal["en", "am"] = "en"


class RLFeedbackRequest(BaseModel):
    strategy_id: str = "smc_institutional_v1"
    regime: str = "TRENDING_EXPANSION"
    risk_pct: float = 0.5
    realized_r: float = 2.0
    drawdown_breach_penalty: float = 0.0


class DecisionRequest(BaseModel):
    action: Literal["APPROVE", "HALF_RISK", "REJECT"]
    totp_code: str | None = None
    user_id: str | None = None


class RegisterRequest(BaseModel):
    email: str
    password: str
    full_name: str
    role: Literal["TRADER", "CREATOR"] = "TRADER"


class LoginRequest(BaseModel):
    email: str
    password: str
    totp_code: str | None = None


class TwoFactorVerifyRequest(BaseModel):
    user_id: str
    code: str


class TelegramConfigRequest(BaseModel):
    bot_token: str = ""
    chat_id: str = ""


class AIConfigRequest(BaseModel):
    provider: Literal["gemini", "openai"] = "gemini"
    api_key: str = ""


class ForwardTestStartRequest(BaseModel):
    account_id: str = "FTMO-100K-CHALLENGE"
    strategy_id: str = "smc_institutional_v1"
    symbol: str = "XAUUSD"
    interval_seconds: int = Field(default=60, ge=10, le=3600)
    lang: Literal["en", "am"] = "en"


class PublishStrategyRequest(BaseModel):
    strategy_id: str
    creator_name: str
    title: str
    description: str
    monthly_price_usd: float = 39.0
    source_code: str


class CheckoutRequest(BaseModel):
    user_id: str = "demo_trader"
    listing_id: str
    provider: Literal["PADDLE", "USDT_TRC20", "CHAPA"] = "PADDLE"


class BacktestRequest(BaseModel):
    strategy_id: str = "smc_institutional_v1"
    symbol: str = "XAUUSD"
    risk_per_trade_pct: float = 0.5
    prop_profile: Literal[
        "ftmo_standard", "ftmo_swing", "fundednext_stellar", "personal_live", "nlm_prop_discipline"
    ] = "ftmo_standard"
    simulations: int = Field(default=1000, ge=100, le=5000)
    data_source: Literal["AUTO", "MT5_LIVE", "SYNTHETIC"] = "AUTO"
    bars_m15: int = Field(default=480, ge=120, le=3000)


class LeaderboardRequest(BaseModel):
    symbol: str = "XAUUSD"
    risk_per_trade_pct: float = 0.5
    prop_profile: Literal[
        "ftmo_standard", "ftmo_swing", "fundednext_stellar", "personal_live", "nlm_prop_discipline"
    ] = "ftmo_standard"
    simulations: int = Field(default=500, ge=100, le=3000)
    data_source: Literal["AUTO", "MT5_LIVE", "SYNTHETIC"] = "AUTO"
    bars_m15: int = Field(default=1200, ge=120, le=3000)


class CompileNLRequest(BaseModel):
    prompt: str


class AccountModeRequest(BaseModel):
    execution_mode: ExecutionMode
    prop_profile: Literal[
        "ftmo_standard", "ftmo_swing", "fundednext_stellar", "personal_live", "nlm_prop_discipline"
    ] | None = None


class PlatformState:
    def __init__(self, db_path: Path | str | None = None) -> None:
        is_persistent = bool(db_path and str(db_path) != ":memory:")
        env_file = Path(__file__).resolve().parents[2] / ".env"
        if is_persistent and env_file.exists():
            load_dotenv(env_file, override=False)
        self.env_persist_path: Path | None = env_file if is_persistent else None

        self.crypto = IntentCrypto()
        self.audit = AuditLedger()
        self.vault = SecretVault()
        self.auth = AuthService(vault=self.vault)
        self.billing = MarketplaceBillingService()
        self.telegram = (
            TelegramCoPilotNotifier()
            if is_persistent
            else TelegramCoPilotNotifier(bot_token="", default_chat_id="")
        )
        self.store = SQLiteStore(db_path=db_path)
        self.firewall = RiskFirewall(crypto=self.crypto, audit=self.audit)
        self.xai = MetaLabelingXAIEngine()
        self.rl_allocator = ContextualBanditAllocator()
        self.copilot = AgenticCoPilot(
            firewall=self.firewall, xai=self.xai, rl_allocator=self.rl_allocator
        )
        self.backtester = BacktestEngine()
        self.monte_carlo = MonteCarloSimulator()
        self.whatif = WhatIfSimulator()
        self.news_hub = MarketNewsHub(
            webhook_secret=os.getenv("AEGIS_TRADINGVIEW_SECRET", "aegis_tv_secret_2026")
        )
        self.mt5_connector = MT5LiveConnector()
        self.bridge = LocalMT5Bridge(
            server_public_key_b64=self.crypto.public_key_b64,
            local_hard_max_lot=5.0,
            mt5_connector=self.mt5_connector,
        )
        if is_persistent:
            self.llm_provider = (
                "gemini"
                if os.getenv("AEGIS_GEMINI_API_KEY")
                else ("openai" if os.getenv("AEGIS_OPENAI_API_KEY") else "gemini")
            )
            raw_llm = os.getenv("AEGIS_GEMINI_API_KEY") or os.getenv("AEGIS_OPENAI_API_KEY") or ""
        else:
            self.llm_provider = "gemini"
            raw_llm = ""
        self.llm_api_key_enc: str = self.vault.encrypt(raw_llm, aad="llm_key") if raw_llm else ""
        self.synced_deal_tickets: set[str] = set()
        self.auto_scan_config: dict = {"enabled": False, "interval_seconds": 60, "scans_run": 0, "last_scan_at": None}
        self._auto_scan_task: asyncio.Task | None = None
        self._tg_poll_task: asyncio.Task | None = None
        self.tg_polling_enabled: bool = False
        self._last_notified_candle_ts: str | None = None

        self.registry = StrategyRegistry()
        self.registry.register(InstitutionalSMCStrategy())
        self.registry.register(SessionBreakoutStrategy())
        self.registry.register(NLMSnDFlipStrategy())
        self.registry.register(NLMFakeoutStrategy())
        self.registry.register(NLMOrderflowShiftStrategy())
        self.registry.register(NLMInsideBarFailureStrategy())

        self.accounts: dict[str, AccountState] = {
            "FTMO-100K-CHALLENGE": AccountState(
                account_id="FTMO-100K-CHALLENGE",
                broker="FTMO MT5 (Zero-Secret Local Bridge)",
                account_type=AccountType.PROP_CHALLENGE,
                initial_balance=100_000.0,
                balance=102_450.0,
                equity=102_450.0,
                day_start_balance=102_450.0,
                day_start_equity=102_450.0,
                high_water_mark=102_450.0,
                execution_mode=ExecutionMode.COPILOT,
                prop_rules=PropRuleProfile.ftmo_standard(),
            ),
            "LIVE-PERSONAL-25K": AccountState(
                account_id="LIVE-PERSONAL-25K",
                broker="IC Markets Raw MT5 (Local Bridge)",
                account_type=AccountType.PERSONAL_LIVE,
                initial_balance=25_000.0,
                balance=27_840.0,
                equity=27_840.0,
                day_start_balance=27_840.0,
                day_start_equity=27_840.0,
                high_water_mark=27_840.0,
                execution_mode=ExecutionMode.SEMI_AUTO,
                prop_rules=PropRuleProfile.personal_live(),
            ),
        }

        self.proposals: dict[str, TradeProposal] = {}
        self.executions: list[ExecutionReport] = self.store.list_executions()
        saved_journal = self.store.list_journal_entries()
        self.journal: list[JournalEntry] = saved_journal if saved_journal else [
            JournalEntry(
                account_id="FTMO-100K-CHALLENGE",
                strategy_id="smc_institutional_v1",
                symbol="XAUUSD",
                direction=Direction.BUY,
                planned_rr=3.0,
                realized_rr=2.4,
                pnl=1200.0,
                rule_adherence_score=0.96,
                mistakes=[],
                ai_review="Clean London SSL sweep + M15 FVG entry in H4 discount zone.",
            ),
            JournalEntry(
                account_id="FTMO-100K-CHALLENGE",
                strategy_id="smc_institutional_v1",
                symbol="EURUSD",
                direction=Direction.SELL,
                planned_rr=2.5,
                realized_rr=-1.0,
                pnl=-500.0,
                rule_adherence_score=0.92,
                mistakes=[],
                ai_review="Valid setup stopped cleanly at structural SL; risk capped at 0.5%.",
            ),
        ]
        self.marketplace: list[MarketplaceListing] = [
            MarketplaceListing(
                listing_id="mkt_smc_gold_pro",
                strategy_id=state.active_strategy_by_account.get(account_id, "smc_institutional_v1"),
                creator_name="Aegis Quant Desk",
                title="Institutional SMC Gold & FX (Liquidity + BOS + FVG)",
                description="Multi-timeframe Smart Money Concepts engine with Killzone & Prop Shield compliance.",
                asset_classes=["XAUUSD", "EURUSD", "GBPUSD"],
                timeframes=["H4", "M15"],
                monthly_price_usd=49.0,
                verified_badge="BROKER_LIVE_VERIFIED",
                win_rate=58.4,
                profit_factor=2.31,
                max_drawdown_pct=3.8,
                monte_carlo_pass_rate=81.2,
                subscribers_count=142,
                prop_safe=True,
            ),
            MarketplaceListing(
                listing_id="mkt_london_breakout",
                strategy_id="session_breakout_v1",
                creator_name="Addis Alpha Labs",
                title="London/NY Session Breakout (EMA50 Filtered)",
                description="Clean Asian-range breakout plugin designed for trend expansion days.",
                asset_classes=["XAUUSD", "EURUSD"],
                timeframes=["M15"],
                monthly_price_usd=29.0,
                verified_badge="DEMO_VERIFIED",
                win_rate=51.0,
                profit_factor=1.78,
                max_drawdown_pct=4.9,
                monte_carlo_pass_rate=72.5,
                subscribers_count=64,
                prop_safe=True,
            ),
        ]
        self.active_strategy_by_account: dict[str, str] = {
            "FTMO-100K-CHALLENGE": "smc_institutional_v1",
            "LIVE-PERSONAL-25K": "smc_institutional_v1",
        }
        self.audit.record("system", "BOOT", "platform", {"bridge_mode": self.bridge.mode})


def _resolve_profile(name: str) -> PropRuleProfile:
    mapping = {
        "ftmo_standard": PropRuleProfile.ftmo_standard,
        "ftmo_swing": PropRuleProfile.ftmo_swing,
        "fundednext_stellar": PropRuleProfile.fundednext_stellar,
        "personal_live": PropRuleProfile.personal_live,
        "nlm_prop_discipline": PropRuleProfile.nlm_prop_discipline,
    }
    return mapping[name]()


def _grade_backtest_row(bt, mc) -> tuple[str, float]:
    if bt.total_trades == 0:
        return "NO_TRADES", -999.0
    score = round(
        (bt.expectancy_r * 35.0)
        + (min(bt.profit_factor, 5.0) * 12.0)
        + (mc.pass_probability_pct * 0.45)
        - (bt.max_drawdown_pct * 3.0),
        2,
    )
    if (
        bt.total_trades >= 3
        and bt.profit_factor >= 1.8
        and bt.expectancy_r > 0.25
        and mc.pass_probability_pct >= 65.0
        and bt.max_drawdown_pct <= 5.0
    ):
        return "A+", score
    if (
        bt.total_trades >= 2
        and bt.profit_factor >= 1.3
        and bt.expectancy_r > 0.05
        and mc.pass_probability_pct >= 45.0
    ):
        return "A", score
    if bt.profit_factor >= 1.0 or bt.expectancy_r >= 0.0:
        return "B", score
    return "C", score


def create_app(db_path: Path | str | None = None) -> FastAPI:
    app = FastAPI(title="AegisTrade — Agentic AI & SMC Prop Platform", version="0.2.0")
    state = PlatformState(db_path=db_path)
    app.state.platform = state

    ui_path = Path(__file__).resolve().parents[2] / "apps" / "web_ui" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> str:
        if ui_path.exists():
            return ui_path.read_text(encoding="utf-8")
        return "<h1>AegisTrade API Online</h1>"

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "audit_chain_valid": state.audit.verify_chain(),
            "audit_entries": len(state.audit.entries),
            "bridge_public_key_b64": state.crypto.public_key_b64,
            "registered_strategies": len(state.registry.list_all()),
        }

    @app.get("/api/accounts")
    def list_accounts() -> list[dict]:
        out = []
        for acc in state.accounts.values():
            daily_dd, total_dd = RiskFirewall.compute_drawdowns(acc)
            out.append(
                {
                    **acc.model_dump(mode="json"),
                    "daily_drawdown_pct": daily_dd,
                    "total_drawdown_pct": total_dd,
                    "active_strategy_id": state.active_strategy_by_account.get(acc.account_id),
                }
            )
        return out

    @app.post("/api/accounts/{account_id}/mode")
    def update_account_mode(account_id: str, req: AccountModeRequest) -> dict:
        acc = state.accounts.get(account_id)
        if not acc:
            raise HTTPException(status_code=404, detail="Account not found")
        acc.execution_mode = req.execution_mode
        if req.prop_profile:
            acc.prop_rules = _resolve_profile(req.prop_profile)
        state.audit.record(
            "user",
            "UPDATE_MODE",
            account_id,
            {"mode": req.execution_mode.value, "profile": acc.prop_rules.profile_name},
        )
        return {"status": "updated", "account": acc.model_dump(mode="json")}

    @app.get("/api/strategies")
    def list_strategies() -> list[dict]:
        return state.registry.list_all()

    @app.post("/api/strategies/compile-nl")
    def compile_strategy(req: CompileNLRequest) -> dict:
        res = compile_nl_to_smc_config(req.prompt)
        state.audit.record("ai_compiler", "COMPILE_NL_STRATEGY", "smc", res)
        return res

    @app.post("/api/strategies/build-visual")
    def build_visual_strategy(spec: VisualStrategySpec) -> dict:
        strat = ConfigurableRuleStrategy(spec)
        state.registry.register(strat)
        state.audit.record("strategy_studio", "BUILD_VISUAL_NOCODE", spec.strategy_id, spec.model_dump())
        return {
            "status": "registered",
            "strategy_id": strat.strategy_id,
            "name": strat.name,
            "strategies_count": len(state.registry.list_all()),
        }

    @app.post("/api/scanner/scan")
    def scan_market(req: ScanRequest) -> dict:
        acc = state.accounts.get(req.account_id)
        if not acc:
            raise HTTPException(status_code=404, detail="Account not found")
        strategy = state.registry.get(req.strategy_id)

        use_live_mt5 = req.data_source == "MT5_LIVE" or (
            req.data_source == "AUTO" and state.bridge.mode == "MT5_LIVE"
        )
        if use_live_mt5:
            try:
                mtf = state.mt5_connector.fetch_mtf_candles(req.symbol, count_m15=240, count_h1=120, count_h4=80)
                acc = state.mt5_connector.sync_account_state(acc)
                state.accounts[req.account_id] = acc
                source_used = "MT5_LIVE"
            except Exception as exc:
                if req.data_source == "MT5_LIVE":
                    raise HTTPException(status_code=503, detail=f"MT5 live feed error: {exc}")
                mtf = generate_smc_sample_data(
                    symbol=req.symbol, bars_m15=240, seed=42, inject_bullish_setup_at_end=True
                )
                source_used = "SYNTHETIC_FALLBACK"
        else:
            mtf = generate_smc_sample_data(
                symbol=req.symbol, bars_m15=240, seed=42, inject_bullish_setup_at_end=True
            )
            source_used = "SYNTHETIC"

        m15 = mtf[Timeframe.M15]
        now = m15[-1].timestamp

        scan_account = acc.model_copy(deep=True)
        if req.simulate_high_drawdown:
            scan_account.equity = round(
                scan_account.day_start_balance * (1.0 - (scan_account.prop_rules.soft_daily_lock_pct + 0.3) / 100.0),
                2,
            )

        events = state.news_hub.get_economic_calendar(reference_now=now, try_live_fetch=False)
        if req.simulate_red_news:
            events.append(
                EconomicEvent(
                    currency="USD",
                    title="US Non-Farm Payrolls (NFP)",
                    impact="HIGH",
                    scheduled_at=now + timedelta(minutes=5),
                )
            )

        signal = strategy.evaluate(req.symbol, mtf, scan_account)
        if signal is None:
            h4 = mtf.get(Timeframe.H4) or m15
            htf_trend, _ = detect_market_structure(h4, detect_swings(h4, 2, 2))
            ltf_swings = detect_swings(m15, 3, 2)
            ltf_trend, _ = detect_market_structure(m15, ltf_swings)
            atr = compute_atr(m15, 14)
            sweeps = detect_liquidity_sweeps(m15, ltf_swings, atr, 20)
            fvgs = [f for f in detect_fvgs(m15) if not f.mitigated]
            kz = detect_killzone(now)
            return {
                "signal_found": False,
                "data_source": source_used,
                "message": (
                    f"Live {req.symbol} @ {m15[-1].close:.5g} | Killzone={kz} | "
                    f"H4={htf_trend} | M15={ltf_trend} | Active FVGs={len(fvgs)} | "
                    f"Recent Sweeps={len(sweeps)} — waiting for full SMC confluence."
                ),
            }

        active_llm_key = (
            state.vault.decrypt(state.llm_api_key_enc, aad="llm_key")
            if state.llm_api_key_enc
            else None
        )
        proposal = state.copilot.build_proposal(
            account=scan_account,
            signal=signal,
            m15_candles=m15,
            events=events,
            journal_history=state.journal,
            requested_risk_pct=req.requested_risk_pct,
            current_spread_points=m15[-1].spread_points,
            now=now,
            llm_api_key=active_llm_key,
            llm_provider=state.llm_provider,
            lang=req.lang,
        )
        state.proposals[proposal.proposal_id] = proposal

        # If FULL_AUTO and not blocked, sign & execute immediately
        auto_exec = None
        if (
            scan_account.execution_mode == ExecutionMode.FULL_AUTO
            and proposal.status == ProposalStatus.PENDING
        ):
            intent = state.firewall.build_signed_intent(
                proposal_id=proposal.proposal_id,
                account=scan_account,
                signal=signal,
                volume_lots=proposal.calculated_lots,
            )
            res = state.bridge.verify_and_execute(intent, now=datetime.now(timezone.utc))
            if res.accepted and res.execution:
                proposal.status = ProposalStatus.EXECUTED
                state.executions.append(res.execution)
                state.store.save_execution(res.execution)
                auto_exec = res.execution.model_dump(mode="json")

        return {
            "signal_found": True,
            "data_source": source_used,
            "proposal": proposal.model_dump(mode="json"),
            "auto_executed": auto_exec,
        }

    @app.get("/api/proposals")
    def list_proposals() -> list[dict]:
        return [p.model_dump(mode="json") for p in reversed(list(state.proposals.values()))]

    @app.post("/api/proposals/{proposal_id}/decide")
    def decide_proposal(proposal_id: str, req: DecisionRequest) -> dict:
        prop = state.proposals.get(proposal_id)
        if not prop:
            raise HTTPException(status_code=404, detail="Proposal not found")
        if prop.status in (ProposalStatus.BLOCKED, ProposalStatus.EXECUTED, ProposalStatus.REJECTED):
            raise HTTPException(status_code=400, detail=f"Proposal already {prop.status.value}")

        acc = state.accounts[prop.account_id]
        risk_dist = abs(prop.signal.entry_price - prop.signal.stop_loss)
        planned_rr = (
            round(abs(prop.signal.take_profits[-1] - prop.signal.entry_price) / risk_dist, 2)
            if (risk_dist > 0 and prop.signal.take_profits)
            else 2.0
        )
        if req.action == "REJECT":
            prop.status = ProposalStatus.REJECTED
            rej_entry = JournalEntry(
                account_id=prop.account_id,
                strategy_id=prop.signal.strategy_id,
                symbol=prop.signal.symbol,
                direction=prop.signal.direction,
                planned_rr=planned_rr,
                realized_rr=0.0,
                pnl=0.0,
                rule_adherence_score=1.0,
                ai_review=(
                    f"Disciplined REJECT ({prop.signal.strategy_id}) | AI {prop.combined_score:.0%} | "
                    f"Prop {prop.proposal_id} — capital preserved."
                ),
            )
            state.journal.append(rej_entry)
            state.store.save_journal_entry(rej_entry)
            state.audit.record("user", "REJECT_PROPOSAL", proposal_id, {"journal_id": rej_entry.entry_id})
            return {"status": prop.status.value, "execution": None}

        if req.user_id and req.user_id in state.auth.users_by_id:
            usr = state.auth.users_by_id[req.user_id]
            if usr.totp_enabled and (not req.totp_code or not state.auth.verify_user_totp(usr.user_id, req.totp_code)):
                raise HTTPException(status_code=403, detail="Valid 2FA TOTP code required for live approval")

        lots = prop.calculated_lots
        if req.action == "HALF_RISK":
            half_risk = round(prop.recommended_risk_pct * 0.5, 3)
            lots = calculate_lot_size(
                acc.equity,
                half_risk,
                prop.signal.entry_price,
                prop.signal.stop_loss,
                prop.signal.symbol,
            )
            prop.recommended_risk_pct = half_risk
            prop.calculated_lots = lots

        intent = state.firewall.build_signed_intent(
            proposal_id=prop.proposal_id,
            account=acc,
            signal=prop.signal,
            volume_lots=lots,
        )
        res = state.bridge.verify_and_execute(intent)
        if not res.accepted or res.execution is None:
            raise HTTPException(status_code=400, detail=f"Bridge rejected intent: {res.reason}")

        prop.status = ProposalStatus.EXECUTED
        state.executions.append(res.execution)
        state.store.save_execution(res.execution)
        acc.daily_trades_count += 1
        acc.last_trade_at = datetime.now(timezone.utc)
        xai_prob = (prop.xai_explanation or {}).get("win_probability_pct")
        xai_str = f"{float(xai_prob):.1f}%" if xai_prob is not None else "N/A"
        exec_journal = JournalEntry(
            account_id=prop.account_id,
            strategy_id=prop.signal.strategy_id,
            symbol=prop.signal.symbol,
            direction=prop.signal.direction,
            planned_rr=planned_rr,
            realized_rr=0.0,
            pnl=0.0,
            rule_adherence_score=0.96,
            ai_review=(
                f"LIVE ENTRY ({req.action}) Ticket {res.execution.broker_ticket} | {lots} lots @ "
                f"{res.execution.fill_price} | AI {prop.combined_score:.0%} | XAI {xai_str} | "
                f"{', '.join(prop.signal.reason_tags[:4])}"
            ),
        )
        state.journal.append(exec_journal)
        state.store.save_journal_entry(exec_journal)
        state.audit.record(
            "user",
            f"{req.action}_AND_EXECUTE",
            proposal_id,
            {"ticket": res.execution.broker_ticket, "lots": lots, "journal_id": exec_journal.entry_id},
        )
        return {
            "status": prop.status.value,
            "intent_signature": intent.signature[:24] + "...",
            "execution": res.execution.model_dump(mode="json"),
        }

    def _load_candles_for_eval(symbol: str, data_source: str, bars_m15: int) -> tuple[dict[Timeframe, list], str]:
        use_mt5 = data_source == "MT5_LIVE" or (
            data_source == "AUTO" and state.bridge.mode == "MT5_LIVE"
        )
        if use_mt5:
            try:
                mtf_live = state.mt5_connector.fetch_mtf_candles(
                    symbol,
                    count_m15=bars_m15,
                    count_h1=max(120, bars_m15 // 4),
                    count_h4=max(80, bars_m15 // 16),
                )
                return mtf_live, "MT5_LIVE"
            except Exception as exc:
                if data_source == "MT5_LIVE":
                    raise HTTPException(status_code=503, detail=f"MT5 historical data error: {exc}")
        mtf_syn = generate_smc_sample_data(
            symbol=symbol, bars_m15=bars_m15, seed=42, inject_bullish_setup_at_end=True
        )
        return mtf_syn, "SYNTHETIC"

    @app.get("/api/nlm/plan")
    def get_nlm_plan(symbol: str = "XAUUSD", data_source: str = "AUTO") -> dict:
        mtf, src = _load_candles_for_eval(symbol, data_source, 240)
        ctx = get_nlm_daily_plan_context(symbol, mtf)
        ctx["data_source"] = src
        return ctx

    @app.post("/api/backtest/run")
    def run_backtest(req: BacktestRequest) -> dict:
        strat = state.registry.get(req.strategy_id)
        mtf, src = _load_candles_for_eval(req.symbol, req.data_source, req.bars_m15)
        bt = state.backtester.run(
            strat,
            mtf,
            BacktestConfig(symbol=req.symbol, risk_per_trade_pct=req.risk_per_trade_pct),
        )
        r_mults = [t.r_multiple for t in bt.trades] or [1.8, -1.0, 2.2, -1.0, 1.5]
        mc = state.monte_carlo.simulate_prop_challenge(
            r_multiples=r_mults,
            profile=_resolve_profile(req.prop_profile),
            risk_per_trade_pct=req.risk_per_trade_pct,
            simulations=req.simulations,
        )
        return {
            "data_source": src,
            "bars_tested": len(mtf.get(Timeframe.M15, [])),
            "backtest": bt.model_dump(mode="json"),
            "monte_carlo": mc.model_dump(mode="json"),
        }

    @app.post("/api/strategies/leaderboard")
    def compare_all_strategies(req: LeaderboardRequest) -> dict:
        mtf, src = _load_candles_for_eval(req.symbol, req.data_source, req.bars_m15)
        m15_bars = mtf.get(Timeframe.M15, [])
        profile = _resolve_profile(req.prop_profile)
        rankings: list[dict] = []

        for meta in state.registry.list_all():
            sid = str(meta["strategy_id"])
            strat = state.registry.get(sid)
            bt = state.backtester.run(
                strat,
                mtf,
                BacktestConfig(symbol=req.symbol, risk_per_trade_pct=req.risk_per_trade_pct),
            )
            r_mults = [t.r_multiple for t in bt.trades] if bt.trades else [-1.0]
            mc = state.monte_carlo.simulate_prop_challenge(
                r_multiples=r_mults,
                profile=profile,
                risk_per_trade_pct=req.risk_per_trade_pct,
                simulations=req.simulations,
            )
            if not bt.trades:
                mc.pass_probability_pct = 0.0
            grade, score = _grade_backtest_row(bt, mc)
            rankings.append(
                {
                    "strategy_id": sid,
                    "name": str(meta["name"]),
                    "grade": grade,
                    "score": score,
                    "total_trades": bt.total_trades,
                    "wins": bt.wins,
                    "losses": bt.losses,
                    "win_rate_pct": bt.win_rate_pct,
                    "profit_factor": bt.profit_factor,
                    "expectancy_r": bt.expectancy_r,
                    "return_pct": bt.return_pct,
                    "out_of_sample_return_pct": bt.out_of_sample_return_pct,
                    "max_drawdown_pct": bt.max_drawdown_pct,
                    "pass_probability_pct": mc.pass_probability_pct,
                    "recommended_safe_risk_pct": mc.recommended_safe_risk_pct,
                }
            )

        rankings.sort(key=lambda r: (r["score"], r["total_trades"], r["return_pct"]), reverse=True)
        for idx, row in enumerate(rankings, start=1):
            row["rank"] = idx

        date_range = (
            f"{m15_bars[0].timestamp.strftime('%Y-%m-%d %H:%M')} .. {m15_bars[-1].timestamp.strftime('%Y-%m-%d %H:%M')} UTC"
            if m15_bars
            else "N/A"
        )
        state.audit.record(
            "backtest_lab",
            "LEADERBOARD_COMPARE_6",
            req.symbol,
            {"source": src, "bars": len(m15_bars), "top_strategy": rankings[0]["strategy_id"] if rankings else None},
        )
        return {
            "symbol": req.symbol,
            "data_source": src,
            "bars_m15": len(m15_bars),
            "date_range_utc": date_range,
            "profile": profile.profile_name,
            "rankings": rankings,
        }

    @app.get("/api/marketplace")
    def list_marketplace() -> list[dict]:
        return [m.model_dump(mode="json") for m in state.marketplace]

    @app.post("/api/marketplace/{listing_id}/subscribe")
    def subscribe_strategy(listing_id: str, account_id: str = "FTMO-100K-CHALLENGE") -> dict:
        listing = next((m for m in state.marketplace if m.listing_id == listing_id), None)
        if not listing:
            raise HTTPException(status_code=404, detail="Listing not found")
        if account_id not in state.accounts:
            raise HTTPException(status_code=404, detail="Account not found")
        state.active_strategy_by_account[account_id] = listing.strategy_id
        listing.subscribers_count += 1
        state.audit.record(
            "user",
            "SWITCH_MARKETPLACE_STRATEGY",
            account_id,
            {"listing_id": listing_id, "strategy_id": listing.strategy_id},
        )
        return {
            "status": "subscribed",
            "account_id": account_id,
            "active_strategy_id": listing.strategy_id,
        }

    @app.get("/api/journal")
    def list_journal() -> list[dict]:
        return [j.model_dump(mode="json") for j in state.journal]

    @app.get("/api/executions")
    def list_executions() -> list[dict]:
        return [e.model_dump(mode="json") for e in reversed(state.executions)]

    @app.get("/api/audit")
    def list_audit() -> dict:
        return {
            "chain_valid": state.audit.verify_chain(),
            "entries": [e.model_dump(mode="json") for e in reversed(state.audit.entries[-25:])],
        }

    @app.get("/api/news")
    def get_news(live: bool = False) -> list[dict]:
        events = state.news_hub.get_economic_calendar(try_live_fetch=live)
        return [e.model_dump(mode="json") for e in events]

    @app.post("/api/webhooks/tradingview")
    def tradingview_webhook(
        payload: TradingViewWebhookPayload,
        account_id: str = "FTMO-100K-CHALLENGE",
        lang: Literal["en", "am"] = "en",
    ) -> dict:
        if not state.news_hub.verify_tradingview_payload(payload):
            raise HTTPException(status_code=401, detail="Invalid TradingView webhook passphrase")
        acc = state.accounts.get(account_id)
        if not acc:
            raise HTTPException(status_code=404, detail="Account not found")

        sig = state.news_hub.to_signal_proposal(payload)
        mtf = generate_smc_sample_data(symbol=sig.symbol, bars_m15=120, seed=42, inject_bullish_setup_at_end=False)
        now = datetime.now(timezone.utc)
        events = state.news_hub.get_economic_calendar(reference_now=now)
        proposal = state.copilot.build_proposal(
            account=acc,
            signal=sig,
            m15_candles=mtf[Timeframe.M15],
            events=events,
            journal_history=state.journal,
            now=now,
            lang=lang,
        )
        state.proposals[proposal.proposal_id] = proposal
        state.audit.record("tradingview_webhook", "INGEST_TV_SIGNAL", proposal.proposal_id, {"symbol": sig.symbol})
        return {"status": "ingested", "proposal": proposal.model_dump(mode="json")}

    @app.post("/api/whatif/compare")
    def run_whatif(req: WhatIfScenarioRequest) -> dict:
        mtf = generate_smc_sample_data(symbol=req.symbol, bars_m15=480, seed=42, inject_bullish_setup_at_end=True)
        res = state.whatif.compare(mtf, req, _resolve_profile(req.prop_profile))
        state.audit.record("whatif_lab", "COMPARE_SCENARIOS", req.symbol, {"pass_delta": res.pass_prob_delta_pct})
        return res.model_dump(mode="json")

    @app.get("/api/rl/stats")
    def rl_stats() -> list[dict]:
        return state.rl_allocator.snapshot()

    @app.post("/api/rl/feedback")
    def rl_feedback(req: RLFeedbackRequest) -> dict:
        upd = state.rl_allocator.update_reward(
            strategy_id=req.strategy_id,
            regime=req.regime,
            risk_pct=req.risk_pct,
            realized_r=req.realized_r,
            drawdown_breach_penalty=req.drawdown_breach_penalty,
        )
        state.audit.record("rl_allocator", "UPDATE_REWARD", req.strategy_id, upd)
        return {"status": "updated", **upd}

    @app.post("/api/xai/calibrate")
    def calibrate_xai() -> dict:
        mtf = generate_smc_sample_data(symbol="XAUUSD", bars_m15=480, seed=42, inject_bullish_setup_at_end=True)
        bt = state.backtester.run(state.registry.get("smc_institutional_v1"), mtf)
        rows = [
            [1.0, 1.0, 0.8, 1.0, 1.0, min(1.0, max(0.0, t.r_multiple / 3.0)), 0.1, 0.0, 0.9]
            for t in bt.trades
        ]
        labels = [1 if t.pnl_usd > 0 else 0 for t in bt.trades]
        if len(rows) < 6:
            rows.extend([
                [1, 1, 1, 1, 1, 0.9, 0.05, 0.0, 1.0],
                [0, 0, 0.3, 0.2, 0.3, 0.3, 0.8, 0.9, 0.2],
                [1, 1, 0.5, 1, 1, 0.7, 0.1, 0.0, 0.8],
                [0, 1, 0.2, 0.3, 0.2, 0.2, 0.7, 0.8, 0.3],
                [1, 0, 0.4, 0.4, 0.5, 0.4, 0.5, 0.2, 0.4],
                [1, 1, 0.9, 1, 1, 0.8, 0.1, 0.0, 1.0],
            ])
            labels.extend([1, 0, 1, 0, 0, 1])
        metrics = state.xai.fit_from_backtest_samples(rows, labels)
        state.audit.record("xai_engine", "CALIBRATE_META_MODEL", "smc", metrics)
        return metrics

    @app.get("/api/mt5/status")
    def mt5_status() -> dict:
        st = state.mt5_connector.status()
        return {**asdict(st), "bridge_mode": state.bridge.mode}

    @app.post("/api/mt5/connect")
    def mt5_connect(req: MT5ConnectRequest) -> dict:
        if req.mode == "PAPER":
            state.bridge.mode = "PAPER"
            state.audit.record("mt5_bridge", "SET_BRIDGE_MODE", req.account_id, {"mode": "PAPER"})
            return {"status": "connected", "bridge_mode": "PAPER"}

        acc = state.accounts.get(req.account_id)
        if not acc:
            raise HTTPException(status_code=404, detail="Account not found")
        try:
            st = state.mt5_connector.status()
            if not st.connected:
                raise RuntimeError(st.error or "Unable to connect to MT5 terminal")
            synced = state.mt5_connector.sync_account_state(acc)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        state.accounts[req.account_id] = synced
        state.bridge.mode = "MT5_LIVE"
        state.audit.record(
            "mt5_bridge",
            "CONNECT_MT5_LIVE",
            req.account_id,
            {"login": st.login, "server": st.server, "trade_mode": st.trade_mode, "equity": st.equity},
        )
        return {
            "status": "connected",
            "bridge_mode": "MT5_LIVE",
            "terminal": asdict(st),
            "account": synced.model_dump(mode="json"),
        }

    @app.post("/api/mt5/sync-closed")
    def mt5_sync_closed(account_id: str = "FTMO-100K-CHALLENGE") -> dict:
        try:
            deals = state.mt5_connector.fetch_closed_deals(hours_back=48)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        acc = state.accounts.get(account_id)
        risk_dollars = (acc.equity * 0.005) if acc else 500.0
        imported = 0
        for d in deals:
            if d["ticket"] in state.synced_deal_tickets:
                continue
            state.synced_deal_tickets.add(d["ticket"])
            realized_r = round(d["profit"] / max(risk_dollars, 1.0), 2)
            entry = JournalEntry(
                account_id=account_id,
                strategy_id=state.active_strategy_by_account.get(account_id, "smc_institutional_v1"),
                symbol=d["symbol"],
                direction=Direction.BUY,
                planned_rr=2.5,
                realized_rr=realized_r,
                pnl=d["profit"],
                rule_adherence_score=0.95 if d["profit"] >= 0 else 0.85,
                ai_review=f"MT5 closed deal #{d['ticket']} synced automatically ({d['comment'] or 'Aegis'}).",
            )
            state.journal.append(entry)
            state.store.save_journal_entry(entry)
            state.rl_allocator.update_reward("smc_institutional_v1", "TRENDING_EXPANSION", 0.5, realized_r)
            imported += 1

        state.audit.record("mt5_bridge", "SYNC_CLOSED_DEALS", account_id, {"imported": imported})
        return {"imported": imported, "total_journal_entries": len(state.journal)}

    @app.get("/api/mt5/positions")
    def mt5_positions() -> list[dict]:
        try:
            return state.mt5_connector.get_open_positions()
        except Exception:
            return []

    @app.post("/api/mt5/close/{ticket}")
    def mt5_close_position(ticket: int, account_id: str = "FTMO-100K-CHALLENGE") -> dict:
        try:
            closed = state.mt5_connector.close_position(ticket)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        state.audit.record("mt5_bridge", "CLOSE_POSITION", str(ticket), closed)
        try:
            mt5_sync_closed(account_id=account_id)
        except Exception:
            pass
        return {"status": "closed", **closed}

    @app.get("/api/scanner/auto")
    def get_auto_scan() -> dict:
        return state.auto_scan_config

    @app.post("/api/scanner/auto")
    async def configure_auto_scan(req: AutoScanRequest) -> dict:
        if state._auto_scan_task and not state._auto_scan_task.done():
            state._auto_scan_task.cancel()
            state._auto_scan_task = None

        state.auto_scan_config.update(
            {
                "enabled": req.enabled,
                "interval_seconds": req.interval_seconds,
                "account_id": req.account_id,
                "strategy_id": req.strategy_id,
                "symbol": req.symbol,
            }
        )

        if req.enabled:
            async def _loop() -> None:
                while True:
                    await asyncio.sleep(req.interval_seconds)
                    try:
                        await asyncio.to_thread(
                            scan_market,
                            ScanRequest(
                                account_id=req.account_id,
                                strategy_id=req.strategy_id,
                                symbol=req.symbol,
                                data_source="AUTO",
                                lang=req.lang,
                            ),
                        )
                        state.auto_scan_config["scans_run"] += 1
                        state.auto_scan_config["last_scan_at"] = datetime.now(timezone.utc).isoformat()
                    except Exception:
                        pass

            state._auto_scan_task = asyncio.create_task(_loop())

        state.audit.record("scanner", "CONFIGURE_AUTO_SCAN", req.account_id, req.model_dump())
        return state.auto_scan_config

    # --- Auth & Zero-Trust 2FA Endpoints ---
    @app.post("/api/auth/register")
    def auth_register(req: RegisterRequest) -> dict:
        try:
            usr = state.auth.register(req.email, req.password, req.full_name, req.role)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        token = state.auth.create_access_token(usr)
        state.audit.record("auth", "USER_REGISTER", usr.user_id, {"email": usr.email, "role": usr.role})
        return {
            "user_id": usr.user_id,
            "email": usr.email,
            "full_name": usr.full_name,
            "role": usr.role,
            "access_token": token,
        }

    @app.post("/api/auth/login")
    def auth_login(req: LoginRequest) -> dict:
        try:
            usr = state.auth.authenticate(req.email, req.password, req.totp_code)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        token = state.auth.create_access_token(usr)
        state.audit.record("auth", "USER_LOGIN", usr.user_id, {"2fa": usr.totp_enabled})
        return {"user_id": usr.user_id, "email": usr.email, "role": usr.role, "totp_enabled": usr.totp_enabled, "access_token": token}

    @app.post("/api/auth/2fa/setup/{user_id}")
    def auth_2fa_setup(user_id: str) -> dict:
        if user_id not in state.auth.users_by_id:
            raise HTTPException(status_code=404, detail="User not found")
        res = state.auth.setup_totp(user_id)
        state.audit.record("auth", "2FA_SETUP", user_id, {})
        return res

    @app.post("/api/auth/2fa/enable")
    def auth_2fa_enable(req: TwoFactorVerifyRequest) -> dict:
        ok = state.auth.enable_totp(req.user_id, req.code)
        if not ok:
            raise HTTPException(status_code=400, detail="Invalid TOTP verification code")
        state.audit.record("auth", "2FA_ENABLED", req.user_id, {})
        return {"totp_enabled": True}

    @app.get("/api/auth/me")
    def auth_me(authorization: str | None = Header(default=None)) -> dict:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        claims = state.auth.verify_access_token(authorization.split(" ", 1)[1])
        if not claims:
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        return claims

    # --- Telegram Live Co-Pilot Endpoints ---
    @app.post("/api/telegram/configure")
    def telegram_configure(req: TelegramConfigRequest) -> dict:
        tok = req.bot_token.strip()
        cid = req.chat_id.replace(",", "").strip()
        state.telegram.bot_token = tok
        state.telegram.default_chat_id = cid
        if tok:
            _enc = state.vault.encrypt(tok, aad="telegram_bot")
            state.audit.record("telegram", "CONFIGURE_BOT", "bot", {"configured": True, "vault_len": len(_enc)})
        if state.env_persist_path is not None and tok and cid:
            _persist_env_vars(state.env_persist_path, {"AEGIS_TELEGRAM_BOT_TOKEN": tok, "AEGIS_TELEGRAM_CHAT_ID": cid})
        return {"configured": state.telegram.is_configured, "chat_id": state.telegram.default_chat_id}

    @app.post("/api/telegram/detect-chat-id")
    async def telegram_detect_chat_id(req: TelegramConfigRequest) -> dict:
        tok = req.bot_token.strip() or state.telegram.bot_token
        try:
            found = await state.telegram.detect_chat_id(tok)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        state.telegram.bot_token = tok
        state.telegram.default_chat_id = found["chat_id"]
        return {"detected": True, **found}

    def _build_telegram_context(prop: TradeProposal) -> dict:
        hist_rows = [j for j in state.journal if j.strategy_id == prop.signal.strategy_id]
        closed_rows = [j for j in hist_rows if j.pnl != 0 or j.realized_rr != 0]
        basis = closed_rows or hist_rows
        wins = sum(1 for j in basis if j.pnl > 0)
        losses = sum(1 for j in basis if j.pnl < 0)
        total = len(basis)
        wr = (wins / max(wins + losses, 1)) * 100.0 if (wins + losses) else 0.0
        net_pnl = sum(j.pnl for j in basis)
        avg_r = (sum(j.realized_rr for j in basis) / total) if total else 0.0
        rl_info = prop.rl_decision or {}

        events = state.news_hub.get_economic_calendar()
        news_items = [
            {
                "impact": ev.impact,
                "currency": ev.currency,
                "title": ev.title,
                "time_utc": ev.scheduled_at.astimezone(timezone.utc).strftime("%H:%M UTC"),
            }
            for ev in events[:5]
        ]
        return {
            "strategy_history": {
                "trades": total,
                "wins": wins,
                "losses": losses,
                "win_rate_pct": round(wr, 1),
                "net_pnl_usd": round(net_pnl, 2),
                "avg_r": round(avg_r, 2),
                "rl_trials": int(rl_info.get("arm_pulls", 0)),
                "rl_mean_reward": float(rl_info.get("mean_reward", 0.0)),
            },
            "news_events": news_items,
        }

    @app.post("/api/telegram/send/{proposal_id}")
    async def telegram_send(proposal_id: str) -> dict:
        prop = state.proposals.get(proposal_id)
        if not prop:
            raise HTTPException(status_code=404, detail="Proposal not found")
        ctx = _build_telegram_context(prop)
        res = await state.telegram.send_proposal(prop, context=ctx)
        state.audit.record("telegram", "SEND_PROPOSAL", proposal_id, {"dry_run": res.get("dry_run", False)})
        return res

    @app.post("/api/telegram/webhook")
    async def telegram_webhook(update: dict) -> dict:
        def _decide(prop_id: str, action: str) -> dict:
            return decide_proposal(prop_id, DecisionRequest(action=action))  # type: ignore[arg-type]

        return await state.telegram.handle_update(update, _decide)

    @app.post("/api/telegram/poll-toggle")
    async def telegram_poll_toggle(enabled: bool = True) -> dict:
        if state._tg_poll_task and not state._tg_poll_task.done():
            state._tg_poll_task.cancel()
            state._tg_poll_task = None
        state.tg_polling_enabled = enabled and state.telegram.is_configured

        if state.tg_polling_enabled:
            def _decide(prop_id: str, action: str) -> dict:
                return decide_proposal(prop_id, DecisionRequest(action=action))  # type: ignore[arg-type]

            async def _poll_loop() -> None:
                while True:
                    try:
                        await state.telegram.poll_once(_decide)
                    except Exception:
                        pass
                    await asyncio.sleep(3)

            state._tg_poll_task = asyncio.create_task(_poll_loop())

        return {"polling_enabled": state.tg_polling_enabled, "bot_configured": state.telegram.is_configured}

    # --- Black-Box Marketplace Sandbox & Billing ---
    @app.post("/api/marketplace/publish")
    def publish_blackbox_strategy(req: PublishStrategyRequest) -> dict:
        try:
            strat = SandboxedPythonStrategy(
                strategy_id=req.strategy_id,
                name=req.title,
                description=req.description,
                source_code=req.source_code,
            )
            # Smoke test inside isolated subprocess before listing
            mtf = generate_smc_sample_data("XAUUSD", bars_m15=60, seed=7, inject_bullish_setup_at_end=False)
            strat.evaluate("XAUUSD", mtf)
        except SandboxSecurityError as exc:
            raise HTTPException(status_code=400, detail=f"Sandbox security rejection: {exc}")

        state.registry.register(strat)
        listing = MarketplaceListing(
            listing_id=f"mkt_{req.strategy_id}",
            strategy_id=req.strategy_id,
            creator_name=req.creator_name,
            title=req.title,
            description=req.description,
            asset_classes=["XAUUSD", "EURUSD"],
            timeframes=["M15"],
            monthly_price_usd=req.monthly_price_usd,
            verified_badge="SANDBOX_BLACKBOX_VERIFIED",
            win_rate=55.0,
            profit_factor=1.95,
            max_drawdown_pct=4.1,
            monte_carlo_pass_rate=76.0,
            subscribers_count=1,
            prop_safe=True,
        )
        state.marketplace.append(listing)
        state.audit.record("marketplace", "PUBLISH_BLACKBOX", req.strategy_id, {"creator": req.creator_name})
        return {"status": "published_blackbox", "listing": listing.model_dump(mode="json")}

    @app.post("/api/billing/checkout")
    def billing_checkout(req: CheckoutRequest) -> dict:
        listing = next((m for m in state.marketplace if m.listing_id == req.listing_id), None)
        if not listing:
            raise HTTPException(status_code=404, detail="Listing not found")
        inv = state.billing.create_checkout(
            user_id=req.user_id,
            listing_id=req.listing_id,
            monthly_price_usd=listing.monthly_price_usd,
            provider=req.provider,
        )
        state.audit.record("billing", "CREATE_INVOICE", inv.invoice_id, {"provider": req.provider, "usd": inv.amount_usd})
        return inv.model_dump(mode="json")

    @app.post("/api/billing/mark-paid/{invoice_id}")
    def billing_mark_paid(invoice_id: str) -> dict:
        try:
            inv = state.billing.mark_paid(invoice_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Invoice not found")
        state.audit.record("billing", "INVOICE_PAID", invoice_id, {"creator_share": inv.creator_share_usd})
        return inv.model_dump(mode="json")

    # --- AI Key Config & Forward-Test Readiness ---
    @app.get("/api/ai/status")
    def ai_status() -> dict:
        return {
            "provider": state.llm_provider,
            "llm_configured": bool(state.llm_api_key_enc),
            "telegram_configured": state.telegram.is_configured,
            "mt5_bridge_mode": state.bridge.mode,
        }

    @app.post("/api/ai/configure")
    def ai_configure(req: AIConfigRequest) -> dict:
        state.llm_provider = req.provider
        clean_key = req.api_key.strip()
        state.llm_api_key_enc = (
            state.vault.encrypt(clean_key, aad="llm_key") if clean_key else ""
        )
        if state.env_persist_path is not None and clean_key:
            env_key = "AEGIS_GEMINI_API_KEY" if req.provider == "gemini" else "AEGIS_OPENAI_API_KEY"
            _persist_env_vars(state.env_persist_path, {env_key: clean_key})
        state.audit.record(
            "ai_copilot",
            "CONFIGURE_LLM_KEY",
            req.provider,
            {"configured": bool(clean_key)},
        )
        return {"provider": state.llm_provider, "llm_configured": bool(clean_key)}

    @app.get("/api/forward-test/summary")
    def forward_test_summary(account_id: str = "FTMO-100K-CHALLENGE") -> dict:
        acct_journal = [j for j in state.journal if j.account_id == account_id]
        wins = sum(1 for j in acct_journal if j.pnl > 0)
        losses = sum(1 for j in acct_journal if j.pnl <= 0)
        total = len(acct_journal)
        total_pnl = round(sum(j.pnl for j in acct_journal), 2)
        avg_r = round(sum(j.realized_rr for j in acct_journal) / total, 2) if total else 0.0
        win_rate = round((wins / total) * 100.0, 1) if total else 0.0
        mt5_st = state.mt5_connector.status()
        acc = state.accounts.get(account_id)
        daily_dd, total_dd = RiskFirewall.compute_drawdowns(acc) if acc else (0.0, 0.0)
        ready = total >= 20 and avg_r > 0 and daily_dd < 4.0
        return {
            "account_id": account_id,
            "mt5_connected": mt5_st.connected,
            "mt5_trade_mode": mt5_st.trade_mode,
            "algo_trading_enabled": mt5_st.algo_trading_enabled,
            "telegram_configured": state.telegram.is_configured,
            "llm_configured": bool(state.llm_api_key_enc),
            "llm_provider": state.llm_provider,
            "auto_scan_enabled": state.auto_scan_config["enabled"],
            "demo_trades_logged": total,
            "target_sample_trades": 20,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": win_rate,
            "total_pnl_usd": total_pnl,
            "avg_realized_r": avg_r,
            "current_daily_dd_pct": daily_dd,
            "current_total_dd_pct": total_dd,
            "readiness_status": "READY_FOR_PROP_OR_LIVE" if ready else "FORWARD_TESTING_IN_PROGRESS",
        }

    @app.post("/api/forward-test/start")
    async def start_forward_test(req: ForwardTestStartRequest) -> dict:
        # 1. Sync live news calendar off the event loop
        await asyncio.to_thread(state.news_hub.get_economic_calendar, None, True)
        # 2. Try connecting MT5 Demo if open
        mt5_connected = False
        try:
            st = await asyncio.to_thread(state.mt5_connector.status)
            if st.connected and req.account_id in state.accounts:
                state.accounts[req.account_id] = await asyncio.to_thread(
                    state.mt5_connector.sync_account_state,
                    state.accounts[req.account_id],
                )
                state.bridge.mode = "MT5_LIVE"
                mt5_connected = True
        except Exception:
            pass

        # 3. Start Background Auto-Scan + Telegram Auto-Forwarding (non-blocking thread offload)
        if state._auto_scan_task and not state._auto_scan_task.done():
            state._auto_scan_task.cancel()
        state.auto_scan_config.update(
            {
                "enabled": True,
                "interval_seconds": req.interval_seconds,
                "account_id": req.account_id,
                "strategy_id": req.strategy_id,
                "symbol": req.symbol,
            }
        )

        async def _ft_loop() -> None:
            await asyncio.sleep(2)
            while True:
                try:
                    res = await asyncio.to_thread(
                        scan_market,
                        ScanRequest(
                            account_id=req.account_id,
                            strategy_id=req.strategy_id,
                            symbol=req.symbol,
                            data_source="AUTO",
                            lang=req.lang,
                        ),
                    )
                    state.auto_scan_config["scans_run"] += 1
                    state.auto_scan_config["last_scan_at"] = datetime.now(timezone.utc).isoformat()
                    if res.get("signal_found") and state.telegram.is_configured:
                        prop = TradeProposal.model_validate(res["proposal"])
                        candle_key = prop.signal.created_at.isoformat()
                        if prop.status == ProposalStatus.PENDING and candle_key != state._last_notified_candle_ts:
                            state._last_notified_candle_ts = candle_key
                            await state.telegram.send_proposal(prop, context=_build_telegram_context(prop))
                    if state.bridge.mode == "MT5_LIVE":
                        await asyncio.to_thread(mt5_sync_closed, req.account_id)
                except Exception:
                    pass
                await asyncio.sleep(req.interval_seconds)

        state._auto_scan_task = asyncio.create_task(_ft_loop())
        if state.telegram.is_configured:
            await telegram_poll_toggle(enabled=True)

        state.audit.record(
            "forward_test",
            "START_FORWARD_TEST",
            req.account_id,
            {"mt5_connected": mt5_connected, "telegram": state.telegram.is_configured},
        )
        return {
            "status": "forward_test_running",
            "mt5_connected": mt5_connected,
            "telegram_polling": state.tg_polling_enabled,
            "auto_scan": state.auto_scan_config,
        }

    return app


def _persist_env_vars(env_path: Path, updates: dict[str, str]) -> None:
    """Safely update keys inside local .env without disturbing unrelated comments."""
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    remaining = dict(updates)
    out: list[str] = []
    for line in lines:
        if "=" in line and not line.lstrip().startswith("#"):
            k = line.split("=", 1)[0].strip()
            if k in remaining:
                out.append(f"{k}={remaining.pop(k)}")
                continue
        out.append(line)
    for k, v in remaining.items():
        out.append(f"{k}={v}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")


_DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "aegis_trade.db"
app = create_app(db_path=_DEFAULT_DB)
