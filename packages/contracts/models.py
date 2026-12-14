from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Timeframe(str, Enum):
    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"


class Direction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class AccountType(str, Enum):
    PERSONAL_LIVE = "PERSONAL_LIVE"
    PROP_CHALLENGE = "PROP_CHALLENGE"
    PROP_FUNDED = "PROP_FUNDED"


class ExecutionMode(str, Enum):
    COPILOT = "COPILOT"       # Human approval required for every trade
    SEMI_AUTO = "SEMI_AUTO"   # Auto above high confidence; asks human on news/caution
    FULL_AUTO = "FULL_AUTO"   # Autonomous inside hard Risk Firewall bounds


class ProposalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    HALF_RISK = "HALF_RISK"
    REJECTED = "REJECTED"
    BLOCKED = "BLOCKED"
    EXPIRED = "EXPIRED"
    EXECUTED = "EXECUTED"


class Candle(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    spread_points: float = 0.0


class EconomicEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    currency: str
    title: str
    impact: str  # HIGH | MEDIUM | LOW
    scheduled_at: datetime


class PropRuleProfile(BaseModel):
    profile_name: str
    max_daily_loss_pct: float = 5.0
    soft_daily_lock_pct: float = 3.2
    hard_daily_kill_pct: float = 4.2
    max_total_loss_pct: float = 10.0
    trailing_drawdown: bool = False
    profit_target_pct: float = 10.0
    news_lock_minutes: int = 15
    allow_news_trading: bool = False
    allow_weekend_hold: bool = False
    max_concurrent_trades: int = 3
    max_total_open_risk_pct: float = 2.0
    max_risk_per_trade_pct: float = 1.0
    min_trade_interval_seconds: int = 120
    tilt_loss_streak_limit: int = 2
    tilt_risk_multiplier: float = 0.5
    max_spread_pips: float = 4.5
    max_trades_per_day: int = 10
    win_streak_step_away: int | None = None

    @classmethod
    def ftmo_standard(cls) -> PropRuleProfile:
        return cls(
            profile_name="FTMO 2-Step Standard",
            max_daily_loss_pct=5.0,
            soft_daily_lock_pct=3.2,
            hard_daily_kill_pct=4.2,
            max_total_loss_pct=10.0,
            trailing_drawdown=False,
            profit_target_pct=10.0,
            news_lock_minutes=15,
            allow_news_trading=False,
            allow_weekend_hold=False,
        )

    @classmethod
    def ftmo_swing(cls) -> PropRuleProfile:
        return cls(
            profile_name="FTMO Swing",
            max_daily_loss_pct=5.0,
            soft_daily_lock_pct=3.5,
            hard_daily_kill_pct=4.3,
            max_total_loss_pct=10.0,
            trailing_drawdown=False,
            profit_target_pct=10.0,
            news_lock_minutes=0,
            allow_news_trading=True,
            allow_weekend_hold=True,
        )

    @classmethod
    def fundednext_stellar(cls) -> PropRuleProfile:
        return cls(
            profile_name="FundedNext Stellar 1-Step",
            max_daily_loss_pct=3.0,
            soft_daily_lock_pct=2.0,
            hard_daily_kill_pct=2.5,
            max_total_loss_pct=6.0,
            trailing_drawdown=True,
            profit_target_pct=10.0,
            news_lock_minutes=10,
            allow_news_trading=False,
        )

    @classmethod
    def personal_live(cls) -> PropRuleProfile:
        return cls(
            profile_name="Personal Live Growth",
            max_daily_loss_pct=4.0,
            soft_daily_lock_pct=3.0,
            hard_daily_kill_pct=3.8,
            max_total_loss_pct=15.0,
            trailing_drawdown=False,
            profit_target_pct=0.0,
            news_lock_minutes=10,
            allow_news_trading=False,
            allow_weekend_hold=True,
            max_concurrent_trades=4,
            max_total_open_risk_pct=3.0,
        )

    @classmethod
    def nlm_prop_discipline(cls) -> PropRuleProfile:
        """Trade Insight Module 13 Discipline + Prop Firm 5%/10% Shield."""
        return cls(
            profile_name="NLM Module 13 + Prop Shield",
            max_daily_loss_pct=5.0,
            soft_daily_lock_pct=3.2,
            hard_daily_kill_pct=4.2,
            max_total_loss_pct=10.0,
            trailing_drawdown=False,
            profit_target_pct=10.0,
            news_lock_minutes=15,
            allow_news_trading=False,
            allow_weekend_hold=False,
            max_concurrent_trades=2,
            max_total_open_risk_pct=2.0,
            max_risk_per_trade_pct=1.0,
            tilt_loss_streak_limit=3,
            max_trades_per_day=3,
            win_streak_step_away=3,
        )


class OpenPosition(BaseModel):
    position_id: str
    symbol: str
    direction: Direction
    volume_lots: float
    entry_price: float
    stop_loss: float
    take_profit: float | None = None
    risk_pct: float = 0.5
    open_pnl: float = 0.0
    magic_number: int = 1001
    strategy_id: str = "smc_institutional_v1"
    opened_at: datetime = Field(default_factory=utc_now)


class AccountState(BaseModel):
    account_id: str
    broker: str = "MetaTrader5"
    account_type: AccountType = AccountType.PROP_CHALLENGE
    currency: str = "USD"
    initial_balance: float = 100_000.0
    balance: float = 100_000.0
    equity: float = 100_000.0
    day_start_balance: float = 100_000.0
    day_start_equity: float = 100_000.0
    high_water_mark: float = 100_000.0
    open_positions: list[OpenPosition] = Field(default_factory=list)
    consecutive_losses: int = 0
    consecutive_wins: int = 0
    daily_trades_count: int = 0
    last_trade_at: datetime | None = None
    execution_mode: ExecutionMode = ExecutionMode.COPILOT
    prop_rules: PropRuleProfile = Field(default_factory=PropRuleProfile.ftmo_standard)


class SignalProposal(BaseModel):
    signal_id: str = Field(default_factory=lambda: f"sig_{uuid4().hex[:12]}")
    strategy_id: str
    strategy_version: str = "1.0.0"
    symbol: str
    direction: Direction
    entry_type: str = "MARKET"  # MARKET | LIMIT
    entry_price: float
    stop_loss: float
    take_profits: list[float]
    invalidation_rule: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    regime_tag: str = "TRENDING"
    reason_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class AgentReport(BaseModel):
    agent_name: str
    verdict: str  # PASS | CAUTION | VETO
    score: float = Field(ge=0.0, le=1.0)
    summary: str
    flags: list[str] = Field(default_factory=list)


class TradeProposal(BaseModel):
    proposal_id: str = Field(default_factory=lambda: f"prop_{uuid4().hex[:12]}")
    account_id: str
    signal: SignalProposal
    agent_reports: list[AgentReport] = Field(default_factory=list)
    combined_score: float = 0.0
    recommended_risk_pct: float = 0.5
    calculated_lots: float = 0.0
    status: ProposalStatus = ProposalStatus.PENDING
    block_reason: str | None = None
    ai_narrative: str = ""
    xai_explanation: dict[str, Any] | None = None
    rl_decision: dict[str, Any] | None = None
    decision_why: list[str] = Field(default_factory=list)
    chart_svg: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime | None = None


class TradeIntent(BaseModel):
    intent_id: str = Field(default_factory=lambda: f"int_{uuid4().hex[:12]}")
    proposal_id: str
    account_id: str
    strategy_id: str
    symbol: str
    direction: Direction
    order_type: str = "MARKET"
    volume_lots: float
    entry_price: float
    stop_loss: float
    take_profit: float
    magic_number: int = 7701
    nonce: str = Field(default_factory=lambda: uuid4().hex)
    issued_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    max_lot_bound: float = 5.0
    signature: str = ""


class ExecutionReport(BaseModel):
    execution_id: str = Field(default_factory=lambda: f"exec_{uuid4().hex[:12]}")
    intent_id: str
    proposal_id: str
    account_id: str
    strategy_id: str
    symbol: str
    direction: Direction
    volume_lots: float
    broker_ticket: str
    status: str  # FILLED | CLOSED | REJECTED
    fill_price: float
    stop_loss: float
    take_profit: float
    slippage_pips: float = 0.0
    executed_at: datetime = Field(default_factory=utc_now)
    exit_price: float | None = None
    exit_reason: str | None = None
    pnl: float = 0.0


class JournalEntry(BaseModel):
    entry_id: str = Field(default_factory=lambda: f"jrn_{uuid4().hex[:12]}")
    account_id: str
    strategy_id: str
    symbol: str
    direction: Direction
    planned_rr: float
    realized_rr: float
    pnl: float
    rule_adherence_score: float
    mistakes: list[str] = Field(default_factory=list)
    ai_review: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class MarketplaceListing(BaseModel):
    listing_id: str
    strategy_id: str
    creator_name: str
    title: str
    description: str
    asset_classes: list[str]
    timeframes: list[str]
    monthly_price_usd: float
    verified_badge: str  # BROKER_LIVE_VERIFIED | DEMO_VERIFIED
    win_rate: float
    profit_factor: float
    max_drawdown_pct: float
    monte_carlo_pass_rate: float
    subscribers_count: int
    prop_safe: bool = True
