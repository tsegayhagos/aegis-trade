from __future__ import annotations

from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from bridges.mt5_ea.local_bridge import LocalMT5Bridge
from packages.contracts.models import (
    AccountState,
    Direction,
    EconomicEvent,
    PropRuleProfile,
    SignalProposal,
    Timeframe,
)
from packages.contracts.security import (
    AuditLedger,
    IntentCrypto,
    SecretVault,
    TwoFactorAuth,
)
from services.ai_copilot.copilot import AgenticCoPilot, compile_nl_to_smc_config
from services.api_gateway.app import create_app
from services.backtest_lab.engine import BacktestConfig, BacktestEngine, MonteCarloSimulator
from services.risk_firewall.firewall import RiskFirewall
from services.strategy_engine.base import generate_smc_sample_data
from services.strategy_engine.smc_strategy import InstitutionalSMCStrategy


def test_security_crypto_vault_audit_and_2fa() -> None:
    crypto = IntentCrypto()
    vault = SecretVault()
    ledger = AuditLedger()

    encrypted = vault.encrypt("secret-broker-key", aad="user_1")
    assert encrypted != "secret-broker-key"
    assert vault.decrypt(encrypted, aad="user_1") == "secret-broker-key"

    ledger.record("user", "LOGIN", "acct_1", {"ip": "10.0.0.1"})
    ledger.record("firewall", "SIGN_INTENT", "int_1", {"lots": 0.5})
    assert ledger.verify_chain() is True

    # Tampering check
    ledger._entries[0].action = "TAMPERED"
    assert ledger.verify_chain() is False

    secret = TwoFactorAuth.generate_secret()
    code = TwoFactorAuth.current_code(secret)
    assert TwoFactorAuth.verify_code(secret, code) is True
    assert TwoFactorAuth.verify_code(secret, "000000") is False


def test_smc_strategy_detects_liquidity_sweep_bos_fvg_setup() -> None:
    mtf = generate_smc_sample_data(
        symbol="XAUUSD", bars_m15=240, seed=42, inject_bullish_setup_at_end=True
    )
    strat = InstitutionalSMCStrategy()
    signal = strat.evaluate("XAUUSD", mtf)
    assert signal is not None
    assert signal.direction == Direction.BUY
    assert signal.stop_loss < signal.entry_price
    assert signal.take_profits[0] > signal.entry_price
    assert any("SWEEP_SSL" in t for t in signal.reason_tags)
    assert any("POI_" in t for t in signal.reason_tags)


def test_prop_firewall_blocks_drawdown_red_news_and_naked_sl() -> None:
    fw = RiskFirewall()
    now = datetime(2026, 1, 9, 12, 20, tzinfo=timezone.utc)
    valid_sig = SignalProposal(
        strategy_id="smc_institutional_v1",
        symbol="XAUUSD",
        direction=Direction.BUY,
        entry_price=2650.0,
        stop_loss=2640.0,
        take_profits=[2665.0, 2680.0],
        invalidation_rule="Below 2640",
        confidence_score=0.82,
    )

    # 1. Hard Kill-Switch when daily loss exceeds 4.2%
    breached_acct = AccountState(
        account_id="prop_1",
        initial_balance=100_000.0,
        balance=100_000.0,
        equity=95_500.0,
        day_start_balance=100_000.0,
        day_start_equity=100_000.0,
        prop_rules=PropRuleProfile.ftmo_standard(),
    )
    res_kill = fw.evaluate(breached_acct, valid_sig, now=now)
    assert res_kill.allowed is False
    assert res_kill.kill_switch_triggered is True

    # 2. High-impact USD news lock within 15 minutes
    healthy_acct = AccountState(
        account_id="prop_1",
        initial_balance=100_000.0,
        balance=100_000.0,
        equity=100_000.0,
        day_start_balance=100_000.0,
        day_start_equity=100_000.0,
        prop_rules=PropRuleProfile.ftmo_standard(),
    )
    nfp = EconomicEvent(
        currency="USD",
        title="US NFP",
        impact="HIGH",
        scheduled_at=now + timedelta(minutes=8),
    )
    res_news = fw.evaluate(healthy_acct, valid_sig, events=[nfp], now=now)
    assert res_news.allowed is False
    assert any("RED_NEWS_LOCK" in r for r in res_news.reasons)

    # 3. Clean window passes & sizes exact lots (0.5% of $100k = $500; $10 SL * 100 = $1000/lot -> 0.50 lots)
    res_ok = fw.evaluate(healthy_acct, valid_sig, requested_risk_pct=0.5, now=now)
    assert res_ok.allowed is True
    assert res_ok.calculated_lots == 0.5


def test_mt5_bridge_enforces_signature_replay_and_lot_bounds() -> None:
    crypto = IntentCrypto()
    fw = RiskFirewall(crypto=crypto)
    bridge = LocalMT5Bridge(server_public_key_b64=crypto.public_key_b64, local_hard_max_lot=2.0)
    acct = AccountState(account_id="prop_1", prop_rules=PropRuleProfile.ftmo_standard())
    sig = SignalProposal(
        strategy_id="smc_institutional_v1",
        symbol="XAUUSD",
        direction=Direction.BUY,
        entry_price=2650.0,
        stop_loss=2640.0,
        take_profits=[2665.0, 2680.0],
        invalidation_rule="Below 2640",
        confidence_score=0.82,
    )
    intent = fw.build_signed_intent("prop_123", acct, sig, volume_lots=0.5, ttl_seconds=60)

    # Tampered intent fails Ed25519 check
    tampered = intent.model_copy(update={"volume_lots": 4.9})
    assert bridge.verify_and_execute(tampered).accepted is False

    # Valid intent executes once, then replay is rejected
    first = bridge.verify_and_execute(intent)
    assert first.accepted is True
    assert first.execution is not None
    replay = bridge.verify_and_execute(intent)
    assert replay.accepted is False
    assert replay.reason == "NONCE_REPLAY_DETECTED"


def test_backtest_and_monte_carlo_simulator() -> None:
    mtf = generate_smc_sample_data(
        symbol="XAUUSD", bars_m15=480, seed=42, inject_bullish_setup_at_end=True
    )
    bt = BacktestEngine().run(
        InstitutionalSMCStrategy(), mtf, BacktestConfig(symbol="XAUUSD", risk_per_trade_pct=0.5)
    )
    assert bt.total_trades >= 1
    assert len(bt.equity_curve) >= 2

    mc = MonteCarloSimulator().simulate_prop_challenge(
        r_multiples=[2.0, -1.0, 2.5, -1.0, 1.8],
        profile=PropRuleProfile.ftmo_standard(),
        risk_per_trade_pct=0.5,
        simulations=500,
    )
    assert mc.simulations == 500
    assert mc.pass_probability_pct > 50.0


def test_end_to_end_api_scan_approve_execute_and_audit() -> None:
    app = create_app()
    client = TestClient(app)

    ui = client.get("/")
    assert ui.status_code == 200
    assert "AegisTrade" in ui.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["audit_chain_valid"] is True

    # 1. Scan produces an SMC proposal with SVG chart and 4-agent reports
    scan = client.post(
        "/api/scanner/scan",
        json={
            "account_id": "FTMO-100K-CHALLENGE",
            "strategy_id": "smc_institutional_v1",
            "symbol": "XAUUSD",
            "requested_risk_pct": 0.5,
            "lang": "am",
        },
    )
    assert scan.status_code == 200
    payload = scan.json()
    assert payload["signal_found"] is True
    prop = payload["proposal"]
    assert prop["status"] == "PENDING"
    assert "<svg" in prop["chart_svg"]
    assert len(prop["agent_reports"]) == 4

    # 2. Approve with HALF_RISK -> signs Ed25519 intent -> executes on local MT5 bridge
    dec = client.post(
        f"/api/proposals/{prop['proposal_id']}/decide",
        json={"action": "HALF_RISK"},
    )
    assert dec.status_code == 200
    assert dec.json()["status"] == "EXECUTED"
    assert dec.json()["execution"]["broker_ticket"].startswith("MT5-")

    # 3. Red news simulation blocks proposal cleanly
    blocked_scan = client.post(
        "/api/scanner/scan",
        json={
            "account_id": "FTMO-100K-CHALLENGE",
            "strategy_id": "smc_institutional_v1",
            "symbol": "XAUUSD",
            "simulate_red_news": True,
        },
    )
    assert blocked_scan.json()["proposal"]["status"] == "BLOCKED"

    # 4. NL Compiler + Backtest + Marketplace subscribe endpoints
    nl = client.post("/api/strategies/compile-nl", json={"prompt": "24/7 no red news 1:3"})
    assert nl.status_code == 200
    assert nl.json()["compiled_config"]["tp2_rr"] == 3.0

    bt = client.post("/api/backtest/run", json={"strategy_id": "smc_institutional_v1", "simulations": 200})
    assert bt.status_code == 200
    assert "monte_carlo" in bt.json()

    sub = client.post("/api/marketplace/mkt_london_breakout/subscribe?account_id=FTMO-100K-CHALLENGE")
    assert sub.status_code == 200
    assert sub.json()["active_strategy_id"] == "session_breakout_v1"

    audit = client.get("/api/audit").json()
    assert audit["chain_valid"] is True


def test_phase2_xai_rl_whatif_news_and_tradingview_webhook() -> None:
    app = create_app()
    client = TestClient(app)

    # 1. Calibrate XAI Meta-Labeler on backtest outcomes
    cal = client.post("/api/xai/calibrate")
    assert cal.status_code == 200
    assert cal.json()["calibrated"] == 1.0

    # 2. Scan with RL Auto Risk -> verify XAI explanation, RL Bandit decision & 5-layer Why
    scan = client.post(
        "/api/scanner/scan",
        json={"account_id": "FTMO-100K-CHALLENGE", "strategy_id": "smc_institutional_v1", "lang": "am"},
    )
    assert scan.status_code == 200
    prop = scan.json()["proposal"]
    assert prop["xai_explanation"] is not None
    assert len(prop["xai_explanation"]["top_drivers"]) >= 3
    assert prop["rl_decision"] is not None
    assert len(prop["decision_why"]) == 5

    # 3. Online RL feedback update
    fb = client.post(
        "/api/rl/feedback",
        json={"strategy_id": "smc_institutional_v1", "regime": "TRENDING_EXPANSION", "risk_pct": 0.5, "realized_r": 2.5},
    )
    assert fb.status_code == 200
    assert fb.json()["status"] == "updated"

    # 4. What-If Counterfactual Comparison Lab
    wi = client.post(
        "/api/whatif/compare",
        json={"symbol": "XAUUSD", "baseline_risk_pct": 0.5, "whatif_risk_pct": 1.0},
    )
    assert wi.status_code == 200
    assert "pass_prob_delta_pct" in wi.json()
    assert "verdict_am" in wi.json()

    # 5. News Calendar + TradingView Webhook Ingestion
    news = client.get("/api/news?live=false")
    assert news.status_code == 200
    assert len(news.json()) >= 1

    tv_bad = client.post(
        "/api/webhooks/tradingview",
        json={"passphrase": "wrong", "direction": "BUY", "entry_price": 2650.0, "stop_loss": 2640.0, "take_profits": [2670.0]},
    )
    assert tv_bad.status_code == 401

    tv_ok = client.post(
        "/api/webhooks/tradingview",
        json={
            "passphrase": "aegis_tv_secret_2026",
            "symbol": "XAUUSD",
            "direction": "BUY",
            "entry_price": 2650.0,
            "stop_loss": 2640.0,
            "take_profits": [2665.0, 2680.0],
        },
    )
    assert tv_ok.status_code == 200
    assert tv_ok.json()["proposal"]["xai_explanation"] is not None


class _FakeMT5:
    TIMEFRAME_M15 = 15
    TIMEFRAME_H1 = 16385
    TIMEFRAME_H4 = 16388
    ORDER_FILLING_IOC = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE = 10009
    DEAL_ENTRY_OUT = 1

    def __init__(self, trade_mode: int = 0, trade_allowed: bool = True) -> None:
        self._trade_mode = trade_mode
        self._trade_allowed = trade_allowed

    def initialize(self) -> bool:
        return True

    def last_error(self) -> tuple[int, str]:
        return (1, "Success")

    def account_info(self):
        return type("Acct", (), {"login": 116875602, "server": "MetaQuotes-Demo", "currency": "USD", "balance": 100000.0, "equity": 100000.0, "profit": 0.0, "trade_mode": self._trade_mode})()

    def terminal_info(self):
        return type("Term", (), {"trade_allowed": self._trade_allowed})()

    def symbol_info(self, sym: str):
        if sym == "XAUUSD":
            return type("Sym", (), {"digits": 2, "point": 0.01, "filling_mode": 2})()
        return None

    def symbol_select(self, sym: str, enable: bool) -> bool:
        return sym == "XAUUSD"

    def symbol_info_tick(self, sym: str):
        return type("Tick", (), {"bid": 3766.0, "ask": 3766.2})()

    def copy_rates_from_pos(self, sym: str, tf: int, start: int, count: int):
        base_ts = 1796780000
        return [
            {"time": base_ts + i * 900, "open": 3760.0, "high": 3767.0, "low": 3758.0, "close": 3765.0, "tick_volume": 1200, "spread": 19}
            for i in range(min(count, 60))
        ]

    def positions_get(self, ticket: int | None = None):
        pos = type(
            "Pos",
            (),
            {
                "ticket": 998877,
                "symbol": "XAUUSD",
                "type": 0,
                "volume": 0.5,
                "price_open": 3766.2,
                "price_current": 3772.0,
                "sl": 3756.0,
                "tp": 3781.5,
                "profit": 290.0,
                "magic": 7701,
                "comment": "Aegis:smc",
                "time": 1796793000,
            },
        )()
        if ticket is not None and ticket != 998877:
            return []
        return [pos] if self._trade_allowed else []

    def order_send(self, req: dict):
        return type("Res", (), {"retcode": 10009, "order": 998877, "price": req["price"], "comment": "ok"})()

    def history_deals_get(self, start, end):
        return [
            type("Deal", (), {"ticket": 554433, "order": 998877, "symbol": "XAUUSD", "volume": 0.5, "price": 3781.0, "profit": 750.0, "magic": 7701, "comment": "Aegis:smc", "entry": 1, "time": 1796793000})()
        ]


def test_mt5_live_connector_safety_and_api_integration() -> None:
    from bridges.mt5_ea.mt5_live import MT5LiveConnector

    # 1. Safety: Real-money account blocked by default
    real_conn = MT5LiveConnector(mt5_module=_FakeMT5(trade_mode=2, trade_allowed=True))
    crypto = IntentCrypto()
    fw = RiskFirewall(crypto=crypto)
    acct = AccountState(account_id="FTMO-100K-CHALLENGE")
    sig = SignalProposal(
        strategy_id="smc_institutional_v1",
        symbol="XAUUSD",
        direction=Direction.BUY,
        entry_price=3766.2,
        stop_loss=3756.0,
        take_profits=[3781.5, 3796.8],
        invalidation_rule="Below 3756",
        confidence_score=0.82,
    )
    intent = fw.build_signed_intent("prop_mt5", acct, sig, volume_lots=0.5)
    bridge_real = LocalMT5Bridge(crypto.public_key_b64, mode="MT5_LIVE", mt5_connector=real_conn)
    res_real = bridge_real.verify_and_execute(intent)
    assert res_real.accepted is False
    assert "SAFETY_BLOCK" in res_real.reason

    # 2. Safety: Algo Trading OFF blocked clearly
    off_conn = MT5LiveConnector(mt5_module=_FakeMT5(trade_mode=0, trade_allowed=False))
    bridge_off = LocalMT5Bridge(crypto.public_key_b64, mode="MT5_LIVE", mt5_connector=off_conn)
    intent2 = fw.build_signed_intent("prop_mt5_2", acct, sig, volume_lots=0.5)
    res_off = bridge_off.verify_and_execute(intent2)
    assert res_off.accepted is False
    assert "MT5_ALGO_TRADING_OFF" in res_off.reason

    # 3. Demo account with Algo ON executes & fetches live candles + syncs closed deals via API
    app = create_app()
    demo_conn = MT5LiveConnector(mt5_module=_FakeMT5(trade_mode=0, trade_allowed=True))
    app.state.platform.mt5_connector = demo_conn
    app.state.platform.bridge.mt5_connector = demo_conn
    client = TestClient(app)

    conn_resp = client.post("/api/mt5/connect", json={"mode": "MT5_LIVE", "account_id": "FTMO-100K-CHALLENGE"})
    assert conn_resp.status_code == 200
    assert conn_resp.json()["bridge_mode"] == "MT5_LIVE"

    sync_resp = client.post("/api/mt5/sync-closed?account_id=FTMO-100K-CHALLENGE")
    assert sync_resp.status_code == 200
    assert sync_resp.json()["imported"] == 1

    intent3 = fw.build_signed_intent(
        "prop_mt5_3", acct, sig, volume_lots=0.5
    )
    # Sign with app's own crypto for app.state.platform.bridge
    app_intent = app.state.platform.firewall.build_signed_intent("prop_mt5_3", acct, sig, volume_lots=0.5)
    res_ok = app.state.platform.bridge.verify_and_execute(app_intent)
    assert res_ok.accepted is True
    assert res_ok.execution is not None
    assert res_ok.execution.broker_ticket == "MT5-998877"


def test_phase4_auth_2fa_telegram_blackbox_sandbox_and_billing() -> None:
    from packages.contracts.security import TwoFactorAuth

    app = create_app()
    client = TestClient(app)

    # 1. Register user, verify Bearer token, setup & enable TOTP 2FA
    reg = client.post(
        "/api/auth/register",
        json={"email": "trader@aegis.io", "password": "StrongPassword!99", "full_name": "Aegis Trader", "role": "CREATOR"},
    )
    assert reg.status_code == 200
    uid = reg.json()["user_id"]
    token = reg.json()["access_token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "trader@aegis.io"

    setup = client.post(f"/api/auth/2fa/setup/{uid}")
    assert setup.status_code == 200
    totp_code = TwoFactorAuth.current_code(setup.json()["secret"])
    en = client.post("/api/auth/2fa/enable", json={"user_id": uid, "code": totp_code})
    assert en.status_code == 200
    assert en.json()["totp_enabled"] is True

    # 2. Black-Box Sandbox rejects malicious OS import, accepts safe strategy
    malicious = client.post(
        "/api/marketplace/publish",
        json={
            "strategy_id": "evil_strat",
            "creator_name": "Attacker",
            "title": "Evil",
            "description": "Tries OS access",
            "source_code": "import os\ndef evaluate_bar(candles, symbol):\n    return None",
        },
    )
    assert malicious.status_code == 400
    assert "Forbidden import" in malicious.json()["detail"]

    safe_code = (
        "def evaluate_bar(candles, symbol):\n"
        "    c = candles[-1]\n"
        "    return {'direction': 'BUY', 'entry_price': c['close'], 'stop_loss': c['close'] - 10.0, 'take_profits': [c['close'] + 25.0]}\n"
    )
    pub = client.post(
        "/api/marketplace/publish",
        json={
            "strategy_id": "creator_alpha_v1",
            "creator_name": "Addis Quant",
            "title": "Addis Black-Box Alpha",
            "description": "Safe isolated strategy",
            "monthly_price_usd": 50.0,
            "source_code": safe_code,
        },
    )
    assert pub.status_code == 200
    assert pub.json()["status"] == "published_blackbox"

    # 3. Billing checkout (Paddle / USDT / Chapa) & 80/20 split
    inv = client.post(
        "/api/billing/checkout",
        json={"user_id": uid, "listing_id": "mkt_creator_alpha_v1", "provider": "USDT_TRC20"},
    )
    assert inv.status_code == 200
    paid = client.post(f"/api/billing/mark-paid/{inv.json()['invoice_id']}")
    assert paid.status_code == 200
    assert paid.json()["creator_share_usd"] == 40.0
    assert paid.json()["platform_fee_usd"] == 10.0

    # 4. Telegram callback webhook executes PENDING proposal when approved
    scan = client.post("/api/scanner/scan", json={"account_id": "FTMO-100K-CHALLENGE", "strategy_id": "smc_institutional_v1"})
    prop_id = scan.json()["proposal"]["proposal_id"]
    tg_send = client.post(f"/api/telegram/send/{prop_id}")
    assert tg_send.status_code == 200
    assert tg_send.json()["dry_run"] is True

    cb = client.post(
        "/api/telegram/webhook",
        json={"callback_query": {"id": "cb_1", "data": f"APPROVE:{prop_id}", "message": {"chat": {"id": "12345"}}}},
    )
    assert cb.status_code == 200
    assert cb.json()["handled"] is True
    assert cb.json()["result"]["status"] == "EXECUTED"


def test_phase5_visual_builder_vision_correlation_and_infra() -> None:
    from pathlib import Path
    from packages.contracts.models import OpenPosition

    app = create_app()
    client = TestClient(app)

    # 1. Visual No-Code Block Builder registers and scans cleanly
    vb = client.post(
        "/api/strategies/build-visual",
        json={
            "strategy_id": "nocode_gold_v1",
            "name": "No-Code Gold SMC",
            "killzone_filter": "LONDON_NY",
            "entry_model": "SWEEP_BOS_FVG",
            "ema_trend_filter": True,
        },
    )
    assert vb.status_code == 200
    assert vb.json()["status"] == "registered"

    scan = client.post(
        "/api/scanner/scan",
        json={"account_id": "FTMO-100K-CHALLENGE", "strategy_id": "nocode_gold_v1", "symbol": "XAUUSD"},
    )
    assert scan.status_code == 200
    if scan.json()["signal_found"]:
        names = [r["agent_name"] for r in scan.json()["proposal"]["agent_reports"]]
        assert "VisionChartAgent" in names

    # 2. Correlated USD directional exposure block (BUY EURUSD + BUY GBPUSD -> SHORT_USD stack)
    fw = RiskFirewall()
    acct = AccountState(
        account_id="corr_test",
        prop_rules=PropRuleProfile.ftmo_standard(),
        open_positions=[
            OpenPosition(
                position_id="p1",
                symbol="EURUSD",
                direction=Direction.BUY,
                volume_lots=1.0,
                entry_price=1.08,
                stop_loss=1.07,
                risk_pct=1.0,
            ),
            OpenPosition(
                position_id="p2",
                symbol="GBPUSD",
                direction=Direction.BUY,
                volume_lots=1.0,
                entry_price=1.30,
                stop_loss=1.29,
                risk_pct=0.8,
            ),
        ],
    )
    sig_xau = SignalProposal(
        strategy_id="smc_institutional_v1",
        symbol="XAUUSD",
        direction=Direction.BUY,
        entry_price=3770.0,
        stop_loss=3760.0,
        take_profits=[3790.0],
        invalidation_rule="Below 3760",
        confidence_score=0.85,
    )
    dec = fw.evaluate(acct, sig_xau, requested_risk_pct=0.5, now=datetime(2026, 1, 9, 13, 0, tzinfo=timezone.utc))
    assert dec.allowed is False
    assert any("CORRELATED_USD_EXPOSURE" in r for r in dec.reasons)

    # 3. Verify Production Docker & TimescaleDB schema files exist
    root = Path(r"C:\Users\pc\.gemini\antigravity\scratch\aegis-trade")
    assert (root / "Dockerfile").exists()
    assert (root / "infra" / "docker-compose.yml").exists()
    assert (root / "infra" / "migrations" / "001_init.sql").exists()


def test_sqlite_persistence_across_restarts(tmp_path) -> None:
    db_file = tmp_path / "persist.db"
    app1 = create_app(db_path=db_file)
    c1 = TestClient(app1)
    scan = c1.post("/api/scanner/scan", json={"account_id": "FTMO-100K-CHALLENGE", "strategy_id": "smc_institutional_v1"})
    prop_id = scan.json()["proposal"]["proposal_id"]
    dec = c1.post(f"/api/proposals/{prop_id}/decide", json={"action": "APPROVE"})
    assert dec.status_code == 200
    ticket = dec.json()["execution"]["broker_ticket"]
    app1.state.platform.store.close()

    # Re-open a brand new app instance against the same SQLite DB -> execution persists
    app2 = create_app(db_path=db_file)
    c2 = TestClient(app2)
    execs = c2.get("/api/executions").json()
    assert any(e["broker_ticket"] == ticket for e in execs)
    app2.state.platform.store.close()


def test_phase6_ai_key_config_mt5_positions_close_and_forward_test() -> None:
    from bridges.mt5_ea.mt5_live import MT5LiveConnector

    app = create_app()
    demo_conn = MT5LiveConnector(mt5_module=_FakeMT5(trade_mode=0, trade_allowed=True))
    app.state.platform.mt5_connector = demo_conn
    app.state.platform.bridge.mt5_connector = demo_conn
    client = TestClient(app)

    # 1. Configure encrypted AI key
    ai_cfg = client.post("/api/ai/configure", json={"provider": "gemini", "api_key": "demo_key_123"})
    assert ai_cfg.status_code == 200
    assert ai_cfg.json()["llm_configured"] is True
    assert client.get("/api/ai/status").json()["llm_configured"] is True

    # 2. List live MT5 open positions & close ticket directly from web API
    pos = client.get("/api/mt5/positions")
    assert pos.status_code == 200
    assert pos.json()[0]["ticket"] == 998877

    closed = client.post("/api/mt5/close/998877?account_id=FTMO-100K-CHALLENGE")
    assert closed.status_code == 200
    assert closed.json()["status"] == "closed"
    assert closed.json()["closed_ticket"] == 998877

    # 3. Forward-test summary & start endpoint
    ft_sum = client.get("/api/forward-test/summary?account_id=FTMO-100K-CHALLENGE")
    assert ft_sum.status_code == 200
    assert ft_sum.json()["llm_configured"] is True
    assert ft_sum.json()["mt5_connected"] is True

    ft_start = client.post(
        "/api/forward-test/start",
        json={"account_id": "FTMO-100K-CHALLENGE", "strategy_id": "smc_institutional_v1", "symbol": "XAUUSD"},
    )
    assert ft_start.status_code == 200
    assert ft_start.json()["status"] == "forward_test_running"

    # 4. Telegram Chat ID extraction helper
    from apps.telegram_bot.bot import TelegramCoPilotNotifier

    extracted = TelegramCoPilotNotifier.extract_chat_from_updates(
        [{"update_id": 1, "message": {"chat": {"id": 987654321, "username": "aegis_user"}, "text": "hi"}}]
    )
    assert extracted == {"chat_id": "987654321", "username": "aegis_user"}

    # 5. Telegram configure strips commas from copied Chat IDs
    tg_cfg = client.post(
        "/api/telegram/configure",
        json={"bot_token": "12345:TEST_TOKEN", "chat_id": "5,934,488,214"},
    )
    assert tg_cfg.status_code == 200
    assert tg_cfg.json()["configured"] is True
    assert tg_cfg.json()["chat_id"] == "5934488214"


def test_phase7_trade_insight_nlm_strategies_discipline_and_leaderboard() -> None:
    from services.strategy_engine.nlm_strategy import NLMConfig, NLMInsideBarFailureStrategy

    app = create_app()
    client = TestClient(app)

    # 1. All 6 strategies (2 built-in + 4 NLM) are registered
    strats = client.get("/api/strategies").json()
    ids = {s["strategy_id"] for s in strats}
    assert {
        "smc_institutional_v1",
        "session_breakout_v1",
        "nlm_snd_flip_v1",
        "nlm_fakeout_v1",
        "nlm_orderflow_shift_v1",
        "nlm_inside_bar_failure_v1",
    }.issubset(ids)

    # 2. NLM Daily Plan returns H4 zones & Module 13 rules
    plan = client.get("/api/nlm/plan?symbol=XAUUSD&data_source=SYNTHETIC")
    assert plan.status_code == 200
    assert plan.json()["module13_rules"]["target_min_rr"] == "1:5"
    assert plan.json()["module13_rules"]["max_trades_per_day"] == 3

    # 3. Module 13 Risk Firewall enforces 3-trade daily cap & 3-win step-away
    fw = RiskFirewall()
    sig = SignalProposal(
        strategy_id="nlm_inside_bar_failure_v1",
        symbol="XAGUSD",
        direction=Direction.BUY,
        entry_price=31.20,
        stop_loss=30.90,
        take_profits=[31.80, 32.70],
        invalidation_rule="Below 30.90",
        confidence_score=0.84,
    )
    mon_noon = datetime(2026, 1, 12, 13, 0, tzinfo=timezone.utc)
    acc_capped = AccountState(
        account_id="NLM-ACC",
        prop_rules=PropRuleProfile.nlm_prop_discipline(),
        daily_trades_count=3,
    )
    dec_cap = fw.evaluate(acc_capped, sig, now=mon_noon)
    assert dec_cap.allowed is False
    assert any("NLM_DAILY_TRADE_CAP" in r for r in dec_cap.reasons)

    acc_wins = AccountState(
        account_id="NLM-ACC-2",
        prop_rules=PropRuleProfile.nlm_prop_discipline(),
        consecutive_wins=3,
    )
    dec_win = fw.evaluate(acc_wins, sig, now=mon_noon)
    assert dec_win.allowed is False
    assert any("NLM_WIN_STEP_AWAY" in r for r in dec_win.reasons)

    # 4. Inside Bar Failure triggers 1:5 R:R on explicit Mother -> Inside -> Reversal candles
    mtf = generate_smc_sample_data("XAUUSD", bars_m15=240, seed=11, inject_bullish_setup_at_end=False)
    m15 = mtf[Timeframe.M15]
    base_ts = datetime(2026, 1, 12, 13, 0, tzinfo=timezone.utc)
    px = m15[-5].close
    from packages.contracts.models import Candle

    m15[-4] = Candle(timestamp=base_ts, open=px, high=px + 2.0, low=px - 4.0, close=px - 2.0, volume=1500)
    m15[-3] = Candle(timestamp=base_ts + timedelta(minutes=15), open=px - 1.5, high=px + 0.5, low=px - 2.5, close=px - 0.5, volume=1100)
    m15[-2] = Candle(timestamp=base_ts + timedelta(minutes=30), open=px - 1.0, high=px + 0.2, low=px - 4.6, close=px - 1.2, volume=1600)
    m15[-1] = Candle(timestamp=base_ts + timedelta(minutes=45), open=px - 1.2, high=px + 3.0, low=px - 1.5, close=px + 2.8, volume=2400)
    ib_strat = NLMInsideBarFailureStrategy(NLMConfig(require_momentum_alignment=False))
    ib_sig = ib_strat.evaluate("XAUUSD", mtf)
    assert ib_sig is not None
    assert ib_sig.direction == Direction.BUY
    risk = ib_sig.entry_price - ib_sig.stop_loss
    assert round((ib_sig.take_profits[-1] - ib_sig.entry_price) / risk, 1) == 5.0

    # 5. Leaderboard compares all 6 strategies and assigns ranks & grades
    lb = client.post(
        "/api/strategies/leaderboard",
        json={"symbol": "XAUUSD", "prop_profile": "nlm_prop_discipline", "simulations": 150, "data_source": "SYNTHETIC", "bars_m15": 300},
    )
    assert lb.status_code == 200
    ranks = lb.json()["rankings"]
    assert len(ranks) >= 6
    assert [r["rank"] for r in ranks] == list(range(1, len(ranks) + 1))

    # 6. Telegram card includes XAI breakdown, history, 3 pillars + auto-journal logs decisions
    scan = client.post(
        "/api/scanner/scan",
        json={"account_id": "FTMO-100K-CHALLENGE", "strategy_id": "smc_institutional_v1", "data_source": "SYNTHETIC"},
    )
    prop_id = scan.json()["proposal"]["proposal_id"]
    tg = client.post(f"/api/telegram/send/{prop_id}")
    assert tg.status_code == 200
    msg_text = tg.json()["text"]
    assert "የንግድ ውሳኔ ካርድ" in msg_text
    assert "SL ከመታ (ኪሳራ): <b>-$" in msg_text
    assert "TP1 ከመታ (ትርፍ): <b>+$" in msg_text
    assert "XAI Win-Edge" in msg_text
    assert "Win Rate" in msg_text
    assert "Fundamental (ዜና):" in msg_text

    before_j = len(client.get("/api/journal").json())
    dec = client.post(f"/api/proposals/{prop_id}/decide", json={"action": "APPROVE"})
    assert dec.status_code == 200
    after_j = client.get("/api/journal").json()
    assert len(after_j) == before_j + 1
    assert "LIVE ENTRY (APPROVE)" in after_j[-1]["ai_review"]
