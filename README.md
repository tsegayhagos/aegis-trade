# AegisTrade — Zero-Trust Agentic AI Forex & Prop-Firm Platform

An institutional-grade, All-in-One **Smart Money Concepts (SMC)** AI trading, backtesting, and strategy marketplace platform built for **Prop-Firm / Funded Accounts** (FTMO, FundedNext, The5ers) and **Live Personal Accounts**.

## Complete System Modules

| Module | Path | Purpose |
| :--- | :--- | :--- |
| **Contracts & Zero-Trust Crypto** | `packages/contracts/` | Pydantic schemas, `Ed25519` intent signing, `NonceRegistry`, `AES-256-GCM` `SecretVault`, `TOTP 2FA`, `SHA-256` hash-chained `AuditLedger` |
| **SMC & Strategy Engine** | `services/strategy_engine/` | Zero-lookahead `BOS`/`CHoCH`, Liquidity Sweeps (`BSL`/`SSL`), `FVG`, `Order Blocks`, Premium/Discount, Killzones, `InstitutionalSMCStrategy`, `SessionBreakoutStrategy`, Visual No-Code `ConfigurableRuleStrategy` |
| **Prop-Firm Shield & Risk Firewall** | `services/risk_firewall/` | Real-time Daily/Trailing Drawdown Kill-Switch, Red-News Lockout (`±15m`), Spread Anomaly Guard, Correlated USD Directional Cap, Tilt Protection, Deterministic Lot Sizer |
| **4-Agent AI Co-Pilot, XAI & RL** | `services/ai_copilot/` | `StructureAgent`, `VisionChartAgent`, `MacroNewsAgent`, `BehavioralCoachAgent`, `MetaLabelingXAIEngine` (+`/`- feature attributions), `ContextualBanditAllocator` (UCB1 dynamic risk), SVG Chart Renderer, EN/AM narratives |
| **Backtest, Monte Carlo & What-If Lab** | `services/backtest_lab/` | Zero-lookahead bar-by-bar backtester (Walk-Forward split), 1,000x Monte Carlo Challenge Pass Simulator, Interactive Counterfactual What-If Comparator |
| **News & TradingView Hub** | `services/market_data/` | Forex Factory economic calendar sync (with fallback) and signed TradingView Pine Script alert webhook ingestion |
| **Black-Box Marketplace & Billing** | `services/marketplace/` | AST-checked isolated `-I` Python subprocess sandbox (`SandboxedPythonStrategy`) + `Paddle` / `USDT_TRC20` / `Chapa` 80/20 billing |
| **MT5 Zero-Secret Bridge** | `bridges/mt5_ea/` | Direct Windows IPC `MT5LiveConnector` (Demo safety lock + Algo Trading check + deal sync) and `AegisBridge.mq5` |
| **Auth, API, Storage & UI** | `services/api_gateway/`, `services/storage/`, `apps/` | FastAPI Gateway, `PBKDF2` + `TOTP 2FA`, `SQLiteStore`, `TelegramCoPilotNotifier` (webhook + polling), and 4-tab Web Command Center |
| **Production Cloud Infra** | `Dockerfile`, `infra/` | Non-root container image, `docker-compose.yml` + PostgreSQL 16 / TimescaleDB / `pgvector` + Redis schema (`001_init.sql`) |

## Quick Start (Windows + MetaTrader 5 Demo)
1. Open **MetaTrader 5**, log into a **Demo** account, and enable **`Algo Trading`** (green).
2. Run tests:
   ```powershell
   .\run_tests.ps1
   ```
3. Launch the platform:
   ```powershell
   .\start_aegistrade.ps1
   ```
4. Open `http://127.0.0.1:8000` in your browser, click **`Connect Live MT5`**, and explore all 4 workspaces:
   - **All-in-One Command Center** (Live MT5 + TradingView + News + XAI + RL + Approval)
   - **Strategy, What-If & Monte Carlo** (NL AI Compiler + Visual No-Code Builder + XAI Calibration + What-If + 1,000x Monte Carlo)
   - **Marketplace, RL & Journal** (Creator Studio Black-Box Sandbox + Paddle/USDT/Chapa Checkout + RL Bandit + Auto-Journal)
   - **Security, 2FA & Telegram** (Multi-user PBKDF2 Auth + TOTP 2FA + Telegram Bot Phone Approval)

## Cloud Deployment (Docker + TimescaleDB + Redis)
```bash
docker compose -f infra/docker-compose.yml up --build -d
```
