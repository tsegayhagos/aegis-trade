# AegisTrade — Shared Multi-AI Engineering Guide (Antigravity / Claude / ChatGPT)

## Workspace & Environment
- OS: Windows, Python `>=3.12` inside `.venv\`
- Run all automated tests before/after any edit:
  ```powershell
  .\run_tests.ps1
  ```
- Launch dashboard server (`http://127.0.0.1:8000`):
  ```powershell
  .\start_aegistrade.ps1
  ```
- Export clean portable zip (excludes `.env`, `.venv`, `data/`, `.git/`):
  ```powershell
  .\make_zip.ps1
  ```

## Key Architecture
- `packages/contracts/` — Pydantic schemas (`PropRuleProfile`, `AccountState`, `TradeProposal`), `Ed25519` intent signing, `AES-256-GCM` `SecretVault`, `TOTP 2FA`, `SHA-256` hash-chained `AuditLedger`.
- `services/strategy_engine/` — 6 registered strategies:
  1. `smc_institutional_v1` (`InstitutionalSMCStrategy`)
  2. `session_breakout_v1` (`SessionBreakoutStrategy`)
  3. `nlm_snd_flip_v1` (`NLMSnDFlipStrategy`)
  4. `nlm_fakeout_v1` (`NLMFakeoutStrategy`)
  5. `nlm_orderflow_shift_v1` (`NLMOrderflowShiftStrategy`)
  6. `nlm_inside_bar_failure_v1` (`NLMInsideBarFailureStrategy`)
- `services/risk_firewall/firewall.py` — Prop-Firm Shield (daily/trailing DD, red-news lock, spread guard, correlated USD cap, Module 13 trade caps, deterministic lot sizing).
- `services/ai_copilot/` — 4-Agent Co-Pilot, NumPy XAI Meta-Labeler, UCB1 RL Contextual Bandit, SVG chart renderer.
- `services/backtest_lab/` — Zero-lookahead event-driven `BacktestEngine`, 1,000x `MonteCarloSimulator`, What-If comparator.
- `bridges/mt5_ea/` — Subprocess-isolated `MT5LiveConnector` (`mt5_worker.py`) with Demo-only safety lock.
- `apps/telegram_bot/bot.py` — Concise Amharic + Dollar SL/TP Telegram decision cards + polling/webhook.
- `apps/web_ui/index.html` — 4-tab dashboard (`Command Center`, `Strategy Lab & 6-Strategy Leaderboard`, `Marketplace/RL/Journal`, `Security/2FA/Telegram/AI`).

## Safety Rules for All AI Agents
1. **Never** commit `.env`, `.venv/`, or `data/*.db` (already blocked by `.gitignore`).
2. Keep `MT5LiveConnector` Demo safety lock (`allow_real_account=False` default).
3. Keep in-memory unit tests (`create_app()` with no `db_path`) isolated from `.env` credentials.
4. Always run `.\run_tests.ps1` after edits and confirm all tests pass.
