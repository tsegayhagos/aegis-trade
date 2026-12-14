from __future__ import annotations

import html
import os
from typing import Any, Callable
import httpx

from packages.contracts.models import TradeProposal
from services.risk_firewall.firewall import SYMBOL_SPECS


def _fmt_px(symbol: str, price: float) -> str:
    clean = symbol.upper()
    decimals = 2 if any(k in clean for k in ("XAU", "XAG", "US30", "NAS", "SPX", "BTC", "ETH")) else 5
    return f"{price:.{decimals}f}"


class TelegramCoPilotNotifier:
    """
    Sends trade approval cards with inline [Approve] [Half Risk] [Reject] buttons
    and handles live Telegram callback queries via Webhook or Polling.
    """

    def __init__(self, bot_token: str | None = None, default_chat_id: str | None = None) -> None:
        self.bot_token = os.getenv("AEGIS_TELEGRAM_BOT_TOKEN", "") if bot_token is None else bot_token
        self.default_chat_id = (
            os.getenv("AEGIS_TELEGRAM_CHAT_ID", "") if default_chat_id is None else default_chat_id
        )
        self._last_update_id: int = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.default_chat_id)

    def format_proposal_message(
        self,
        proposal: TradeProposal,
        context: dict[str, Any] | None = None,
    ) -> dict:
        s = proposal.signal
        ctx = context or {}
        esc = lambda v: html.escape(str(v), quote=False)

        entry_s = _fmt_px(s.symbol, s.entry_price)
        sl_s = _fmt_px(s.symbol, s.stop_loss)
        tp1_s = _fmt_px(s.symbol, s.take_profits[0]) if s.take_profits else "N/A"
        tp2_s = _fmt_px(s.symbol, s.take_profits[-1]) if len(s.take_profits) > 1 else tp1_s
        risk_dist = abs(s.entry_price - s.stop_loss)
        rr_str = f"1:{abs(s.take_profits[-1] - s.entry_price) / risk_dist:.1f}" if (risk_dist > 0 and s.take_profits) else "N/A"

        # Calculate exact dollar loss at SL and dollar profits at TP1 / TP2
        spec = SYMBOL_SPECS.get(s.symbol.upper(), SYMBOL_SPECS["EURUSD"])
        lots = float(proposal.calculated_lots or 0.0)
        sl_usd = abs(s.entry_price - s.stop_loss) * lots * spec.contract_size
        tp1_usd = (abs(s.take_profits[0] - s.entry_price) * lots * spec.contract_size) if s.take_profits else 0.0
        tp2_usd = (abs(s.take_profits[-1] - s.entry_price) * lots * spec.contract_size) if len(s.take_profits) > 1 else tp1_usd

        # 1. XAI Current Confidence & Top 2-3 Drivers
        xai = proposal.xai_explanation or {}
        xai_prob = xai.get("calibrated_win_probability")
        xai_prob_str = f"{float(xai_prob) * 100:.1f}%" if xai_prob is not None else f"{proposal.combined_score * 100:.1f}%"
        xai_regime = xai.get("regime", s.regime_tag)
        drivers = xai.get("top_drivers", [])[:3]
        driver_str = " | ".join(
            f"<code>{d.get('impact_pct', 0):+.1f}%</code> {esc(d.get('feature', ''))}"
            for d in drivers
        ) or "SMC Confluence"

        # 2. Historical Strategy Track Record (Journal + RL Bandit)
        hist = ctx.get("strategy_history") or {}
        h_trades = int(hist.get("trades", 0))
        h_wins = int(hist.get("wins", 0))
        h_losses = int(hist.get("losses", 0))
        h_wr = float(hist.get("win_rate_pct", 0.0))
        h_pnl = float(hist.get("net_pnl_usd", 0.0))

        # 3. Concise Technical / Fundamental / Sentimental lines in Amharic (+ universal terms)
        agents_by_name = {r.agent_name: r for r in proposal.agent_reports}
        macro_r = agents_by_name.get("MacroNewsAgent")
        sent_r = agents_by_name.get("BehavioralCoachAgent")

        tags_str = ", ".join(s.reason_tags[:4]) or s.regime_tag
        macro_ok = macro_r and macro_r.verdict == "PASS"
        news_items = ctx.get("news_events") or []
        next_news = news_items[0] if news_items else None
        if next_news:
            news_note = f"{'✅ ዜና ንጹህ (60m)' if macro_ok else '⚠️ የዜና ማስጠንቀቂያ'} | ቀጣይ: [{esc(next_news.get('impact'))}] {esc(next_news.get('currency'))} {esc(next_news.get('title'))} ({esc(next_news.get('time_utc'))})"
        else:
            news_note = "✅ በቀጣዩ 60 ደቂቃ አደገኛ High-Impact ዜና የለም"

        sent_ok = not sent_r or sent_r.verdict == "PASS"
        sent_note = (
            f"ዲሲፕሊን & Prop Shield ✅ (Regime: <code>{esc(xai_regime)}</code>)"
            if sent_ok
            else f"⚠️ {esc(sent_r.summary)}"
        )

        dir_am = "ግዛ (BUY)" if s.direction.value == "BUY" else "ሽጥ (SELL)"
        text = (
            f"🛡 <b>AegisTrade AI — የንግድ ውሳኔ ካርድ</b>\n"
            f"<b>{esc(s.symbol)} {dir_am}</b> | <code>{esc(s.strategy_id)}</code>\n\n"
            f"📌 <b>ዋጋዎች &amp; R:R</b>\n"
            f"• Entry: <code>{entry_s}</code> | <b>R:R {rr_str}</b>\n"
            f"• SL: <code>{sl_s}</code> | TP1: <code>{tp1_s}</code> | TP2: <code>{tp2_s}</code>\n\n"
            f"💵 <b>የገንዘብ ስሌት (በዶላር &amp; Lots)</b>\n"
            f"• Risk: <b>{proposal.recommended_risk_pct}%</b> (<b>{lots:.2f} lots</b>)\n"
            f"• ❌ SL ከመታ (ኪሳራ): <b>-${sl_usd:,.2f}</b>\n"
            f"• ✅ TP1 ከመታ (ትርፍ): <b>+${tp1_usd:,.2f}</b> | TP2 (ሙሉ): <b>+${tp2_usd:,.2f}</b>\n\n"
            f"📊 <b>ውጤት &amp; XAI ግምት</b>\n"
            f"• የአሁኑ ዕድል: AI <b>{proposal.combined_score:.0%}</b> | XAI Win-Edge <b>{xai_prob_str}</b>\n"
            f"• የስትራቴጂ ታሪክ: Win Rate <b>{h_wr:.0f}%</b> ({h_wins}W/{h_losses}L ከ{h_trades} ትሬድ | <b>${h_pnl:+,.0f}</b>)\n\n"
            f"🔎 <b>ለምን እንገባለን? (Technical / Fundamental / Sentimental)</b>\n"
            f"• <b>Technical:</b> {esc(tags_str)}\n"
            f"• <b>XAI Drivers:</b> {driver_str}\n"
            f"• <b>Fundamental (ዜና):</b> {news_note}\n"
            f"• <b>Sentimental &amp; Shield:</b> {sent_note}"
        )
        keyboard = {
            "inline_keyboard": [
                [
                    {"text": "✅ አጽድቅ (Approve)", "callback_data": f"APPROVE:{proposal.proposal_id}"},
                    {"text": "⚖️ ግማሽ Risk", "callback_data": f"HALF_RISK:{proposal.proposal_id}"},
                    {"text": "❌ ተውው (Reject)", "callback_data": f"REJECT:{proposal.proposal_id}"},
                ]
            ]
        }
        return {"text": text, "parse_mode": "HTML", "reply_markup": keyboard}

    async def send_proposal(
        self,
        proposal: TradeProposal,
        chat_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict:
        target_chat = chat_id or self.default_chat_id
        payload = self.format_proposal_message(proposal, context=context)
        if not self.bot_token or not target_chat:
            return {"dry_run": True, "chat_id": target_chat or "unconfigured", **payload}
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                json={"chat_id": target_chat, **payload},
            )
            resp.raise_for_status()
            return resp.json()

    @staticmethod
    def parse_callback_data(callback_data: str) -> tuple[str, str]:
        """Parse 'ACTION:proposal_id' safely."""
        if ":" not in callback_data:
            raise ValueError("Invalid callback format")
        action, prop_id = callback_data.split(":", 1)
        action_u = action.upper()
        if action_u not in ("APPROVE", "HALF_RISK", "REJECT"):
            raise ValueError(f"Unsupported callback action: {action}")
        return action_u, prop_id

    async def handle_update(
        self,
        update: dict[str, Any],
        decision_handler: Callable[[str, str], dict[str, Any]],
    ) -> dict[str, Any]:
        cb = update.get("callback_query")
        if not cb:
            return {"handled": False, "reason": "No callback_query"}
        data = str(cb.get("data", ""))
        action, prop_id = self.parse_callback_data(data)
        result = decision_handler(prop_id, action)

        cb_id = cb.get("id")
        chat_id = str(cb.get("message", {}).get("chat", {}).get("id", self.default_chat_id))
        exec_info = result.get("execution")
        confirm_msg = (
            f"✅ Executed {exec_info['symbol']} {exec_info['direction']} "
            f"| Ticket {exec_info['broker_ticket']} | {exec_info['volume_lots']} lots"
            if exec_info
            else f"Proposal {prop_id}: {result.get('status')}"
        )
        if self.bot_token and cb_id:
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    await client.post(
                        f"https://api.telegram.org/bot{self.bot_token}/answerCallbackQuery",
                        json={"callback_query_id": cb_id, "text": confirm_msg[:180]},
                    )
                    if chat_id:
                        await client.post(
                            f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                            json={"chat_id": chat_id, "text": confirm_msg},
                        )
            except Exception:
                pass
        return {"handled": True, "action": action, "proposal_id": prop_id, "result": result}

    async def poll_once(
        self,
        decision_handler: Callable[[str, str], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not self.bot_token:
            return []
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                f"https://api.telegram.org/bot{self.bot_token}/getUpdates",
                params={"offset": self._last_update_id + 1, "timeout": 1},
            )
            resp.raise_for_status()
            updates = resp.json().get("result", [])
        results: list[dict[str, Any]] = []
        for upd in updates:
            self._last_update_id = max(self._last_update_id, int(upd.get("update_id", 0)))
            res = await self.handle_update(upd, decision_handler)
            results.append(res)
        return results

    @staticmethod
    def extract_chat_from_updates(updates: list[dict[str, Any]]) -> dict[str, Any] | None:
        for upd in reversed(updates):
            msg = upd.get("message") or upd.get("edited_message") or upd.get("callback_query", {}).get("message")
            if msg and "chat" in msg:
                chat = msg["chat"]
                return {
                    "chat_id": str(chat["id"]),
                    "username": chat.get("username") or chat.get("first_name") or "",
                }
        return None

    async def detect_chat_id(self, bot_token: str | None = None) -> dict[str, Any]:
        tok = (bot_token or self.bot_token).strip()
        if not tok:
            raise ValueError("Bot token is required first")
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"https://api.telegram.org/bot{tok}/getUpdates")
            resp.raise_for_status()
            updates = resp.json().get("result", [])
        found = self.extract_chat_from_updates(updates)
        if not found:
            raise ValueError("No messages found yet — open your bot in Telegram and send 'hi' or click Start first!")
        return found
