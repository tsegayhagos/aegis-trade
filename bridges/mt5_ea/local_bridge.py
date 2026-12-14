from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from bridges.mt5_ea.mt5_live import MT5LiveConnector
from packages.contracts.models import ExecutionReport, TradeIntent
from packages.contracts.security import IntentCrypto, NonceRegistry


@dataclass
class BridgeResult:
    accepted: bool
    reason: str
    execution: ExecutionReport | None = None


class LocalMT5Bridge:
    """
    Zero-Secret Local Execution Bridge running alongside the trader's own MT5 / VPS.
    Never stores broker passwords in the cloud; verifies Ed25519 signature, TTL,
    replay nonce, mandatory Stop Loss, and local hard max-lot bounds before executing
    either in PAPER simulation or directly to the running MT5 Desktop Terminal.
    """

    def __init__(
        self,
        server_public_key_b64: str,
        local_hard_max_lot: float = 5.0,
        mode: str = "PAPER",
        mt5_connector: MT5LiveConnector | None = None,
    ) -> None:
        self.server_public_key_b64 = server_public_key_b64
        self.local_hard_max_lot = local_hard_max_lot
        self.mode = mode  # PAPER | MT5_LIVE
        self.mt5_connector = mt5_connector or MT5LiveConnector()
        self._nonces = NonceRegistry(default_ttl_seconds=600)
        self.executions: list[ExecutionReport] = []

    def verify_and_execute(
        self,
        intent: TradeIntent,
        market_fill_price: float | None = None,
        now: datetime | None = None,
    ) -> BridgeResult:
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

        # 1. Verify Ed25519 signature
        if not IntentCrypto.verify_intent(intent, self.server_public_key_b64):
            return BridgeResult(accepted=False, reason="SIGNATURE_INVALID")

        # 2. Enforce short expiry (prevents stale signals executing late)
        if now > intent.expires_at.astimezone(timezone.utc):
            return BridgeResult(accepted=False, reason="INTENT_EXPIRED")

        # 3. Replay protection
        if not self._nonces.consume(intent.nonce):
            return BridgeResult(accepted=False, reason="NONCE_REPLAY_DETECTED")

        # 4. Mandatory Stop Loss & direction sanity check
        if intent.stop_loss <= 0:
            return BridgeResult(accepted=False, reason="MANDATORY_SL_MISSING")
        if intent.direction.value == "BUY" and intent.stop_loss >= intent.entry_price:
            return BridgeResult(accepted=False, reason="INVALID_BUY_SL")
        if intent.direction.value == "SELL" and intent.stop_loss <= intent.entry_price:
            return BridgeResult(accepted=False, reason="INVALID_SELL_SL")

        # 5. Local Hard Lot Bound (independent of cloud server!)
        hard_cap = min(intent.max_lot_bound, self.local_hard_max_lot)
        if intent.volume_lots <= 0 or intent.volume_lots > hard_cap:
            return BridgeResult(
                accepted=False,
                reason=f"LOT_BOUND_EXCEEDED: {intent.volume_lots} > {hard_cap}",
            )

        if self.mode == "MT5_LIVE":
            try:
                report = self.mt5_connector.execute_intent(intent)
            except Exception as exc:
                return BridgeResult(accepted=False, reason=str(exc))
            self.executions.append(report)
            return BridgeResult(accepted=True, reason="EXECUTED_MT5_LIVE", execution=report)

        fill_px = market_fill_price if market_fill_price is not None else intent.entry_price
        report = ExecutionReport(
            intent_id=intent.intent_id,
            proposal_id=intent.proposal_id,
            account_id=intent.account_id,
            strategy_id=intent.strategy_id,
            symbol=intent.symbol,
            direction=intent.direction,
            volume_lots=intent.volume_lots,
            broker_ticket=f"MT5-{uuid4().hex[:8].upper()}",
            status="FILLED",
            fill_price=fill_px,
            stop_loss=intent.stop_loss,
            take_profit=intent.take_profit,
            slippage_pips=0.1,
            executed_at=now,
        )
        self.executions.append(report)
        return BridgeResult(accepted=True, reason="EXECUTED", execution=report)
