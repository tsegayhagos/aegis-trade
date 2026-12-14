from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from packages.contracts.models import (
    AccountState,
    AccountType,
    Candle,
    Direction,
    ExecutionReport,
    OpenPosition,
    Timeframe,
    TradeIntent,
)


@dataclass
class MT5TerminalStatus:
    connected: bool
    login: int | None = None
    server: str | None = None
    currency: str = "USD"
    balance: float = 0.0
    equity: float = 0.0
    profit: float = 0.0
    trade_mode: str = "UNKNOWN"  # DEMO | CONTEST | REAL
    algo_trading_enabled: bool = False
    error: str | None = None


class MT5LiveConnector:
    """
    Direct Windows IPC connector to the local MetaTrader 5 Desktop Terminal.
    Zero-Secret design: never stores or transmits MT5 passwords to the cloud.
    Runs native MT5 C-extension calls in an isolated subprocess with strict timeout
    so an MT5 LiveUpdate modal or hung IPC pipe can NEVER freeze the web server GIL.
    """

    def __init__(
        self,
        mt5_module: Any | None = None,
        allow_real_account: bool = False,
        ipc_timeout_seconds: float = 6.0,
        use_subprocess_isolation: bool = True,
    ) -> None:
        self._mt5_override = mt5_module
        self.allow_real_account = allow_real_account
        self.ipc_timeout_seconds = ipc_timeout_seconds
        self.use_subprocess_isolation = use_subprocess_isolation and (mt5_module is None)
        self._initialized = False
        self._lock = threading.RLock()
        self._cooldown_until: float = 0.0
        self._cached_status: tuple[float, MT5TerminalStatus] | None = None

    def _mt5(self) -> Any:
        if self._mt5_override is not None:
            return self._mt5_override
        import MetaTrader5 as mt5

        return mt5

    def _call_worker(
        self, op: str, payload: dict[str, Any] | None = None, timeout_override: float | None = None
    ) -> Any:
        with self._lock:
            if time.monotonic() < self._cooldown_until:
                raise RuntimeError("MT5 terminal IPC busy/updating — retry in a few seconds.")
            worker_path = Path(__file__).resolve().parent / "mt5_worker.py"
            req = {"op": op, "allow_real": self.allow_real_account, **(payload or {})}
            try:
                proc = subprocess.run(
                    [sys.executable, str(worker_path)],
                    input=json.dumps(req),
                    capture_output=True,
                    text=True,
                    timeout=timeout_override or self.ipc_timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                self._cooldown_until = time.monotonic() + 3.0
                raise RuntimeError(
                    "MT5 IPC timed out (check if MT5 is running LiveUpdate or waiting on a dialog)."
                ) from exc

        raw = proc.stdout.strip()
        if proc.returncode != 0:
            try:
                err_obj = json.loads(raw) if raw else {}
                raise RuntimeError(err_obj.get("__error__", proc.stderr.strip() or "MT5 worker error"))
            except json.JSONDecodeError:
                raise RuntimeError(proc.stderr.strip() or raw or "MT5 worker failed")
        return json.loads(raw)

    def ensure_initialized(self) -> tuple[bool, str | None]:
        with self._lock:
            mt5 = self._mt5()
            if not self._initialized:
                ok = mt5.initialize()
                if not ok:
                    return False, f"MT5 initialize failed: {mt5.last_error()}"
                self._initialized = True
            return True, None

    def status(self) -> MT5TerminalStatus:
        if self.use_subprocess_isolation:
            with self._lock:
                if self._cached_status and (time.monotonic() - self._cached_status[0]) < 3.0:
                    return self._cached_status[1]
                try:
                    data = self._call_worker("status")
                    st = MT5TerminalStatus(**data)
                except Exception as exc:
                    st = MT5TerminalStatus(connected=False, error=str(exc))
                self._cached_status = (time.monotonic(), st)
                return st
        return self._status_sync()

    def _status_sync(self) -> MT5TerminalStatus:
        with self._lock:
            ok, err = self.ensure_initialized()
            if not ok:
                return MT5TerminalStatus(connected=False, error=err)
            mt5 = self._mt5()
            info = mt5.account_info()
            term = mt5.terminal_info()
            if info is None:
                return MT5TerminalStatus(
                    connected=False, error=f"MT5 account_info unavailable: {mt5.last_error()}"
                )
            mode_map = {0: "DEMO", 1: "CONTEST", 2: "REAL"}
            trade_mode = mode_map.get(getattr(info, "trade_mode", 0), "DEMO")
            return MT5TerminalStatus(
                connected=True,
                login=int(info.login),
                server=str(info.server),
                currency=str(getattr(info, "currency", "USD")),
                balance=float(info.balance),
                equity=float(info.equity),
                profit=float(getattr(info, "profit", 0.0)),
                trade_mode=trade_mode,
                algo_trading_enabled=bool(getattr(term, "trade_allowed", False)) if term else False,
            )

    def resolve_symbol(self, symbol: str) -> str:
        """Resolve broker symbol suffixes (e.g., XAUUSD -> XAUUSDm / GOLD) automatically."""
        with self._lock:
            ok, err = self.ensure_initialized()
            if not ok:
                raise RuntimeError(err or "MT5 not initialized")
            mt5 = self._mt5()
            clean = symbol.upper()
            candidates = [clean, f"{clean}m", f"{clean}.r", f"{clean}_i"]
            if clean == "XAUUSD":
                candidates.append("GOLD")

            for cand in candidates:
                info = mt5.symbol_info(cand)
                if info is not None and mt5.symbol_select(cand, True):
                    return cand
            raise RuntimeError(f"Symbol '{symbol}' not found in MT5 Market Watch")

    def fetch_mtf_candles(
        self,
        symbol: str,
        count_m15: int = 240,
        count_h1: int = 120,
        count_h4: int = 80,
    ) -> dict[Timeframe, list[Candle]]:
        if self.use_subprocess_isolation:
            timeout = max(self.ipc_timeout_seconds, 10.0) if count_m15 > 400 else None
            raw = self._call_worker(
                "candles",
                {"symbol": symbol, "count_m15": count_m15, "count_h1": count_h1, "count_h4": count_h4},
                timeout_override=timeout,
            )
            return {
                Timeframe(tf): [Candle.model_validate(c) for c in bars]
                for tf, bars in raw.items()
            }
        return self._fetch_mtf_candles_sync(symbol, count_m15, count_h1, count_h4)

    def _fetch_mtf_candles_sync(
        self,
        symbol: str,
        count_m15: int = 240,
        count_h1: int = 120,
        count_h4: int = 80,
    ) -> dict[Timeframe, list[Candle]]:
        with self._lock:
            ok, err = self.ensure_initialized()
            if not ok:
                raise RuntimeError(err or "MT5 not initialized")
            mt5 = self._mt5()
            resolved = self.resolve_symbol(symbol)

            tf_map = {
                Timeframe.M15: (getattr(mt5, "TIMEFRAME_M15", 15), count_m15),
                Timeframe.H1: (getattr(mt5, "TIMEFRAME_H1", 16385), count_h1),
                Timeframe.H4: (getattr(mt5, "TIMEFRAME_H4", 16388), count_h4),
            }
            out: dict[Timeframe, list[Candle]] = {}
            for tf_enum, (mt5_tf, count) in tf_map.items():
                rates = mt5.copy_rates_from_pos(resolved, mt5_tf, 0, count)
                if rates is None or len(rates) == 0:
                    raise RuntimeError(f"No MT5 rates returned for {resolved} {tf_enum.value}")
                candles: list[Candle] = []
                for r in rates:
                    candles.append(
                        Candle(
                            timestamp=datetime.fromtimestamp(int(r["time"]), tz=timezone.utc),
                            open=float(r["open"]),
                            high=float(r["high"]),
                            low=float(r["low"]),
                            close=float(r["close"]),
                            volume=float(r["tick_volume"]),
                            spread_points=float(r["spread"]),
                        )
                    )
                out[tf_enum] = candles
            return out

    def sync_account_state(self, base: AccountState) -> AccountState:
        if self.use_subprocess_isolation:
            raw = self._call_worker("sync_account", {"account": base.model_dump(mode="json")})
            return AccountState.model_validate(raw)
        return self._sync_account_state_sync(base)

    def _sync_account_state_sync(self, base: AccountState) -> AccountState:
        with self._lock:
            st = self._status_sync()
            if not st.connected:
                raise RuntimeError(st.error or "MT5 disconnected")
            mt5 = self._mt5()
            raw_positions = mt5.positions_get() or []
        open_positions: list[OpenPosition] = []
        for p in raw_positions:
            direction = Direction.BUY if int(p.type) == 0 else Direction.SELL
            open_positions.append(
                OpenPosition(
                    position_id=str(p.ticket),
                    symbol=str(p.symbol),
                    direction=direction,
                    volume_lots=float(p.volume),
                    entry_price=float(p.price_open),
                    stop_loss=float(p.sl),
                    take_profit=float(p.tp) if float(p.tp) > 0 else None,
                    open_pnl=float(p.profit),
                    magic_number=int(p.magic),
                    opened_at=datetime.fromtimestamp(int(p.time), tz=timezone.utc),
                )
            )
        updated = base.model_copy(deep=True)
        updated.broker = f"MT5 {st.server} (#{st.login})"
        updated.balance = st.balance
        updated.equity = st.equity
        updated.high_water_mark = max(updated.high_water_mark, st.equity)
        updated.open_positions = open_positions
        if st.trade_mode == "REAL" and updated.account_type != AccountType.PROP_FUNDED:
            updated.account_type = AccountType.PERSONAL_LIVE
        return updated

    def execute_intent(self, intent: TradeIntent) -> ExecutionReport:
        if self.use_subprocess_isolation:
            raw = self._call_worker("execute", {"intent": intent.model_dump(mode="json")})
            return ExecutionReport.model_validate(raw)
        return self._execute_intent_locked(intent)

    def _execute_intent_locked(self, intent: TradeIntent) -> ExecutionReport:
        with self._lock:
            return self._execute_intent_body(intent)

    def _execute_intent_body(self, intent: TradeIntent) -> ExecutionReport:
        st = self._status_sync()
        if not st.connected:
            raise RuntimeError(st.error or "MT5 terminal is not connected")
        if st.trade_mode == "REAL" and not self.allow_real_account:
            raise RuntimeError(
                "SAFETY_BLOCK: Real-money MT5 execution is locked. Enable allow_real_account explicitly after Demo testing."
            )
        if not st.algo_trading_enabled:
            raise RuntimeError(
                "MT5_ALGO_TRADING_OFF: Please click the 'Algo Trading' button in MT5 toolbar so it turns green."
            )

        mt5 = self._mt5()
        resolved = self.resolve_symbol(intent.symbol)
        sym_info = mt5.symbol_info(resolved)
        tick = mt5.symbol_info_tick(resolved)
        if sym_info is None or tick is None:
            raise RuntimeError(f"Market tick unavailable for {resolved}")

        digits = int(getattr(sym_info, "digits", 2))
        is_buy = intent.direction == Direction.BUY
        exec_price = float(tick.ask if is_buy else tick.bid)
        if exec_price <= 0:
            raise RuntimeError(f"Zero tick price for {resolved} — check Market Watch feed")

        sl_dist = abs(intent.entry_price - intent.stop_loss)
        tp_dist = abs(intent.take_profit - intent.entry_price)
        sl = round(exec_price - sl_dist if is_buy else exec_price + sl_dist, digits)
        tp = round(exec_price + tp_dist if is_buy else exec_price - tp_dist, digits)

        filling_mask = int(getattr(sym_info, "filling_mode", 2))
        if filling_mask & 2:
            filling = getattr(mt5, "ORDER_FILLING_IOC", 1)
        elif filling_mask & 1:
            filling = getattr(mt5, "ORDER_FILLING_FOK", 0)
        else:
            filling = getattr(mt5, "ORDER_FILLING_RETURN", 2)

        order_type = getattr(mt5, "ORDER_TYPE_BUY", 0) if is_buy else getattr(mt5, "ORDER_TYPE_SELL", 1)
        action = getattr(mt5, "TRADE_ACTION_DEAL", 1)
        gtc = getattr(mt5, "ORDER_TIME_GTC", 0)

        request = {
            "action": action,
            "symbol": resolved,
            "volume": float(intent.volume_lots),
            "type": order_type,
            "price": round(exec_price, digits),
            "sl": sl,
            "tp": tp,
            "deviation": 30,
            "magic": int(intent.magic_number),
            "comment": f"Aegis:{intent.strategy_id[:14]}",
            "type_time": gtc,
            "type_filling": filling,
        }
        result = mt5.order_send(request)
        if result is None:
            raise RuntimeError(f"MT5 order_send returned None: {mt5.last_error()}")

        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        if int(result.retcode) != done_code:
            raise RuntimeError(
                f"MT5 order rejected (retcode={result.retcode}): {getattr(result, 'comment', '')}"
            )

        fill_px = float(getattr(result, "price", exec_price)) or exec_price
        point = float(getattr(sym_info, "point", 0.01)) or 0.01
        slippage_pips = round(abs(fill_px - intent.entry_price) / (point * 10.0), 2)

        return ExecutionReport(
            intent_id=intent.intent_id,
            proposal_id=intent.proposal_id,
            account_id=intent.account_id,
            strategy_id=intent.strategy_id,
            symbol=resolved,
            direction=intent.direction,
            volume_lots=float(intent.volume_lots),
            broker_ticket=f"MT5-{int(result.order)}",
            status="FILLED",
            fill_price=fill_px,
            stop_loss=sl,
            take_profit=tp,
            slippage_pips=slippage_pips,
            executed_at=datetime.now(timezone.utc),
        )

    def fetch_closed_deals(self, hours_back: int = 24) -> list[dict[str, Any]]:
        if self.use_subprocess_isolation:
            return self._call_worker("closed_deals", {"hours_back": hours_back})
        return self._fetch_closed_deals_sync(hours_back)

    def _fetch_closed_deals_sync(self, hours_back: int = 24) -> list[dict[str, Any]]:
        with self._lock:
            ok, err = self.ensure_initialized()
            if not ok:
                raise RuntimeError(err or "MT5 not initialized")
            mt5 = self._mt5()
            end = datetime.now(timezone.utc) + timedelta(minutes=5)
            start = end - timedelta(hours=hours_back)
            deals = mt5.history_deals_get(start, end) or []
            deal_entry_out = getattr(mt5, "DEAL_ENTRY_OUT", 1)
            closed: list[dict[str, Any]] = []
            for d in deals:
                if int(getattr(d, "entry", -1)) == deal_entry_out:
                    closed.append(
                        {
                            "ticket": str(d.ticket),
                            "order": str(d.order),
                            "symbol": str(d.symbol),
                            "volume": float(d.volume),
                            "price": float(d.price),
                            "profit": float(d.profit),
                            "magic": int(d.magic),
                            "comment": str(getattr(d, "comment", "")),
                            "time": datetime.fromtimestamp(int(d.time), tz=timezone.utc).isoformat(),
                        }
                    )
            return closed

    def get_open_positions(self) -> list[dict[str, Any]]:
        if self.use_subprocess_isolation:
            return self._call_worker("positions")
        return self._get_open_positions_sync()

    def _get_open_positions_sync(self) -> list[dict[str, Any]]:
        with self._lock:
            ok, err = self.ensure_initialized()
            if not ok:
                raise RuntimeError(err or "MT5 not initialized")
            mt5 = self._mt5()
            raw = mt5.positions_get() or []
            return [
                {
                    "ticket": int(p.ticket),
                    "symbol": str(p.symbol),
                    "direction": "BUY" if int(p.type) == 0 else "SELL",
                    "volume": float(p.volume),
                    "price_open": float(p.price_open),
                    "price_current": float(getattr(p, "price_current", p.price_open)),
                    "sl": float(p.sl),
                    "tp": float(p.tp),
                    "profit": float(p.profit),
                    "magic": int(p.magic),
                    "comment": str(getattr(p, "comment", "")),
                }
                for p in raw
            ]

    def close_position(self, ticket: int) -> dict[str, Any]:
        if self.use_subprocess_isolation:
            return self._call_worker("close_position", {"ticket": ticket})
        return self._close_position_locked(ticket)

    def _close_position_locked(self, ticket: int) -> dict[str, Any]:
        with self._lock:
            return self._close_position_body(ticket)

    def _close_position_body(self, ticket: int) -> dict[str, Any]:
        st = self._status_sync()
        if not st.connected:
            raise RuntimeError(st.error or "MT5 terminal is not connected")
        if st.trade_mode == "REAL" and not self.allow_real_account:
            raise RuntimeError("SAFETY_BLOCK: Real-money MT5 close is locked.")
        if not st.algo_trading_enabled:
            raise RuntimeError("MT5_ALGO_TRADING_OFF: Enable Algo Trading in MT5 first.")

        mt5 = self._mt5()
        positions = mt5.positions_get(ticket=ticket) or []
        if not positions:
            raise RuntimeError(f"Position ticket #{ticket} not found in MT5")
        pos = positions[0]
        sym = str(pos.symbol)
        tick = mt5.symbol_info_tick(sym)
        sym_info = mt5.symbol_info(sym)
        if tick is None or sym_info is None:
            raise RuntimeError(f"Tick/symbol unavailable for {sym}")

        is_buy = int(pos.type) == 0
        close_type = getattr(mt5, "ORDER_TYPE_SELL", 1) if is_buy else getattr(mt5, "ORDER_TYPE_BUY", 0)
        close_px = float(tick.bid if is_buy else tick.ask)
        digits = int(getattr(sym_info, "digits", 2))
        filling_mask = int(getattr(sym_info, "filling_mode", 2))
        filling = (
            getattr(mt5, "ORDER_FILLING_IOC", 1)
            if (filling_mask & 2)
            else (getattr(mt5, "ORDER_FILLING_FOK", 0) if (filling_mask & 1) else getattr(mt5, "ORDER_FILLING_RETURN", 2))
        )
        req = {
            "action": getattr(mt5, "TRADE_ACTION_DEAL", 1),
            "symbol": sym,
            "volume": float(pos.volume),
            "type": close_type,
            "position": int(ticket),
            "price": round(close_px, digits),
            "deviation": 30,
            "magic": int(pos.magic),
            "comment": "Aegis:Close",
            "type_time": getattr(mt5, "ORDER_TIME_GTC", 0),
            "type_filling": filling,
        }
        res = mt5.order_send(req)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        if res is None or int(res.retcode) != done_code:
            raise RuntimeError(f"MT5 close rejected: {getattr(res, 'comment', mt5.last_error())}")
        return {
            "closed_ticket": ticket,
            "symbol": sym,
            "close_price": float(getattr(res, "price", close_px)) or close_px,
            "profit": float(pos.profit),
        }
