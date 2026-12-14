"""Isolated worker process for native MetaTrader5 IPC calls so FastAPI's GIL can never block."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bridges.mt5_ea.mt5_live import MT5LiveConnector
from packages.contracts.models import AccountState, TradeIntent


def main() -> None:
    req = json.loads(sys.stdin.read())
    op = req["op"]
    allow_real = bool(req.get("allow_real", False))
    conn = MT5LiveConnector(allow_real_account=allow_real, use_subprocess_isolation=False)

    if op == "status":
        st = conn.status()
        print(json.dumps(st.__dict__))
    elif op == "positions":
        print(json.dumps(conn.get_open_positions()))
    elif op == "candles":
        mtf = conn.fetch_mtf_candles(
            req["symbol"],
            count_m15=int(req.get("count_m15", 240)),
            count_h1=int(req.get("count_h1", 120)),
            count_h4=int(req.get("count_h4", 80)),
        )
        out = {tf.value: [c.model_dump(mode="json") for c in bars] for tf, bars in mtf.items()}
        print(json.dumps(out))
    elif op == "sync_account":
        acc = AccountState.model_validate(req["account"])
        synced = conn.sync_account_state(acc)
        print(synced.model_dump_json())
    elif op == "execute":
        intent = TradeIntent.model_validate(req["intent"])
        rep = conn.execute_intent(intent)
        print(rep.model_dump_json())
    elif op == "closed_deals":
        print(json.dumps(conn.fetch_closed_deals(hours_back=int(req.get("hours_back", 24)))))
    elif op == "close_position":
        print(json.dumps(conn.close_position(int(req["ticket"]))))
    else:
        raise ValueError(f"Unknown MT5 worker op: {op}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"__error__": str(exc)}))
        sys.exit(1)
