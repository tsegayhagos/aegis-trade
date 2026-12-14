from __future__ import annotations

import ast
import json
import subprocess
import sys

from packages.contracts.models import (
    AccountState,
    Candle,
    Direction,
    SignalProposal,
    Timeframe,
)
from services.strategy_engine.base import BaseStrategy


class SandboxSecurityError(ValueError):
    """Raised when creator strategy code violates static or runtime sandbox policy."""


ALLOWED_IMPORTS = {"math", "statistics"}
FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
}


def validate_strategy_ast(source_code: str) -> None:
    """Static AST security check preventing OS, network, filesystem, or reflection escapes."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error in strategy code: {exc}") from exc

    has_evaluate = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate_bar":
            has_evaluate = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxSecurityError(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                raise SandboxSecurityError(f"Forbidden import from: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Forbidden builtin call: {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxSecurityError(f"Forbidden dunder attribute access: {node.attr}")

    if not has_evaluate:
        raise SandboxSecurityError("Strategy must define `def evaluate_bar(candles, symbol):`")


_RUNNER_BOOTSTRAP = """
import json, math, statistics, sys
SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "round": round, "range": range, "enumerate": enumerate, "zip": zip,
    "float": float, "int": int, "bool": bool, "str": str,
    "list": list, "dict": dict, "tuple": tuple, "sorted": sorted,
    "any": any, "all": all, "True": True, "False": False, "None": None,
}
payload = json.loads(sys.stdin.read())
ns = {"__builtins__": SAFE_BUILTINS, "math": math, "statistics": statistics}
exec(compile(payload["code"], "<creator_strategy>", "exec"), ns, ns)
res = ns["evaluate_bar"](payload["candles"], payload["symbol"])
print(json.dumps(res))
"""


class SandboxedPythonStrategy(BaseStrategy):
    """
    Black-Box Creator Strategy Plugin:
      - Keeps creator source code hidden from subscribers (IP protection)
      - Validates AST & executes inside an isolated `-I` Python subprocess with 2.5s timeout
    """

    def __init__(
        self,
        strategy_id: str,
        name: str,
        description: str,
        source_code: str,
        supported_symbols: tuple[str, ...] = ("XAUUSD", "EURUSD", "GBPUSD"),
        timeout_seconds: float = 2.5,
    ) -> None:
        validate_strategy_ast(source_code)
        self.strategy_id = strategy_id
        self.name = name
        self.description = description
        self._source_code = source_code  # Private: never exposed in API responses
        self.supported_symbols = supported_symbols
        self.timeout_seconds = timeout_seconds

    def evaluate(
        self,
        symbol: str,
        mtf_candles: dict[Timeframe, list[Candle]],
        account: AccountState | None = None,
    ) -> SignalProposal | None:
        m15 = mtf_candles.get(Timeframe.M15, [])
        if not m15:
            return None

        serialized = [
            {
                "timestamp": c.timestamp.isoformat(),
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
            }
            for c in m15[-120:]
        ]
        stdin_data = json.dumps(
            {"code": self._source_code, "candles": serialized, "symbol": symbol}
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_BOOTSTRAP],
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            raise SandboxSecurityError(f"Sandbox runtime error: {proc.stderr.strip()[:240]}")

        raw = proc.stdout.strip()
        if not raw or raw == "null":
            return None
        sig = json.loads(raw)
        if not sig:
            return None

        return SignalProposal(
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            symbol=symbol,
            direction=Direction(sig["direction"]),
            entry_price=float(sig["entry_price"]),
            stop_loss=float(sig["stop_loss"]),
            take_profits=[float(x) for x in sig["take_profits"]],
            invalidation_rule=str(sig.get("invalidation_rule", "Black-box invalidation")),
            confidence_score=float(sig.get("confidence_score", 0.74)),
            regime_tag="SANDBOX_BLACKBOX",
            reason_tags=["BLACKBOX_SANDBOX_VERIFIED"],
            metadata={"poi_type": "BLACKBOX_CREATOR"},
        )
