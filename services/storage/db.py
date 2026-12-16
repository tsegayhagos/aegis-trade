from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from packages.contracts.models import ExecutionReport, JournalEntry


class SQLiteStore:
    """Lightweight durable persistence for executions, journal entries, and RL state."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path and str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path) if db_path else ":memory:"
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS executions (
                execution_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS journal_entries (
                entry_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE TABLE IF NOT EXISTS kv_state (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
        self._conn.commit()

    def save_execution(self, report: ExecutionReport) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO executions (execution_id, account_id, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (report.execution_id, report.account_id, report.model_dump_json(), report.executed_at.isoformat()),
        )
        self._conn.commit()

    def list_executions(self) -> list[ExecutionReport]:
        rows = self._conn.execute(
            "SELECT payload_json FROM executions ORDER BY created_at DESC"
        ).fetchall()
        return [ExecutionReport.model_validate_json(r[0]) for r in rows]

    def save_journal_entry(self, entry: JournalEntry) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO journal_entries (entry_id, account_id, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (entry.entry_id, entry.account_id, entry.model_dump_json(), entry.created_at.isoformat()),
        )
        self._conn.commit()

    def list_journal_entries(self) -> list[JournalEntry]:
        rows = self._conn.execute(
            "SELECT payload_json FROM journal_entries ORDER BY created_at DESC"
        ).fetchall()
        return [JournalEntry.model_validate_json(r[0]) for r in rows]

    def save_kv(self, k: str, v: str) -> None:
        self._conn.execute("INSERT OR REPLACE INTO kv_state (key, value_json) VALUES (?, ?)", (k, v)); self._conn.commit()
    def load_kv(self, k: str) -> str | None:
        r = self._conn.execute("SELECT value_json FROM kv_state WHERE key = ?", (k,)).fetchone()
        return r[0] if r else None
    def close(self) -> None:
        self._conn.close()
