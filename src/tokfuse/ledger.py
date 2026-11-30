"""Atomic pre-flight USD reservation ledger (in-memory session + SQLite WAL daily cap)."""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


class BudgetExceededError(RuntimeError):
    """Raised when pre-flight reservation exceeds --max-usd or --daily-usd."""

    def __init__(self, message: str, *, scope: str, limit_usd: float, used_usd: float) -> None:
        super().__init__(message)
        self.scope = scope
        self.limit_usd = limit_usd
        self.used_usd = used_usd


@dataclass(frozen=True, slots=True)
class Reservation:
    reservation_id: str
    day_utc: str
    model: str
    reserved_usd: float
    est_input_tokens: int
    max_output_tokens: int


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    day_utc: str
    session_settled_usd: float
    session_reserved_usd: float
    session_calls: int
    session_input_tokens: int
    session_output_tokens: int
    session_tripped: int
    daily_settled_usd: float
    daily_reserved_usd: float
    daily_calls: int
    daily_tripped: int


def default_ledger_path() -> Path:
    override = os.environ.get("TOKFUSE_LEDGER_PATH")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "tokfuse" / "ledger.sqlite"


def _utc_today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class BudgetLedger:
    """Thread-safe and multi-process-safe pre-reservation budget tracker."""

    def __init__(
        self,
        *,
        max_usd: float | None = None,
        daily_usd: float | None = None,
        ledger_path: Path | None = None,
    ) -> None:
        self.max_usd = max_usd
        self.daily_usd = daily_usd
        self.ledger_path = ledger_path or (default_ledger_path() if daily_usd is not None else None)
        self._lock = threading.Lock()
        self._active: dict[str, Reservation] = {}
        self._settled_usd = 0.0
        self._reserved_usd = 0.0
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._tripped = 0

        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        assert self.ledger_path is not None
        conn = sqlite3.connect(
            str(self.ledger_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_spend (
                    day_utc TEXT PRIMARY KEY,
                    settled_usd REAL NOT NULL DEFAULT 0.0,
                    reserved_usd REAL NOT NULL DEFAULT 0.0,
                    calls INTEGER NOT NULL DEFAULT 0,
                    tripped INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def reserve(
        self,
        *,
        model: str,
        worst_case_usd: float,
        est_input_tokens: int,
        max_output_tokens: int,
        day_utc: str | None = None,
    ) -> Reservation:
        amount = max(0.0, float(worst_case_usd))
        day = day_utc or _utc_today()

        with self._lock:
            projected_session = self._settled_usd + self._reserved_usd + amount
            if self.max_usd is not None and projected_session > self.max_usd + 1e-12:
                self._tripped += 1
                self._record_db_trip(day)
                used = self._settled_usd + self._reserved_usd
                remaining = max(0.0, self.max_usd - used)
                raise BudgetExceededError(
                    f"Pre-flight reservation ${amount:.4f} for '{model}' exceeds session "
                    f"--max-usd ${self.max_usd:.4f} (${remaining:.4f} unreserved remaining).",
                    scope="session",
                    limit_usd=self.max_usd,
                    used_usd=used,
                )

            if self.ledger_path is not None:
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "INSERT INTO daily_spend (day_utc) VALUES (?) ON CONFLICT(day_utc) DO NOTHING",
                        (day,),
                    )
                    row = conn.execute(
                        "SELECT settled_usd, reserved_usd FROM daily_spend WHERE day_utc = ?",
                        (day,),
                    ).fetchone()
                    db_settled = float(row[0]) if row else 0.0
                    db_reserved = float(row[1]) if row else 0.0
                    projected_daily = db_settled + db_reserved + amount
                    if self.daily_usd is not None and projected_daily > self.daily_usd + 1e-12:
                        conn.execute(
                            "UPDATE daily_spend SET tripped = tripped + 1 WHERE day_utc = ?",
                            (day,),
                        )
                        conn.execute("COMMIT")
                        self._tripped += 1
                        used_daily = db_settled + db_reserved
                        rem_daily = max(0.0, self.daily_usd - used_daily)
                        raise BudgetExceededError(
                            f"Pre-flight reservation ${amount:.4f} for '{model}' exceeds "
                            f"--daily-usd ${self.daily_usd:.4f} (${rem_daily:.4f} remaining today).",
                            scope="daily",
                            limit_usd=self.daily_usd,
                            used_usd=used_daily,
                        )
                    conn.execute(
                        """
                        UPDATE daily_spend
                        SET reserved_usd = reserved_usd + ?, calls = calls + 1
                        WHERE day_utc = ?
                        """,
                        (amount, day),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                finally:
                    conn.close()

            res = Reservation(
                reservation_id=uuid.uuid4().hex,
                day_utc=day,
                model=model,
                reserved_usd=amount,
                est_input_tokens=est_input_tokens,
                max_output_tokens=max_output_tokens,
            )
            self._active[res.reservation_id] = res
            self._reserved_usd += amount
            self._calls += 1
            return res

    def _record_db_trip(self, day: str) -> None:
        if self.ledger_path is None:
            return
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO daily_spend (day_utc, tripped) VALUES (?, 1)
                ON CONFLICT(day_utc) DO UPDATE SET tripped = tripped + 1
                """,
                (day,),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def settle(
        self,
        reservation_id: str,
        *,
        actual_usd: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        actual = max(0.0, float(actual_usd))
        with self._lock:
            res = self._active.pop(reservation_id, None)
            if res is None:
                return
            self._reserved_usd = max(0.0, self._reserved_usd - res.reserved_usd)
            self._settled_usd += actual
            self._input_tokens += max(0, input_tokens)
            self._output_tokens += max(0, output_tokens)

            if self.ledger_path is not None:
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        """
                        UPDATE daily_spend
                        SET reserved_usd = MAX(0.0, reserved_usd - ?),
                            settled_usd = settled_usd + ?
                        WHERE day_utc = ?
                        """,
                        (res.reserved_usd, actual, res.day_utc),
                    )
                    conn.execute("COMMIT")
                finally:
                    conn.close()

    def refund_all_active(self) -> None:
        """Release any in-flight reservations on proxy shutdown."""
        with self._lock:
            pending = list(self._active.values())
            self._active.clear()
            self._reserved_usd = 0.0
            if not pending or self.ledger_path is None:
                return
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                for res in pending:
                    conn.execute(
                        """
                        UPDATE daily_spend
                        SET reserved_usd = MAX(0.0, reserved_usd - ?)
                        WHERE day_utc = ?
                        """,
                        (res.reserved_usd, res.day_utc),
                    )
                conn.execute("COMMIT")
            finally:
                conn.close()

    def snapshot(self, *, day_utc: str | None = None) -> LedgerSnapshot:
        day = day_utc or _utc_today()
        with self._lock:
            daily_settled = 0.0
            daily_reserved = 0.0
            daily_calls = 0
            daily_tripped = 0
            if self.ledger_path is not None and self.ledger_path.exists():
                conn = self._connect()
                try:
                    row = conn.execute(
                        "SELECT settled_usd, reserved_usd, calls, tripped FROM daily_spend WHERE day_utc = ?",
                        (day,),
                    ).fetchone()
                    if row:
                        daily_settled = float(row[0])
                        daily_reserved = float(row[1])
                        daily_calls = int(row[2])
                        daily_tripped = int(row[3])
                finally:
                    conn.close()
            return LedgerSnapshot(
                day_utc=day,
                session_settled_usd=self._settled_usd,
                session_reserved_usd=self._reserved_usd,
                session_calls=self._calls,
                session_input_tokens=self._input_tokens,
                session_output_tokens=self._output_tokens,
                session_tripped=self._tripped,
                daily_settled_usd=daily_settled,
                daily_reserved_usd=daily_reserved,
                daily_calls=daily_calls,
                daily_tripped=daily_tripped,
            )


def read_daily_status(ledger_path: Path, *, day_utc: str | None = None) -> LedgerSnapshot:
    day = day_utc or _utc_today()
    if not ledger_path.exists():
        return LedgerSnapshot(day, 0.0, 0.0, 0, 0, 0, 0, 0.0, 0.0, 0, 0)
    ledger = BudgetLedger(ledger_path=ledger_path)
    return ledger.snapshot(day_utc=day)


def reset_daily_ledger(ledger_path: Path, *, all_days: bool = False, day_utc: str | None = None) -> int:
    if not ledger_path.exists():
        return 0
    day = day_utc or _utc_today()
    ledger = BudgetLedger(ledger_path=ledger_path)
    conn = ledger._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        if all_days:
            cur = conn.execute("DELETE FROM daily_spend")
        else:
            cur = conn.execute("DELETE FROM daily_spend WHERE day_utc = ?", (day,))
        conn.execute("COMMIT")
        return cur.rowcount
    finally:
        conn.close()
