"""Pre-dispatch reservations for a dispatcher with a bounded transport.

The dispatcher owns this database and chooses the scope and maximum charge.
Expose only its request interface to runners. All amounts are integer USD
micros. Transport must honor the maximum across all billable attempts.
"""

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


class SpendDenied(Exception):
    """The request requires review or exceeds its authority."""


@dataclass(frozen=True)
class Charge:
    reference: str
    usd_micros: int


def _amount(value: int) -> None:
    if type(value) is not int or not 0 <= value <= 10**15:
        raise ValueError("expected nonnegative integer USD micros, at most 10**15")


class SpendReservations:
    """One operator-provisioned SQLite ledger for one immutable job scope."""

    def __init__(self, path: Path):
        self._path = path.resolve()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @classmethod
    def provision(
        cls,
        path: Path,
        *,
        expires_at: int,
        ceiling: int,
        per_action: int,
        counterparties: set[str],
    ) -> "SpendReservations":
        """Set the grant once, from the operator side of the boundary."""
        _amount(ceiling)
        _amount(per_action)
        if not 0 < per_action <= ceiling or expires_at <= time.time() or not counterparties:
            raise ValueError("expected a future expiry, positive limits and permitted counterparties")
        ledger = cls(path)
        with closing(sqlite3.connect(ledger._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE grant_scope (
                expires_at INTEGER, ceiling INTEGER, per_action INTEGER, counterparties TEXT
            )""")
            db.execute(
                "INSERT INTO grant_scope VALUES (?, ?, ?, ?)",
                (expires_at, ceiling, per_action, json.dumps(sorted(counterparties))),
            )
            db.execute("""CREATE TABLE reservations (
                request_id TEXT PRIMARY KEY, counterparty TEXT NOT NULL,
                maximum INTEGER NOT NULL, reference TEXT, charged INTEGER
            )""")
        return ledger

    def dispatch(
        self,
        request_id: str,
        counterparty: str,
        maximum: int,
        send: Callable[[str, str, int], Charge],
    ) -> Charge:
        """Reserve once and dispatch once. Replay a final receipt by request ID.

        The trusted dispatcher binds the ID to one logical request and resolves
        its maximum. A transport failure leaves the reservation pending until
        authoritative reconciliation, including after expiry.
        """
        _amount(maximum)
        if not request_id or maximum == 0:
            raise ValueError("expected a request ID and positive maximum")
        with self._write() as db:
            previous = db.execute(
                "SELECT counterparty, maximum, reference, charged FROM reservations "
                "WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if previous is not None:
                if previous[:2] != (counterparty, maximum):
                    raise SpendDenied("request ID reused with different terms")
                if previous[3] is None:
                    raise SpendDenied("request is pending reconciliation")
                return Charge(previous[2], previous[3])

            expires_at, ceiling, per_action, allowed = db.execute(
                "SELECT expires_at, ceiling, per_action, counterparties FROM grant_scope"
            ).fetchone()
            if time.time() >= expires_at:
                raise SpendDenied("scope expired")
            if counterparty not in json.loads(allowed):
                raise SpendDenied("counterparty requires approval")
            if maximum > per_action:
                raise SpendDenied("per-action maximum exceeded")
            used, overrun = db.execute(
                "SELECT COALESCE(SUM(MIN(COALESCE(charged, maximum), maximum)), 0), MAX(charged > maximum) "
                "FROM reservations"
            ).fetchone()
            if overrun or used + maximum > ceiling:
                raise SpendDenied("scope ceiling unavailable")
            db.execute(
                "INSERT INTO reservations (request_id, counterparty, maximum) VALUES (?, ?, ?)",
                (request_id, counterparty, maximum),
            )
        charge = send(request_id, counterparty, maximum)
        self.reconcile(request_id, charge)
        return charge

    def reconcile(self, request_id: str, charge: Charge) -> None:
        """Record an authoritative outcome. Use zero only for confirmed no-charge."""
        _amount(charge.usd_micros)
        if not charge.reference:
            raise ValueError("expected an authoritative charge reference")
        with self._write() as db:
            updated = db.execute(
                "UPDATE reservations SET reference = ?, charged = ? "
                "WHERE request_id = ? AND charged IS NULL",
                (charge.reference, charge.usd_micros, request_id),
            )
            if updated.rowcount == 0:
                previous = db.execute(
                    "SELECT reference, charged FROM reservations WHERE request_id = ?",
                    (request_id,),
                ).fetchone()
                if previous != (charge.reference, charge.usd_micros):
                    raise SpendDenied("unknown request or conflicting charge")
