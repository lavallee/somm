import subprocess
import sys
import time

import pytest
from somm.spend_reservation import Charge, SpendDenied, SpendReservations

# A separate interpreter, not multiprocessing: spawn would re-import this test
# module by its rootdir-relative name, and fork is unsafe in a threaded runner.
_WORKER = """
import sys, time
from pathlib import Path
from somm.spend_reservation import Charge, SpendReservations

path, entered, release = map(Path, sys.argv[1:4])

def transport(request_id, counterparty, maximum):
    assert (request_id, counterparty, maximum) == ("a", "fixture", 80)
    entered.touch()
    deadline = time.monotonic() + 15
    while not release.exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return Charge("synthetic-a", 30)

SpendReservations(path).dispatch("a", "fixture", 80, transport)
"""


def _wait_for(path, seconds=15):
    deadline = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _must_not_send(*args):
    pytest.fail("transport reached on a denied or replayed request")


@pytest.fixture
def ledger(tmp_path):
    return SpendReservations.provision(
        tmp_path / "spend.sqlite",
        ceiling=100,
        per_action=80,
        counterparties={"fixture"},
        expires_at=int(time.time()) + 60,
    )


def test_two_processes_reserve_before_dispatch(tmp_path, ledger):
    entered, release = tmp_path / "entered", tmp_path / "release"
    worker = subprocess.Popen(
        [sys.executable, "-c", _WORKER, str(tmp_path / "spend.sqlite"), str(entered), str(release)]
    )
    try:
        assert _wait_for(entered)
        with pytest.raises(SpendDenied, match="pending"):
            ledger.dispatch("a", "fixture", 80, _must_not_send)
        with pytest.raises(SpendDenied, match="ceiling"):
            ledger.dispatch("b", "fixture", 70, _must_not_send)
        print("IN FLIGHT: duplicate a denied; distinct b denied (80 reserved + 70 > 100)")
    finally:
        release.touch()
        try:
            worker.wait(15)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
    assert worker.returncode == 0
    receipt = ledger.dispatch("a", "fixture", 80, _must_not_send)
    assert receipt == Charge("synthetic-a", 30)
    released = ledger.dispatch("b", "fixture", 70, lambda *_: Charge("synthetic-b", 70))
    assert released == Charge("synthetic-b", 70)
    with pytest.raises(SpendDenied, match="ceiling"):
        ledger.dispatch("c", "fixture", 1, _must_not_send)
    print(f"SETTLED: a replayed {receipt}; b admitted {released}; c denied at 100")


def test_scope_and_conflicting_replay(ledger, monkeypatch):
    with pytest.raises(SpendDenied, match="counterparty"):
        ledger.dispatch("a", "unknown", 1, _must_not_send)
    with pytest.raises(SpendDenied, match="per-action"):
        ledger.dispatch("a", "fixture", 81, _must_not_send)
    ledger.dispatch("a", "fixture", 1, lambda *_: Charge("synthetic-a", 1))
    with pytest.raises(SpendDenied, match="different terms"):
        ledger.dispatch("a", "fixture", 2, _must_not_send)
    monkeypatch.setattr("somm.spend_reservation.time.time", lambda: 10**12)
    with pytest.raises(SpendDenied, match="expired"):
        ledger.dispatch("b", "fixture", 1, _must_not_send)
    print("SCOPE: unknown counterparty, per-action overage, changed retry and expired grant denied")


def test_ambiguous_transport_failure_requires_reconciliation(ledger):
    def lost_reply(*args):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        ledger.dispatch("a", "fixture", 80, lost_reply)
    with pytest.raises(SpendDenied, match="pending"):
        ledger.dispatch("a", "fixture", 80, _must_not_send)
    with pytest.raises(SpendDenied, match="ceiling"):
        ledger.dispatch("b", "fixture", 21, _must_not_send)
    no_charge = Charge("synthetic-no-charge", 0)
    ledger.reconcile("a", no_charge)
    ledger.reconcile("a", no_charge)
    with pytest.raises(SpendDenied, match="conflicting"):
        ledger.reconcile("a", Charge("different", 1))
    assert ledger.dispatch("a", "fixture", 80, _must_not_send) == no_charge
    assert ledger.dispatch("b", "fixture", 80, lambda *_: Charge("synthetic-b", 80)).usd_micros == 80
    print("TIMEOUT: 80 stayed reserved; confirmed zero released capacity; conflicting receipt denied")


def test_transport_overrun_freezes_scope(ledger):
    receipt = ledger.dispatch("a", "fixture", 10, lambda *_: Charge("synthetic-overrun", 11))
    assert receipt.usd_micros == 11
    with pytest.raises(SpendDenied, match="ceiling"):
        ledger.dispatch("b", "fixture", 1, _must_not_send)
    print("OVERCHARGE: actual 11 recorded against maximum 10; further dispatch denied")
