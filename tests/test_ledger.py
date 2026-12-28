"""Your first pytest suite — and the argument for 'engines never import
Streamlit' made concrete.

HOW PYTEST WORKS (60-second version)
------------------------------------
* Any function named test_* in a file named test_* is a test.
* A bare `assert` is the whole assertion API — pytest rewrites asserts to
  show you both sides on failure.
* A FIXTURE (the @pytest.fixture below) is reusable setup: any test that
  names `con` as a parameter receives a fresh, isolated, in-memory
  database. No test can pollute another; no test touches your tracker.db.
* Run with:  pytest tests/ -v

Notice what we're NOT testing: Streamlit. The UI has no logic to test —
that was the point of the split. If a button misbehaves, the bug is either
here (provable) or it's three lines of glue (readable).
"""

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from stocktool import links, entry, marketdata
from stocktool.lotmatch import run_fifo

SCHEMA = (Path(__file__).parent.parent / "stocktool" / "schema.sql").read_text()


@pytest.fixture
def con():
    """Fresh in-memory DB per test. ':memory:' lives only in RAM and
    vanishes when the connection closes — perfect test isolation."""
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript(SCHEMA)
    yield c
    c.close()


def _seed_sell_with_inferred_link(con):
    """A sell and a same-day buy, linked at INFERRED confidence —
    exactly what the migration produced 24 times."""
    con.execute("""INSERT INTO decisions (id, decided_on, ticker, action, qty, price)
                   VALUES (1,'2026-01-28','GLD','SELL',5,250.0)""")
    con.execute("""INSERT INTO decisions (id, decided_on, ticker, action, qty, price)
                   VALUES (2,'2026-01-28','GLDM','BUY',25,49.8)""")
    con.execute("""INSERT INTO proceeds_links
                   (id, sell_decision_id, destination_kind, dest_decision_id, confidence)
                   VALUES (10,1,'DECISION',2,'INFERRED')""")
    con.commit()


# ---------------------------------------------------------------- links --

def test_pending_links_surfaces_unconfirmed(con):
    _seed_sell_with_inferred_link(con)
    q = links.pending_links(con)
    assert len(q) == 1
    assert q[0]["confidence"] == "INFERRED"
    assert q[0]["dest_ticker"] == "GLDM"
    assert q[0]["proceeds"] == pytest.approx(1250.0)


def test_confirm_removes_from_queue(con):
    _seed_sell_with_inferred_link(con)
    links.resolve_link(con, 10, "DECISION", dest_decision_id=2)
    assert links.pending_links(con) == []
    assert links.queue_stats(con)["confirmed"] == 1


def test_correct_to_cash_nulls_destination(con):
    """Rejecting a bad inference must also clear the stale dest id —
    a CASH link pointing at a decision would be a lie in two columns."""
    _seed_sell_with_inferred_link(con)
    links.resolve_link(con, 10, "CASH")
    row = con.execute("SELECT * FROM proceeds_links WHERE id=10").fetchone()
    assert row["destination_kind"] == "CASH"
    assert row["dest_decision_id"] is None
    assert row["confidence"] == "CONFIRMED"


def test_candidates_ordered_by_date_distance(con):
    con.execute("""INSERT INTO decisions (id, decided_on, ticker, action, qty, price)
                   VALUES (1,'2026-03-10','QS','SELL',10,9.3)""")
    for i, (day, tkr) in enumerate(
        [("2026-03-12", "NVDA"), ("2026-03-10", "CEG"), ("2026-03-30", "FAR")],
        start=2,
    ):
        con.execute("""INSERT INTO decisions (id, decided_on, ticker, action, qty, price)
                       VALUES (?,?,?,'BUY',1,100)""", (i, day, tkr))
    cands = links.candidate_destinations(con, 1, window_days=7)
    assert [c["ticker"] for c in cands] == ["CEG", "NVDA"]  # FAR outside window


def test_split_proceeds_two_links(con):
    _seed_sell_with_inferred_link(con)
    links.resolve_link(con, 10, "DECISION", dest_decision_id=2, amount=800.0)
    links.add_link(con, 1, "CASH", amount=450.0)
    rows = con.execute(
        "SELECT * FROM proceeds_links WHERE sell_decision_id=1").fetchall()
    assert len(rows) == 2
    assert sum(r["amount"] for r in rows) == pytest.approx(1250.0)


def test_bad_kind_rejected(con):
    _seed_sell_with_inferred_link(con)
    with pytest.raises(ValueError):
        links.resolve_link(con, 10, "VIBES")


# ---------------------------------------------------------------- entry --

def test_new_sell_enters_review_queue(con, monkeypatch):
    """Invariant 3: no sell escapes the 'where did the money go' question.
    monkeypatch swaps the network call for a stub — tests never hit Yahoo."""
    monkeypatch.setattr(marketdata, "compute_snapshot",
                        lambda t: {"spy_close": 620.0, "vix_close": 14.2,
                                   "mom_30d": 0.05, "mom_90d": 0.11,
                                   "pct_off_52w_high": -0.03})
    entry.record_decision(con, ticker="nvda", action="BUY", qty=4, price=180.0)
    sid = entry.record_decision(con, ticker="NVDA", action="SELL",
                                qty=4, price=195.0, conviction=3)
    q = links.pending_links(con)
    assert len(q) == 1 and q[0]["sell_id"] == sid


def test_snapshot_written_with_decision(con, monkeypatch):
    monkeypatch.setattr(marketdata, "compute_snapshot",
                        lambda t: {"spy_close": 620.0, "vix_close": 14.2,
                                   "mom_30d": None, "mom_90d": None,
                                   "pct_off_52w_high": None})
    did = entry.record_decision(con, ticker="CEG", action="BUY",
                                qty=2, price=310.0, conviction=4,
                                thesis="Nuclear demand")
    snap = con.execute("SELECT * FROM snapshots WHERE decision_id=?",
                       (did,)).fetchone()
    assert snap["vix_close"] == pytest.approx(14.2)
    # thesis vocabulary grew from use, no schema change needed
    assert "Nuclear demand" in entry.thesis_vocab(con)


def test_fifo_reruns_after_entry(con, monkeypatch):
    monkeypatch.setattr(marketdata, "compute_snapshot", lambda t: {})
    entry.record_decision(con, ticker="QS", action="BUY", qty=10, price=5.76,
                          decided_on="2024-06-01")
    entry.record_decision(con, ticker="QS", action="BUY", qty=10, price=7.20,
                          decided_on="2025-02-01")
    entry.record_decision(con, ticker="QS", action="SELL", qty=12, price=9.00,
                          decided_on="2026-01-05")
    rows = con.execute("""SELECT l.cost_basis, c.qty FROM closures c
                          JOIN lots l ON l.id=c.lot_id
                          ORDER BY l.opened_on""").fetchall()
    # FIFO: the sell consumed all of the old 5.76 lot, then 2sh of the 7.20 lot
    assert [(r["cost_basis"], r["qty"]) for r in rows] == [(5.76, 10.0), (7.20, 2.0)]


def test_garbage_rejected_before_write(con):
    with pytest.raises(ValueError):
        entry.record_decision(con, ticker="", action="BUY", qty=1, price=1)
    with pytest.raises(ValueError):
        entry.record_decision(con, ticker="X", action="HOLD", qty=1, price=1)
    assert con.execute("SELECT COUNT(*) c FROM decisions").fetchone()["c"] == 0


# ---------------------------------------------------------------------------
# Refresh window — must cover every cached row, or adj_close goes stale
# ---------------------------------------------------------------------------

def _days_ago(n):
    return (date.today() - timedelta(days=n)).isoformat()


def test_full_history_lookback_empty_and_recent_use_minimum(con):
    assert marketdata.full_history_lookback(con) == 400
    con.execute("INSERT INTO prices VALUES ('SPY',?,1,1)", (_days_ago(5),))
    assert marketdata.full_history_lookback(con) == 400


def test_full_history_lookback_reaches_earliest_row(con):
    con.execute("""INSERT INTO decisions (decided_on,ticker,action,qty,price)
                   VALUES (?,'AAA','BUY',1,1)""", (_days_ago(900),))
    assert marketdata.full_history_lookback(con) == 910
    # A cached price older than the first trade must be re-fetched too, but
    # unpadded, or every run would push the window further back.
    con.execute("INSERT INTO prices VALUES ('SPY',?,1,1)", (_days_ago(1000),))
    assert marketdata.full_history_lookback(con) == 1000


def test_init_db_adds_estimate_flag_to_older_database(tmp_path):
    """A tracker.db from before the column existed gains it, rows intact."""
    from stocktool.db import connect, init_db
    path = tmp_path / "old.db"
    old = connect(path)
    old.executescript(SCHEMA)
    old.execute("ALTER TABLE proceeds_links DROP COLUMN amount_estimated")
    sell = _seed_sell_with_inferred_link(old)
    old.commit()
    old.close()
    for _ in range(2):                      # second open must be a no-op
        c = init_db(path)
        assert c.execute("SELECT amount_estimated e FROM proceeds_links"
                         ).fetchone()["e"] == 0
        c.close()
