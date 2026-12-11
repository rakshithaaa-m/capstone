"""
Ticket store: the agent's draft maintenance tickets become persistent work orders, and every
human decision on them is recorded. SQLite, one file (operations/tickets.db, not in git).

Lifecycle:  draft --(operator approves)--> approved --(technician closes)--> done
                  `--(operator rejects)--> rejected
The agent can only create or refresh a *draft*; approving, rejecting and closing need a named
person. The agent's text is a *suggested* action; closing a work order also needs the action
the technician actually took, kept next to the suggestion. Every change is appended to
ticket_events (who, when, what), which is never updated.

    python ticket_store.py list [--status draft]     # print work orders
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path("operations/tickets.db")
STATUSES = ("draft", "approved", "rejected", "done")
TRANSITIONS = {"approve": ("draft", "approved"), "reject": ("draft", "rejected"), "close": ("approved", "done")}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    serial_number TEXT NOT NULL,
    drive_model TEXT,
    priority TEXT,
    root_cause TEXT,
    recommended_action TEXT,
    technician_slot TEXT,
    parts_available INTEGER,
    assessment_as_of TEXT,
    agent_mode TEXT,
    decision_source TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    decided_by TEXT,
    decided_at TEXT,
    decision_note TEXT,
    payload TEXT,
    action_taken TEXT,
    closed_by TEXT,
    closed_at TEXT
);
CREATE TABLE IF NOT EXISTS ticket_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    at TEXT NOT NULL,
    actor TEXT NOT NULL,
    event TEXT NOT NULL,
    note TEXT
);
"""


_ADDED_COLUMNS = {"action_taken": "TEXT", "closed_by": "TEXT", "closed_at": "TEXT"}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def connect(db: Path | str = DB_PATH) -> sqlite3.Connection:
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA)
    have = {r["name"] for r in con.execute("PRAGMA table_info(tickets)")}
    for col, typ in _ADDED_COLUMNS.items():  # databases created before these columns existed
        if col not in have:
            con.execute(f"ALTER TABLE tickets ADD COLUMN {col} {typ}")
    return con


def _event(con: sqlite3.Connection, ticket_id: str, actor: str, event: str, note: str | None = None) -> None:
    con.execute("INSERT INTO ticket_events (ticket_id, at, actor, event, note) VALUES (?, ?, ?, ?, ?)",
                (ticket_id, _now(), actor, event, note))


def save_draft(ticket: dict[str, Any], agent_mode: str = "", decision_source: str = "",
               db: Path | str = DB_PATH) -> dict[str, Any]:
    """Store the agent's draft. Re-running the agent refreshes an open draft; a ticket that a
    person has already decided is never overwritten by the agent."""
    tid = str(ticket["ticket_id"])
    with closing(connect(db)) as con, con:
        row = con.execute("SELECT status FROM tickets WHERE ticket_id = ?", (tid,)).fetchone()
        if row is not None and row["status"] != "draft":
            return get(tid, db)
        vals = (str(ticket.get("serial_number", "")), ticket.get("drive_model"), ticket.get("priority"),
                ticket.get("root_cause"), ticket.get("recommended_action"), ticket.get("technician_slot"),
                None if ticket.get("parts_available") is None else int(bool(ticket["parts_available"])),
                ticket.get("assessment_as_of"), agent_mode, decision_source, json.dumps(ticket, default=str))
        if row is None:
            con.execute("""INSERT INTO tickets (serial_number, drive_model, priority, root_cause,
                           recommended_action, technician_slot, parts_available, assessment_as_of,
                           agent_mode, decision_source, payload, ticket_id, status, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?)""",
                        vals + (tid, _now(), _now()))
            _event(con, tid, "agent", "drafted", f"{agent_mode} / {decision_source}")
        else:
            con.execute("""UPDATE tickets SET serial_number=?, drive_model=?, priority=?, root_cause=?,
                           recommended_action=?, technician_slot=?, parts_available=?, assessment_as_of=?,
                           agent_mode=?, decision_source=?, payload=?, updated_at=? WHERE ticket_id=?""",
                        vals + (_now(), tid))
            _event(con, tid, "agent", "redrafted", f"{agent_mode} / {decision_source}")
    return get(tid, db)


def decide(ticket_id: str, action: str, actor: str, note: str = "", db: Path | str = DB_PATH,
           action_taken: str = "") -> dict[str, Any]:
    """approve / reject a draft, or close an approved ticket. Needs a named person; closing
    also needs the action actually taken, which may differ from the suggested action."""
    if action not in TRANSITIONS:
        raise ValueError(f"unknown action {action!r}")
    actor = (actor or "").strip()
    if not actor or actor.lower() == "agent":
        raise ValueError("a named person is required to approve, reject or close a ticket")
    action_taken = (action_taken or "").strip()
    if action == "close" and not action_taken:
        raise ValueError("describe the action actually taken before closing the work order")
    frm, to = TRANSITIONS[action]
    closing_now = action == "close"
    with closing(connect(db)) as con, con:
        cur = con.execute("""UPDATE tickets SET status=?, updated_at=?, decided_by=COALESCE(?, decided_by),
                             decided_at=COALESCE(?, decided_at), decision_note=COALESCE(?, decision_note),
                             action_taken=COALESCE(?, action_taken), closed_by=COALESCE(?, closed_by),
                             closed_at=COALESCE(?, closed_at)
                             WHERE ticket_id=? AND status=?""",
                          (to, _now(), None if closing_now else actor,
                           None if closing_now else _now(), None if closing_now else (note or None),
                           action_taken if closing_now else None, actor if closing_now else None,
                           _now() if closing_now else None, ticket_id, frm))
        if cur.rowcount != 1:
            raise ValueError(f"ticket {ticket_id} is not in status '{frm}'")
        event_note = f"action taken: {action_taken}" if closing_now else (note or None)
        if closing_now and note:
            event_note += f" · note: {note}"
        _event(con, ticket_id, actor, {"approve": "approved", "reject": "rejected", "close": "closed"}[action],
               event_note)
    return get(ticket_id, db)


def get(ticket_id: str, db: Path | str = DB_PATH) -> dict[str, Any] | None:
    with closing(connect(db)) as con:
        row = con.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    return dict(row) if row else None


def list_tickets(status: str | None = None, db: Path | str = DB_PATH) -> list[dict[str, Any]]:
    q = "SELECT * FROM tickets" + (" WHERE status = ?" if status else "") + " ORDER BY updated_at DESC"
    with closing(connect(db)) as con:
        return [dict(r) for r in con.execute(q, (status,) if status else ())]


def events(ticket_id: str | None = None, db: Path | str = DB_PATH) -> list[dict[str, Any]]:
    q = "SELECT * FROM ticket_events" + (" WHERE ticket_id = ?" if ticket_id else "") + " ORDER BY event_id"
    with closing(connect(db)) as con:
        return [dict(r) for r in con.execute(q, (ticket_id,) if ticket_id else ())]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--status", choices=STATUSES)
    a = ap.parse_args()
    for t in list_tickets(a.status):
        print(f"{t['ticket_id']:<32} {t['status']:<9} {t['priority'] or '':<7} "
              f"{t['decided_by'] or '':<14} {t['updated_at']}"
              + (f"  taken: {t['action_taken']}" if t.get("action_taken") else ""))
