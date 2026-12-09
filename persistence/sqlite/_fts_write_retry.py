"""Classify and detach failures in derived FTS state without losing canonical writes."""
from __future__ import annotations

import logging
import sqlite3
from typing import Optional

from persistence.sqlite._schema_ddl import FTS_STALE_KEY

logger = logging.getLogger("hermes_state")


def _find_legacy_fts_orphan_rowid(self, next_id: int) -> Optional[int]:
    """Return a canonical-free rowid retained by legacy inline FTS.

    The internal-content layouts used before schema v23 expose ``*_content``
    shadow tables. Prefer an orphan at or above the next AUTOINCREMENT id so
    a failed multi-row append can be reproduced even when the collision was
    not on its first row. External-content layouts have no such shadow table
    and simply fall back to probing *next_id*.
    """
    for shadow_table in (
        "messages_fts_content",
        "messages_fts_trigram_content",
    ):
        exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (shadow_table,),
        ).fetchone()
        if exists is None:
            continue
        for at_or_above_next in (True, False):
            range_sql = "AND f.id >= ?" if at_or_above_next else ""
            params = (next_id,) if at_or_above_next else ()
            try:
                row = self._conn.execute(
                    f"SELECT f.id FROM {shadow_table} AS f "
                    "WHERE f.id > 0 "
                    f"AND f.id <= 9223372036854775807 {range_sql} "
                    "AND NOT EXISTS ("
                    "SELECT 1 FROM messages AS m WHERE m.id = f.id"
                    ") ORDER BY f.id LIMIT 1",
                    params,
                ).fetchone()
            except sqlite3.DatabaseError:
                break
            if row is not None:
                return int(row[0])
    return None


def _probe_fts_trigger_failure(self) -> bool:
    """Confirm a generic constraint originates in ``messages`` FTS triggers.

    This deliberately does not inspect exception text beyond requiring the
    caller's exact ``constraint failed`` shape. It inserts one disposable,
    known-valid canonical message at an unused id with the FTS triggers
    present. For legacy inline indexes it prefers a detected orphan rowid;
    otherwise it uses the next AUTOINCREMENT id. If that statement fails
    constraint, the probe drops only FTS triggers inside the *same manual
    transaction* and retries the identical insert. Success only after the
    trigger drop proves the canonical row is valid and derived FTS state is
    the failing phase.

    The transaction is always rolled back. The probe message, sqlite_sequence
    movement, and transactional trigger drops therefore leave no durable
    trace. Any uncertainty fails closed and the original exception remains
    visible to the caller.
    """
    from persistence.sqlite._schema import _drop_all_fts_triggers

    if not self._fts_enabled:
        return False

    self._raise_if_db_corrupt()
    self._halt_if_db_generation_changed()
    confirmed = False
    try:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                session_row = self._conn.execute(
                    "SELECT id FROM sessions ORDER BY started_at, id LIMIT 1"
                ).fetchone()
                if session_row is None:
                    return False
                session_id = session_row[0]
                next_id_row = self._conn.execute(
                    "SELECT COALESCE((SELECT seq FROM sqlite_sequence "
                    "WHERE name = 'messages'), 0) + 1"
                ).fetchone()
                next_id = int(next_id_row[0])
                probe_id = _find_legacy_fts_orphan_rowid(self, next_id) or next_id
                probe_values = (
                    probe_id,
                    session_id,
                    "system",
                    "__hermes_fts_trigger_probe__",
                    0.0,
                )
                probe_sql = (
                    "INSERT INTO messages "
                    "(id, session_id, role, content, timestamp) "
                    "VALUES (?, ?, ?, ?, ?)"
                )

                try:
                    self._conn.execute(probe_sql, probe_values)
                except sqlite3.DatabaseError as probe_exc:
                    if (
                        str(probe_exc).strip().lower() != "constraint failed"
                        or not self._conn.in_transaction
                    ):
                        # RAISE(ROLLBACK) and fatal engine failures can end
                        # the transaction. Never perform trigger DDL or a
                        # second insert once rollback-only isolation is gone.
                        return False
                else:
                    # The canonical insert and all FTS triggers succeeded.
                    return False

                if not self._conn.in_transaction:
                    return False
                _drop_all_fts_triggers(self, self._conn.cursor())
                if not self._conn.in_transaction:
                    return False
                try:
                    self._conn.execute(probe_sql, probe_values)
                except sqlite3.DatabaseError:
                    # A canonical or non-FTS trigger still rejects the same
                    # row, so FTS has not been isolated as the cause.
                    return False
                if not self._conn.in_transaction:
                    return False
                confirmed = True
            finally:
                if self._conn.in_transaction:
                    self._conn.rollback()
    except sqlite3.Error as probe_exc:
        logger.warning(
            "Could not safely classify generic SQLite constraint as an "
            "FTS-trigger failure; preserving the original error: %s",
            probe_exc,
        )
        return False

    if confirmed:
        logger.error(
            "Confirmed generic SQLite constraint originates in derived "
            "messages FTS triggers; canonical probe succeeded with only "
            "those triggers transactionally disabled."
        )
    return confirmed


def _adopt_peer_fts_fail_open(self) -> bool:
    """Observe and enforce a fail-open transition committed by a peer.

    ``BEGIN IMMEDIATE`` serializes this read with peer detach/recovery
    transactions. If the marker exists, re-dropping the derived triggers is
    idempotent and restores the invariant for databases created by older
    builds: stale must be durable before canonical writes run without sync.
    """
    self._raise_if_db_corrupt()
    self._halt_if_db_generation_changed()
    try:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                stale = self._conn.execute(
                    "SELECT 1 FROM state_meta WHERE key = ? LIMIT 1",
                    (FTS_STALE_KEY,),
                ).fetchone()
                if stale is None:
                    self._conn.rollback()
                    return False
                _mark_fts_stale_and_drop_triggers(self, self._conn.cursor())
                self._conn.commit()
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise
    except sqlite3.Error as peer_exc:
        logger.warning(
            "Could not synchronize with a peer FTS fail-open transition: %s",
            peer_exc,
        )
        return False

    self._fts_stale = True
    self._fts_enabled = False
    self._trigram_available = False
    logger.warning(
        "Observed a peer FTS fail-open transition; retrying the canonical "
        "write once with derived search sync detached."
    )
    return True


def _mark_fts_stale_and_drop_triggers(self, cursor: sqlite3.Cursor) -> None:
    """Atomically record stale derived indexes before detaching sync."""
    from persistence.sqlite._schema import _drop_all_fts_triggers

    cursor.execute(
        "INSERT INTO state_meta (key, value) VALUES (?, '1') "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (FTS_STALE_KEY,),
    )
    _drop_all_fts_triggers(self, cursor)


def _detach_stale_fts_if_marked(self, cursor: sqlite3.Cursor) -> bool:
    """Detach marked indexes atomically without write-locking a settled open."""
    # A healthy open needs no writer admission. If a marker is present, re-read
    # it under BEGIN IMMEDIATE: a peer may have rebuilt and restored triggers
    # since this read, and stale local state must never detach those triggers.
    if cursor.execute(
        "SELECT 1 FROM state_meta WHERE key = ? LIMIT 1", (FTS_STALE_KEY,),
    ).fetchone() is None:
        return False
    cursor.connection.execute("BEGIN IMMEDIATE")
    try:
        stale = cursor.execute(
            "SELECT 1 FROM state_meta WHERE key = ? LIMIT 1",
            (FTS_STALE_KEY,),
        ).fetchone()
        if stale is None:
            cursor.connection.rollback()
            return False
        _mark_fts_stale_and_drop_triggers(self, cursor)
        cursor.connection.commit()
        return True
    except BaseException:
        if cursor.connection.in_transaction:
            cursor.connection.rollback()
        raise


def fts_fail_open_for_write(
    db, exc: sqlite3.DatabaseError, *, enter_fail_open, retry_attempted: bool, deadline: float, patience_s: float,
) -> bool:
    """True when the caller should retry the write once with FTS sync detached."""
    # A bare constraint is ambiguous: only a rollback-only trigger-on/off
    # probe can attribute it to legacy inline FTS. Canonical constraints stay errors.
    from persistence.sqlite._schema import _is_fts_write_corruption_error

    fts_failure = _is_fts_write_corruption_error(exc)
    if not fts_failure and str(exc).strip().lower() == "constraint failed":
        fts_failure = _probe_fts_trigger_failure(db)
        if not fts_failure and not retry_attempted and _adopt_peer_fts_fail_open(db):
            return True
    # Never rebuild on the live write path; one retry after durable detach.
    return bool(
        fts_failure and not retry_attempted
        and enter_fail_open(db, exc, confirmed=True, deadline=deadline, patience_s=patience_s)
    )
