"""Recover stale SQLite search state within the caller’s rebuild admission."""
from __future__ import annotations
import logging
import sqlite3
from typing import TYPE_CHECKING
from ._fts_write_retry import _mark_fts_stale_and_drop_triggers
if TYPE_CHECKING:
    from ._holder import StoreHolder

logger = logging.getLogger("hermes_state")


def _recover_stale_fts_locked(holder: StoreHolder, cursor: sqlite3.Cursor, *, legacy: bool) -> bool:
    """Body of :meth:`_recover_stale_fts`; caller holds rebuild authority. One write
    transaction, so no canonical writer slips between rebuild and trigger restoration."""
    from . import _schema as schema

    include_trigram = False
    try:
        cursor.connection.execute("BEGIN IMMEDIATE")
        marker = cursor.execute(
            "SELECT 1 FROM state_meta WHERE key = ? LIMIT 1",
            (schema.FTS_STALE_KEY,),
        ).fetchone()
        if marker is None:
            # A peer may have completed recovery after our initial read.
            # Missing metadata alone does not prove the indexes are healthy.
            try:
                base_status = schema._fts_table_probe(holder, cursor, "messages_fts")
                trigram_status = schema._fts_table_probe(holder,
                    cursor, "messages_fts_trigram"
                )
            except (sqlite3.DatabaseError, UnicodeDecodeError):
                # Keep the admitted write transaction and rebuild the corrupt
                # vtable, just as the marked-stale path below does.
                pass
            else:
                cursor.connection.rollback()
                holder._fts_stale = False
                holder._fts_enabled = base_status is True
                holder._trigram_available = trigram_status is True
                return holder._fts_enabled

        try:
            trigram_status = schema._fts_table_probe(holder,
                cursor, "messages_fts_trigram"
            )
        except (sqlite3.DatabaseError, UnicodeDecodeError):
            # A corrupt vtable may fail even a LIMIT 0 probe. It still
            # needs to be included in the drop-and-recreate recovery.
            trigram_status = True
        include_trigram = trigram_status is True or (
            not legacy and schema._trigram_tokenizer_available(holder, cursor)
        )

        # Keep marker creation and every trigger/table transition in the
        # same write transaction.
        _mark_fts_stale_and_drop_triggers(holder, cursor)
        if include_trigram:
            cursor.execute("DROP TABLE IF EXISTS messages_fts_trigram")
        cursor.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
        cursor.execute("DROP TABLE IF EXISTS messages_fts")

        schema_sql = schema.LEGACY_FTS_SQL if legacy else schema.FTS_SQL
        if include_trigram:
            schema_sql += (
                schema.LEGACY_FTS_TRIGRAM_SQL if legacy else schema.FTS_TRIGRAM_SQL
            )
        schema._execute_ddl_script_transactional(cursor, schema_sql)
        schema._rebuild_fts_indexes(cursor, legacy=legacy, include_trigram=include_trigram)
        if not legacy:
            cursor.execute(schema._DROP_RETIRED_TOOL_HIGH_WATER_SQL)
        cursor.execute(
            "DELETE FROM state_meta WHERE key IN (?, ?)",
            (schema.FTS_STALE_KEY, schema.FTS_REBUILD_DEFERRAL_KEY),
        )
        cursor.connection.commit()
    except sqlite3.DatabaseError as exc:
        try:
            if cursor.connection.in_transaction:
                cursor.connection.rollback()
        except sqlite3.Error:
            pass

        # Recovery failed. Re-establish the marker/trigger invariant in a
        # fresh transaction: triggers may be absent only while stale is
        # durably recorded. This also repairs any pre-existing unmarked gap.
        detach_exc = None
        try:
            cursor.connection.execute("BEGIN IMMEDIATE")
            _mark_fts_stale_and_drop_triggers(holder, cursor)
            cursor.connection.commit()
        except sqlite3.Error as cleanup_exc:
            detach_exc = cleanup_exc
            try:
                if cursor.connection.in_transaction:
                    cursor.connection.rollback()
            except sqlite3.Error:
                pass

        holder._fts_stale = True
        holder._fts_enabled = False
        holder._trigram_available = False
        if detach_exc is not None:
            logger.error(
                "Automatic FTS recovery failed (%s), and stale-marker "
                "cleanup also failed (%s).",
                exc,
                detach_exc,
            )
        else:
            logger.error(
                "Automatic rebuild of stale FTS indexes failed (%s); "
                "canonical writes remain enabled with FTS detached.",
                exc,
            )
        return False

    holder._fts_stale = False
    holder._fts_enabled = True
    holder._trigram_available = include_trigram
    logger.warning(
        "Rebuilt stale state.db FTS indexes from canonical messages and "
        "restored sync triggers."
    )
    return True

