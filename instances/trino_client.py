"""Connection check for the Trino database used by the DB Agent."""
import time

import trino
from trino.auth import BasicAuthentication

TIMEOUT_SECONDS = 10


def test_connection(host, port, username, catalog, schema, password='', use_https=False):
    """Run `SELECT 1` through Trino. Never raises; returns {'ok', 'detail', 'latency_ms'}."""
    started = time.monotonic()
    connection = None
    try:
        connection = trino.dbapi.connect(
            host=host, port=port, user=username, catalog=catalog, schema=schema,
            http_scheme='https' if use_https else 'http',
            auth=BasicAuthentication(username, password) if password else None,
            request_timeout=TIMEOUT_SECONDS,
        )
        cursor = connection.cursor()
        cursor.execute('SELECT 1')
        cursor.fetchall()
    except Exception as exc:  # the trino client raises many unrelated types (HTTP, auth, query errors)
        return {'ok': False, 'detail': f'{type(exc).__name__}: {exc}'[:400]}
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
    return {'ok': True, 'detail': 'Connected and ran a test query.',
            'latency_ms': int((time.monotonic() - started) * 1000)}


# ---- queries for the DB Agent ----------------------------------------------------------------------------------

QUERY_TIMEOUT = '30s'  # Trino stops a query that runs longer than this
REQUEST_TIMEOUT = 40


class QueryError(Exception):
    """The query could not be run; the message is safe to show to the model and the user."""


def connect(config):
    """A Trino connection for an InstanceDatabaseConfig, with the catalog / schema set and a run-time limit."""
    return trino.dbapi.connect(
        host=config.host, port=config.port, user=config.username, catalog=config.catalog, schema=config.schema,
        http_scheme='https' if config.use_https else 'http',
        auth=BasicAuthentication(config.username, config.password) if config.password else None,
        session_properties={'query_max_run_time': QUERY_TIMEOUT}, request_timeout=REQUEST_TIMEOUT,
    )


def query(config, sql, max_rows):
    """Run one statement. Returns (column names, up to `max_rows` rows, whether more rows existed)."""
    connection = None
    try:
        connection = connect(config)
        cursor = connection.cursor()
        cursor.execute(sql)
        rows = cursor.fetchmany(max_rows + 1)
        columns = [d[0] for d in (cursor.description or [])]
    except Exception as exc:  # the trino client raises many unrelated types (HTTP, auth, query errors)
        message = getattr(exc, 'message', None) or str(exc)
        raise QueryError(f'{type(exc).__name__}: {message}'[:600]) from exc
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
    return columns, [list(r) for r in rows[:max_rows]], len(rows) > max_rows
