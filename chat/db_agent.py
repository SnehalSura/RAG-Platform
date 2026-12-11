"""DB Agent: turn a question into one read-only Trino query, run it, and hand the rows to the answering step.

Flow: schema (cached) -> the Instance's LLM writes SQL (or NO_QUERY) -> the SQL is checked -> it is run with a row limit
and a time limit -> on a database error the LLM gets the message and may fix the query (twice at most).
The Trino user should still be read-only: the checks below are a second line of defence, not the only one.
"""
import re

from django.core.cache import cache

from instances import trino_client
from registry import services as model_services
from registry.services import ModelCallError

NO_QUERY = 'NO_QUERY'
MAX_ROWS = 100  # rows read from Trino
CONTEXT_ROWS = 50  # rows shown to the answering model
CONTEXT_CHARS = 6000
CELL_CHARS = 80
SCHEMA_TTL = 300
MAX_TABLES = 60
MAX_COLUMNS = 60
REPAIRS = 2
HISTORY_MESSAGES = 4

FORBIDDEN = {'INSERT', 'UPDATE', 'DELETE', 'DROP', 'ALTER', 'CREATE', 'TRUNCATE', 'MERGE', 'GRANT', 'REVOKE', 'CALL'}

SQL_PROMPT = (
    "You write one read-only Trino SQL query that answers the user's question from the tables below. "
    "Reply with only the query inside a ```sql block, or with the single word {no_query} when the question cannot be "
    "answered from these tables (greetings, questions about documents, anything unrelated).\n"
    "Rules: SELECT or WITH only, one statement. The session is already set to catalog {catalog} and schema {schema}, so "
    "name tables without a prefix. Use only the tables and columns listed. Add LIMIT {limit} unless the query aggregates. "
    "Trino syntax: no ILIKE (use lower(col) LIKE), cast with CAST(x AS type), date_trunc for dates.\n\n"
    "Tables (name: column type, ...):\n{schema_text}"
)


class UnsafeQuery(Exception):
    """The generated SQL is not a single read-only SELECT."""


# ---- schema ------------------------------------------------------------------------------------------------------
def schema_columns(config):
    """{table: [(column, type), ...]} for the configured schema, cached for a few minutes."""
    key = f'dbagent-schema:{config.pk}:{config.host}:{config.port}:{config.catalog}:{config.schema}'
    cached = cache.get(key)
    if cached is not None:
        return cached
    schema = config.schema.replace("'", "''")
    _, rows, _ = trino_client.query(
        config, f"SELECT table_name, column_name, data_type FROM information_schema.columns WHERE table_schema = '{schema}' "
                'ORDER BY table_name, ordinal_position', 5000)
    tables = {}
    for table, column, data_type in rows:
        tables.setdefault(table, []).append((column, data_type))
    cache.set(key, tables, SCHEMA_TTL)
    return tables


def _words(text):
    return set(re.findall(r'[a-z0-9]+', text.lower()))


def schema_text(tables, question):
    """Tables with their columns; when there are many, the ones whose names match the question come first."""
    asked = _words(question)

    def relevance(item):
        name, columns = item
        return -len(asked & (_words(name) | {w for column, _ in columns for w in _words(column)}))

    ordered = sorted(tables.items(), key=lambda item: (relevance(item), item[0]))
    lines = []
    for name, columns in ordered[:MAX_TABLES]:
        shown = ', '.join(f'{c} {t}' for c, t in columns[:MAX_COLUMNS])
        lines.append(f'{name}: {shown}' + (', ...' if len(columns) > MAX_COLUMNS else ''))
    if len(ordered) > MAX_TABLES:
        lines.append(f'(+ {len(ordered) - MAX_TABLES} more tables: ' + ', '.join(n for n, _ in ordered[MAX_TABLES:MAX_TABLES + 40]) + ')')
    return '\n'.join(lines)


# ---- SQL safety --------------------------------------------------------------------------------------------------
def extract_sql(reply):
    """The query in an LLM reply, or None for NO_QUERY / nothing usable."""
    reply = (reply or '').strip()
    if not reply or re.match(rf'\W*{NO_QUERY}\b', reply, re.IGNORECASE):
        return None
    block = re.search(r'```(?:sql)?\s*(.*?)```', reply, re.DOTALL | re.IGNORECASE)
    return (block.group(1) if block else reply).strip().rstrip(';').strip() or None


def _bare(sql):
    """SQL with string literals, quoted identifiers and comments blanked out, for keyword and ';' checks."""
    out, i, n = [], 0, len(sql)
    while i < n:
        c = sql[i]
        if c in ("'", '"'):
            j = i + 1
            while j < n:
                if sql[j] == c:
                    if j + 1 < n and sql[j + 1] == c:  # doubled quote = escaped quote
                        j += 2
                        continue
                    break
                j += 1
            out.append(' ')
            i = j + 1
        elif sql.startswith('--', i):
            raise UnsafeQuery('Comments are not allowed in the query.')
        elif sql.startswith('/*', i):
            raise UnsafeQuery('Comments are not allowed in the query.')
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def validate_sql(sql):
    """Return the SQL if it is one read-only SELECT / WITH statement; otherwise raise UnsafeQuery."""
    sql = (sql or '').strip().rstrip(';').strip()
    if not sql:
        raise UnsafeQuery('The query is empty.')
    bare = _bare(sql)
    if ';' in bare:
        raise UnsafeQuery('Only one statement is allowed.')
    words = re.findall(r'[A-Za-z_]+', bare)
    if not words or words[0].upper() not in ('SELECT', 'WITH'):
        raise UnsafeQuery('Only SELECT queries are allowed.')
    blocked = sorted({w.upper() for w in words} & FORBIDDEN)
    if blocked:
        raise UnsafeQuery(f'The query uses {", ".join(blocked)}, which is not allowed.')
    return sql


# ---- LLM + execution ---------------------------------------------------------------------------------------------
def _messages(config, tables, question, history):
    system = SQL_PROMPT.format(no_query=NO_QUERY, catalog=config.catalog, schema=config.schema, limit=MAX_ROWS,
                               schema_text=schema_text(tables, question))
    messages = [{'role': 'system', 'content': system}]
    messages += [{'role': m.role, 'content': m.content[:600]} for m in list(history)[-HISTORY_MESSAGES:] if not m.is_error]
    messages.append({'role': 'user', 'content': question})
    return messages


def run(instance, question, history=()):
    """None when the question needs no database query. Otherwise
    {'sql', 'columns', 'rows', 'truncated', 'error'} (error set, rows empty, when no working query was found)."""
    config = instance.database_config
    try:
        tables = schema_columns(config)
    except trino_client.QueryError as exc:
        return {'sql': '', 'columns': [], 'rows': [], 'truncated': False, 'error': f'Could not read the database schema. {exc}'}
    if not tables:
        return {'sql': '', 'columns': [], 'rows': [], 'truncated': False,
                'error': f'No tables were found in {config.catalog}.{config.schema}.'}

    messages = _messages(config, tables, question, history)
    sql, error = None, ''
    for attempt in range(REPAIRS + 1):
        reply = model_services.chat_completion(instance.llm, messages, max_tokens=600, temperature=0)
        sql = extract_sql(reply)
        if sql is None:
            return None if attempt == 0 else {'sql': '', 'columns': [], 'rows': [], 'truncated': False, 'error': error}
        try:
            sql = validate_sql(sql)
            columns, rows, truncated = trino_client.query(config, sql, MAX_ROWS)
            return {'sql': sql, 'columns': columns, 'rows': rows, 'truncated': truncated, 'error': ''}
        except (UnsafeQuery, trino_client.QueryError) as exc:
            error = str(exc)
            messages += [{'role': 'assistant', 'content': f'```sql\n{sql}\n```'},
                         {'role': 'user', 'content': f'That query failed: {error}\nWrite a corrected query, or {NO_QUERY} '
                                                     'if the question cannot be answered from these tables.'}]
    return {'sql': sql or '', 'columns': [], 'rows': [], 'truncated': False, 'error': error}


# ---- what the answering model sees --------------------------------------------------------------------------------
def _cell(value):
    text = '' if value is None else str(value)
    return text.replace('|', '/').replace('\n', ' ')[:CELL_CHARS]


def context_text(result, number):
    """The query result as a numbered excerpt, in the same form as document passages."""
    head = f'[{number}] (Database query)\nSQL: {result["sql"]}\n'
    if not result['rows']:
        return head + 'Result: the query returned no rows.'
    lines = ['| ' + ' | '.join(result['columns']) + ' |', '| ' + ' | '.join('---' for _ in result['columns']) + ' |']
    for row in result['rows'][:CONTEXT_ROWS]:
        lines.append('| ' + ' | '.join(_cell(v) for v in row) + ' |')
    table = '\n'.join(lines)[:CONTEXT_CHARS]
    note = ''
    if len(result['rows']) > CONTEXT_ROWS or result['truncated']:
        note = f'\n(Only the first {min(len(result["rows"]), CONTEXT_ROWS)} rows are shown; the query matched more.)'
    return head + 'Result:\n' + table + note


def source(instance, result, number):
    """The database as a source group, in the same shape as a document group."""
    config = instance.database_config
    count = len(result['rows'])
    return {
        'document': f'Database ({config.catalog}.{config.schema})', 'document_id': None, 'file_type': 'database', 'relevance': 1.0,
        'passages': [{'n': number, 'chunk_id': None, 'ref': 'SQL query' + (f' · {count}{"+" if result["truncated"] else ""} rows'),
                      'location': '', 'snippet': result['sql'][:400], 'sql': result['sql'], 'score': None, 'image': None}],
    }
