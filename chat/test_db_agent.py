from types import SimpleNamespace
from unittest import mock

from django.core.cache import cache
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase

from accounts.roles import sync_profile
from documents import retrieval
from documents.models import Chunk, Document
from instances import trino_client
from instances.models import Instance, InstanceDatabaseConfig
from registry.models import ModelEndpoint

from . import db_agent, services

User = get_user_model()

SCHEMA_ROWS = [['orders', 'id', 'bigint'], ['orders', 'customer', 'varchar'], ['orders', 'total', 'double'],
               ['customers', 'name', 'varchar'], ['customers', 'country', 'varchar']]


class ValidateSqlTests(SimpleTestCase):
    def test_plain_selects_pass(self):
        for sql in ('SELECT 1', 'select * from orders where customer = \'Ann\' limit 5;',
                    'WITH t AS (SELECT 1 AS x) SELECT x FROM t',
                    "SELECT 'a;b' AS note, \"drop\" FROM orders", "SELECT 'it''s; DROP TABLE x' FROM orders"):
            self.assertEqual(db_agent.validate_sql(sql), sql.rstrip(';').strip(), sql)

    def test_everything_else_is_refused(self):
        for sql in ('DROP TABLE orders', 'DELETE FROM orders', 'INSERT INTO orders VALUES (1)', 'SHOW TABLES',
                    'SELECT 1; SELECT 2', 'SELECT 1; DROP TABLE orders', 'SELECT * FROM orders -- hide', 'SELECT /* x */ 1',
                    'WITH t AS (SELECT 1) DELETE FROM orders', 'CALL system.runtime.kill_query()', '', '   ;'):
            with self.assertRaises(db_agent.UnsafeQuery, msg=sql):
                db_agent.validate_sql(sql)

    def test_extract_sql(self):
        self.assertEqual(db_agent.extract_sql('Here:\n```sql\nSELECT 1;\n```\nDone'), 'SELECT 1')
        self.assertEqual(db_agent.extract_sql('SELECT 2'), 'SELECT 2')
        self.assertIsNone(db_agent.extract_sql('NO_QUERY'))
        self.assertIsNone(db_agent.extract_sql('  no_query.'))
        self.assertIsNone(db_agent.extract_sql(''))


class SchemaTextTests(SimpleTestCase):
    def test_tables_matching_the_question_come_first(self):
        tables = {'audit': [('id', 'bigint')], 'orders': [('total', 'double')], 'customers': [('country', 'varchar')]}
        lines = db_agent.schema_text(tables, 'total orders by country').splitlines()
        self.assertTrue(lines[0].startswith(('orders', 'customers')))
        self.assertTrue(lines[-1].startswith('audit'))
        self.assertIn('total double', db_agent.schema_text(tables, 'x'))

    def test_large_schemas_are_cut(self):
        tables = {f't{i:03d}': [('c', 'int')] for i in range(db_agent.MAX_TABLES + 10)}
        text = db_agent.schema_text(tables, 'nothing')
        self.assertEqual(len(text.splitlines()), db_agent.MAX_TABLES + 1)
        self.assertIn('more tables', text.splitlines()[-1])


class ContextTests(SimpleTestCase):
    def result(self, rows, truncated=False):
        return {'sql': 'SELECT a, b FROM t', 'columns': ['a', 'b'], 'rows': rows, 'truncated': truncated, 'error': ''}

    def test_rows_become_a_numbered_table(self):
        text = db_agent.context_text(self.result([[1, 'x|y'], [2, None]]), 3)
        self.assertTrue(text.startswith('[3] (Database query)\nSQL: SELECT a, b FROM t'))
        self.assertIn('| a | b |', text)
        self.assertIn('| 1 | x/y |', text)
        self.assertIn('| 2 |  |', text)

    def test_no_rows_and_truncation_are_stated(self):
        self.assertIn('returned no rows', db_agent.context_text(self.result([]), 1))
        rows = [[i, 'v'] for i in range(db_agent.CONTEXT_ROWS + 5)]
        self.assertIn('Only the first 50 rows', db_agent.context_text(self.result(rows), 1))


class AgentFixture(TestCase):
    def setUp(self):
        cache.clear()
        self.owner = User.objects.create(username='owner')
        sync_profile(self.owner, ['developer'], 'owner')
        self.llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.instance = Instance.objects.create(name='Sales', owner=self.owner, llm=self.llm)
        InstanceDatabaseConfig.objects.create(instance=self.instance, host='trino', port=8080, catalog='hive',
                                              schema='sales', username='svc')
        self.instance = Instance.objects.get(pk=self.instance.pk)

    def patch_trino(self, results):
        """Trino stub: the schema query, then one entry of `results` per query ((columns, rows, truncated) or an exception)."""
        calls = []

        def fake(config, sql, max_rows):
            calls.append(sql)
            if 'information_schema' in sql:
                return ['t', 'c', 'd'], SCHEMA_ROWS, False
            result = results.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        return mock.patch('chat.db_agent.trino_client.query', side_effect=fake), calls


class AgentRunTests(AgentFixture):
    def run_agent(self, replies, results):
        patcher, calls = self.patch_trino(results)
        with patcher, mock.patch('chat.db_agent.model_services.chat_completion', side_effect=replies) as llm:
            return db_agent.run(self.instance, 'total sales per customer?'), calls, llm

    def test_question_becomes_sql_that_is_run(self):
        result, calls, llm = self.run_agent(['```sql\nSELECT customer, sum(total) FROM orders GROUP BY 1\n```'],
                                            [(['customer', '_col1'], [['Ann', 10.0], ['Bob', 5.0]], False)])
        self.assertEqual((result['error'], result['columns'], len(result['rows'])), ('', ['customer', '_col1'], 2))
        self.assertEqual(calls[1], 'SELECT customer, sum(total) FROM orders GROUP BY 1')
        system = llm.call_args.args[1][0]['content']
        self.assertIn('orders: id bigint, customer varchar, total double', system)  # the schema reaches the model
        self.assertIn('hive', system)

    def test_no_query_for_questions_the_database_cannot_answer(self):
        result, calls, _ = self.run_agent(['NO_QUERY'], [])
        self.assertIsNone(result)
        self.assertEqual(len(calls), 1)  # only the schema lookup

    def test_database_errors_are_sent_back_so_the_query_can_be_fixed(self):
        result, calls, llm = self.run_agent(
            ['SELECT cust FROM orders', 'SELECT customer FROM orders'],
            [trino_client.QueryError("TrinoUserError: Column 'cust' cannot be resolved"), (['customer'], [['Ann']], False)])
        self.assertEqual((result['error'], result['sql']), ('', 'SELECT customer FROM orders'))
        repair = llm.call_args_list[1].args[1][-1]['content']
        self.assertIn("Column 'cust' cannot be resolved", repair)

    def test_unsafe_sql_is_never_run_and_the_agent_gives_up(self):
        result, calls, _ = self.run_agent(['DROP TABLE orders'] * 3, [])
        self.assertIn('Only SELECT', result['error'])
        self.assertEqual(len(calls), 1)  # nothing but the schema lookup reached Trino

    def test_repairs_are_limited(self):
        errors = [trino_client.QueryError('boom')] * 3
        result, calls, llm = self.run_agent(['SELECT 1 FROM orders'] * 3, errors)
        self.assertEqual((result['rows'], result['error'].endswith('boom')), ([], True))
        self.assertEqual(llm.call_count, db_agent.REPAIRS + 1)

    def test_schema_failure_and_empty_schema(self):
        with mock.patch('chat.db_agent.trino_client.query', side_effect=trino_client.QueryError('refused')):
            self.assertIn('Could not read the database schema', db_agent.run(self.instance, 'q')['error'])
        cache.clear()
        with mock.patch('chat.db_agent.trino_client.query', return_value=([], [], False)):
            self.assertIn('No tables were found', db_agent.run(self.instance, 'q')['error'])

    def test_schema_is_cached(self):
        patcher, calls = self.patch_trino([])
        with patcher:
            db_agent.schema_columns(self.instance.database_config)
            db_agent.schema_columns(self.instance.database_config)
        self.assertEqual(len(calls), 1)


class AnswerWithDatabaseTests(AgentFixture):
    DB = {'sql': 'SELECT count(*) FROM orders', 'columns': ['_col0'], 'rows': [[42]], 'truncated': False, 'error': ''}

    def answer(self, reply, hits=(), db=None, question='How many orders?'):
        with mock.patch('chat.services.retrieval.retrieve', return_value=list(hits)), \
                mock.patch('chat.services.db_agent.run', return_value=db), \
                mock.patch('chat.services.model_services.chat_completion', return_value=reply) as llm:
            return services.answer(self.instance, question), llm

    def hit(self):
        document = Document.objects.create(instance=self.instance, file_type='pdf', original_name='policy.pdf', object_key=f'k{Document.objects.count()}', size=1)
        chunk = Chunk.objects.create(document=document, index=0, text='Orders ship in two days.', collection='c', metadata={'page': 2})
        return retrieval.Hit(chunk, 0.8, 'pdf')

    def test_database_only_instance_answers_from_the_rows(self):
        result, llm = self.answer('There are 42 orders [1].', db=self.DB)
        self.assertEqual(result['answer'], 'There are 42 orders.')
        group = result['sources'][0]
        self.assertEqual((group['document'], group['file_type']), ('Database (hive.sales)', 'database'))
        passage = group['passages'][0]
        self.assertEqual((passage['n'], passage['ref'], passage['sql']), (1, 'SQL query · 1 rows', 'SELECT count(*) FROM orders'))
        sent = llm.call_args.args[1][-1]['content']
        self.assertIn('[1] (Database query)', sent)
        self.assertIn('| 42 |', sent)

    def test_documents_and_database_are_combined_with_the_database_numbered_last(self):
        result, llm = self.answer('42 orders [2]; they ship in two days [1].', hits=[self.hit()], db=self.DB)
        self.assertEqual([g['document'] for g in result['sources']], ['Database (hive.sales)', 'policy.pdf'])
        self.assertEqual(result['sources'][0]['passages'][0]['n'], 2)
        sent = llm.call_args.args[1][-1]['content']
        self.assertTrue(sent.index('[1] (policy.pdf') < sent.index('[2] (Database query)'))

    def test_only_cited_sources_are_listed(self):
        result, _ = self.answer('They ship in two days [1].', hits=[self.hit()], db=self.DB)
        self.assertEqual([g['document'] for g in result['sources']], ['policy.pdf'])
        result, _ = self.answer('There are 42 orders [2].', hits=[self.hit()], db=self.DB)
        self.assertEqual([g['document'] for g in result['sources']], ['Database (hive.sales)'])

    def test_not_found_hides_the_database_source(self):
        result, _ = self.answer('NOT_FOUND', db=self.DB)
        self.assertEqual((result['answer'], result['sources']), (services.NOT_FOUND_ANSWER, []))

    def test_database_failure_without_documents_is_explained(self):
        failed = {**self.DB, 'rows': [], 'error': 'Table not found'}
        result, llm = self.answer('unused', db=failed)
        self.assertIn('could not get an answer from the database. Table not found', result['answer'])
        llm.assert_not_called()

    def test_database_failure_with_documents_still_answers_from_them(self):
        failed = {**self.DB, 'rows': [], 'error': 'Table not found'}
        result, llm = self.answer('They ship in two days [1].', hits=[self.hit()], db=failed)
        self.assertEqual([g['document'] for g in result['sources']], ['policy.pdf'])
        self.assertNotIn('Database query', llm.call_args.args[1][-1]['content'])

    def test_instances_without_a_database_never_call_the_agent(self):
        plain = Instance.objects.create(name='Plain', owner=self.owner, llm=self.llm)
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit()]), \
                mock.patch('chat.services.db_agent.run') as agent, \
                mock.patch('chat.services.model_services.chat_completion', return_value='ok [1]'):
            services.answer(plain, 'q')
        agent.assert_not_called()
