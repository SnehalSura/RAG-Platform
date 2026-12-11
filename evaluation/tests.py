import json
from types import SimpleNamespace
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, TestCase
from rest_framework.test import APIClient

from accounts.roles import sync_profile
from documents.models import Document
from instances.models import Instance
from registry.models import ModelEndpoint

from . import metrics, services
from .models import EvaluationDataset, EvaluationResult, EvaluationRun

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role])
    return User.objects.get(pk=user.pk)


def row(**over):
    base = {'question': 'q', 'answer': 'a', 'contexts': ['c'], 'reference': '', 'found': True}
    return {**base, **over}


class ParseSamplesTests(SimpleTestCase):
    def test_csv(self):
        csv_text = 'question,reference_answer,reference_documents\nHow long?,Three years,guide.pdf; faq.docx\nWho?,,\n'
        samples = services.parse_samples(csv_text, 'x.csv')
        self.assertEqual(samples[0], {'question': 'How long?', 'reference_answer': 'Three years',
                                      'reference_documents': ['guide.pdf', 'faq.docx'], 'unanswerable': False})
        self.assertEqual(samples[1]['reference_documents'], [])

    def test_json_formats_and_alias_columns(self):
        listed = services.parse_samples(json.dumps([{'user_input': 'a?', 'ground_truth': 'b', 'documents': ['x.pdf']}, 'plain question']))
        self.assertEqual([s['question'] for s in listed], ['a?', 'plain question'])
        self.assertEqual((listed[0]['reference_answer'], listed[0]['reference_documents']), ('b', ['x.pdf']))
        wrapped = services.parse_samples(json.dumps({'samples': [{'question': 'q'}]}), 'a.json')
        self.assertEqual(len(wrapped), 1)

    def test_bad_input_is_explained(self):
        for text, message in (('', 'empty'), ('{bad', 'could not be read'), ('[{"answer": "x"}]', 'no question'),
                              ('[]', 'no samples'), ('name\nx', 'no question')):
            with self.assertRaisesMessage(services.EvaluationError, message):
                services.parse_samples(text)


class MetricMathTests(SimpleTestCase):
    def test_retrieval_scores(self):
        self.assertEqual(metrics.retrieval_scores(['b.pdf'], ['a.pdf', 'B.pdf']), {'hit_rate': 1.0, 'mrr': 0.5, 'doc_recall': 1.0})
        self.assertEqual(metrics.retrieval_scores(['a.pdf', 'z.pdf'], ['a.pdf']), {'hit_rate': 1.0, 'mrr': 1.0, 'doc_recall': 0.5})
        self.assertEqual(metrics.retrieval_scores(['z.pdf'], ['a.pdf']), {'hit_rate': 0.0, 'mrr': 0.0, 'doc_recall': 0.0})
        self.assertEqual(metrics.retrieval_scores([], ['a.pdf']), {'hit_rate': None, 'mrr': None, 'doc_recall': None})

    def test_what_each_metric_does_with_a_question_that_found_nothing(self):
        lost = row(found=False, answer='not found', contexts=[], reference='Three years')
        self.assertEqual(metrics.eligibility('faithfulness', lost), ('skip', None))
        self.assertEqual(metrics.eligibility('answer_relevancy', lost), ('skip', None))
        self.assertEqual(metrics.eligibility('context_recall', lost), ('fixed', 0.0))  # nothing retrieved: recall is zero
        self.assertEqual(metrics.eligibility('factual_correctness', lost), ('fixed', 0.0))
        self.assertEqual(metrics.eligibility('answer_similarity', lost), ('fixed', 0.0))
        self.assertEqual(metrics.eligibility('context_precision', lost), ('skip', None))
        self.assertEqual(metrics.eligibility('factual_correctness', row(found=False, reference='')), ('skip', None))

    def test_what_each_metric_needs_from_a_good_question(self):
        good = row(reference='Three years')
        for key in ('faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'factual_correctness', 'answer_similarity'):
            self.assertEqual(metrics.eligibility(key, good), ('score', None), key)
        self.assertEqual(metrics.eligibility('context_recall', row()), ('skip', None))  # no reference answer
        self.assertEqual(metrics.eligibility('faithfulness', row(contexts=[])), ('skip', None))

    def test_answer_decision(self):
        self.assertEqual(metrics.answer_decision(found=False, unanswerable=True, answerable=False), 1.0)   # rightly refused
        self.assertEqual(metrics.answer_decision(found=True, unanswerable=True, answerable=False), 0.0)    # made something up
        self.assertEqual(metrics.answer_decision(found=True, unanswerable=False, answerable=True), 1.0)
        self.assertEqual(metrics.answer_decision(found=False, unanswerable=False, answerable=True), 0.0)   # missed an answerable one
        self.assertIsNone(metrics.answer_decision(found=True, unanswerable=False, answerable=False))
        self.assertEqual(metrics.eligibility('context_recall', row(unanswerable=True, reference='x')), ('skip', None))

    def test_csv_reads_the_unanswerable_column(self):
        samples = services.parse_samples('question,unanswerable' + chr(10) + 'Who?,yes' + chr(10) + 'What?,' + chr(10))
        self.assertEqual([s['unanswerable'] for s in samples], [True, False])

    def test_catalogue(self):
        self.assertTrue(set(metrics.DEFAULT_METRICS) <= set(metrics.METRICS))
        self.assertTrue(metrics.METRICS['context_recall'].needs_reference)
        self.assertTrue(metrics.METRICS['hit_rate'].needs_documents)
        self.assertEqual(metrics._clean(float('nan')), None)
        self.assertEqual(metrics._clean(0.123456), 0.1235)

    @mock.patch('ragas.evaluate')
    @mock.patch('evaluation.metrics._ragas_metric')
    def test_ragas_scoring_groups_and_fixes(self, metric, evaluate):
        metric.side_effect = lambda key, has_reference: SimpleNamespace(name=f'{key}-{has_reference}')
        evaluate.side_effect = lambda dataset, metrics, **kw: SimpleNamespace(scores=[{metrics[0].name: 0.5 + 0.1 * i} for i in range(len(dataset))])
        rows = [row(reference='r', question='a'), row(question='b'), row(found=False, contexts=[], reference='r', answer='')]
        scores, errors = metrics.ragas_scores(rows, ['context_precision', 'context_recall'], object(), None)
        self.assertEqual(errors, {})
        self.assertEqual(scores[0]['context_precision'], 0.5)   # with reference
        self.assertEqual(scores[1]['context_precision'], 0.5)   # without reference: its own metric run
        self.assertIsNone(scores[2]['context_precision'])
        self.assertEqual(scores[0]['context_recall'], 0.5)
        self.assertIsNone(scores[1]['context_recall'])          # no reference answer
        self.assertEqual(scores[2]['context_recall'], 0.0)      # nothing retrieved
        self.assertEqual(sorted(call.args[0] for call in metric.call_args_list), ['context_precision', 'context_precision', 'context_recall'])

    @mock.patch('ragas.evaluate', side_effect=RuntimeError('judge unreachable'))
    @mock.patch('evaluation.metrics._ragas_metric')
    def test_one_broken_metric_does_not_stop_the_others(self, metric, evaluate):
        scores, errors = metrics.ragas_scores([row()], ['faithfulness', 'answer_relevancy'], object(), None)
        self.assertEqual(set(errors), {'faithfulness', 'answer_relevancy'})
        self.assertIn('judge unreachable', errors['faithfulness'])
        self.assertIsNone(scores[0]['faithfulness'])


class EvalFixture(TestCase):
    def setUp(self):
        self.admin = make_user('admin', 'admin')
        self.dev = make_user('dev', 'developer')
        self.dev2 = make_user('dev2', 'developer')
        self.end_user = make_user('enduser', 'end_user')
        self.llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.embedding = ModelEndpoint.objects.create(name='emb', model_type='embedding', endpoint_url='http://x/v1')
        self.instance = Instance.objects.create(name='Docs', owner=self.dev, llm=self.llm)
        Document.objects.create(instance=self.instance, file_type='pdf', original_name='guide.pdf', object_key='k1', size=1, status='ready')
        self.dataset = services.create_dataset(self.dev, 'Warranty', 'qa', [
            {'question': 'How long is the warranty?', 'reference_answer': 'Three years', 'reference_documents': ['guide.pdf']},
            {'question': 'What is the colour?', 'reference_answer': '', 'reference_documents': []}])


class DatasetAndRunTests(EvalFixture):
    def test_datasets_are_scoped_to_their_owner(self):
        self.assertEqual(list(services.datasets_for(self.dev)), [self.dataset])
        self.assertEqual(list(services.datasets_for(self.dev2)), [])
        self.assertEqual(list(services.datasets_for(self.admin)), [self.dataset])
        self.assertEqual(list(services.datasets_for(self.end_user)), [])

    def test_sample_limit(self):
        with mock.patch.object(services, 'MAX_SAMPLES', 2):
            with self.assertRaisesMessage(services.EvaluationError, 'at most 2'):
                services.add_samples(self.dataset, [{'question': 'x'}])

    def test_start_run_validates_everything_at_once(self):
        empty = services.create_dataset(self.dev, 'Empty')
        with self.assertRaises(services.EvaluationError) as raised:
            services.start_run(self.dev, empty, self.instance, ['hit_rate', 'context_recall', 'nope'])
        message = str(raised.exception)
        for part in ('Unknown metric', 'no samples', 'reference answers'):
            self.assertIn(part, message)
        bare = Instance.objects.create(name='Bare', owner=self.dev, llm=self.llm)
        with self.assertRaisesMessage(services.EvaluationError, 'no Ready documents'):
            services.start_run(self.dev, self.dataset, bare, ['hit_rate'])
        with self.assertRaisesMessage(services.EvaluationError, 'Select at least one metric'):
            services.start_run(self.dev, self.dataset, self.instance, [])
        no_docs = services.create_dataset(self.dev, 'NoDocs', samples=[{'question': 'q', 'reference_answer': 'a'}])
        with self.assertRaisesMessage(services.EvaluationError, 'expected documents'):
            services.start_run(self.dev, no_docs, self.instance, ['mrr'])

    def test_embedding_is_required_for_relevancy(self):
        self.embedding.is_active = False
        self.embedding.save()
        with self.assertRaisesMessage(services.EvaluationError, 'embedding model'):
            services.start_run(self.dev, self.dataset, self.instance, ['answer_relevancy'])

    @mock.patch('evaluation.services._queue')
    def test_start_run_snapshots_the_configuration_and_queues(self, queue):
        with self.captureOnCommitCallbacks(execute=True):
            run = services.start_run(self.dev, self.dataset, self.instance, ['faithfulness', 'hit_rate'])
        self.assertEqual((run.status, run.instance_name, run.judge_llm, run.name), ('queued', 'Docs', self.llm, 'Warranty on Docs'))
        self.assertEqual(run.config_snapshot['name'], 'Docs')
        queue.assert_called_once_with(run.pk)

    @mock.patch('evaluation.services._queue')
    def test_metrics_that_need_no_model_skip_the_judge(self, queue):
        run = services.start_run(self.dev, self.dataset, self.instance, ['hit_rate', 'mrr'])
        self.assertIsNone(run.judge_llm)


class ExecuteRunTests(EvalFixture):
    def make_run(self, metric_keys):
        with mock.patch('evaluation.services._queue'):
            return services.start_run(self.dev, self.dataset, self.instance, metric_keys)

    @staticmethod
    def fake_answer(instance, question, history=(), trace=None):
        if 'colour' in question:
            trace.update(found=False, contexts=[], retrieved_documents=[])
            return {'answer': 'not found', 'sources': []}
        trace.update(found=True, contexts=['The warranty is three years.'], retrieved_documents=['faq.docx', 'guide.pdf'])
        return {'answer': 'Three years.', 'sources': [{'document': 'guide.pdf'}]}

    @mock.patch('evaluation.services.metric_catalog.build_judges', return_value=(object(), None))
    @mock.patch('evaluation.services.metric_catalog.ragas_scores')
    @mock.patch('evaluation.services.chat_services.answer', side_effect=fake_answer)
    def test_full_run(self, answer, ragas, judges):
        ragas.return_value = ({0: {'faithfulness': 1.0}, 1: {'faithfulness': None}}, {})
        run = self.make_run(['faithfulness', 'hit_rate', 'mrr'])
        services.execute_run(run.pk)
        run.refresh_from_db()
        self.assertEqual((run.status, run.progress, run.error), ('completed', 100, ''))
        first, second = run.results.order_by('order')
        self.assertEqual((first.found, first.answer, first.retrieved_documents), (True, 'Three years.', ['faq.docx', 'guide.pdf']))
        self.assertEqual(first.scores, {'hit_rate': 1.0, 'mrr': 0.5, 'faithfulness': 1.0})
        self.assertFalse(second.found)
        self.assertEqual(second.scores['hit_rate'], None)
        self.assertEqual(run.summary['metrics']['mrr'], {'mean': 0.5, 'count': 1})
        self.assertEqual(run.summary['metrics']['faithfulness'], {'mean': 1.0, 'count': 1})
        self.assertEqual((run.summary['answered_rate'], run.summary['samples'], run.summary['failed_samples']), (0.5, 2, 0))
        self.assertEqual(ragas.call_args.args[0][0]['reference'], 'Three years')
        self.assertEqual(ragas.call_args.args[1], ['faithfulness'])  # only the Ragas metrics go to Ragas

    @mock.patch('evaluation.services.chat_services.answer', side_effect=fake_answer)
    def test_unanswerable_samples_score_on_refusal(self, answer):
        # fake_answer says "not found" for questions containing "colour" and answers everything else
        services.add_samples(self.dataset, [{'question': 'What is the colour of the moon?', 'unanswerable': True},
                                            {'question': 'How long is the lease?', 'unanswerable': True}])
        run = self.make_run(['answer_decision', 'hit_rate'])
        services.execute_run(run.pk)
        by_question = {r.question: r.scores for r in run.results.all()}
        self.assertEqual(by_question['How long is the warranty?'], {'answer_decision': 1.0, 'hit_rate': 1.0})  # answerable, answered
        self.assertEqual(by_question['What is the colour?'], {'answer_decision': None, 'hit_rate': None})  # no reference at all: no verdict
        self.assertEqual(by_question['What is the colour of the moon?']['answer_decision'], 1.0)  # unanswerable, rightly refused
        self.assertEqual(by_question['How long is the lease?']['answer_decision'], 0.0)  # unanswerable, but it answered

    def test_default_metrics_follow_what_the_dataset_has(self):
        bare = services.create_dataset(self.dev, 'Bare', samples=[{'question': 'q'}])
        self.assertEqual(services.default_metrics_for(bare), ['faithfulness', 'answer_relevancy', 'context_precision', 'answer_decision'])
        self.assertEqual(services.default_metrics_for(self.dataset), metrics.DEFAULT_METRICS)

    @mock.patch('evaluation.services.chat_services.answer')
    def test_a_failing_question_is_recorded_not_fatal(self, answer):
        answer.side_effect = [RuntimeError('LLM down'), self.fake_answer(None, 'q', trace={})]
        run = self.make_run(['hit_rate'])
        services.execute_run(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, 'completed')
        failed = run.results.get(order=0)
        self.assertIn('LLM down', failed.error)
        self.assertEqual(run.summary['failed_samples'], 1)

    @mock.patch('evaluation.services.metric_catalog.build_judges', return_value=(object(), None))
    @mock.patch('evaluation.services.metric_catalog.ragas_scores', return_value=({0: {'faithfulness': None}, 1: {'faithfulness': None}}, {'faithfulness': 'RuntimeError: judge down'}))
    @mock.patch('evaluation.services.chat_services.answer', side_effect=fake_answer)
    def test_judge_errors_are_reported_in_the_summary(self, answer, ragas, judges):
        run = self.make_run(['faithfulness'])
        services.execute_run(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, 'completed')
        self.assertIn('judge down', run.summary['errors']['faithfulness'])

    def test_a_deleted_instance_fails_the_run_clearly(self):
        run = self.make_run(['hit_rate'])
        self.instance.delete()
        services.execute_run(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, 'failed')
        self.assertIn('no longer exists', run.error)

    @mock.patch('evaluation.services.chat_services.answer', side_effect=fake_answer)
    def test_compare_marks_the_best_run(self, answer):
        good, bad = self.make_run(['hit_rate', 'mrr']), self.make_run(['hit_rate', 'mrr'])
        services.execute_run(good.pk)
        services.execute_run(bad.pk)
        good.refresh_from_db()
        bad.refresh_from_db()
        bad.summary['metrics']['mrr']['mean'] = 0.1
        bad.summary['answered_rate'] = 0.1
        bad.save()
        comparison = services.compare([good, bad])
        self.assertEqual(comparison['best']['mrr'], [good.pk])
        self.assertNotIn('hit_rate', comparison['best'])  # tied: no winner
        self.assertEqual(comparison['metrics'], ['hit_rate', 'mrr'])
        self.assertEqual(comparison['rows'][0]['config'][0]['file_type'], 'answer model')

    @mock.patch('evaluation.services.chat_services.answer', side_effect=fake_answer)
    def test_csv_export(self, answer):
        run = self.make_run(['hit_rate'])
        services.execute_run(run.pk)
        lines = services.results_csv(run).strip().splitlines()
        self.assertTrue(lines[0].startswith('question,reference_answer,unanswerable,answer,found'))
        self.assertIn('hit_rate', lines[0])
        self.assertEqual(len(lines), 3)


class ApiTests(EvalFixture):
    def client_for(self, user):
        client = APIClient()
        client.force_authenticate(user)
        return client

    def test_roles(self):
        self.assertEqual(self.client_for(self.end_user).get('/api/v1/evaluation/datasets/').status_code, 403)
        self.assertEqual(APIClient().get('/api/v1/evaluation/datasets/').status_code, 401)
        self.assertEqual(len(self.client_for(self.dev).get('/api/v1/evaluation/metrics/').data), len(metrics.METRICS))

    def test_dataset_crud_and_isolation(self):
        client = self.client_for(self.dev)
        created = client.post('/api/v1/evaluation/datasets/', {'name': 'New', 'samples': [{'question': 'q1'}, {'question': 'q2', 'reference_answer': 'a'}]}, format='json')
        self.assertEqual(created.status_code, 201, created.data)
        dataset_id = created.data['id']
        self.assertEqual(len(created.data['samples']), 2)
        self.assertEqual(client.get(f'/api/v1/evaluation/datasets/{dataset_id}/').data['sample_count'], 2)
        self.assertEqual(self.client_for(self.dev2).get(f'/api/v1/evaluation/datasets/{dataset_id}/').status_code, 404)
        self.assertEqual(client.patch(f'/api/v1/evaluation/datasets/{dataset_id}/', {'name': 'Renamed'}, format='json').data['name'], 'Renamed')
        added = client.post(f'/api/v1/evaluation/datasets/{dataset_id}/samples/', {'samples': [{'question': 'q3'}]}, format='json')
        self.assertEqual(len(added.data['samples']), 3)
        sample_id = added.data['samples'][0]['id']
        self.assertEqual(client.delete(f'/api/v1/evaluation/datasets/{dataset_id}/samples/{sample_id}/').status_code, 204)
        self.assertEqual(client.delete(f'/api/v1/evaluation/datasets/{dataset_id}/').status_code, 204)
        self.assertFalse(EvaluationDataset.objects.filter(pk=dataset_id).exists())

    def test_import_a_file(self):
        upload = SimpleUploadedFile('qs.csv', b'question,reference_answer\nWhat?,That\n')
        response = self.client_for(self.dev).post(f'/api/v1/evaluation/datasets/{self.dataset.pk}/samples/', {'file': upload}, format='multipart')
        self.assertEqual(response.status_code, 201, response.data)
        self.assertEqual(response.data['sample_count'], 3)
        bad = SimpleUploadedFile('qs.csv', b'a,b\n1,2\n')
        self.assertEqual(self.client_for(self.dev).post(f'/api/v1/evaluation/datasets/{self.dataset.pk}/samples/', {'file': bad}, format='multipart').status_code, 400)

    @mock.patch('evaluation.services._queue')
    def test_runs(self, queue):
        client = self.client_for(self.dev)
        body = {'dataset': self.dataset.pk, 'instance': self.instance.pk, 'metrics': ['hit_rate', 'mrr'], 'name': 'first'}
        response = client.post('/api/v1/evaluation/runs/', body, format='json')
        self.assertEqual(response.status_code, 202, response.data)
        run_id = response.data['id']
        self.assertEqual(client.get(f'/api/v1/evaluation/runs/{run_id}/').data['instance_name'], 'Docs')
        self.assertEqual(len(client.get('/api/v1/evaluation/runs/', {'dataset': self.dataset.pk}).data), 1)
        self.assertEqual(self.client_for(self.dev2).get(f'/api/v1/evaluation/runs/{run_id}/').status_code, 404)
        other = Instance.objects.create(name='Other', owner=self.dev2, llm=self.llm)
        self.assertEqual(client.post('/api/v1/evaluation/runs/', {**body, 'instance': other.pk}, format='json').status_code, 404)
        invalid = client.post('/api/v1/evaluation/runs/', {**body, 'metrics': ['nope']}, format='json')
        self.assertEqual(invalid.status_code, 400)
        self.assertIn('Unknown metric', invalid.data['detail'])
        csv_response = client.get(f'/api/v1/evaluation/runs/{run_id}/results.csv')
        self.assertEqual(csv_response.status_code, 200)
        self.assertEqual(client.delete(f'/api/v1/evaluation/runs/{run_id}/').status_code, 204)

    @mock.patch('evaluation.services._queue')
    def test_compare_needs_two_runs(self, queue):
        client = self.client_for(self.dev)
        ids = []
        for _ in range(2):
            ids.append(client.post('/api/v1/evaluation/runs/', {'dataset': self.dataset.pk, 'instance': self.instance.pk, 'metrics': ['hit_rate']}, format='json').data['id'])
        self.assertEqual(client.get('/api/v1/evaluation/runs/compare/', {'ids': str(ids[0])}).status_code, 400)
        response = client.get('/api/v1/evaluation/runs/compare/', {'ids': ','.join(map(str, ids))})
        self.assertEqual((response.status_code, len(response.data['runs'])), (200, 2))


class UiTests(EvalFixture):
    def page(self, user, url, method='get', data=None):
        client = Client()
        client.force_login(user)
        return getattr(client, method)(url, data or {})

    @mock.patch('evaluation.services._queue')
    def test_pages_render_for_developers_and_admins_only(self, queue):
        with mock.patch('evaluation.services._queue'):
            run = services.start_run(self.dev, self.dataset, self.instance, ['hit_rate'])
        urls = ['/evaluation/', f'/evaluation/datasets/{self.dataset.pk}/', f'/evaluation/datasets/{self.dataset.pk}/run/',
                f'/evaluation/runs/{run.pk}/']
        for user in (self.dev, self.admin):
            for url in urls:
                self.assertEqual(self.page(user, url).status_code, 200, url)
        for url in urls:
            self.assertEqual(self.page(self.end_user, url).status_code, 403, url)
            self.assertEqual(self.page(self.dev2, url).status_code, 404 if 'datasets/' in url or 'runs/' in url else 200, url)
        self.assertIn('Evaluation', self.page(self.dev, '/').content.decode())
        self.assertEqual(self.page(self.dev, f'/evaluation/runs/{run.pk}/status/').json()['status'], 'queued')

    def test_create_dataset_with_a_file_and_add_a_sample(self):
        client = Client()
        client.force_login(self.dev)
        upload = SimpleUploadedFile('qs.csv', b'question,reference_answer\nWhat?,That\nWhy?,Because\n')
        response = client.post('/evaluation/', {'name': 'From file', 'description': 'd', 'file': upload})
        dataset = EvaluationDataset.objects.get(name='From file')
        self.assertRedirects(response, f'/evaluation/datasets/{dataset.pk}/')
        self.assertEqual(dataset.samples.count(), 2)
        client.post(f'/evaluation/datasets/{dataset.pk}/', {'action': 'add', 'question': 'New?', 'reference_documents': 'a.pdf; b.pdf'})
        self.assertEqual(dataset.samples.get(question='New?').reference_documents, ['a.pdf', 'b.pdf'])
        client.post(f'/evaluation/datasets/{dataset.pk}/', {'action': 'import', 'text': 'question\nPasted?'})
        self.assertEqual(dataset.samples.count(), 4)
        client.post(f'/evaluation/datasets/{dataset.pk}/', {'action': 'delete_sample', 'sample': dataset.samples.first().pk})
        self.assertEqual(dataset.samples.count(), 3)
        client.post(f'/evaluation/datasets/{dataset.pk}/', {'action': 'delete'})
        self.assertFalse(EvaluationDataset.objects.filter(pk=dataset.pk).exists())

    @mock.patch('evaluation.services._queue')
    def test_starting_a_run_from_the_form(self, queue):
        client = Client()
        client.force_login(self.dev)
        response = client.post(f'/evaluation/datasets/{self.dataset.pk}/run/', {
            'instance': self.instance.pk, 'metrics': ['hit_rate', 'mrr'], 'name': 'ui run'})
        run = EvaluationRun.objects.get(name='ui run')
        self.assertRedirects(response, f'/evaluation/runs/{run.pk}/')
        self.assertEqual(run.metrics, ['hit_rate', 'mrr'])
        missing = client.post(f'/evaluation/datasets/{self.dataset.pk}/run/', {'metrics': ['hit_rate']})
        self.assertContains(missing, 'Choose an Instance')
        invalid = client.post(f'/evaluation/datasets/{self.dataset.pk}/run/', {'instance': self.instance.pk})
        self.assertContains(invalid, 'Select at least one metric')

    @mock.patch('evaluation.services.chat_services.answer', side_effect=ExecuteRunTests.fake_answer)
    def test_a_finished_run_shows_scores_and_compares(self, answer):
        with mock.patch('evaluation.services._queue'):
            first = services.start_run(self.dev, self.dataset, self.instance, ['hit_rate', 'mrr'])
            second = services.start_run(self.dev, self.dataset, self.instance, ['hit_rate', 'mrr'])
        services.execute_run(first.pk)
        services.execute_run(second.pk)
        html = self.page(self.dev, f'/evaluation/runs/{first.pk}/').content.decode()
        for expected in ('How long is the warranty?', 'MRR', 'Retrieved context', 'Configuration used', 'Download CSV'):
            self.assertIn(expected, html)
        compare = self.page(self.dev, f'/evaluation/compare/?ids={first.pk},{second.pk}')
        self.assertContains(compare, 'Compare runs')
        self.assertRedirects(self.page(self.dev, f'/evaluation/compare/?ids={first.pk}'), '/evaluation/')
        self.page(self.dev, f'/evaluation/runs/{second.pk}/', 'post', {'action': 'delete'})
        self.assertFalse(EvaluationRun.objects.filter(pk=second.pk).exists())
        self.assertEqual(EvaluationResult.objects.filter(run_id=second.pk).count(), 0)
