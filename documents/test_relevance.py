"""Relevance filtering (Minimum score) and what the answer shows as sources."""
import uuid
from types import SimpleNamespace
from unittest import mock

from django.test import SimpleTestCase

from catalog import registry
from chat import services as chat_services
from registry.services import ModelCallError

from . import retrieval
from .models import Chunk, Document
from .pipeline import colpali
from .test_colpali import ColpaliFixture
from .test_pipeline import PipelineFixture


def candidate(chunk_id, score, vector=None):
    item = {'chunk_id': chunk_id, 'document_id': 1, 'score': score}
    if vector is not None:
        item['vector'] = vector
    return item


class MinimumScoreTests(SimpleTestCase):
    def test_default_applies_when_a_saved_config_has_no_threshold(self):
        # configs saved before the option existed (or via hybrid / mmr) must still be filtered
        candidates = [candidate(1, 0.80), candidate(2, 0.50), candidate(3, 0.30)]
        kept = retrieval._similarity(candidates, {'top_k': 5})
        self.assertEqual([c['chunk_id'] for c in kept], [1, 2])

    def test_explicit_values_win_including_zero(self):
        candidates = [candidate(1, 0.80), candidate(2, 0.30)]
        self.assertEqual(len(retrieval._similarity(candidates, {'top_k': 5, 'score_threshold': 0.0})), 2)
        self.assertEqual([c['chunk_id'] for c in retrieval._similarity(candidates, {'top_k': 5, 'score_threshold': 0.9})], [])

    def test_fewer_than_top_k_when_few_pass(self):
        candidates = [candidate(i, s) for i, s in enumerate((0.9, 0.2, 0.1, 0.05, 0.01), 1)]
        self.assertEqual(len(retrieval._similarity(candidates, {'top_k': 5, 'score_threshold': 0.4})), 1)

    def test_mmr_and_hybrid_pools_are_filtered_by_the_same_floor(self):
        pool = [candidate(1, 0.8, [1.0, 0.0]), candidate(2, 0.2, [0.0, 1.0])]
        self.assertEqual([c['chunk_id'] for c in retrieval._above_floor(pool, {'score_threshold': 0.45})], [1])
        self.assertEqual(len(retrieval._above_floor(pool, {'score_threshold': 0.0})), 2)

    def test_catalog_exposes_the_option_on_every_text_strategy(self):
        for strategy in ('similarity', 'mmr', 'hybrid'):
            keys = [o.key for o in registry.RETRIEVAL_STRATEGIES[strategy].options]
            self.assertIn('score_threshold', keys, strategy)
        self.assertEqual(registry.RETRIEVAL_STRATEGIES['hybrid'].options[-1].default, 0.45)
        self.assertIn('min_score', [o.key for o in registry.APPROACHES['colpali'].options])


@mock.patch('documents.pipeline.colpali.vectorstore')
class ColpaliMinScoreTests(SimpleTestCase):
    def setUp(self):
        self.query = [[1.0, 0.0], [0.0, 1.0]]  # two query tokens

    def pages(self, store, best_per_token):
        """One page whose patches reach `best_per_token` similarity for both tokens."""
        store.search_many.return_value = [[{'chunk_id': 1, 'score': 0.9}], [{'chunk_id': 1, 'score': 0.9}]]
        store.fetch_vectors.return_value = {1: [[best_per_token, 0.0], [0.0, best_per_token]]}

    def test_page_below_the_floor_is_dropped(self, store):
        self.pages(store, 0.6)  # MaxSim 1.2 over 2 tokens = 0.6 per token
        self.assertEqual(colpali.search_pages('c', self.query, 3, min_score=0.7), [])

    def test_page_above_the_floor_is_kept(self, store):
        self.pages(store, 0.9)
        self.assertEqual([c for c, _ in colpali.search_pages('c', self.query, 3, min_score=0.7)], [1])

    def test_floor_is_per_query_token_so_long_questions_are_not_penalised(self, store):
        store.search_many.return_value = [[{'chunk_id': 1, 'score': 0.9}]] * 10
        store.fetch_vectors.return_value = {1: [[1.0] + [0.0] * 9]}
        query = [[1.0] + [0.0] * 9] * 10
        self.assertEqual(len(colpali.search_pages('c', query, 3, min_score=0.9)), 1)  # 10.0 total, 1.0 per token

    def test_default_keeps_everything_when_min_score_is_zero(self, store):
        self.pages(store, 0.1)
        self.assertEqual(len(colpali.search_pages('c', self.query, 3, min_score=0.0)), 1)


class FakeHitFactory(PipelineFixture):
    def hit(self, index, page=None, visual=False, file_type='pdf', name='guide.pdf', score=0.8):
        document = Document.objects.create(instance=self.instance, file_type=file_type, original_name=name,
                                           object_key=f'k/{name}/{index}/{visual}', size=1, status='ready', chunk_count=1)
        metadata = {'page': page} if page else {}
        if visual:
            metadata['image_key'] = f'img/{index}.jpg'
        chunk = Chunk.objects.create(document=document, index=index, text='' if visual else f'text {index}',
                                     collection='c', metadata=metadata)
        return retrieval.Hit(chunk, score, file_type)


def numbers(sources):
    """The [n] numbers of every passage, in display order."""
    return [p['n'] for group in sources for p in group['passages']]


class SourceReferenceTests(FakeHitFactory):
    def test_reference_shapes_for_every_file_type(self):
        text_chunk = self.hit(11, page=3)
        pdf_page = self.hit(0, page=4, visual=True, name='scan.pdf')
        image = self.hit(0, visual=True, file_type='image', name='penguins.jpg')
        sheet = self.hit(2, name='staff.csv', file_type='spreadsheet')
        sheet.chunk.metadata = {'sheet': 'csv', 'row': 4, 'row_end': 5}
        groups = {g['document']: g for g in chat_services.build_sources([text_chunk, pdf_page, image, sheet])}
        ref = lambda name: groups[name]['passages'][0]['ref']  # noqa: E731
        self.assertEqual(ref('guide.pdf'), 'chunk 12 · p. 3')
        self.assertEqual(ref('scan.pdf'), 'page 4')
        self.assertEqual(ref('penguins.jpg'), 'image')  # the file name is the image name
        self.assertEqual(ref('staff.csv'), 'chunk 3 · sheet csv, row 4-5')
        self.assertIsNotNone(groups['scan.pdf']['passages'][0]['image'])
        self.assertIsNone(groups['guide.pdf']['passages'][0]['image'])
        self.assertEqual({g['file_type'] for g in groups.values()}, {'pdf', 'image', 'spreadsheet'})

    def test_numbers_limit_the_list_but_keep_their_numbering(self):
        hits = [self.hit(i, page=i + 1, name=f'f{i}.pdf') for i in range(4)]
        groups = chat_services.build_sources(hits, {2, 4})
        self.assertEqual([(g['document'], numbers([g])) for g in groups], [('f1.pdf', [2]), ('f3.pdf', [4])])


class GroupingAndRankingTests(FakeHitFactory):
    def hits_for(self, layout):
        """layout: document name per retrieval rank, e.g. ['a', 'b', 'a'] -> three hits, ranks 1..3."""
        documents, hits = {}, []
        for rank, name in enumerate(layout, 1):
            if name not in documents:
                documents[name] = Document.objects.create(
                    instance=self.instance, file_type='pdf', original_name=f'{name}.pdf', object_key=f'k/{name}/{uuid.uuid4().hex}',
                    size=1, status='ready', chunk_count=9)
            chunk = Chunk.objects.create(document=documents[name], index=rank, text=f'text {rank}', collection='c',
                                         metadata={'page': rank})
            hits.append(retrieval.Hit(chunk, 1.0 / rank, 'pdf'))
        return hits

    def order(self, layout):
        return [g['document'] for g in chat_services.build_sources(self.hits_for(layout))]

    def test_each_document_appears_once_with_all_its_passages_best_first(self):
        groups = chat_services.build_sources(self.hits_for(['a', 'b', 'a', 'a']))
        self.assertEqual([g['document'] for g in groups], ['a.pdf', 'b.pdf'])
        self.assertEqual(numbers(groups[:1]), [1, 3, 4])  # passages keep their [n] and are listed best first
        self.assertEqual([p['ref'] for p in groups[0]['passages']], ['chunk 2 · p. 1', 'chunk 4 · p. 3', 'chunk 5 · p. 4'])
        self.assertEqual(numbers(groups[1:]), [2])

    def test_best_passage_dominates(self):
        # one top hit beats a document with several lower-ranked hits
        self.assertEqual(self.order(['a', 'b', 'b', 'b']), ['a.pdf', 'b.pdf'])

    def test_extra_passages_break_the_balance_between_close_documents(self):
        # a: ranks 1 and 5; b: ranks 2 and 3 -> a's best hit is better and wins
        self.assertEqual(self.order(['a', 'b', 'b', 'c', 'a']), ['a.pdf', 'b.pdf', 'c.pdf'])
        # b has three strong passages (ranks 2-4) against a lone weak hit at rank 5
        self.assertEqual(self.order(['x', 'b', 'b', 'b', 'c']), ['x.pdf', 'b.pdf', 'c.pdf'])

    def test_several_good_passages_can_outrank_a_single_slightly_better_one(self):
        # rank 2 alone (0.5) < rank 3 + extra passages (0.33 + 0.25 * (0.25 + 0.2 + 0.17 + 0.14 + 0.13))
        self.assertEqual(self.order(['x', 'y', 'b', 'b', 'b', 'b', 'b', 'b'])[:2], ['x.pdf', 'b.pdf'])

    def test_ties_go_to_the_better_best_rank_then_name(self):
        self.assertEqual(self.order(['b', 'a']), ['b.pdf', 'a.pdf'])

    def test_relevance_is_reported_and_decreasing(self):
        groups = chat_services.build_sources(self.hits_for(['a', 'b', 'b', 'c']))
        scores = [g['relevance'] for g in groups]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(scores[0], 1.0)

    def test_mixed_file_types_are_ranked_together(self):
        pdf = self.hit(1, page=2, name='guide.pdf')
        picture = self.hit(0, visual=True, file_type='image', name='penguins.jpg')
        sheet = self.hit(3, name='staff.csv', file_type='spreadsheet')
        groups = chat_services.build_sources([picture, pdf, sheet])  # retrieval order decides, not the file type
        self.assertEqual([g['document'] for g in groups], ['penguins.jpg', 'guide.pdf', 'staff.csv'])


class CitationParsingTests(SimpleTestCase):
    def test_forms(self):
        parse = chat_services.cited_numbers
        self.assertEqual(parse('See [1] and [3].'), {1, 3})
        self.assertEqual(parse('Both [1, 2] agree'), {1, 2})
        self.assertEqual(parse('Pages [2]–[5] cover it'), {2, 3, 4, 5})
        self.assertEqual(parse('Pages [2]-[4] cover it'), {2, 3, 4})
        self.assertEqual(parse('no citations here, array[0] is not one'), {0})  # filtered against real sources later
        self.assertEqual(parse(''), set())


@mock.patch('chat.services.model_services.chat_completion')
@mock.patch('chat.services.retrieval.retrieve')
class AnswerSourceTests(FakeHitFactory):
    def ask(self, retrieve, completion, reply, hits):
        retrieve.return_value = hits
        completion.return_value = reply
        return chat_services.answer(self.instance, 'q')

    def test_only_cited_sources_are_returned(self, retrieve, completion):
        hits = [self.hit(i, page=i + 1, name=f'f{i}.pdf') for i in range(5)]
        result = self.ask(retrieve, completion, 'The answer is X [2] and Y [4].', hits)
        self.assertEqual(numbers(result['sources']), [2, 4])

    def test_citation_ranges_are_expanded(self, retrieve, completion):
        hits = [self.hit(i, page=i + 1, name=f'f{i}.pdf') for i in range(6)]
        result = self.ask(retrieve, completion, 'Covered in [2]–[4].', hits)
        self.assertEqual(numbers(result['sources']), [2, 3, 4])

    def test_all_retrieved_sources_when_the_answer_cites_none(self, retrieve, completion):
        hits = [self.hit(i, page=i + 1, name=f'f{i}.pdf') for i in range(3)]
        result = self.ask(retrieve, completion, 'A confident answer without brackets.', hits)
        self.assertEqual(len(numbers(result['sources'])), 3)

    def test_citations_to_numbers_that_do_not_exist_are_ignored(self, retrieve, completion):
        hits = [self.hit(0, page=1)]
        result = self.ask(retrieve, completion, 'Per [1] and the made-up [9].', hits)
        self.assertEqual(numbers(result['sources']), [1])

    def test_not_found_signal_hides_every_source(self, retrieve, completion):
        hits = [self.hit(i, page=i + 1, name=f'f{i}.pdf') for i in range(5)]
        for reply in ('NOT_FOUND', 'not_found', '  NOT_FOUND.', 'NOT_FOUND [1]'):
            result = self.ask(retrieve, completion, reply, hits)
            self.assertEqual(result['sources'], [], reply)
            self.assertEqual(result['answer'], chat_services.NOT_FOUND_ANSWER)

    def test_an_answer_that_merely_mentions_the_word_is_kept(self, retrieve, completion):
        result = self.ask(retrieve, completion, 'The NOT_FOUND status means missing [1].', [self.hit(0, page=1)])
        self.assertIn('status means missing', result['answer'])

    def test_prompt_asks_for_not_found_and_selective_citations(self, retrieve, completion):
        self.ask(retrieve, completion, 'ok [1]', [self.hit(0, page=1)])
        system = completion.call_args.args[1][0]['content']
        self.assertIn('NOT_FOUND', system)
        self.assertIn('only the ones that actually support', system)
        self.assertIn('complete sentences', system)


class ApproachScoreDefaultTests(FakeHitFactory):
    """Transcript / description approaches start with a lower Minimum score than the catalog default."""

    def test_catalog_serves_the_approach_default(self):
        from catalog import registry
        from catalog.services import CatalogState, serialize_approach
        state = CatalogState()

        def default(approach_id):
            data = serialize_approach(registry.APPROACHES[approach_id], state)
            options = data['retrieval_strategies'][0]['options']
            return next(o['default'] for o in options if o['key'] == 'score_threshold')

        self.assertEqual(default('basic_parsing'), 0.45)
        for approach_id in ('audio_stt', 'video_stt', 'vlm_caption'):
            self.assertEqual(default(approach_id), 0.3, approach_id)

    @mock.patch('documents.retrieval.vectorstore.search')
    def test_configs_without_a_saved_threshold_use_the_approach_default(self, search):
        from instances.models import InstanceFileTypeConfig
        config = InstanceFileTypeConfig.objects.create(
            instance=self.instance, file_type='video', approach_id='video_stt', options={},
            retrieval={'strategy': 'similarity', 'params': {'top_k': 5}})
        chunk_a, chunk_b = self.hit(1).chunk, self.hit(2).chunk
        search.return_value = [{'chunk_id': chunk_a.pk, 'score': 0.35}, {'chunk_id': chunk_b.pk, 'score': 0.2}]
        hits = retrieval._retrieve_file_type(config, {}, 'q', [0.1])
        self.assertEqual([h.chunk.pk for h in hits], [chunk_a.pk])  # 0.35 passes the 0.3 default, 0.2 does not
