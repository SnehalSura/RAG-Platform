from types import SimpleNamespace
from unittest import mock

from django.contrib.auth import get_user_model
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile
from documents.models import Document
from documents.retrieval import Hit
from instances.models import Instance, InstanceAccess, InstanceFileTypeConfig
from registry.models import ModelEndpoint
from registry.services import ModelCallError

from .models import ChatMessage, ChatSession

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role], name)
    return User.objects.get(pk=user.pk)


class FakeChunk:
    def __init__(self, text, document='guide.pdf', page=3, index=11, pk=70):
        self.text, self.context_text, self.metadata, self.index, self.pk = text, '', {'page': page}, index, pk
        self.document = SimpleNamespace(original_name=document)
        self.document_id = 1


class AskTests(APITestCase):
    def setUp(self):
        self.dev = make_user('dev', 'developer')
        self.user = make_user('enduser', 'end_user')
        self.stranger = make_user('stranger', 'end_user')
        self.llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.instance = Instance.objects.create(name='Docs', owner=self.dev, llm=self.llm)
        InstanceAccess.objects.create(instance=self.instance, user=self.user, granted_by=self.dev)

    def api(self, user):
        client = APIClient()
        client.force_authenticate(user)
        return client

    def ask(self, user, question='What is it?', **extra):
        return self.api(user).post('/api/v1/chat/ask/', {'instance': self.instance.pk, 'question': question, **extra},
                                   format='json')

    @staticmethod
    def hit(text='OFDMA is supported.'):
        return Hit(FakeChunk(text), 0.8, 'pdf')

    def test_answer_with_sources_and_session_reuse(self):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit()]), \
                mock.patch('chat.services.model_services.chat_completion', return_value='It supports OFDMA [1].') as llm:
            first = self.ask(self.user)
            self.assertEqual(first.status_code, 200, first.data)
            message = first.data['message']
            self.assertEqual(message['content'], 'It supports OFDMA.')  # [n] markers are stripped
            self.assertEqual(message['sources'][0]['document'], 'guide.pdf')
            self.assertEqual(message['sources'][0]['passages'][0]['location'], 'p. 3')
            self.assertEqual(message['sources'][0]['passages'][0]['ref'], 'chunk 12 · p. 3')
            sent = llm.call_args.args[1]
            self.assertEqual(sent[0]['role'], 'system')
            self.assertIn('[1] (guide.pdf, p. 3)', sent[-1]['content'])
            second = self.ask(self.user, 'And bandwidth?', session=first.data['session'])
            self.assertEqual(second.data['session'], first.data['session'])
            roles = [m['role'] for m in llm.call_args.args[1]]
            self.assertEqual(roles, ['system', 'user', 'assistant', 'user'])  # the earlier turn is included
        self.assertEqual(ChatSession.objects.count(), 1)
        self.assertEqual(ChatMessage.objects.count(), 4)

    def test_nothing_found_does_not_call_the_llm(self):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[]), \
                mock.patch('chat.services.model_services.chat_completion') as llm:
            response = self.ask(self.user)
        self.assertIn('could not find anything', response.data['message']['content'])
        self.assertIn('None of its documents are Ready', response.data['message']['content'])
        llm.assert_not_called()

    def test_nothing_found_explains_the_relevance_filter(self):
        Document.objects.create(instance=self.instance, file_type='pdf', original_name='a.pdf', object_key='k',
                                size=1, status='ready')
        with mock.patch('chat.services.retrieval.retrieve', return_value=[]):
            text = self.ask(self.user).data['message']['content']
        self.assertIn('Minimum score', text)
        self.assertIn('lower it', text)

    def test_model_failure_is_stored_as_error_and_returns_502(self):
        with mock.patch('chat.services.retrieval.retrieve', side_effect=ModelCallError('Could not reach "emb"')):
            response = self.ask(self.user)
        self.assertEqual(response.status_code, 502)
        self.assertTrue(response.data['message']['is_error'])
        self.assertIn('Could not reach "emb"', response.data['message']['content'])

    def test_access_control(self):
        self.assertEqual(self.ask(self.stranger).status_code, 404)  # not granted
        self.assertEqual(APIClient().post('/api/v1/chat/ask/', {}, format='json').status_code, 401)
        bad = self.api(self.user).post('/api/v1/chat/ask/', {'instance': self.instance.pk}, format='json')
        self.assertEqual(bad.status_code, 400)

    def test_sessions_are_private_to_their_user(self):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit()]), \
                mock.patch('chat.services.model_services.chat_completion', return_value='ok'):
            session = self.ask(self.user).data['session']
        self.assertEqual([s['id'] for s in self.api(self.user).get('/api/v1/chat/sessions/').data], [session])
        self.assertEqual(self.api(self.dev).get('/api/v1/chat/sessions/').data, [])
        self.assertEqual(self.api(self.dev).get(f'/api/v1/chat/sessions/{session}/').status_code, 404)
        detail = self.api(self.user).get(f'/api/v1/chat/sessions/{session}/').data
        self.assertEqual([m['role'] for m in detail['messages']], ['user', 'assistant'])
        self.assertEqual(self.ask(self.stranger, session=session).status_code, 404)
        self.assertEqual(self.api(self.user).delete(f'/api/v1/chat/sessions/{session}/').status_code, 204)

    def test_chat_page_restores_the_last_conversation(self):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit()]), \
                mock.patch('chat.services.model_services.chat_completion', return_value='Remembered answer'):
            self.ask(self.user, 'Remember me?')
        self.client.force_login(self.user)
        html = self.client.get(f'/chat/?instance={self.instance.pk}').content.decode()
        self.assertIn('Remembered answer', html)
        self.assertIn('Remember me?', html)
        fresh = self.client.get(f'/chat/?instance={self.instance.pk}&new=1').content.decode()
        self.assertNotIn('Remembered answer', fresh)
