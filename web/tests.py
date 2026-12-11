from django.contrib.auth import get_user_model
from django.test import Client, TestCase

from accounts.roles import sync_profile
from chat.models import ChatSession
from instances.models import Instance, InstanceAccess
from registry.models import ModelEndpoint

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role])
    return User.objects.get(pk=user.pk)


class HomePageTests(TestCase):
    def setUp(self):
        self.dev = make_user('dev', 'developer')
        self.end_user = make_user('enduser', 'end_user')
        llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.shared = Instance.objects.create(name='Shared docs', description='HR policies', owner=self.dev, llm=llm)
        self.private = Instance.objects.create(name='Private docs', owner=self.dev, llm=llm)
        InstanceAccess.objects.create(instance=self.shared, user=self.end_user)

    def home(self, user):
        client = Client()
        client.force_login(user)
        return client.get('/')

    def test_end_users_get_a_home_page_with_their_instances_only(self):
        response = self.home(self.end_user)
        self.assertEqual(response.status_code, 200)  # not a redirect to the chat
        html = response.content.decode()
        self.assertIn('Shared docs', html)
        self.assertIn('HR policies', html)
        self.assertNotIn('Private docs', html)
        self.assertIn(f'/chat/?instance={self.shared.pk}', html)
        self.assertNotIn('Create Instance', html)  # no builder links for End Users

    def test_end_user_home_lists_recent_conversations_and_an_empty_state(self):
        self.assertIn('Recent conversations', (lambda s: s)(self._with_session()))
        nobody = make_user('nobody', 'end_user')
        self.assertIn('No Instances have been shared with you yet', self.home(nobody).content.decode())

    def _with_session(self):
        session = ChatSession.objects.create(user=self.end_user, instance=self.shared, title='Leave policy')
        html = self.home(self.end_user).content.decode()
        self.assertIn('Leave policy', html)
        self.assertIn(f'session={session.pk}', html)
        return html

    def test_admins_and_developers_keep_their_dashboard(self):
        html = self.home(self.dev).content.decode()
        self.assertIn('Create Instance', html)
        self.assertIn('Getting started', html)

    def test_anonymous_visitors_go_to_login(self):
        self.assertEqual(Client().get('/').status_code, 302)
