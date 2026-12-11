from django.contrib.auth import get_user_model
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile
from instances.models import Instance, InstanceAccess
from registry.models import ModelEndpoint

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role])
    return User.objects.get(pk=user.pk)


class ChatAccessTests(APITestCase):
    def setUp(self):
        self.admin = make_user('admin', 'admin')
        self.dev = make_user('dev', 'developer')
        self.dev2 = make_user('dev2', 'developer')
        self.user = make_user('enduser', 'end_user')
        self.llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.mine = Instance.objects.create(name='Mine', owner=self.dev, llm=self.llm)
        self.theirs = Instance.objects.create(name='Theirs', owner=self.dev2, llm=self.llm)

    def names(self, user):
        client = APIClient()
        client.force_authenticate(user)
        response = client.get('/api/v1/chat/instances/')
        self.assertEqual(response.status_code, 200)
        return sorted(i['name'] for i in response.data)

    def test_end_user_sees_nothing_until_granted(self):
        self.assertEqual(self.names(self.user), [])
        InstanceAccess.objects.create(instance=self.mine, user=self.user, granted_by=self.dev)
        self.assertEqual(self.names(self.user), ['Mine'])

    def test_scope_per_role(self):
        InstanceAccess.objects.create(instance=self.theirs, user=self.dev, granted_by=self.dev2)
        self.assertEqual(self.names(self.admin), ['Mine', 'Theirs'])
        self.assertEqual(self.names(self.dev), ['Mine', 'Theirs'])  # own + granted
        self.assertEqual(self.names(self.dev2), ['Theirs'])

    def test_no_duplicates_when_owner_is_also_granted(self):
        InstanceAccess.objects.create(instance=self.mine, user=self.dev, granted_by=self.admin)
        self.assertEqual(self.names(self.dev), ['Mine'])

    def test_payload_has_no_configuration_details(self):
        InstanceAccess.objects.create(instance=self.mine, user=self.user, granted_by=self.dev)
        client = APIClient()
        client.force_authenticate(self.user)
        self.assertEqual(set(client.get('/api/v1/chat/instances/').data[0]),
                         {'id', 'name', 'description', 'file_types', 'has_database', 'document_count', 'ready_count'})

    def test_anonymous_denied(self):
        self.assertEqual(APIClient().get('/api/v1/chat/instances/').status_code, 401)

    def test_end_user_home_and_chat_show_the_granted_instance(self):
        InstanceAccess.objects.create(instance=self.mine, user=self.user, granted_by=self.dev)
        self.client.force_login(self.user)
        home = self.client.get('/')
        self.assertEqual(home.status_code, 200)
        self.assertIn('Mine', home.content.decode())
        self.assertNotIn('Theirs', home.content.decode())
        page = self.client.get('/chat/')
        self.assertEqual(page.status_code, 200)
        html = page.content.decode()
        self.assertIn('Mine', html)
        self.assertNotIn('Theirs', html)  # not granted
        self.assertEqual(self.client.get('/instances/').status_code, 403)  # still no management access

    def test_chat_page_empty_state_for_end_user(self):
        self.client.force_login(self.user)
        self.assertIn('not been given access', self.client.get('/chat/').content.decode())

    def test_selecting_ungranted_instance_is_ignored(self):
        self.client.force_login(self.user)
        InstanceAccess.objects.create(instance=self.mine, user=self.user, granted_by=self.dev)
        html = self.client.get(f'/chat/?instance={self.theirs.pk}').content.decode()
        self.assertNotIn('Theirs', html)

    def test_admin_and_developer_reach_chat_page(self):
        for user in (self.admin, self.dev):
            self.client.force_login(user)
            self.assertEqual(self.client.get('/chat/').status_code, 200)
        self.client.logout()
        self.assertEqual(self.client.get('/chat/').status_code, 302)
