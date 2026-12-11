from django.contrib.auth import get_user_model
from rest_framework.test import APIClient, APITestCase

from .models import Role, UserProfile
from .roles import get_role, resolve_role, sync_profile

User = get_user_model()


class RoleResolutionTests(APITestCase):
    def test_highest_role_wins(self):
        self.assertEqual(resolve_role(['end_user', 'developer']), Role.DEVELOPER)
        self.assertEqual(resolve_role(['developer', 'admin', 'end_user']), Role.ADMIN)

    def test_unknown_roles_give_no_role(self):
        self.assertEqual(resolve_role(['offline_access', 'uma_authorization']), '')

    def test_sync_creates_and_updates_profile(self):
        user = User.objects.create(username='sub-1')
        sync_profile(user, ['end_user'])
        self.assertEqual(UserProfile.objects.get(user=user).role, Role.END_USER)
        sync_profile(user, ['developer'])
        self.assertEqual(UserProfile.objects.get(user=user).role, Role.DEVELOPER)

    def test_admin_gets_django_admin_access_and_loses_it(self):
        user = User.objects.create(username='sub-2')
        sync_profile(user, ['admin'])
        user.refresh_from_db()
        self.assertTrue(user.is_staff and user.is_superuser)
        sync_profile(user, ['developer'])
        user.refresh_from_db()
        self.assertFalse(user.is_staff or user.is_superuser)


class MeEndpointTests(APITestCase):
    url = '/api/v1/auth/me/'

    def _user(self, name, roles):
        user = User.objects.create(username=name)
        sync_profile(user, roles)
        return User.objects.get(pk=user.pk)

    def test_requires_authentication(self):
        self.assertEqual(APIClient().get(self.url).status_code, 401)

    def test_bad_bearer_token_rejected(self):
        self.assertEqual(APIClient().get(self.url, HTTP_AUTHORIZATION='Bearer nope').status_code, 401)

    def test_user_without_role_forbidden(self):
        client = APIClient()
        client.force_authenticate(self._user('norole', []))
        self.assertEqual(client.get(self.url).status_code, 403)

    def test_each_role_can_read_me(self):
        for role in ('admin', 'developer', 'end_user'):
            client = APIClient()
            client.force_authenticate(self._user(f'u-{role}', [role]))
            response = client.get(self.url)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.data['role'], role)


class UiShellTests(APITestCase):
    def test_home_redirects_anonymous_to_login(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response['Location'].startswith('/login/'))

    def test_login_page_public(self):
        self.assertEqual(self.client.get('/login/').status_code, 200)

    def test_home_by_role(self):
        user = User.objects.create(username='ui-1')
        sync_profile(user, ['end_user'])
        self.client.force_login(User.objects.get(pk=user.pk))
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)  # End Users have a Home page too (their Instances), no builder links
        self.assertNotIn('Create Instance', response.content.decode())

        dev = User.objects.create(username='ui-dev')
        sync_profile(dev, ['developer'])
        self.client.force_login(User.objects.get(pk=dev.pk))
        self.assertEqual(self.client.get('/').status_code, 200)

    def test_no_role_gets_403_page(self):
        user = User.objects.create(username='ui-2')
        sync_profile(user, [])
        self.client.force_login(User.objects.get(pk=user.pk))
        self.assertEqual(self.client.get('/').status_code, 403)
        self.assertEqual(get_role(User.objects.get(pk=user.pk)), '')


class DisplayNameTests(APITestCase):
    def test_prefers_login_name_over_uuid_and_updates(self):
        from .roles import display_name

        user = User.objects.create(username='6f33031e-e3bb-49e0-82d7-7390bc71e796')
        sync_profile(user, ['end_user'])
        self.assertEqual(display_name(User.objects.get(pk=user.pk)), '6f33031e-e3bb-49e0-82d7-7390bc71e796')
        sync_profile(user, ['end_user'], 'user1')
        self.assertEqual(display_name(User.objects.get(pk=user.pk)), 'user1')
        sync_profile(user, ['end_user'])  # a call without a name must not erase it
        self.assertEqual(display_name(User.objects.get(pk=user.pk)), 'user1')

    def test_user_directory_shows_and_searches_login_name(self):
        admin = User.objects.create(username='sub-a')
        sync_profile(admin, ['admin'])
        person = User.objects.create(username='sub-b')
        sync_profile(person, ['end_user'], 'user1')
        client = APIClient()
        client.force_authenticate(User.objects.get(pk=admin.pk))
        found = client.get('/api/v1/auth/users/?q=user1').data
        self.assertEqual([u['username'] for u in found], ['user1'])
