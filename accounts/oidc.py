import logging
from urllib.parse import urlencode

import jwt
from django.conf import settings
from mozilla_django_oidc.auth import OIDCAuthenticationBackend

from .authentication import decode_token, extract_roles
from .roles import sync_profile

logger = logging.getLogger(__name__)


class KeycloakOIDCBackend(OIDCAuthenticationBackend):
    """Browser login. Users are keyed by Keycloak `sub`, the same key the Bearer-JWT API auth uses."""

    def filter_users_by_claims(self, claims):
        sub = claims.get('sub')
        return self.UserModel.objects.filter(username=sub) if sub else self.UserModel.objects.none()

    def get_username(self, claims):
        return claims['sub']

    def create_user(self, claims):
        user = super().create_user(claims)
        user.set_unusable_password()
        user.save(update_fields=['password'])
        return self.update_user(user, claims)

    def update_user(self, user, claims):
        user.email = claims.get('email', user.email)
        user.first_name = claims.get('given_name', user.first_name)
        user.last_name = claims.get('family_name', user.last_name)
        user.save()
        return user

    def get_or_create_user(self, access_token, id_token, payload):
        user = super().get_or_create_user(access_token, id_token, payload)
        if user is None:
            return None
        try:
            token_claims = decode_token(access_token)
            roles = extract_roles(token_claims)
            username = token_claims.get('preferred_username', '')
        except jwt.PyJWTError as exc:
            logger.warning('Could not read roles from access token: %s', exc)
            roles, username = [], ''
        sync_profile(user, roles, username)
        return user


def provider_logout(request):
    """RP-initiated logout URL at Keycloak (ends the SSO session too)."""
    params = {
        'client_id': settings.OIDC_RP_CLIENT_ID,
        'post_logout_redirect_uri': request.build_absolute_uri(settings.LOGOUT_REDIRECT_URL),
    }
    id_token = request.session.get('oidc_id_token')
    if id_token:
        params['id_token_hint'] = id_token
    return f'{settings.KEYCLOAK_ISSUER}/protocol/openid-connect/logout?{urlencode(params)}'
