import logging

import jwt
from django.conf import settings
from django.contrib.auth import get_user_model
from jwt import PyJWKClient
from rest_framework import authentication, exceptions

from .roles import sync_profile

logger = logging.getLogger(__name__)

_jwks_client = None


def get_jwks_client():
    global _jwks_client
    if _jwks_client is None:
        _jwks_client = PyJWKClient(
            settings.KEYCLOAK_JWKS_URL,
            cache_keys=True,
            lifespan=settings.KEYCLOAK_JWKS_CACHE_SECONDS,
        )
    return _jwks_client


def _get_signing_key(token):
    try:
        return get_jwks_client().get_signing_key_from_jwt(token)
    except jwt.PyJWKClientError:
        # Unknown `kid`: realm keys were probably rotated. Drop the cached key set and retry once.
        global _jwks_client
        _jwks_client = None
        return get_jwks_client().get_signing_key_from_jwt(token)


def decode_token(token):
    signing_key = _get_signing_key(token)
    audience = settings.KEYCLOAK_AUDIENCE or None
    return jwt.decode(
        token,
        signing_key.key,
        algorithms=['RS256'],
        audience=audience,
        issuer=settings.KEYCLOAK_ISSUER,
        options={'verify_aud': bool(audience)},
    )


def extract_roles(claims):
    roles = set(claims.get('realm_access', {}).get('roles', []))
    client_access = claims.get('resource_access', {}).get(settings.KEYCLOAK_CLIENT_ID, {})
    roles.update(client_access.get('roles', []))
    return sorted(roles)


class KeycloakJWTAuthentication(authentication.BaseAuthentication):
    """Validate Keycloak-issued Bearer JWT; map to local Django user keyed by `sub`."""

    keyword = 'Bearer'

    def authenticate_header(self, request):
        return f'{self.keyword} realm="{settings.KEYCLOAK_REALM}"'

    def authenticate(self, request):
        header = authentication.get_authorization_header(request).split()
        if not header or header[0].lower() != self.keyword.lower().encode():
            return None
        if len(header) != 2:
            raise exceptions.AuthenticationFailed('Invalid Authorization header.')
        try:
            token = header[1].decode()
        except UnicodeError:
            raise exceptions.AuthenticationFailed('Invalid token encoding.')

        try:
            claims = decode_token(token)
        except jwt.ExpiredSignatureError:
            raise exceptions.AuthenticationFailed('Token expired.')
        except (jwt.PyJWTError, jwt.PyJWKClientError) as exc:
            logger.warning('Keycloak token rejected: %s', exc)
            raise exceptions.AuthenticationFailed('Invalid token.')

        user = self.get_or_create_user(claims)
        sync_profile(user, extract_roles(claims), claims.get('preferred_username', ''))
        return user, claims

    @staticmethod
    def get_or_create_user(claims):
        User = get_user_model()
        sub = claims.get('sub')
        if not sub:
            raise exceptions.AuthenticationFailed('Token missing sub claim.')
        user, created = User.objects.get_or_create(
            username=sub,
            defaults={
                'email': claims.get('email', ''),
                'first_name': claims.get('given_name', ''),
                'last_name': claims.get('family_name', ''),
            },
        )
        if created:
            user.set_unusable_password()
            user.save(update_fields=['password'])
            return user
        changed = False
        for field, claim in (('email', 'email'), ('first_name', 'given_name'), ('last_name', 'family_name')):
            value = claims.get(claim, '')
            if value and getattr(user, field) != value:
                setattr(user, field, value)
                changed = True
        if changed:
            user.save()
        return user
