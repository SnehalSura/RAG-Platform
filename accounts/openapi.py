"""Tell drf-spectacular how the API authenticates, so Swagger UI offers an Authorize button for the Bearer token."""
from drf_spectacular.extensions import OpenApiAuthenticationExtension


class KeycloakJWTScheme(OpenApiAuthenticationExtension):
    target_class = 'accounts.authentication.KeycloakJWTAuthentication'
    name = 'bearerAuth'

    def get_security_definition(self, auto_schema):
        return {
            'type': 'http',
            'scheme': 'bearer',
            'bearerFormat': 'JWT',
            'description': 'Keycloak access token of a platform user: `Authorization: Bearer <token>`. '
                           'Use "Use my login token" above, or paste a token you requested from Keycloak.',
        }
