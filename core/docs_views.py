"""Swagger UI / ReDoc pages and the helper that lets a signed-in user authorise Swagger UI with their own token."""
import time

import jwt
from django.http import JsonResponse
from django.views import View
from drf_spectacular.views import SpectacularRedocView, SpectacularSwaggerView


class SwaggerView(SpectacularSwaggerView):
    """Swagger UI with a "Use my login token" button (see core/templates/core/swagger_ui.html)."""

    template_name = 'core/swagger_ui.html'


class ReDocView(SpectacularRedocView):
    pass


class SessionTokenView(View):
    """The access token of the browser session, for Swagger UI's Authorize. Same user, same browser: nothing new is exposed.

    Access tokens are short lived (Keycloak default: minutes). `expires_in` tells the page when to ask again, and a
    session older than the token answers 401 so the page can say "sign in again".
    """

    def get(self, request):
        token = request.session.get('oidc_access_token') if request.user.is_authenticated else None
        if not token:
            return JsonResponse({'detail': 'Sign in to the platform first, or paste a token.'}, status=401)
        try:
            expires = jwt.decode(token, options={'verify_signature': False}).get('exp')
        except jwt.PyJWTError:
            expires = None
        left = int(expires - time.time()) if expires else None
        if left is not None and left <= 0:
            return JsonResponse({'detail': 'Your login token has expired. Open the platform in this browser to refresh it, then try again.'},
                                status=401)
        response = JsonResponse({'access_token': token, 'expires_in': left, 'username': request.user.get_username()})
        response['Cache-Control'] = 'no-store'
        return response
