import json

from django.conf import settings
from django.shortcuts import render
from django.views import View

from accounts.mixins import RoleRequiredMixin

from . import tools
from .views import SERVER_INFO, SUPPORTED_VERSIONS


class MCPPageView(RoleRequiredMixin, View):
    """How to connect an MCP client to the platform, and what it can do there. Admins and Developers."""

    allowed_roles = ('admin', 'developer')

    def get(self, request):
        endpoint = request.build_absolute_uri('/mcp/')
        client_config = {'mcpServers': {SERVER_INFO['name']: {
            'type': 'http', 'url': endpoint, 'headers': {'Authorization': 'Bearer <access token>'}}}}
        token_url = f'{settings.KEYCLOAK_SERVER_URL.rstrip("/")}/realms/{settings.KEYCLOAK_REALM}/protocol/openid-connect/token'
        groups = [{'name': name, 'tools': [tools.BY_NAME[t] for t in members]} for name, members in tools.GROUPS]
        return render(request, 'mcp_layer/mcp.html', {
            'endpoint': endpoint, 'token_url': token_url, 'groups': groups, 'tool_count': len(tools.TOOLS),
            'versions': ', '.join(SUPPORTED_VERSIONS), 'client_config': json.dumps(client_config, indent=2),
            'curl_example': (f"curl -X POST {endpoint} \\\n  -H 'Authorization: Bearer <access token>' \\\n"
                             "  -H 'Content-Type: application/json' \\\n"
                             "  -d '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}'"),
        })
