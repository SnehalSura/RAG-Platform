"""Minimal MCP client for the RAG Platform.

Speaks the MCP Streamable HTTP transport (JSON-RPC 2.0 over POST) with nothing but `requests`, so you can see exactly
what goes over the wire. The other example scripts in this folder import it.

Configuration (environment variables):
    RAG_MCP_URL        MCP endpoint, default http://localhost:8001/mcp/
    RAG_TOKEN          a Keycloak access token. If unset, one is requested with the variables below.
    KEYCLOAK_URL       default http://localhost:8080
    KEYCLOAK_REALM     default rag-platform
    KC_CLIENT_ID       default rag-platform-web   (a client with "Direct access grants" enabled)
    KC_CLIENT_SECRET   the client's secret, if it has one
    RAG_USERNAME / RAG_PASSWORD   the platform user to act as
"""
import json
import os
import sys

import requests

if hasattr(sys.stdout, 'reconfigure'):  # Windows consoles default to a legacy code page; the platform's answers are UTF-8
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def _load_dotenv():
    """Read KEY=value lines from a .env file next to this script (existing environment variables win)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if not os.path.exists(path):
        return
    with open(path, encoding='utf-8-sig') as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


class McpError(Exception):
    """The server rejected the call, or a tool reported an error."""


def get_token():
    """Ask Keycloak for an access token for RAG_USERNAME (password grant; for local development and scripts)."""
    base = os.environ.get('KEYCLOAK_URL', 'http://localhost:8080').rstrip('/')
    realm = os.environ.get('KEYCLOAK_REALM', 'rag-platform')
    username, password = os.environ.get('RAG_USERNAME'), os.environ.get('RAG_PASSWORD')
    secret = os.environ.get('KC_CLIENT_SECRET')
    if not (username and password):
        if not sys.stdin.isatty():
            sys.exit('Set RAG_TOKEN, or RAG_USERNAME and RAG_PASSWORD (see the top of mcp_client.py).')
        import getpass
        print('No RAG_TOKEN / RAG_USERNAME set: log in with a platform user (the password is not echoed).')
        try:
            username = username or input('Username: ').strip()
            password = password or getpass.getpass('Password: ')
            if secret is None and 'KC_CLIENT_SECRET' not in os.environ:
                secret = getpass.getpass('Keycloak client secret (Enter if the client has none): ') or None
        except (EOFError, KeyboardInterrupt):
            sys.exit('Set RAG_TOKEN, or RAG_USERNAME and RAG_PASSWORD (see the top of mcp_client.py).')
    form = {'grant_type': 'password', 'client_id': os.environ.get('KC_CLIENT_ID', 'rag-platform-web'),
            'username': username, 'password': password, 'scope': 'openid basic'}
    if secret:
        form['client_secret'] = secret
    response = requests.post(f'{base}/realms/{realm}/protocol/openid-connect/token', data=form, timeout=30)
    if not response.ok:
        sys.exit(f'Keycloak refused the login ({response.status_code}): {response.text[:200]}')
    return response.json()['access_token']


class RagMcp:
    def __init__(self, url=None, token=None):
        self.url = url or os.environ.get('RAG_MCP_URL', 'http://localhost:8001/mcp/')
        self.http = requests.Session()
        self.http.headers.update({'Authorization': f'Bearer {token or os.environ.get("RAG_TOKEN") or get_token()}',
                                  'Content-Type': 'application/json', 'Accept': 'application/json'})
        self._next_id = 0
        self.server = self._handshake()

    # ---- protocol ----------------------------------------------------------------------------------------------
    def _post(self, message):
        response = self.http.post(self.url, data=json.dumps(message), timeout=300)
        if response.status_code in (401, 403):
            raise McpError(f'Not allowed ({response.status_code}): is the token valid and the user a platform user?')
        return response

    def _rpc(self, method, params=None):
        self._next_id += 1
        response = self._post({'jsonrpc': '2.0', 'id': self._next_id, 'method': method, 'params': params or {}})
        body = response.json()
        if 'error' in body:
            raise McpError(f'{method}: {body["error"]["message"]}')
        return body['result']

    def _handshake(self):
        """initialize, then tell the server we are ready (a notification: it has no id and gets no reply)."""
        result = self._rpc('initialize', {'protocolVersion': '2025-06-18', 'capabilities': {},
                                          'clientInfo': {'name': 'rag-platform-example', 'version': '1.0'}})
        self._post({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        return result['serverInfo']

    # ---- tools -------------------------------------------------------------------------------------------------
    def tools(self):
        """Every tool the server offers, with its description and input schema."""
        return self._rpc('tools/list')['tools']

    def call(self, tool_name, /, **arguments):
        """Call one tool. Returns the decoded result {'status': <HTTP status of the API call>, 'data': ...}.

        Each tool wraps one REST API call, so `status` and `data` are that API's answer. A 4xx / 5xx raises McpError.
        """
        result = self._rpc('tools/call', {'name': tool_name, 'arguments': {k: v for k, v in arguments.items() if v is not None}})
        payload = json.loads(result['content'][0]['text'])
        if result.get('isError'):
            raise McpError(f'{tool_name} failed: {json.dumps(payload.get("data", payload))[:500]}')
        return payload


if __name__ == '__main__':
    client = RagMcp()
    print(f'Connected to {client.server["name"]} {client.server["version"]}. Tools:')
    for tool in client.tools():
        required = tool['inputSchema'].get('required', [])
        print(f'  {tool["name"]:<28} {", ".join(required) or "-"}')
