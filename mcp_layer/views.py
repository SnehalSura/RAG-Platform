"""MCP server (Streamable HTTP transport, stateless): one endpoint that speaks JSON-RPC 2.0.

Clients authenticate exactly like API clients: `Authorization: Bearer <Keycloak access token>`.
"""
import json

from django.core.serializers.json import DjangoJSONEncoder
from rest_framework import status
from rest_framework.exceptions import ParseError
from rest_framework.parsers import JSONParser
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsPlatformUser

from . import tools

SUPPORTED_VERSIONS = ('2025-06-18', '2025-03-26', '2024-11-05')
SERVER_INFO = {'name': 'rag-platform', 'version': '1.0.0'}
INSTRUCTIONS = ('RAG Platform. Use list_instances to find an Instance, retrieve or ask to query it, and '
                'upload_document + get_job to ingest documents (Admin / Developer).')

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


def _error(request_id, code, message):
    return {'jsonrpc': '2.0', 'id': request_id, 'error': {'code': code, 'message': message}}


def _text(data):
    return json.dumps(data, cls=DjangoJSONEncoder, ensure_ascii=False, indent=2)


def handle(message, user):
    """One JSON-RPC message -> a response dict, or None for notifications."""
    if not isinstance(message, dict) or message.get('jsonrpc') != '2.0' or 'method' not in message:
        return _error(message.get('id') if isinstance(message, dict) else None, INVALID_REQUEST, 'Not a JSON-RPC 2.0 request.')
    method, params, request_id = message['method'], message.get('params') or {}, message.get('id')
    if 'id' not in message:  # notification (e.g. notifications/initialized): nothing to answer
        return None

    if method == 'initialize':
        asked = params.get('protocolVersion')
        return {'jsonrpc': '2.0', 'id': request_id, 'result': {
            'protocolVersion': asked if asked in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0],
            'capabilities': {'tools': {'listChanged': False}},
            'serverInfo': SERVER_INFO, 'instructions': INSTRUCTIONS}}
    if method == 'ping':
        return {'jsonrpc': '2.0', 'id': request_id, 'result': {}}
    if method == 'tools/list':
        return {'jsonrpc': '2.0', 'id': request_id, 'result': {'tools': [t.descriptor() for t in tools.TOOLS]}}
    if method in ('resources/list', 'prompts/list'):
        return {'jsonrpc': '2.0', 'id': request_id, 'result': {method.split('/')[0]: []}}
    if method == 'tools/call':
        tool = tools.BY_NAME.get(params.get('name'))
        if tool is None:
            return _error(request_id, INVALID_PARAMS, f'Unknown tool: {params.get("name")}')
        try:
            is_error, data = tools.run(tool, user, params.get('arguments'))
        except tools.ToolError as exc:
            is_error, data = True, {'detail': str(exc)}
        return {'jsonrpc': '2.0', 'id': request_id, 'result': {
            'content': [{'type': 'text', 'text': _text(data)}], 'isError': is_error}}
    return _error(request_id, METHOD_NOT_FOUND, f'Method not found: {method}')


class MCPView(APIView):
    permission_classes = [IsPlatformUser]
    parser_classes = [JSONParser]

    def get(self, request):
        """Not part of the protocol (no server-initiated stream): a readable description of the endpoint."""
        return Response({**SERVER_INFO, 'transport': 'streamable-http (POST JSON-RPC 2.0)',
                         'protocolVersions': list(SUPPORTED_VERSIONS), 'tools': [t.name for t in tools.TOOLS]})

    def post(self, request):
        try:
            payload = request.data  # parsed by DRF: session (browser) requests have their body read by the CSRF check
        except ParseError:
            return Response(_error(None, PARSE_ERROR, 'Invalid JSON.'), status=status.HTTP_400_BAD_REQUEST)
        if isinstance(payload, list):
            replies = [r for r in (handle(m, request.user) for m in payload) if r is not None]
            return Response(replies, status=status.HTTP_200_OK) if replies else Response(status=status.HTTP_202_ACCEPTED)
        reply = handle(payload, request.user)
        if reply is None:
            return Response(status=status.HTTP_202_ACCEPTED)
        return Response(reply)
