"""MCP tools. Each tool is a thin description of one RAG Platform REST API call: no processing logic lives here.

A tool call is dispatched to the real API view in-process, as the authenticated user, so the API's permissions,
validation and behaviour apply unchanged.
"""
import base64
import binascii
import io
import json
from dataclasses import dataclass, field

from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import Resolver404, resolve
from rest_framework.test import APIRequestFactory, force_authenticate

API_PREFIX = '/api/v1/'
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # base64 uploads travel inside JSON, so keep them modest


def _id(description):
    return {'type': 'integer', 'description': description}


def _schema(properties=None, required=()):
    return {'type': 'object', 'properties': properties or {}, 'required': list(required), 'additionalProperties': False}


@dataclass
class Tool:
    name: str
    description: str
    method: str
    path: str  # relative to /api/v1/, with {placeholders} filled from the tool arguments
    schema: dict = field(default_factory=_schema)
    query: tuple = ()  # argument names sent as query parameters (GET)
    body: tuple = ()  # argument names sent as the JSON body (POST)
    upload: bool = False  # multipart file upload built from `filename` + `content_base64`
    group: str = ''  # section on the MCP page
    access: str = 'Everyone'  # who the underlying API lets use it (shown on the MCP page)

    def descriptor(self):
        return {'name': self.name, 'description': self.description, 'inputSchema': self.schema}

    def inputs(self):
        """[(name, type, required, description)] for the MCP page."""
        required = set(self.schema['required'])
        return [(n, p.get('type', ''), n in required, p.get('description', '')) for n, p in self.schema['properties'].items()]


TOOLS = [
    Tool('list_instances', 'List the RAG Instances you may chat with (id, name, file types, how many documents are ready).',
         'GET', 'chat/instances/'),
    Tool('get_instance', 'Full configuration of one RAG Instance (file types, approaches, chunking, retrieval, models). '
                         'Admin / Developer only.', 'GET', 'instances/{instance_id}/',
         _schema({'instance_id': _id('Instance id')}, ['instance_id'])),
    Tool('get_approach', 'Everything needed to configure one RAG approach for a file type: its options, chunking and retrieval '
                         'strategies (with their parameters), and the model roles with the registered models that can fill them.',
         'GET', 'catalog/approaches/{approach_id}/',
         _schema({'approach_id': {'type': 'string', 'description': 'e.g. basic_parsing, colpali, vlm_caption, advanced_mineru, audio_stt'},
                  'file_type': {'type': 'string', 'description': 'e.g. pdf, image, text, audio, video'}}, ['approach_id']),
         query=('file_type',)),
    Tool('validate_file_type_config', 'Check one file-type configuration without saving anything. Returns the configuration with '
                                      'defaults filled in, or the errors with the path of each bad field.', 'POST', 'catalog/validate/',
         _schema({'file_type': {'type': 'string'}, 'approach_id': {'type': 'string'}, 'options': {'type': 'object'},
                  'chunking': {'type': 'object'}, 'retrieval': {'type': 'object'}, 'reranking': {'type': 'object'},
                  'models': {'type': 'object', 'description': 'role -> model id'}}, ['file_type', 'approach_id']),
         body=('file_type', 'approach_id', 'options', 'chunking', 'retrieval', 'reranking', 'models')),
    Tool('create_instance', 'Create a RAG Instance: a name, the answering language model, and one configuration per file type '
                            '(and/or a Trino database). Use list_models for model ids and get_approach for the options. The whole '
                            'request is validated first; nothing is saved when anything is wrong. You become its owner.',
         'POST', 'instances/',
         _schema({'name': {'type': 'string'}, 'description': {'type': 'string'}, 'llm': _id('Model id of the answering language model'),
                  'file_types': {'type': 'array', 'items': {'type': 'object', 'description': 'One file type: file_type, approach_id, options, chunking {strategy, params}, '
                                         'retrieval {strategy, params}, reranking, models {role: model id}. Use get_approach to see '
                                         'what an approach accepts.'}},
                  'database': {'type': 'object', 'description': 'Trino: host, port, catalog, schema, username, password, use_https'}},
                 ['name', 'llm']),
         body=('name', 'description', 'llm', 'file_types', 'database')),
    Tool('update_instance', 'Change an Instance. Send only what changes; `file_types` replaces the whole list of file-type '
                            'configurations. Existing documents are not reprocessed: use reprocess_document afterwards.',
         'PATCH', 'instances/{instance_id}/',
         _schema({'instance_id': _id('Instance id'), 'name': {'type': 'string'}, 'description': {'type': 'string'},
                  'llm': _id('Model id of the answering language model'),
                  'file_types': {'type': 'array', 'items': {'type': 'object', 'description': 'One file type: file_type, approach_id, options, chunking {strategy, params}, '
                                         'retrieval {strategy, params}, reranking, models {role: model id}. Use get_approach to see '
                                         'what an approach accepts.'}}, 'database': {'type': 'object'}}, ['instance_id']),
         body=('name', 'description', 'llm', 'file_types', 'database')),
    Tool('delete_instance', 'Delete an Instance with all its documents, vectors and chat history. Cannot be undone.', 'DELETE',
         'instances/{instance_id}/', _schema({'instance_id': _id('Instance id')}, ['instance_id'])),
    Tool('test_database_connection', 'Check Trino credentials before saving them in an Instance.', 'POST', 'instances/test-db/',
         _schema({'host': {'type': 'string'}, 'port': {'type': 'integer'}, 'catalog': {'type': 'string'}, 'schema': {'type': 'string'},
                  'username': {'type': 'string'}, 'password': {'type': 'string'}, 'use_https': {'type': 'boolean'},
                  'instance': _id('Reuse the password stored for this Instance when `password` is empty')},
                 ['host', 'catalog', 'schema', 'username']),
         body=('host', 'port', 'catalog', 'schema', 'username', 'password', 'use_https', 'instance')),
    Tool('list_users', 'Platform users that can be given access to an Instance. Optional filter by role (end_user, developer) or '
                       'by name / email.', 'GET', 'auth/users/',
         _schema({'role': {'type': 'string', 'description': 'admin, developer or end_user'}, 'q': {'type': 'string'}}), query=('role', 'q')),
    Tool('list_instance_access', 'Who has been given access to chat with an Instance.', 'GET', 'instances/{instance_id}/access/',
         _schema({'instance_id': _id('Instance id')}, ['instance_id'])),
    Tool('grant_instance_access', 'Let a user chat with an Instance ("Who can chat with this Instance"). Find user ids with list_users.',
         'POST', 'instances/{instance_id}/access/',
         _schema({'instance_id': _id('Instance id'), 'user': _id('User id')}, ['instance_id', 'user']), body=('user',)),
    Tool('revoke_instance_access', 'Take a user\'s chat access to an Instance away.', 'DELETE', 'instances/{instance_id}/access/{user_id}/',
         _schema({'instance_id': _id('Instance id'), 'user_id': _id('User id')}, ['instance_id', 'user_id'])),
    Tool('list_documents', 'List the documents of an Instance with their processing status. Admin / Developer only.',
         'GET', 'instances/{instance_id}/documents/', _schema({'instance_id': _id('Instance id')}, ['instance_id'])),
    Tool('upload_document', 'Ingest a document into an Instance: it is stored, then parsed, chunked, embedded and indexed '
                            'in the background (follow it with get_job). The file content is sent base64 encoded. '
                            'Admin / Developer only.', 'POST', 'instances/{instance_id}/documents/',
         _schema({'instance_id': _id('Instance id'),
                  'filename': {'type': 'string', 'description': 'File name with extension, e.g. guide.pdf'},
                  'content_base64': {'type': 'string', 'description': 'File bytes, base64 encoded'}},
                 ['instance_id', 'filename', 'content_base64']), upload=True),
    Tool('get_document', 'Status and details of one document.', 'GET', 'documents/{document_id}/',
         _schema({'document_id': _id('Document id')}, ['document_id'])),
    Tool('get_document_chunks', 'The chunks a document was split into (the parsing and chunking result), in order.',
         'GET', 'documents/{document_id}/chunks/',
         _schema({'document_id': _id('Document id'), 'limit': _id('Chunks to return, default 50, max 200'),
                  'offset': _id('Chunks to skip')}, ['document_id']), query=('limit', 'offset')),
    Tool('reprocess_document', 'Run a document through parsing, chunking, embedding and indexing again.',
         'POST', 'documents/{document_id}/reprocess/', _schema({'document_id': _id('Document id')}, ['document_id'])),
    Tool('delete_document', 'Delete a document, its chunks and its vectors.', 'DELETE', 'documents/{document_id}/',
         _schema({'document_id': _id('Document id')}, ['document_id'])),
    Tool('list_jobs', 'Processing jobs (stage, progress, errors), newest first. Optionally for one Instance or document.',
         'GET', 'jobs/', _schema({'instance': _id('Only jobs of this Instance'), 'document': _id('Only jobs of this document')}),
         query=('instance', 'document')),
    Tool('get_job', 'Status of one processing job: stage (parse, chunk, embed, index), progress, error.',
         'GET', 'jobs/{job_id}/', _schema({'job_id': _id('Job id')}, ['job_id'])),
    Tool('retrieve', 'Search an Instance and return the ranked passages (after the Instance\'s retrieval strategy, score '
                     'floor and reranking), without generating an answer.', 'POST', 'chat/retrieve/',
         _schema({'instance': _id('Instance id'), 'query': {'type': 'string', 'description': 'Search query'},
                  'limit': _id('Passages to return, max 50')}, ['instance', 'query']), body=('instance', 'query', 'limit')),
    Tool('ask', 'RAG query: retrieve from the Instance and answer with its language model, with cited sources grouped by '
                'document. Pass `session` to continue a conversation.', 'POST', 'chat/ask/',
         _schema({'instance': _id('Instance id'), 'question': {'type': 'string', 'description': 'The question'},
                  'session': _id('Chat session id to continue')}, ['instance', 'question']),
         body=('instance', 'question', 'session')),
    Tool('list_chat_sessions', 'Your chat sessions, newest first.', 'GET', 'chat/sessions/'),
    Tool('get_chat_session', 'One chat session with all its messages and sources.', 'GET', 'chat/sessions/{session_id}/',
         _schema({'session_id': _id('Session id')}, ['session_id'])),
    Tool('list_models', 'Registered models and endpoints (embedding, reranker, LLM, VLM, ...). Admin / Developer only.',
         'GET', 'models/', _schema({'model_type': {'type': 'string', 'description': 'Only this type, e.g. embedding'}}),
         query=('model_type',)),
    Tool('invoke_model', 'Call a registered embedding, reranker, LLM or VLM model directly with a sample input '
                         '(embedding of the prompt, reranking of `documents` against it, or a chat reply). Admin only.',
         'POST', 'models/{model_id}/invoke/',
         _schema({'model_id': _id('Model id'), 'prompt': {'type': 'string', 'description': 'Text to embed, query to rerank by, or chat prompt'},
                  'documents': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Documents to rerank'}},
                 ['model_id', 'prompt']), body=('prompt', 'documents')),
    Tool('get_catalog', 'The RAG catalog: file types, approaches, chunking and retrieval strategies that are available.',
         'GET', 'catalog/'),
    Tool('list_evaluation_metrics', 'The metrics an evaluation can compute (retrieval metrics and Ragas answer-quality metrics), '
                                    'with what each one needs.', 'GET', 'evaluation/metrics/'),
    Tool('list_evaluation_datasets', 'Your evaluation datasets (sets of test questions).', 'GET', 'evaluation/datasets/'),
    Tool('create_evaluation_dataset', 'Create an evaluation dataset, optionally with samples. Each sample has a question and '
                                      'optionally a reference_answer and reference_documents (file names that should be retrieved).',
         'POST', 'evaluation/datasets/',
         _schema({'name': {'type': 'string', 'description': 'Dataset name'}, 'description': {'type': 'string'},
                  'samples': {'type': 'array', 'description': 'Test questions',
                              'items': {'type': 'object', 'properties': {
                                  'question': {'type': 'string'}, 'reference_answer': {'type': 'string'},
                                  'reference_documents': {'type': 'array', 'items': {'type': 'string'}},
                                  'unanswerable': {'type': 'boolean', 'description': 'The documents do not contain the answer'}},
                                  'required': ['question']}}}, ['name']),
         body=('name', 'description', 'samples')),
    Tool('add_evaluation_samples', 'Add test questions to an existing evaluation dataset.', 'POST',
         'evaluation/datasets/{dataset_id}/samples/',
         _schema({'dataset_id': _id('Dataset id'),
                  'samples': {'type': 'array', 'items': {'type': 'object', 'properties': {
                      'question': {'type': 'string'}, 'reference_answer': {'type': 'string'},
                      'reference_documents': {'type': 'array', 'items': {'type': 'string'}},
                      'unanswerable': {'type': 'boolean'}}, 'required': ['question']}}},
                 ['dataset_id', 'samples']), body=('samples',)),
    Tool('get_evaluation_dataset', 'One evaluation dataset with all its samples.', 'GET', 'evaluation/datasets/{dataset_id}/',
         _schema({'dataset_id': _id('Dataset id')}, ['dataset_id'])),
    Tool('start_evaluation', 'Run a dataset through an Instance (its real retrieval and answering pipeline) and score the '
                             'results. Runs in the background: poll get_evaluation_run. Leave `metrics` out for the defaults.',
         'POST', 'evaluation/runs/',
         _schema({'dataset': _id('Dataset id'), 'instance': _id('Instance id'),
                  'metrics': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Metric keys from list_evaluation_metrics'},
                  'judge_llm': _id('Model id of the judge language model (default: the Instance\'s answer model)'),
                  'judge_embedding': _id('Model id of the embedding model for relevancy / similarity metrics'),
                  'name': {'type': 'string'}, 'note': {'type': 'string'}}, ['dataset', 'instance']),
         body=('dataset', 'instance', 'metrics', 'judge_llm', 'judge_embedding', 'name', 'note')),
    Tool('list_evaluation_runs', 'Your evaluation runs, newest first. Optionally for one dataset or Instance.', 'GET',
         'evaluation/runs/', _schema({'dataset': _id('Only runs of this dataset'), 'instance': _id('Only runs of this Instance')}),
         query=('dataset', 'instance')),
    Tool('get_evaluation_run', 'Status, summary scores, configuration and per-question results of one evaluation run.', 'GET',
         'evaluation/runs/{run_id}/', _schema({'run_id': _id('Run id')}, ['run_id'])),
    Tool('compare_evaluation_runs', 'Compare the summary scores of several runs side by side.', 'GET', 'evaluation/runs/compare/',
         _schema({'ids': {'type': 'string', 'description': 'Comma separated run ids, at least two, e.g. "3,4"'}}, ['ids']),
         query=('ids',)),
]
GROUPS = (
    ('Instance management', ('get_approach', 'validate_file_type_config', 'create_instance', 'update_instance', 'delete_instance',
                             'test_database_connection', 'list_users', 'list_instance_access', 'grant_instance_access',
                             'revoke_instance_access')),
    ('Instances & chat', ('list_instances', 'get_instance', 'list_chat_sessions', 'get_chat_session', 'get_catalog')),
    ('Ingestion', ('upload_document', 'list_documents', 'get_document', 'get_document_chunks', 'reprocess_document',
                   'delete_document', 'list_jobs', 'get_job')),
    ('Querying', ('retrieve', 'ask')),
    ('Models', ('list_models', 'invoke_model')),
    ('Evaluation', ('list_evaluation_metrics', 'list_evaluation_datasets', 'create_evaluation_dataset', 'add_evaluation_samples',
                    'get_evaluation_dataset', 'start_evaluation', 'list_evaluation_runs', 'get_evaluation_run',
                    'compare_evaluation_runs')),
)
ACCESS = {'Admin': ('invoke_model',),
          'Admin, Developer': ('get_approach', 'validate_file_type_config', 'create_instance', 'update_instance',
                               'delete_instance', 'test_database_connection', 'list_users', 'list_instance_access',
                               'grant_instance_access', 'revoke_instance_access',
                               'get_instance', 'list_documents', 'upload_document', 'get_document', 'get_document_chunks',
                               'reprocess_document', 'delete_document', 'list_jobs', 'get_job', 'list_models',
                               'list_evaluation_metrics', 'list_evaluation_datasets', 'create_evaluation_dataset',
                               'add_evaluation_samples', 'get_evaluation_dataset', 'start_evaluation',
                               'list_evaluation_runs', 'get_evaluation_run', 'compare_evaluation_runs')}
for _tool in TOOLS:
    _tool.group = next(name for name, members in GROUPS if _tool.name in members)
    _tool.access = next((who for who, members in ACCESS.items() if _tool.name in members), 'Everyone')
BY_NAME = {t.name: t for t in TOOLS}


class ToolError(Exception):
    """The arguments are not usable; shown to the model as a tool error."""


def _arguments(tool, arguments):
    arguments = arguments or {}
    if not isinstance(arguments, dict):
        raise ToolError('Arguments must be an object.')
    unknown = set(arguments) - set(tool.schema['properties'])
    if unknown:
        raise ToolError(f'Unknown argument(s): {", ".join(sorted(unknown))}.')
    missing = [name for name in tool.schema['required'] if arguments.get(name) in (None, '')]
    if missing:
        raise ToolError(f'Missing required argument(s): {", ".join(missing)}.')
    return arguments


def call_api(user, method, path, query=None, body=None, files=None):
    """Run one REST API call in-process as `user`. Returns (status code, decoded data)."""
    try:
        match = resolve(API_PREFIX + path)
    except Resolver404:
        return 404, {'detail': f'No such API route: {path}'}
    factory = APIRequestFactory()
    url = API_PREFIX + path
    if method == 'GET':
        request = factory.get(url, query or {})
    elif files:
        request = factory.post(url, {**(body or {}), **files}, format='multipart')
    elif method == 'DELETE':
        request = factory.delete(url)
    elif method == 'PATCH':
        request = factory.patch(url, body or {}, format='json')
    else:
        request = factory.post(url, body or {}, format='json')
    force_authenticate(request, user=user)
    response = match.func(request, *match.args, **match.kwargs)
    return response.status_code, getattr(response, 'data', None)


def run(tool, user, arguments):
    """Execute a tool. Returns (is_error, data)."""
    arguments = _arguments(tool, arguments)
    path = tool.path.format(**{k: arguments[k] for k in tool.schema['required'] if '{' + k + '}' in tool.path})
    files = None
    if tool.upload:
        try:
            content = base64.b64decode(arguments['content_base64'], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ToolError('content_base64 is not valid base64.') from exc
        if len(content) > MAX_UPLOAD_BYTES:
            raise ToolError(f'The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.')
        files = {'files': SimpleUploadedFile(arguments['filename'], content)}
    query = {k: arguments[k] for k in tool.query if arguments.get(k) not in (None, '')}
    body = {k: arguments[k] for k in tool.body if arguments.get(k) is not None}
    status_code, data = call_api(user, tool.method, path, query=query, body=body, files=files)
    return status_code >= 400, {'status': status_code, 'data': data}
