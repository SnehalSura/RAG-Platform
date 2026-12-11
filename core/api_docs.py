"""OpenAPI documentation (Swagger UI / ReDoc) for every REST endpoint.

The views stay free of documentation noise: this module describes each operation (tag, summary, parameters, request
and response bodies) and attaches it to the view classes when Django starts (`CoreConfig.ready`). The serializers here
are documentation-only; they mirror what the views return.
"""
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import OpenApiExample, OpenApiParameter, extend_schema, extend_schema_view
from rest_framework import serializers as s

# ---------------------------------------------------------------------------------------------------------------------
# Shared shapes
# ---------------------------------------------------------------------------------------------------------------------


class ErrorSerializer(s.Serializer):
    detail = s.CharField(help_text='What went wrong.')


class FieldErrorsSerializer(s.Serializer):
    """Validation errors: field name (or dotted path, e.g. `file_types.pdf.models`) -> message(s)."""

    field_name = s.ListField(child=s.CharField(), help_text='Messages for this field.', required=False)


ROLES = ['admin', 'developer', 'end_user']
# Choice sets that several serializers share; settings.ENUM_NAME_OVERRIDES names them so the schema has one enum each.
ROLE_CHOICES = [(r, r) for r in ROLES]
DOCUMENT_STATUS_CHOICES = [(v, v) for v in ('uploaded', 'processing', 'ready', 'failed')]
JOB_STATUS_CHOICES = [(v, v) for v in ('queued', 'running', 'succeeded', 'failed')]
RUN_STATUS_CHOICES = [(v, v) for v in ('queued', 'running', 'completed', 'failed')]
UNAUTH = 'Missing, invalid or expired token.'
FORBIDDEN = 'Your role may not use this endpoint.'


def responses(ok, *codes):
    """`ok` is the success entry ({status: serializer-or-response}); `codes` adds the usual error responses."""
    out = dict(ok)
    for code in codes:
        out[code] = {400: FieldErrorsSerializer, 401: ErrorSerializer, 403: ErrorSerializer, 404: ErrorSerializer,
                     409: ErrorSerializer, 502: ErrorSerializer}[code]
    return out


def pk_param(name='id', what='Id'):
    return OpenApiParameter(name, OpenApiTypes.INT, OpenApiParameter.PATH, description=what)


# ---------------------------------------------------------------------------------------------------------------------
# Account, health
# ---------------------------------------------------------------------------------------------------------------------


class MeSerializer(s.Serializer):
    id = s.CharField(help_text='Keycloak subject id.')
    username = s.CharField()
    email = s.CharField(allow_blank=True)
    name = s.CharField(allow_blank=True)
    role = s.ChoiceField(choices=ROLE_CHOICES)


class UserItemSerializer(s.Serializer):
    id = s.IntegerField()
    username = s.CharField()
    name = s.CharField(allow_blank=True)
    email = s.CharField(allow_blank=True)
    role = s.ChoiceField(choices=ROLE_CHOICES)


class HealthSerializer(s.Serializer):
    status = s.CharField(help_text='"ok" while the service is running.')


# ---------------------------------------------------------------------------------------------------------------------
# Models and certificates (registry)
# ---------------------------------------------------------------------------------------------------------------------


class ConnectionResultSerializer(s.Serializer):
    ok = s.BooleanField(help_text='True when the endpoint answered.')
    status = s.IntegerField(allow_null=True, help_text='HTTP status of the endpoint, null when it was unreachable.')
    detail = s.CharField()
    latency_ms = s.IntegerField(required=False)


class InvokeRequestSerializer(s.Serializer):
    prompt = s.CharField(max_length=4000, help_text='Text to embed, query to rerank by, or the chat prompt.')
    documents = s.ListField(child=s.CharField(), required=False, help_text='Rerankers only: the documents to rank.')
    image = s.FileField(required=False, help_text='VLMs only (send as multipart). PNG, JPEG, WebP or GIF up to 8 MB.')


class InvokeResultSerializer(s.Serializer):
    ok = s.BooleanField()
    status = s.IntegerField(allow_null=True)
    latency_ms = s.IntegerField(required=False)
    output = s.CharField(required=False, help_text='The model\'s answer, an embedding summary or the ranking.')
    usage = s.DictField(required=False, allow_null=True)
    raw = s.DictField(required=False, help_text='The model\'s raw response (long values trimmed).')
    error = s.CharField(required=False)


# ---------------------------------------------------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------------------------------------------------


class ChoiceSerializer(s.Serializer):
    value = s.CharField()
    label = s.CharField()


class OptionSerializer(s.Serializer):
    key = s.CharField()
    label = s.CharField()
    type = s.ChoiceField(choices=['int', 'float', 'bool', 'string', 'text', 'choice'])
    default = s.JSONField(allow_null=True)
    required = s.BooleanField()
    min = s.FloatField(allow_null=True)
    max = s.FloatField(allow_null=True)
    help = s.CharField(allow_blank=True)
    choices = ChoiceSerializer(many=True)


class StrategySerializer(s.Serializer):
    id = s.CharField()
    name = s.CharField()
    description = s.CharField()
    options = OptionSerializer(many=True)


class ModelCandidateSerializer(s.Serializer):
    id = s.IntegerField()
    name = s.CharField()
    model_id = s.CharField(allow_blank=True)


class ModelRoleSerializer(s.Serializer):
    role = s.CharField(help_text='Key to use in `models` when configuring a file type, e.g. embedding, vlm, stt.')
    label = s.CharField()
    required = s.BooleanField()
    help = s.CharField(allow_blank=True)
    model_types = s.ListField(child=s.CharField())
    candidates = ModelCandidateSerializer(many=True, help_text='Active registered models that can fill this role.')


class ApproachUsesSerializer(s.Serializer):
    parsing = s.BooleanField()
    chunking = s.BooleanField()
    embedding = s.BooleanField()
    retrieval = s.BooleanField()
    reranking = s.BooleanField()


class ApproachSerializer(s.Serializer):
    id = s.CharField(help_text='Use as `approach_id`.')
    name = s.CharField()
    description = s.CharField()
    category = s.CharField()
    file_types = s.ListField(child=s.CharField())
    reference_url = s.CharField(allow_blank=True)
    note = s.CharField(allow_blank=True)
    implemented = s.BooleanField()
    uses = ApproachUsesSerializer()
    options = OptionSerializer(many=True)
    chunkers = StrategySerializer(many=True)
    retrieval_strategies = StrategySerializer(many=True)
    reranking_options = OptionSerializer(many=True)
    model_roles = ModelRoleSerializer(many=True)


class ApproachDetailSerializer(ApproachSerializer):
    unavailable_reasons = s.ListField(child=s.CharField(), help_text='Empty when the approach can be used now.')


class FileTypeSerializer(s.Serializer):
    id = s.CharField(help_text='Use as `file_type`: pdf, docx, image, audio, video, spreadsheet, text, other.')
    label = s.CharField()
    extensions = s.ListField(child=s.CharField())
    description = s.CharField(allow_blank=True)
    enabled = s.BooleanField()
    available_approaches = s.IntegerField()


class FileTypeTreeSerializer(FileTypeSerializer):
    approaches = ApproachSerializer(many=True)


class CatalogTreeSerializer(s.Serializer):
    file_types = FileTypeTreeSerializer(many=True)


class AdminEntrySerializer(s.Serializer):
    kind = s.CharField()
    key = s.CharField()
    name = s.CharField()
    enabled = s.BooleanField()
    file_types = s.ListField(child=s.CharField(), required=False)
    category = s.CharField(required=False)
    unavailable_reasons = s.ListField(child=s.CharField(), required=False)


class AdminOverviewSerializer(s.Serializer):
    file_types = AdminEntrySerializer(many=True)
    approaches = AdminEntrySerializer(many=True)
    chunkers = AdminEntrySerializer(many=True)
    retrieval_strategies = AdminEntrySerializer(many=True)


class ToggleSerializer(s.Serializer):
    kind = s.ChoiceField(choices=['file_type', 'approach', 'chunker', 'retrieval'])
    key = s.CharField(help_text='Id of the entry, e.g. "colpali".')
    enabled = s.BooleanField()


class StrategyConfigSerializer(s.Serializer):
    strategy = s.CharField(help_text='A chunker / retrieval strategy id offered by the approach.')
    params = s.DictField(required=False, help_text='Its parameters; missing ones get their defaults.')


class FileTypeConfigSerializer(s.Serializer):
    """Configuration of one file type inside an Instance."""

    file_type = s.CharField(help_text='pdf, docx, image, audio, video, spreadsheet, text or other.')
    approach_id = s.CharField(help_text='From GET /catalog/approaches/.')
    options = s.DictField(required=False, help_text='Approach options (see the approach\'s `options`).')
    chunking = StrategyConfigSerializer(required=False)
    retrieval = StrategyConfigSerializer(required=False)
    reranking = s.DictField(required=False, help_text='{"params": {"top_n": 5}}; used when a reranker model is selected.')
    models = s.DictField(child=s.IntegerField(), required=False,
                         help_text='Model role -> registered model id, e.g. {"embedding": 3, "vlm": 5}.')


class ValidateResultSerializer(s.Serializer):
    valid = s.BooleanField()
    config = FileTypeConfigSerializer(required=False)
    errors = s.DictField(child=s.CharField(), required=False, help_text='Dotted field path -> message.')


# ---------------------------------------------------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------------------------------------------------


class DatabaseInputSerializer(s.Serializer):
    host = s.CharField()
    port = s.IntegerField(default=8080)
    catalog = s.CharField()
    schema = s.CharField()
    username = s.CharField()
    password = s.CharField(required=False, allow_blank=True, write_only=True, help_text='Blank keeps the stored one.')
    use_https = s.BooleanField(default=False)


class DatabaseSerializer(s.Serializer):
    host = s.CharField()
    port = s.IntegerField()
    catalog = s.CharField()
    schema = s.CharField()
    username = s.CharField()
    use_https = s.BooleanField()
    has_password = s.BooleanField(help_text='The password itself is never returned.')


class InstanceInputSerializer(s.Serializer):
    name = s.CharField(max_length=120, help_text='Unique (case-insensitive).')
    description = s.CharField(required=False, allow_blank=True)
    llm = s.IntegerField(help_text='Id of an active registered LLM that writes the answers.')
    file_types = FileTypeConfigSerializer(many=True, required=False,
                                          help_text='One entry per file type. Replaces the whole list on update.')
    database = DatabaseInputSerializer(required=False, allow_null=True,
                                       help_text='Trino connection for the DB agent. null removes it.')


class InstancePatchSerializer(InstanceInputSerializer):
    name = s.CharField(max_length=120, required=False)
    llm = s.IntegerField(required=False)


class OwnerSerializer(s.Serializer):
    id = s.IntegerField()
    username = s.CharField()


class ModelRefSerializer(s.Serializer):
    id = s.IntegerField()
    name = s.CharField()


class FileTypeConfigOutSerializer(s.Serializer):
    file_type = s.CharField()
    approach_id = s.CharField()
    options = s.DictField()
    chunking = s.DictField()
    retrieval = s.DictField()
    reranking = s.DictField()
    models = s.DictField(child=ModelRefSerializer())


class InstanceSerializer(s.Serializer):
    id = s.IntegerField()
    name = s.CharField()
    description = s.CharField(allow_blank=True)
    owner = OwnerSerializer()
    llm = ModelRefSerializer()
    file_types = FileTypeConfigOutSerializer(many=True)
    database = DatabaseSerializer(allow_null=True)
    created_at = s.DateTimeField()
    updated_at = s.DateTimeField()


class TestDatabaseRequestSerializer(DatabaseInputSerializer):
    instance = s.IntegerField(required=False, help_text='Reuse this Instance\'s stored password when `password` is blank.')


class GrantRequestSerializer(s.Serializer):
    user = s.IntegerField(help_text='User id from GET /auth/users/ (an End User or Developer).')


class GrantSerializer(s.Serializer):
    user = s.IntegerField()
    username = s.CharField()
    name = s.CharField(allow_blank=True)
    email = s.CharField(allow_blank=True)
    role = s.ChoiceField(choices=ROLE_CHOICES)
    granted_at = s.DateTimeField()


# ---------------------------------------------------------------------------------------------------------------------
# Documents and jobs
# ---------------------------------------------------------------------------------------------------------------------


class DocumentSerializer(s.Serializer):
    id = s.IntegerField()
    instance = s.IntegerField()
    file_type = s.CharField()
    name = s.CharField()
    size = s.IntegerField(help_text='Bytes.')
    status = s.ChoiceField(choices=DOCUMENT_STATUS_CHOICES)
    chunk_count = s.IntegerField()
    error = s.CharField(allow_blank=True)
    uploaded_by = s.CharField(allow_null=True)
    created_at = s.DateTimeField()


class UploadRequestSerializer(s.Serializer):
    files = s.ListField(child=s.FileField(), help_text='One or more files (repeat the "files" form field).')


class UploadResultSerializer(s.Serializer):
    uploaded = DocumentSerializer(many=True)
    errors = s.ListField(child=s.CharField(), help_text='One message per refused file.')


class JobSerializer(s.Serializer):
    id = s.IntegerField()
    document = s.IntegerField()
    status = s.ChoiceField(choices=JOB_STATUS_CHOICES)
    stage = s.CharField(help_text='parse, chunk, embed, index or done.', allow_blank=True)
    progress = s.IntegerField(help_text='0-100.')
    error = s.CharField(allow_blank=True)
    chunk_count = s.IntegerField()
    created_at = s.DateTimeField()
    started_at = s.DateTimeField(allow_null=True)
    finished_at = s.DateTimeField(allow_null=True)


class ChunkItemSerializer(s.Serializer):
    id = s.IntegerField()
    index = s.IntegerField(help_text='Position in the document, from 0.')
    text = s.CharField(allow_blank=True)
    metadata = s.DictField(help_text='Page, row, time range or heading, depending on the file type.')
    has_image = s.BooleanField(help_text='True when GET /chunks/{id}/image/ returns a picture.')


class ChunkListSerializer(s.Serializer):
    document = s.IntegerField()
    count = s.IntegerField(help_text='Total chunks of the document.')
    results = ChunkItemSerializer(many=True)


# ---------------------------------------------------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------------------------------------------------


class ChatInstanceSerializer(s.Serializer):
    id = s.IntegerField()
    name = s.CharField()
    description = s.CharField(allow_blank=True)
    file_types = s.ListField(child=s.CharField())
    has_database = s.BooleanField()
    document_count = s.IntegerField()
    ready_count = s.IntegerField()


class PassageSerializer(s.Serializer):
    n = s.IntegerField(help_text='The number the answer text used to cite it.')
    chunk_id = s.IntegerField(allow_null=True)
    ref = s.CharField(help_text='"chunk 5 · p. 4", "page 3", "image", "SQL query · 3 rows" ...')
    location = s.CharField(allow_blank=True)
    snippet = s.CharField(allow_blank=True)
    score = s.FloatField(allow_null=True)
    image = s.CharField(allow_null=True, help_text='URL of the page / image picture when there is one.')
    sql = s.CharField(required=False, help_text='Database sources only.')


class SourceGroupSerializer(s.Serializer):
    document = s.CharField(help_text='File name, or "Database (catalog.schema)".')
    document_id = s.IntegerField(allow_null=True)
    file_type = s.CharField()
    relevance = s.FloatField(help_text='Rank-based; the groups are ordered most relevant first.')
    passages = PassageSerializer(many=True)


class ChatMessageSerializer(s.Serializer):
    id = s.IntegerField()
    role = s.ChoiceField(choices=['user', 'assistant'])
    content = s.CharField()
    sources = SourceGroupSerializer(many=True)
    is_error = s.BooleanField()
    created_at = s.DateTimeField()


class AskRequestSerializer(s.Serializer):
    instance = s.IntegerField()
    question = s.CharField(max_length=4000)
    session = s.IntegerField(required=False, allow_null=True, help_text='Continue this conversation; omit to start a new one.')


class AskResultSerializer(s.Serializer):
    session = s.IntegerField()
    message = ChatMessageSerializer()


class RetrieveRequestSerializer(s.Serializer):
    instance = s.IntegerField()
    query = s.CharField(max_length=4000)
    limit = s.IntegerField(required=False, min_value=1, max_value=50)


class HitSerializer(s.Serializer):
    rank = s.IntegerField()
    chunk_id = s.IntegerField()
    document = s.CharField()
    document_id = s.IntegerField()
    file_type = s.CharField()
    score = s.FloatField()
    location = s.CharField(allow_blank=True)
    text = s.CharField(allow_blank=True)
    image = s.CharField(allow_null=True)


class RetrieveResultSerializer(s.Serializer):
    query = s.CharField()
    hits = HitSerializer(many=True)
    sources = SourceGroupSerializer(many=True)


class SessionItemSerializer(s.Serializer):
    id = s.IntegerField()
    instance = s.IntegerField()
    title = s.CharField(allow_blank=True)
    updated_at = s.DateTimeField()


class SessionDetailSerializer(s.Serializer):
    id = s.IntegerField()
    instance = s.IntegerField()
    title = s.CharField(allow_blank=True)
    messages = ChatMessageSerializer(many=True)


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------


class MetricInfoSerializer(s.Serializer):
    key = s.CharField()
    label = s.CharField()
    description = s.CharField()
    kind = s.ChoiceField(choices=['ragas', 'retrieval'])
    needs_reference = s.BooleanField()
    needs_documents = s.BooleanField()
    needs_embedding = s.BooleanField()
    default = s.BooleanField()


class SampleInputSerializer(s.Serializer):
    question = s.CharField()
    reference_answer = s.CharField(required=False, allow_blank=True, help_text='Ground truth; enables correctness / recall metrics.')
    reference_documents = s.ListField(child=s.CharField(), required=False,
                                      help_text='File names that should be retrieved; enables hit rate / MRR / recall.')
    unanswerable = s.BooleanField(required=False, help_text='The documents do not contain the answer: refusing is correct.')


class SampleSerializer(SampleInputSerializer):
    id = s.IntegerField()
    reference_answer = s.CharField(allow_blank=True)
    reference_documents = s.ListField(child=s.CharField())
    unanswerable = s.BooleanField()


class DatasetInputSerializer(s.Serializer):
    name = s.CharField(max_length=160)
    description = s.CharField(required=False, allow_blank=True)
    samples = SampleInputSerializer(many=True, required=False)


class DatasetPatchSerializer(s.Serializer):
    name = s.CharField(required=False)
    description = s.CharField(required=False, allow_blank=True)


class DatasetSerializer(s.Serializer):
    id = s.IntegerField()
    name = s.CharField()
    description = s.CharField(allow_blank=True)
    sample_count = s.IntegerField()
    created_at = s.DateTimeField()
    updated_at = s.DateTimeField()


class DatasetDetailSerializer(DatasetSerializer):
    samples = SampleSerializer(many=True)


class SamplesRequestSerializer(s.Serializer):
    samples = SampleInputSerializer(many=True, required=False, help_text='JSON body.')
    file = s.FileField(required=False, help_text='Or a CSV / JSON file (multipart) with question, reference_answer, '
                                                 'reference_documents (separated by ;), unanswerable columns.')


class RunInputSerializer(s.Serializer):
    dataset = s.IntegerField()
    instance = s.IntegerField(help_text='An Instance you manage.')
    metrics = s.ListField(child=s.CharField(), required=False, help_text='Keys from GET /evaluation/metrics/. Omit for the defaults.')
    judge_llm = s.IntegerField(required=False, allow_null=True, help_text='Language model that judges the Ragas metrics (default: the Instance\'s).')
    judge_embedding = s.IntegerField(required=False, allow_null=True, help_text='Embedding model for relevancy / similarity metrics.')
    name = s.CharField(required=False, allow_blank=True)
    note = s.CharField(required=False, allow_blank=True)


class MetricSummarySerializer(s.Serializer):
    mean = s.FloatField(allow_null=True)
    count = s.IntegerField(help_text='Samples the metric applied to.')


class RunSummarySerializer(s.Serializer):
    samples = s.IntegerField()
    metrics = s.DictField(child=MetricSummarySerializer(), help_text='Metric key -> average over the samples it applied to.')
    errors = s.DictField(child=s.CharField(), help_text='Metric key -> judge error, when a whole metric failed.')
    answered_rate = s.FloatField(allow_null=True)
    avg_latency_ms = s.IntegerField(allow_null=True)
    failed_samples = s.IntegerField()


class RunSerializer(s.Serializer):
    id = s.IntegerField()
    name = s.CharField()
    note = s.CharField(allow_blank=True)
    dataset = s.IntegerField()
    dataset_name = s.CharField()
    instance = s.IntegerField(allow_null=True)
    instance_name = s.CharField()
    metrics = s.ListField(child=s.CharField())
    status = s.ChoiceField(choices=RUN_STATUS_CHOICES)
    stage = s.CharField(allow_blank=True)
    progress = s.IntegerField()
    summary = RunSummarySerializer()
    error = s.CharField(allow_blank=True)
    judge_llm = s.CharField(allow_null=True)
    judge_embedding = s.CharField(allow_null=True)
    created_at = s.DateTimeField()
    started_at = s.DateTimeField(allow_null=True)
    finished_at = s.DateTimeField(allow_null=True)


class ResultSerializer(s.Serializer):
    id = s.IntegerField()
    question = s.CharField()
    reference_answer = s.CharField(allow_blank=True)
    reference_documents = s.ListField(child=s.CharField())
    unanswerable = s.BooleanField()
    answer = s.CharField(allow_blank=True)
    found = s.BooleanField(help_text='False when the Instance said it could not find an answer.')
    retrieved_documents = s.ListField(child=s.CharField())
    contexts = s.ListField(child=s.CharField(), help_text='The passages the answering model saw.')
    sources = SourceGroupSerializer(many=True)
    scores = s.DictField(child=s.FloatField(allow_null=True), help_text='Metric key -> score (0-1), null when it did not apply.')
    latency_ms = s.IntegerField()
    error = s.CharField(allow_blank=True)


class RunDetailSerializer(RunSerializer):
    results = ResultSerializer(many=True)
    config_snapshot = s.DictField(help_text='The Instance configuration when the run started.')


class CompareRunSerializer(RunSerializer):
    values = s.DictField(child=s.FloatField(allow_null=True), help_text='Metric key (+ answered_rate, avg_latency_ms) -> value.')
    config = s.ListField(child=s.DictField(), help_text='One line per file type of the configuration used.')


class CompareSerializer(s.Serializer):
    metrics = s.ListField(child=s.CharField())
    best = s.DictField(child=s.ListField(child=s.IntegerField()), help_text='Metric key -> ids of the best run(s); absent on ties.')
    runs = CompareRunSerializer(many=True)


# ---------------------------------------------------------------------------------------------------------------------
# MCP
# ---------------------------------------------------------------------------------------------------------------------


class JsonRpcRequestSerializer(s.Serializer):
    jsonrpc = s.CharField(default='2.0')
    id = s.IntegerField(required=False, help_text='Omit for notifications (they get no reply).')
    method = s.CharField(help_text='initialize, ping, tools/list, tools/call, ...')
    params = s.DictField(required=False)


class JsonRpcResponseSerializer(s.Serializer):
    jsonrpc = s.CharField()
    id = s.IntegerField(allow_null=True)
    result = s.DictField(required=False)
    error = s.DictField(required=False, help_text='{"code": ..., "message": ...}')


class McpInfoSerializer(s.Serializer):
    name = s.CharField()
    version = s.CharField()
    transport = s.CharField()
    protocolVersions = s.ListField(child=s.CharField())
    tools = s.ListField(child=s.CharField())


# ---------------------------------------------------------------------------------------------------------------------
# Attaching the documentation to the views
# ---------------------------------------------------------------------------------------------------------------------
TAGS = [
    {'name': 'Account', 'description': 'Who am I, and which users exist (for sharing Instances).'},
    {'name': 'Health', 'description': 'Liveness check. No authentication.'},
    {'name': 'Models', 'description': 'Registry of model endpoints (embedding, LLM, VLM, reranker, ColPali, MinerU, speech...). '
                                      'Admins manage them; Developers get a read-only list without secrets.'},
    {'name': 'Certificates', 'description': 'CA and client certificates for model endpoints that use private TLS. Admin only.'},
    {'name': 'Catalog', 'description': 'What can be configured: file types, RAG approaches, chunking and retrieval strategies. '
                                        'Admins switch entries on and off.'},
    {'name': 'Instances', 'description': 'RAG Instances: one configuration per file type, an answering LLM and an optional '
                                          'Trino database. Admins manage all, Developers their own.'},
    {'name': 'Documents', 'description': 'Upload files into an Instance and inspect the result: documents, chunks and pictures.'},
    {'name': 'Jobs', 'description': 'Background processing of uploaded documents (parse, chunk, embed, index).'},
    {'name': 'Chat', 'description': 'Retrieval and answering with sources, and chat history. Available to every role for the '
                                     'Instances they may use.'},
    {'name': 'Evaluation', 'description': 'Datasets of test questions, evaluation runs scored with Ragas and retrieval metrics, '
                                           'and run comparison. Admin and Developer.'},
    {'name': 'MCP', 'description': 'Model Context Protocol endpoint exposing the platform to agents as tools (JSON-RPC 2.0 over POST).'},
]

PK = pk_param()
DOC_PK = pk_param('id', 'Document id')


def _apply():
    from accounts.views import MeView, UserListView
    from catalog import views as catalog_views
    from chat import views as chat_views
    from core.views import HealthView
    from documents import views as doc_views
    from evaluation import views as eval_views
    from instances.views import InstanceViewSet
    from mcp_layer.views import MCPView
    from registry.serializers import CertificateSerializer, ModelEndpointSerializer
    from registry.views import CertificateViewSet, ModelEndpointViewSet

    def view(cls, **methods):
        extend_schema_view(**methods)(cls)

    # ---- account / health
    view(MeView, get=extend_schema(
        tags=['Account'], operation_id='auth_me', summary='Current user',
        description='The authenticated user\'s identity and platform role (taken from the Keycloak token).',
        responses=responses({200: MeSerializer}, 401, 403)))
    view(UserListView, get=extend_schema(
        tags=['Account'], operation_id='auth_users_list', summary='List users',
        description='Users who have signed in and hold a role. Use it to find the `user` id for granting Instance access. '
                    'At most 50 are returned.',
        parameters=[OpenApiParameter('role', str, enum=ROLES, description='Only users with this role.'),
                    OpenApiParameter('q', str, description='Search username, name or e-mail.')],
        responses=responses({200: UserItemSerializer(many=True)}, 401, 403)))
    view(HealthView, get=extend_schema(tags=['Health'], operation_id='health', summary='Health check', auth=[],
                                       responses={200: HealthSerializer}))

    # ---- models and certificates
    admin_note = 'Admin only. '
    view(ModelEndpointViewSet,
         list=extend_schema(tags=['Models'], operation_id='models_list', summary='List model endpoints',
                            description='Admins see every endpoint in full (API keys are never returned: `has_api_key`). '
                                        'Developers get active ones only, and the same fields.',
                            parameters=[OpenApiParameter('model_type', str, description='embedding, llm, vlm, reranker, stt, '
                                                                                        'diarization, colpali, mineru, tts, clip, other')],
                            responses=responses({200: ModelEndpointSerializer(many=True)}, 401, 403)),
         retrieve=extend_schema(tags=['Models'], operation_id='models_retrieve', summary='Get a model endpoint', parameters=[pk_param('id', 'Model id')],
                                responses=responses({200: ModelEndpointSerializer}, 401, 403, 404)),
         create=extend_schema(tags=['Models'], operation_id='models_create', summary='Register a model endpoint',
                              description=admin_note + 'Send `api_key` to store a key ("" clears it).',
                              request=ModelEndpointSerializer, responses=responses({201: ModelEndpointSerializer}, 400, 401, 403)),
         update=extend_schema(tags=['Models'], operation_id='models_update', summary='Replace a model endpoint', description=admin_note.strip(),
                              parameters=[pk_param('id', 'Model id')], request=ModelEndpointSerializer,
                              responses=responses({200: ModelEndpointSerializer}, 400, 401, 403, 404)),
         partial_update=extend_schema(tags=['Models'], operation_id='models_partial_update', summary='Change a model endpoint',
                                      description=admin_note.strip(), parameters=[pk_param('id', 'Model id')], request=ModelEndpointSerializer,
                                      responses=responses({200: ModelEndpointSerializer}, 400, 401, 403, 404)),
         destroy=extend_schema(tags=['Models'], operation_id='models_destroy', summary='Delete a model endpoint',
                               description=admin_note + 'Refused with 409 while an Instance uses it.', parameters=[pk_param('id', 'Model id')],
                               responses=responses({204: None}, 401, 403, 404, 409)),
         toggle=extend_schema(tags=['Models'], operation_id='models_toggle', summary='Switch a model on or off', description=admin_note.strip(),
                              parameters=[pk_param('id', 'Model id')], request=None,
                              responses=responses({200: ModelEndpointSerializer}, 401, 403, 404)),
         test=extend_schema(tags=['Models'], operation_id='models_test', summary='Test connection',
                            description=admin_note + 'Checks that the endpoint is reachable (health route). '
                                                     'Does not run the model; use `invoke` for that.',
                            parameters=[pk_param('id', 'Model id')], request=None,
                            responses=responses({200: ConnectionResultSerializer}, 401, 403, 404)),
         invoke=extend_schema(tags=['Models'], operation_id='models_invoke', summary='Test model (real call)',
                              description=admin_note + 'Sends a sample input to the model: a chat prompt (LLM / VLM; VLMs also take an '
                                                       'image), text to embed, or a query plus `documents` to rerank. Never fails with a '
                                                       'server error: failures are reported in the result.',
                              parameters=[pk_param('id', 'Model id')], request={'application/json': InvokeRequestSerializer,
                                                                                'multipart/form-data': InvokeRequestSerializer},
                              responses=responses({200: InvokeResultSerializer}, 400, 401, 403, 404)))
    view(CertificateViewSet,
         list=extend_schema(tags=['Certificates'], operation_id='certificates_list', summary='List certificates', description=admin_note.strip(),
                            responses=responses({200: CertificateSerializer(many=True)}, 401, 403)),
         retrieve=extend_schema(tags=['Certificates'], operation_id='certificates_retrieve', summary='Get a certificate', description=admin_note.strip(),
                                parameters=[pk_param('id', 'Certificate id')], responses=responses({200: CertificateSerializer}, 401, 403, 404)),
         create=extend_schema(tags=['Certificates'], operation_id='certificates_create', summary='Add a certificate',
                              description=admin_note + 'PEM text is validated and stored encrypted; it is never returned.',
                              request=CertificateSerializer, responses=responses({201: CertificateSerializer}, 400, 401, 403)),
         destroy=extend_schema(tags=['Certificates'], operation_id='certificates_destroy', summary='Delete a certificate', description=admin_note.strip(),
                               parameters=[pk_param('id', 'Certificate id')], responses=responses({204: None}, 401, 403, 404)))

    # ---- catalog
    dev = 'Admin or Developer. '
    view(catalog_views.CatalogView, get=extend_schema(
        tags=['Catalog'], operation_id='catalog_tree', summary='Catalog tree',
        description=dev + 'Everything the Create Instance wizard needs: every file type that has usable approaches, with those approaches.',
        responses=responses({200: CatalogTreeSerializer}, 401, 403)))
    view(catalog_views.FileTypeListView, get=extend_schema(
        tags=['Catalog'], operation_id='catalog_file_types', summary='List file types', description=dev.strip(),
        responses=responses({200: FileTypeSerializer(many=True)}, 401, 403)))
    view(catalog_views.ApproachListView, get=extend_schema(
        tags=['Catalog'], operation_id='catalog_approaches_list', summary='List available approaches',
        description=dev + 'Approaches that are enabled and have every required model registered.',
        parameters=[OpenApiParameter('file_type', str, description='Only approaches for this file type, e.g. pdf.')],
        responses=responses({200: ApproachSerializer(many=True)}, 401, 403, 404)))
    view(catalog_views.ApproachDetailView, get=extend_schema(
        tags=['Catalog'], operation_id='catalog_approaches_retrieve', summary='Get one approach',
        description=dev + 'Options, chunkers, retrieval strategies and the model roles (with candidate models) that the approach '
                          'accepts, and why it is unavailable if it is.',
        parameters=[OpenApiParameter('approach_id', str, OpenApiParameter.PATH, description='e.g. basic_parsing, colpali, vlm_caption'),
                    OpenApiParameter('file_type', str, description='Narrow the options to one file type.')],
        responses=responses({200: ApproachDetailSerializer}, 401, 403, 404)))
    view(catalog_views.ValidateConfigView, post=extend_schema(
        tags=['Catalog'], operation_id='catalog_validate', summary='Validate a file-type configuration',
        description=dev + 'Checks one configuration without saving it. Returns it with defaults filled in, or 400 with the errors.',
        request=FileTypeConfigSerializer, responses=responses({200: ValidateResultSerializer}, 400, 401, 403)))
    view(catalog_views.AdminOverviewView, get=extend_schema(
        tags=['Catalog'], operation_id='catalog_admin_overview', summary='Catalog switches (Admin)',
        description='Admin only. Every entry with its on/off switch and why an approach is unavailable.',
        responses=responses({200: AdminOverviewSerializer}, 401, 403)))
    toggle_doc = dict(tags=['Catalog'], summary='Switch a catalog entry on or off', description='Admin only. Disabled entries disappear from the wizard.',
                      request=ToggleSerializer, responses=responses({200: ToggleSerializer}, 400, 401, 403, 404))
    extend_schema(methods=['PUT'], operation_id='catalog_toggle_put', **toggle_doc)(catalog_views.ToggleView.put)
    extend_schema(methods=['POST'], operation_id='catalog_toggle_post', **toggle_doc)(catalog_views.ToggleView.put)  # post = put

    # ---- instances
    manage = 'Admin (any Instance) or Developer (own Instances). '
    view(InstanceViewSet,
         list=extend_schema(tags=['Instances'], operation_id='instances_list', summary='List Instances', description=manage.strip(),
                            responses=responses({200: InstanceSerializer(many=True)}, 401, 403)),
         retrieve=extend_schema(tags=['Instances'], operation_id='instances_retrieve', summary='Get an Instance', description=manage.strip(),
                                parameters=[pk_param('id', 'Instance id')], responses=responses({200: InstanceSerializer}, 401, 403, 404)),
         create=extend_schema(tags=['Instances'], operation_id='instances_create', summary='Create an Instance',
                              description=manage + 'The whole request is validated first (each file-type configuration against the '
                                                   'catalog and the registered models); nothing is saved if anything is wrong. '
                                                   'Errors are keyed by dotted path, e.g. `file_types.pdf.models.embedding`. '
                                                   'You become the owner. At least one file type or a database is required.',
                              request=InstanceInputSerializer, responses=responses({201: InstanceSerializer}, 400, 401, 403),
                              examples=[OpenApiExample('Text files with basic parsing', request_only=True, value={
                                  'name': 'Policies', 'description': 'HR policies', 'llm': 1,
                                  'file_types': [{'file_type': 'text', 'approach_id': 'basic_parsing',
                                                  'chunking': {'strategy': 'fixed', 'params': {'chunk_size': 800}},
                                                  'retrieval': {'strategy': 'similarity', 'params': {'top_k': 5}},
                                                  'models': {'embedding': 2}}]})]),
         update=extend_schema(tags=['Instances'], operation_id='instances_update', summary='Replace an Instance', description=manage.strip(),
                              parameters=[pk_param('id', 'Instance id')], request=InstanceInputSerializer,
                              responses=responses({200: InstanceSerializer}, 400, 401, 403, 404)),
         partial_update=extend_schema(tags=['Instances'], operation_id='instances_partial_update', summary='Change an Instance',
                                      description=manage + 'Send only what changes. `file_types` replaces the whole list. Existing '
                                                           'documents are not reprocessed automatically.',
                                      parameters=[pk_param('id', 'Instance id')], request=InstancePatchSerializer,
                                      responses=responses({200: InstanceSerializer}, 400, 401, 403, 404)),
         destroy=extend_schema(tags=['Instances'], operation_id='instances_destroy', summary='Delete an Instance',
                               description=manage + 'Deletes its documents, vectors, chat history and access grants. Cannot be undone.',
                               parameters=[pk_param('id', 'Instance id')], responses=responses({204: None}, 401, 403, 404)),
         test_db=extend_schema(tags=['Instances'], operation_id='instances_test_db', summary='Test Trino credentials',
                               description=manage + 'Runs a test query. A blank password reuses the stored one when `instance` is given.',
                               request=TestDatabaseRequestSerializer,
                               responses=responses({200: inline_connection()}, 400, 401, 403)),
         revoke=extend_schema(tags=['Instances'], operation_id='instances_access_revoke', summary='Revoke chat access',
                              description=manage.strip(), parameters=[pk_param('id', 'Instance id'), pk_param('user_id', 'User id')],
                              responses=responses({204: None}, 401, 403, 404)))
    # `access` serves GET and POST from one function
    access = InstanceViewSet.access
    extend_schema(methods=['GET'], tags=['Instances'], operation_id='instances_access_list', summary='Who can chat with an Instance',
                  description=manage.strip(), parameters=[pk_param('id', 'Instance id')],
                  responses=responses({200: GrantSerializer(many=True)}, 401, 403, 404))(access)
    extend_schema(methods=['POST'], tags=['Instances'], operation_id='instances_access_grant', summary='Let a user chat with an Instance',
                  description=manage + 'The user must be an End User or Developer other than the owner.', parameters=[pk_param('id', 'Instance id')],
                  request=GrantRequestSerializer, responses=responses({201: GrantSerializer}, 400, 401, 403, 404))(access)

    # ---- documents and jobs
    view(doc_views.InstanceDocumentsView,
         get=extend_schema(tags=['Documents'], operation_id='instance_documents_list', summary='List an Instance\'s documents',
                           description=manage.strip(), parameters=[pk_param('pk', 'Instance id')],
                           responses=responses({200: DocumentSerializer(many=True)}, 401, 403, 404)),
         post=extend_schema(tags=['Documents'], operation_id='instance_documents_upload', summary='Upload documents',
                            description=manage + 'Multipart form, field `files` (repeat it for several). Each file is checked against the '
                                                 'Instance\'s file types and approach, stored, and queued for parsing, chunking, embedding '
                                                 'and indexing; follow it with `GET /jobs/?document=<id>`. 201 when at least one file was '
                                                 'accepted; refused files are listed in `errors`.',
                            parameters=[pk_param('pk', 'Instance id')], request={'multipart/form-data': UploadRequestSerializer},
                            responses=responses({201: UploadResultSerializer}, 400, 401, 403, 404)))
    view(doc_views.DocumentDetailView,
         get=extend_schema(tags=['Documents'], operation_id='documents_retrieve', summary='Get a document', description=manage.strip(),
                           parameters=[DOC_PK], responses=responses({200: DocumentSerializer}, 401, 403, 404)),
         delete=extend_schema(tags=['Documents'], operation_id='documents_destroy', summary='Delete a document',
                              description=manage + 'Also removes its chunks, vectors and stored files.', parameters=[DOC_PK],
                              responses=responses({204: None}, 401, 403, 404)))
    view(doc_views.DocumentReprocessView, post=extend_schema(
        tags=['Documents'], operation_id='documents_reprocess', summary='Process a document again',
        description=manage + 'Use after changing the Instance configuration.', parameters=[DOC_PK], request=None,
        responses=responses({202: JobSerializer}, 401, 403, 404)))
    view(doc_views.DocumentChunksView, get=extend_schema(
        tags=['Documents'], operation_id='documents_chunks', summary='List a document\'s chunks',
        description=manage + 'The parsing and chunking result, in order.', parameters=[
            DOC_PK, OpenApiParameter('limit', int, description='Default 50, at most 200.'), OpenApiParameter('offset', int)],
        responses=responses({200: ChunkListSerializer}, 401, 403, 404)))
    view(doc_views.ChunkImageView, get=extend_schema(
        tags=['Documents'], operation_id='chunks_image', summary='Picture of a page or image chunk',
        description='JPEG of a visually indexed page (ColPali) or image. Any role that may chat with the Instance.',
        parameters=[pk_param('id', 'Chunk id')],
        responses={200: OpenApiTypes.BINARY, 401: ErrorSerializer, 404: ErrorSerializer}))
    view(doc_views.JobListView, get=extend_schema(
        tags=['Jobs'], operation_id='jobs_list', summary='List processing jobs', description=manage + 'Newest first, at most 100.',
        parameters=[OpenApiParameter('instance', int, description='Only jobs of this Instance.'),
                    OpenApiParameter('document', int, description='Only jobs of this document.')],
        responses=responses({200: JobSerializer(many=True)}, 401, 403)))
    view(doc_views.JobDetailView, get=extend_schema(
        tags=['Jobs'], operation_id='jobs_retrieve', summary='Get a processing job', description=manage.strip(),
        parameters=[pk_param('id', 'Job id')], responses=responses({200: JobSerializer}, 401, 403, 404)))

    # ---- chat
    anyrole = 'Any role, for the Instances the caller may chat with. '
    view(chat_views.ChatInstanceListView, get=extend_schema(
        tags=['Chat'], operation_id='chat_instances', summary='Instances available in chat',
        description='Admin: all. Developer: own and granted. End User: granted. Only what a picker needs.',
        responses=responses({200: ChatInstanceSerializer(many=True)}, 401, 403)))
    view(chat_views.AskView, post=extend_schema(
        tags=['Chat'], operation_id='chat_ask', summary='Ask a question (RAG answer)',
        description=anyrole + 'Retrieves from the Instance, answers with its language model, and returns the sources grouped by '
                              'document, most relevant first. Creates a session unless `session` is given. 502 when a model '
                              'call fails (the failure is also recorded in the session).',
        request=AskRequestSerializer, responses=responses({200: AskResultSerializer}, 400, 401, 403, 404, 502)))
    view(chat_views.RetrieveView, post=extend_schema(
        tags=['Chat'], operation_id='chat_retrieve', summary='Retrieve passages (no answer)',
        description=anyrole + 'The retrieval half of RAG: ranked passages after the Instance\'s retrieval strategy, score floor and '
                              'reranking, without writing an answer.',
        request=RetrieveRequestSerializer, responses=responses({200: RetrieveResultSerializer}, 400, 401, 403, 404, 502)))
    view(chat_views.SessionListView, get=extend_schema(
        tags=['Chat'], operation_id='chat_sessions_list', summary='My chat sessions', description='Your own sessions, newest first (50 at most).',
        parameters=[OpenApiParameter('instance', int, description='Only sessions with this Instance.')],
        responses=responses({200: SessionItemSerializer(many=True)}, 401, 403)))
    view(chat_views.SessionDetailView,
         get=extend_schema(tags=['Chat'], operation_id='chat_sessions_retrieve', summary='Get a chat session', description='With all its messages and sources.',
                           parameters=[pk_param('id', 'Session id')], responses=responses({200: SessionDetailSerializer}, 401, 403, 404)),
         delete=extend_schema(tags=['Chat'], operation_id='chat_sessions_destroy', summary='Delete a chat session',
                              parameters=[pk_param('id', 'Session id')], responses=responses({204: None}, 401, 403, 404)))

    # ---- evaluation
    view(eval_views.MetricListView, get=extend_schema(
        tags=['Evaluation'], operation_id='evaluation_metrics', summary='List metrics', description=dev + 'What an evaluation can compute and what each needs.',
        responses=responses({200: MetricInfoSerializer(many=True)}, 401, 403)))
    view(eval_views.DatasetListView,
         get=extend_schema(tags=['Evaluation'], operation_id='evaluation_datasets_list', summary='List datasets',
                           description=dev + 'Admin: all datasets. Developer: own.', responses=responses({200: DatasetSerializer(many=True)}, 401, 403)),
         post=extend_schema(tags=['Evaluation'], operation_id='evaluation_datasets_create', summary='Create a dataset',
                            description=dev + 'Optionally with samples (up to 500 per dataset).', request=DatasetInputSerializer,
                            responses=responses({201: DatasetDetailSerializer}, 400, 401, 403)))
    view(eval_views.DatasetDetailView,
         get=extend_schema(tags=['Evaluation'], operation_id='evaluation_datasets_retrieve', summary='Get a dataset', description=dev + 'With its samples.',
                           parameters=[pk_param('id', 'Dataset id')], responses=responses({200: DatasetDetailSerializer}, 401, 403, 404)),
         patch=extend_schema(tags=['Evaluation'], operation_id='evaluation_datasets_partial_update', summary='Rename a dataset', description=dev.strip(),
                             parameters=[pk_param('id', 'Dataset id')], request=DatasetPatchSerializer,
                             responses=responses({200: DatasetSerializer}, 400, 401, 403, 404)),
         delete=extend_schema(tags=['Evaluation'], operation_id='evaluation_datasets_destroy', summary='Delete a dataset', description=dev + 'Its runs are deleted too.',
                              parameters=[pk_param('id', 'Dataset id')], responses=responses({204: None}, 401, 403, 404)))
    view(eval_views.DatasetSamplesView, post=extend_schema(
        tags=['Evaluation'], operation_id='evaluation_samples_add', summary='Add samples',
        description=dev + 'Send JSON `{"samples": [...]}`, or upload a CSV / JSON file in the form field `file`.',
        parameters=[pk_param('id', 'Dataset id')],
        request={'application/json': SamplesRequestSerializer, 'multipart/form-data': SamplesRequestSerializer},
        responses=responses({201: DatasetDetailSerializer}, 400, 401, 403, 404)))
    view(eval_views.DatasetSampleView, delete=extend_schema(
        tags=['Evaluation'], operation_id='evaluation_samples_destroy', summary='Delete a sample', description=dev.strip(),
        parameters=[pk_param('id', 'Dataset id')], responses=responses({204: None}, 401, 403, 404)))
    view(eval_views.RunListView,
         get=extend_schema(tags=['Evaluation'], operation_id='evaluation_runs_list', summary='List evaluation runs', description=dev + 'Newest first, at most 200.',
                           parameters=[OpenApiParameter('dataset', int), OpenApiParameter('instance', int)],
                           responses=responses({200: RunSerializer(many=True)}, 401, 403)),
         post=extend_schema(tags=['Evaluation'], operation_id='evaluation_runs_create', summary='Start an evaluation run',
                            description=dev + 'Runs every question through the Instance\'s real pipeline in the background, then scores them. '
                                              'Returns 202 immediately: poll `GET /evaluation/runs/{id}/` until `status` is completed or '
                                              'failed. All problems with the request (missing reference answers for a chosen metric, no '
                                              'Ready documents, no judge model...) are reported together in `detail`.',
                            request=RunInputSerializer, responses=responses({202: RunSerializer}, 400, 401, 403, 404)))
    view(eval_views.RunDetailView,
         get=extend_schema(tags=['Evaluation'], operation_id='evaluation_runs_retrieve', summary='Get an evaluation run',
                           description=dev + 'Status, progress, summary scores, per-question results and the configuration used.',
                           parameters=[pk_param('id', 'Run id')], responses=responses({200: RunDetailSerializer}, 401, 403, 404)),
         delete=extend_schema(tags=['Evaluation'], operation_id='evaluation_runs_destroy', summary='Delete an evaluation run', description=dev.strip(),
                              parameters=[pk_param('id', 'Run id')], responses=responses({204: None}, 401, 403, 404)))
    view(eval_views.RunResultsCsvView, get=extend_schema(
        tags=['Evaluation'], operation_id='evaluation_runs_csv', summary='Download results as CSV', description=dev.strip(),
        parameters=[pk_param('id', 'Run id')], responses={200: OpenApiTypes.STR, 401: ErrorSerializer, 403: ErrorSerializer, 404: ErrorSerializer}))
    view(eval_views.RunCompareView, get=extend_schema(
        tags=['Evaluation'], operation_id='evaluation_runs_compare', summary='Compare runs',
        description=dev + 'Summary numbers of several runs side by side, with the best run per metric (none on ties).',
        parameters=[OpenApiParameter('ids', str, required=True, description='Comma separated run ids, at least two, e.g. 3,4')],
        responses=responses({200: CompareSerializer}, 400, 401, 403)))

    # ---- MCP
    view(MCPView,
         get=extend_schema(tags=['MCP'], operation_id='mcp_info', summary='MCP endpoint description',
                           description='Not part of the protocol: a readable summary of the endpoint and its tools.',
                           responses=responses({200: McpInfoSerializer}, 401, 403)),
         post=extend_schema(tags=['MCP'], operation_id='mcp_rpc', summary='MCP JSON-RPC call',
                            description='Streamable HTTP transport, stateless. Methods: `initialize`, `ping`, `tools/list`, `tools/call`. '
                                        'Send an array to batch. Notifications (no `id`) answer 202 with no body. Each tool wraps one of '
                                        'the REST operations on this page and applies the same role rules. See the MCP access page for '
                                        'the tool list.',
                            request=JsonRpcRequestSerializer, responses={200: JsonRpcResponseSerializer, 202: None, 400: JsonRpcResponseSerializer,
                                                                          401: ErrorSerializer, 403: ErrorSerializer},
                            examples=[OpenApiExample('List the tools', request_only=True, value={'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}),
                                      OpenApiExample('Ask a question', request_only=True, value={
                                          'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                                          'params': {'name': 'ask', 'arguments': {'instance': 1, 'question': 'What is the warranty?'}}})]))


def inline_connection():
    from drf_spectacular.utils import inline_serializer

    return inline_serializer('DatabaseTestResult', {'ok': s.BooleanField(), 'detail': s.CharField(), 'latency_ms': s.IntegerField(required=False)})


_applied = False


def apply():
    """Attach the documentation once (called from CoreConfig.ready)."""
    global _applied
    if not _applied:
        from drf_spectacular.settings import spectacular_settings

        spectacular_settings.TAGS = TAGS  # settings.py cannot import this module (it is loaded first)
        _apply()
        _applied = True
