from django.shortcuts import get_object_or_404, render
from django.views import View
from rest_framework import serializers, status
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.mixins import RoleRequiredMixin
from accounts.permissions import IsPlatformUser
from catalog import registry
from instances.models import Instance
from registry.services import ModelCallError

from documents import retrieval

from . import services
from .models import ChatMessage, ChatSession


def chat_instances(user):
    """Instances this user may chat with, with only what a chat picker needs (no configuration details)."""
    queryset = Instance.objects.chat_accessible_to(user).select_related('owner').prefetch_related(
        'file_type_configs', 'documents')
    return [
        {
            'id': i.pk,
            'name': i.name,
            'description': i.description,
            'file_types': [registry.FILE_TYPES[c.file_type].label for c in i.file_type_configs.all()
                           if c.file_type in registry.FILE_TYPES],
            'has_database': i.has_database,
            'document_count': len(i.documents.all()),
            'ready_count': sum(1 for d in i.documents.all() if d.status == 'ready'),
        }
        for i in queryset
    ]


def serialize_message(message):
    return {'id': message.pk, 'role': message.role, 'content': message.content, 'sources': message.sources,
            'is_error': message.is_error, 'created_at': message.created_at}


class ChatInstanceListView(APIView):
    """Instances available to the caller in RAG Chat (Admin: all, Developer: own + granted, End User: granted)."""

    permission_classes = [IsPlatformUser]

    def get(self, request):
        return Response(chat_instances(request.user))


class AskSerializer(serializers.Serializer):
    instance = serializers.IntegerField()
    question = serializers.CharField(max_length=4000)
    session = serializers.IntegerField(required=False, allow_null=True)


class AskView(APIView):
    """Ask a question about an Instance's documents. Creates a session when none is given."""

    permission_classes = [IsPlatformUser]

    def post(self, request):
        data = AskSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        instance = get_object_or_404(
            Instance.objects.chat_accessible_to(request.user).select_related('llm'), pk=data.validated_data['instance'])
        question = data.validated_data['question'].strip()

        session = None
        if data.validated_data.get('session'):
            session = get_object_or_404(ChatSession, pk=data.validated_data['session'], user=request.user, instance=instance)
        if session is None:
            session = ChatSession.objects.create(user=request.user, instance=instance, title=question[:80])

        history = list(session.messages.all())
        ChatMessage.objects.create(session=session, role=ChatMessage.Role.USER, content=question)
        try:
            result = services.answer(instance, question, history)
            reply = ChatMessage.objects.create(
                session=session, role=ChatMessage.Role.ASSISTANT, content=result['answer'], sources=result['sources'])
            http_status = status.HTTP_200_OK
        except ModelCallError as exc:
            reply = ChatMessage.objects.create(
                session=session, role=ChatMessage.Role.ASSISTANT, is_error=True,
                content=f'Sorry, I could not answer that. {exc}')
            http_status = status.HTTP_502_BAD_GATEWAY
        session.save(update_fields=['updated_at'])
        return Response({'session': session.pk, 'message': serialize_message(reply)}, status=http_status)


class RetrieveSerializer(serializers.Serializer):
    instance = serializers.IntegerField()
    query = serializers.CharField(max_length=4000)
    limit = serializers.IntegerField(required=False, min_value=1, max_value=50)


class RetrieveView(APIView):
    """Search an Instance and return the ranked passages, without writing an answer (the retrieval half of RAG)."""

    permission_classes = [IsPlatformUser]

    def post(self, request):
        data = RetrieveSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        instance = get_object_or_404(Instance.objects.chat_accessible_to(request.user), pk=data.validated_data['instance'])
        query = data.validated_data['query'].strip()
        try:
            hits = retrieval.retrieve(instance, query, data.validated_data.get('limit'))
        except ModelCallError as exc:
            return Response({'detail': str(exc)}, status=status.HTTP_502_BAD_GATEWAY)
        return Response({
            'query': query,
            'hits': [{
                'rank': n, 'chunk_id': hit.chunk.pk, 'document': hit.chunk.document.original_name,
                'document_id': hit.chunk.document_id, 'file_type': hit.file_type, 'score': round(hit.score, 4),
                'location': services._location(hit.chunk), 'text': hit.chunk.text[:2000],
                'image': f'/api/v1/chunks/{hit.chunk.pk}/image/' if hit.visual else None,
            } for n, hit in enumerate(hits, 1)],
            'sources': services.build_sources(hits),
        })


class SessionListView(APIView):
    """The caller's own sessions, newest first. Filter with ?instance=<id>."""

    permission_classes = [IsPlatformUser]

    def get(self, request):
        sessions = ChatSession.objects.filter(
            user=request.user, instance__in=Instance.objects.chat_accessible_to(request.user))
        if (value := request.query_params.get('instance')) and value.isdigit():
            sessions = sessions.filter(instance_id=int(value))
        return Response([{'id': s.pk, 'instance': s.instance_id, 'title': s.title, 'updated_at': s.updated_at}
                         for s in sessions[:50]])


class SessionDetailView(APIView):
    permission_classes = [IsPlatformUser]

    def _get(self, request, pk):
        return get_object_or_404(
            ChatSession.objects.filter(user=request.user, instance__in=Instance.objects.chat_accessible_to(request.user)),
            pk=pk)

    def get(self, request, pk):
        session = self._get(request, pk)
        return Response({'id': session.pk, 'instance': session.instance_id, 'title': session.title,
                         'messages': [serialize_message(m) for m in session.messages.all()]})

    def delete(self, request, pk):
        self._get(request, pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class ChatPageView(RoleRequiredMixin, View):
    """RAG Chat for every role. Lists only the Instances the user may use and lets them pick one."""

    allowed_roles = ('admin', 'developer', 'end_user')

    def get(self, request):
        instances = chat_instances(request.user)
        selected = None
        wanted = request.GET.get('instance')
        if wanted and wanted.isdigit():
            selected = next((i for i in instances if i['id'] == int(wanted)), None)
        if selected is None and len(instances) == 1:
            selected = instances[0]

        session, messages = None, []
        if selected:
            sessions = ChatSession.objects.filter(user=request.user, instance_id=selected['id'])
            wanted_session = request.GET.get('session')
            if request.GET.get('new'):
                session = None
            elif wanted_session and wanted_session.isdigit():
                session = sessions.filter(pk=int(wanted_session)).first()
            else:
                session = sessions.first()
            messages = [serialize_message(m) for m in session.messages.all()] if session else []
        return render(request, 'chat/chat.html', {
            'instances': instances, 'selected': selected, 'session': session, 'messages_data': messages,
            'recent': ChatSession.objects.filter(user=request.user, instance_id=selected['id'])[:8] if selected else [],
        })
