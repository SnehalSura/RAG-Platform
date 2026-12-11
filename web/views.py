from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render

from accounts.roles import get_role


def login_page(request):
    if request.user.is_authenticated:
        return redirect('home')
    return render(request, 'web/login.html', {'error': request.GET.get('error')})


@login_required
def home(request):
    role = get_role(request.user)
    if not role:
        return render(request, 'web/no_access.html', status=403)
    if role == 'end_user':
        return _end_user_home(request)

    from documents.models import Document
    from instances.models import Instance
    from registry.models import ModelEndpoint

    managed = Instance.objects.manageable_by(request.user)
    stats = {
        'instances': managed.count(),
        'documents': Document.objects.filter(instance__in=managed).count(),
        'chat_instances': Instance.objects.chat_accessible_to(request.user).count(),
        'models': ModelEndpoint.objects.filter(is_active=True).count(),
    }
    return render(request, 'web/home.html', {'stats': stats})


def _end_user_home(request):
    """End Users get RAG Chat only, but still a Home page: their Instances and recent conversations."""
    from chat.models import ChatSession
    from chat.views import chat_instances

    sessions = ChatSession.objects.filter(user=request.user).select_related('instance').order_by('-updated_at')[:6]
    return render(request, 'web/home_user.html', {'instances': chat_instances(request.user), 'sessions': sessions})
