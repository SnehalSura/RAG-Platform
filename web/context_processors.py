import os

from django.contrib.staticfiles import finders

from accounts.roles import get_role

# (path prefix, nav key) in match order
_NAV = (
    ('/chat/', 'chat'),
    ('/instances/', 'instances'),
    ('/manage/models/', 'models'),
    ('/manage/catalog/', 'catalog'),
    ('/manage/mcp/', 'mcp'),
    ('/evaluation/', 'evaluation'),
)


def _active_nav(path):
    if path == '/':
        return 'home'
    return next((key for prefix, key in _NAV if path.startswith(prefix)), '')


def _asset_version():
    """Changes whenever app.css or wizard.css changes, so browsers never mix old CSS with new HTML."""
    stamp = 0
    for name in ('web/app.css', 'instances/wizard.css', 'chat/chat.css', 'chat/chat.js', 'chat/markdown.js', 'instances/wizard.js'):
        path = finders.find(name)
        if path:
            stamp = max(stamp, int(os.path.getmtime(path)))
    return stamp


def platform_role(request):
    """Expose the platform role and the active sidebar entry to templates."""
    role = get_role(request.user) if request.user.is_authenticated else ''
    return {
        'platform_role': role,
        'is_admin': role == 'admin',
        'is_developer': role == 'developer',
        'is_end_user': role == 'end_user',
        'active_nav': _active_nav(request.path),
        'asset_version': _asset_version(),
    }
