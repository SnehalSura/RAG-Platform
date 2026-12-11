from django.urls import path

from .views import AskView, ChatInstanceListView, RetrieveView, SessionDetailView, SessionListView

urlpatterns = [
    path('chat/instances/', ChatInstanceListView.as_view(), name='chat_instances'),
    path('chat/ask/', AskView.as_view(), name='chat_ask'),
    path('chat/retrieve/', RetrieveView.as_view(), name='chat_retrieve'),
    path('chat/sessions/', SessionListView.as_view(), name='chat_sessions'),
    path('chat/sessions/<int:pk>/', SessionDetailView.as_view(), name='chat_session'),
]
