from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('fake/', views.fake, name='fake'),
    path('faksubmit/', views.faksubmit, name='faksubmit'),
    path('chat_submit/', views.chat_submit, name='chat_submit'),
]
