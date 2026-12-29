from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("data/", views.data_view, name="data"),
    path("cluster/", views.cluster_view, name="cluster"),
    path("result/", views.result_view, name="result"),
    path("compare/", views.compare_view, name="compare"),
]