from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("upload/", views.upload_resume, name="upload"),
    path("api/analyze/", views.analyze_api, name="analyze_api"),
    path("api/ai/rewrite/", views.ai_rewrite_api, name="ai_rewrite_api"),
    path("api/ai/interview/", views.ai_interview_api, name="ai_interview_api"),
    path("download-report/", views.download_report, name="download_report"),
]