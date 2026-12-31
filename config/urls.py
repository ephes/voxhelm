from django.urls import include, path

from jobs.views import health
from operators.views import logout_view, operator_artifact, root
from synthesis.views import audio_speech
from transcriptions.score_view import audio_text_scores
from transcriptions.views import audio_transcriptions, list_models

urlpatterns = [
    path("", root, name="root"),
    path("logout", logout_view, name="logout"),
    path(
        "transcripts/<uuid:job_id>/artifacts/by-name/<path:name>",
        operator_artifact,
        name="operator-artifact-by-name",
    ),
    path(
        "transcripts/<uuid:job_id>/artifacts/<str:format_name>",
        operator_artifact,
        name="operator-artifact",
    ),
    path("v1/health", health, name="health"),
    path("v1/models", list_models, name="models"),
    path("v1/audio/speech", audio_speech, name="audio-speech"),
    path("v1/audio/transcriptions", audio_transcriptions, name="audio-transcriptions"),
    path("v1/audio/text-scores", audio_text_scores, name="audio-text-scores"),
    path("v1/", include("jobs.urls")),
]
