from celery import Celery

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "ingestion",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.ingestion.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,           # don't ack until the task actually finishes -- a crashed
                                    # worker mid-ingestion will redeliver the job instead of losing it
    worker_prefetch_multiplier=1,  # avoid one worker hoarding jobs while others sit idle
    task_track_started=True,
    result_expires=3600,
)
