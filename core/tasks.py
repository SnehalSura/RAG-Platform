from celery import shared_task


@shared_task
def ping():
    """Worker smoke test."""
    return 'pong'
