from celery import shared_task

from .pipeline import runner


@shared_task(name='documents.process_job')
def process_job(job_id):
    """Process one document in the background. Failures are recorded on the job, never raised."""
    runner.run(job_id)
