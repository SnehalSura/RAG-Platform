from celery import shared_task

from . import services


@shared_task(name='evaluation.run_evaluation')
def run_evaluation(run_id):
    """Run one evaluation in the background. Failures are recorded on the run, never raised."""
    services.execute_run(run_id)
