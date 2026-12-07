"""Background jobs (training, matches, Elo tests) with progress reporting for the UI."""
import threading
import time
import traceback
import uuid

_jobs = {}
_lock = threading.Lock()


class Job:
    def __init__(self, kind, title):
        self.id = uuid.uuid4().hex[:10]
        self.kind = kind
        self.title = title
        self.status = "running"
        self.progress = 0.0
        self.message = "starting"
        self.data = {}      # live data for the UI (scores, estimates...)
        self.result = None
        self.error = None
        self.started = time.time()
        self.finished = None
        self.cancel_event = threading.Event()

    def update(self, progress=None, message=None, **data):
        if progress is not None:
            self.progress = max(0.0, min(1.0, progress))
        if message is not None:
            self.message = message
        self.data.update(data)

    def cancelled(self):
        return self.cancel_event.is_set()

    def to_dict(self, full=True):
        d = {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
             "progress": self.progress, "message": self.message, "error": self.error,
             "started": self.started, "finished": self.finished}
        if full:
            d.update(data=self.data, result=self.result)
        return d


def start(kind, title, fn, *args, **kwargs):
    job = Job(kind, title)
    with _lock:
        _jobs[job.id] = job

    def run():
        try:
            fn(job, *args, **kwargs)
            job.status = "cancelled" if job.cancelled() else "done"
        except Exception as e:
            job.status = "error"
            job.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        job.finished = time.time()

    threading.Thread(target=run, daemon=True, name=f"job-{kind}").start()
    return job


def get(job_id):
    return _jobs.get(job_id)


def all_jobs():
    with _lock:
        jobs = sorted(_jobs.values(), key=lambda j: -j.started)
    return jobs[:30]
