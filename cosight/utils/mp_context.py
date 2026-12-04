import multiprocessing
import os

if os.environ.get("COSIGHT_FORKSERVER", "").strip().lower() in ("1", "true"):
    multiprocessing.set_forkserver_preload(["openai", "httpx", "json", "os", "sys"])
    mp_context = multiprocessing.get_context("forkserver")
else:
    mp_context = multiprocessing.get_context("fork")
