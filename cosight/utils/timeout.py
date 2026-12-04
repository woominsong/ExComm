# Copyright 2025 ZTE Corporation.
# All Rights Reserved.
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.

import contextvars
import threading
import time
from functools import wraps


def with_timeout(seconds):
    """Run the wrapped function in a daemon thread and raise TimeoutError after `seconds`."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            ctx = contextvars.copy_context()
            result_box = [None]
            error_box = [None]

            def target():
                try:
                    result_box[0] = ctx.run(func, *args, **kwargs)
                except Exception as e:
                    error_box[0] = e

            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            thread.join(timeout=seconds)

            if thread.is_alive():
                raise TimeoutError(f"Function '{func.__name__}' timed out after {seconds} seconds")
            if error_box[0] is not None:
                raise error_box[0]
            return result_box[0]
        return wrapper
    return decorator


def with_retry(max_retries=5, delay=1):
    """Retry the wrapped function on TimeoutError (max_retries=0 retries forever)."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            attempt = 0
            while max_retries == 0 or attempt < max_retries:
                try:
                    return func(*args, **kwargs)
                except TimeoutError as e:
                    last_exception = e
                    attempt += 1
                    label = f"{attempt}" if max_retries == 0 else f"{attempt}/{max_retries}"
                    print(f"Function '{func.__name__}' timed out (attempt {label}), retrying in {delay}s...")
                    time.sleep(delay)
            print(f"Function '{func.__name__}' failed after {max_retries} retries")
            raise last_exception
        return wrapper
    return decorator
