"""Bounded dispatch: pause on failure without draining an entire queued batch."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def bounded_results(function, items, workers=4):
    source = iter(items)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = set()
    try:
        for _ in range(workers):
            item = next(source, None)
            if item is not None:
                pending.add(pool.submit(function, item))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            # Check every finished request before dispatching additional work.
            values = [future.result() for future in done]
            for value in values:
                yield value
            for _ in done:
                item = next(source, None)
                if item is not None:
                    pending.add(pool.submit(function, item))
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
