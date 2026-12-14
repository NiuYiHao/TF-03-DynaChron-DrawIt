"""Rate-limited stage progress, including redirected CLI logs."""

import logging
from time import monotonic


def progress(items, name, total=None):
    total = len(items) if total is None else total
    log = logging.getLogger("Progress")
    start = last = monotonic()
    log.info("%s 0/%d", name, total)
    for count, item in enumerate(items, 1):
        yield item
        now = monotonic()
        if count == total or now - last >= 3:
            elapsed = now - start
            filled = 10 * count // total
            log.info("%s [%s] %d/%d %.0f%% elapsed %.1fs ETA %.1fs", name,
                     "#" * filled + "-" * (10 - filled), count, total,
                     100 * count / total, elapsed, elapsed * (total - count) / count)
            last = now
