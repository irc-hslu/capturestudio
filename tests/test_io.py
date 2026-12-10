"""The read-ahead and background-write helpers that overlap file I/O with GPU work."""
import threading
import time

import numpy as np
import pytest


def test_prefetch_is_ordered_bounded_and_closes_early():
    from utils.misc import prefetch
    results = list(prefetch(lambda x: (time.sleep(0.01 * (x % 3)), x * x)[1], range(50), num_workers=8, lookahead=4))
    assert results == [x * x for x in range(50)]

    in_flight, peak, lock = [0], [0], threading.Lock()

    def tracked(x):
        with lock:
            in_flight[0] += 1
            peak[0] = max(peak[0], in_flight[0])
        time.sleep(0.005)
        with lock:
            in_flight[0] -= 1
        return x

    for _ in prefetch(tracked, range(40), num_workers=16, lookahead=4):
        time.sleep(0.002)
    assert peak[0] <= 4

    generator = prefetch(lambda x: x, range(1000))
    next(generator)
    generator.close()


def test_background_writer_writes_everything_and_raises(tmp_path):
    from utils.misc import BackgroundWriter, PathUtils
    depths = [np.random.default_rng(i).integers(200, 5000, (48, 64)).astype(np.uint16) for i in range(30)]  # (H, W)
    with BackgroundWriter(num_workers=4, max_pending=3) as writer:
        for i, depth in enumerate(depths):
            writer.write(tmp_path / f'{i:03d}.png', depth, png_type='depth', fsync=False)
    assert len(list(tmp_path.glob('*.png'))) == 30
    assert not list(tmp_path.glob('.*.tmp'))
    assert PathUtils.read_file(tmp_path / '000.png', png_type='depth').shape == (48, 64)

    with pytest.raises(ZeroDivisionError):
        with BackgroundWriter() as writer:
            writer.submit(lambda: 1 / 0)
