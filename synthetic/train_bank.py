"""Rebuild the six float32 image arrays and binary labels of development sample 801."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from run_ijcv import np, render, root, spec, verify

directory = root / "artifacts" / "training"


def generate(index):
    pop = spec["laws"][index]
    path = directory / ("phase801_%d_%d_%d.npz" % tuple(pop))
    images = np.empty((512, 16, 169), np.float32)
    delta = np.empty((512, 16), np.float64)
    for k in range(512):
        pixels, info, _ = render(801, k, index)
        images[k] = pixels
        delta[k] = info["delta"]
    assert np.isfinite(images).all() and np.isfinite(delta).all()
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, images=images, delta=delta, labels=(delta < .45).astype("u1"),
                            trial_ids=np.arange(512))
    path.with_suffix(".tmp").replace(path)
    return path.name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    verify()
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name in pool.map(generate, range(6)):
            print(name, flush=True)
