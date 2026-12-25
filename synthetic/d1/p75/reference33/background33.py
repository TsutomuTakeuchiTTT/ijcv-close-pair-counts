"""Selected-field full and far-only background moments for Pilot 33.

The source partition is fixed in detector coordinates, about (0, 0). Input
catalog offsets are relative to the true pair photocenter, so the inherited
pointing offset is added before applying the radius cut. The two target
sources are already absent from ``inputs``' neighbor list. Near means r < R;
far means r >= R within the inherited 24-pixel, photocenter-relative support.

The same selected fields provide the full-background control and both far
backgrounds. Widths 0.5 and 0.75 are acquisition settings, not nodes in the
unknown PSF perturbation. Moments marginalize that perturbation and stay fixed
during fitting. Near/far dependence is measured, not assumed absent.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = Path(__file__).resolve().parent
REF32 = ROOT / "reference32"
sys.path.insert(0, str(REF32))
from background32 import WIDTHS, POPS, geometry, inputs, render, metric as _metric32

ST = ROOT / "study"
ST.mkdir(exist_ok=True)
RADII = np.array([3.0, 4.0])
LAWS = np.array(["full", "far_R3", "far_R4"])
SPLIT_ORIGIN = np.array([0.0, 0.0])
N_SLOTS = 16
N_PIXELS = 169


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_digests():
    names = [
        "background33.py",
        "reference32/background32.py",
        "reference32/background32_renderer.cpp",
        "reference32/reference31/survey31.py",
        "reference32/reference31/process31.py",
        "reference32/reference31/fit31.hpp",
        "reference32/reference31/safe31.hpp",
        "reference32/reference31/reference/image27.cpp",
    ]
    return {name: sha256(ROOT / name) for name in names}


def split_neighbors(param, offsets, neighbors, radius):
    """Return the exact complementary near/far source lists and slot counts.

    Stored neighbor coordinates remain photocenter-relative so the unchanged
    renderer can be reused. Only the radius predicate uses detector positions.
    Equality at the boundary belongs to the far part.
    """
    param = np.asarray(param, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.int32)
    neighbors = np.asarray(neighbors, dtype=np.float64)
    if radius <= 0 or param.shape != (16, 7) or offsets.shape != (17,):
        raise ValueError("Positive radius and inherited 16-slot inputs required")
    if neighbors.ndim != 2 or neighbors.shape[1] != 3:
        raise ValueError("Neighbors must have columns dx, dy, intrinsic flux")
    if offsets[0] != 0 or offsets[-1] != len(neighbors) or np.any(np.diff(offsets) < 0):
        raise ValueError("Invalid neighbor offsets")
    near_blocks, far_blocks = [], []
    near_offsets, far_offsets = [0], [0]
    counts = np.empty(N_SLOTS, dtype=np.int32)
    for s in range(N_SLOTS):
        block = neighbors[offsets[s]:offsets[s + 1]]
        detector_xy = block[:, :2] + param[s, 2:4] - SPLIT_ORIGIN
        inside = np.einsum("ij,ij->i", detector_xy, detector_xy) < radius * radius
        near_blocks.append(block[inside])
        far_blocks.append(block[~inside])
        counts[s] = int(np.count_nonzero(inside))
        near_offsets.append(near_offsets[-1] + counts[s])
        far_offsets.append(far_offsets[-1] + len(block) - counts[s])
    return (
        np.asarray(near_offsets, dtype=np.int32),
        np.ascontiguousarray(np.concatenate(near_blocks), dtype=np.float64),
        np.asarray(far_offsets, dtype=np.int32),
        np.ascontiguousarray(np.concatenate(far_blocks), dtype=np.float64),
        counts,
    )


def field(phase, trial, density_index, mu):
    """Generate all mark variants of one inherited accepted geometry."""
    g = geometry(phase, trial, density_index, mu)
    n_variant = 1 if mu == 0 else 2
    B = np.empty((n_variant, len(WIDTHS), len(LAWS), N_SLOTS, N_PIXELS))
    count_near = np.empty((n_variant, len(RADII), N_SLOTS), dtype=np.int32)
    count_full = np.empty((n_variant, N_SLOTS), dtype=np.int32)
    reconstruction = np.empty((n_variant, len(RADII), len(WIDTHS)))
    quantization = np.empty_like(reconstruction)
    branch = np.empty((n_variant, N_SLOTS), dtype=np.int8)
    delta = np.empty((n_variant, N_SLOTS))
    eta = np.empty(n_variant)
    pointing = np.empty((n_variant, N_SLOTS, 2))
    for v in range(n_variant):
        args, info, _ = inputs(phase, trial, density_index, mu, v == 1, g)
        param, mark, offsets, neighbors, noise = args
        count_full[v] = np.diff(offsets)
        branch[v], delta[v] = info["branch"], info["delta"]
        eta[v], pointing[v] = param[0, 5], param[:, 2:4]
        assert np.all(param[:, 5] == param[0, 5])
        for wi, w in enumerate(WIDTHS):
            B[v, wi, 0] = render(param, offsets, neighbors, w)
        for ri, radius in enumerate(RADII):
            noff, near, foff, far, counts = split_neighbors(param, offsets, neighbors, radius)
            count_near[v, ri] = counts
            assert np.array_equal(np.diff(noff) + np.diff(foff), count_full[v])
            for wi, w in enumerate(WIDTHS):
                nimage = render(param, noff, near, w)
                fimage = render(param, foff, far, w)
                B[v, wi, ri + 1] = fimage
                reconstruction[v, ri, wi] = np.max(np.abs(B[v, wi, 0] - nimage - fimage))
                # Raw files use float32, as in Pilot32. Near moments are later
                # formed from the exact stored full-minus-far values.
                quantization[v, ri, wi] = np.max(np.abs(
                    B[v, wi, 0].astype(np.float32).astype(np.float64)
                    - fimage.astype(np.float32).astype(np.float64) - nimage))
    assert np.isfinite(B).all() and np.all(B >= 0)
    assert np.all(count_near[:, 0] <= count_near[:, 1])
    assert reconstruction.max() < 2.e-12, reconstruction.max()
    # The far_R4 image is a source subset of far_R3. Summation roundoff is
    # allowed in this renderer-only check, not used to alter the saved values.
    assert np.max(B[:, :, 2] - B[:, :, 1]) < 2.e-12
    return dict(B=B.astype(np.float32), near_counts=count_near, full_counts=count_full,
                reconstruction_error=reconstruction, quantization_error=quantization,
                branch=branch, delta=delta, eta=eta, pointing=pointing,
                attempts=g[4], catalog_size=len(g[0]), eligible_pairs=g[5])


def chunk(key):
    phase, di, mu, first, count = key
    started = time.time()
    values = [field(phase, trial, di, mu) for trial in range(first, first + count)]
    # [field, variant, width, law, slot, pixel]. All moments are recomputed
    # in float64 from these exact stored float32 arrays.
    B = np.array([v["B"] for v in values], dtype=np.float32)
    x = B.transpose(1, 2, 3, 0, 4, 5).reshape(B.shape[1], len(WIDTHS), len(LAWS), -1, N_PIXELS).astype(np.float64)
    near = x[:, :, :1] - x[:, :, 1:]
    far = x[:, :, 1:]
    result = dict(
        B=B, sums=x.sum(-2), second=np.einsum("...ni,...nj->...ij", x, x, optimize=True),
        near_sums=near.sum(-2), near_second=np.einsum("...ni,...nj->...ij", near, near, optimize=True),
        near_far_second=np.einsum("...ni,...nj->...ij", near, far, optimize=True),
        field_mean=B.mean(-2, dtype=np.float64),
    )
    for name in ["near_counts", "full_counts", "reconstruction_error", "quantization_error",
                 "branch", "delta", "eta", "pointing", "attempts", "catalog_size", "eligible_pairs"]:
        result[name] = np.array([v[name] for v in values])
    return key, result, time.time() - started


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(".new")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temporary.replace(path)


def train(n=512, phase=401, workers=2):
    if n < 1 or workers < 1:
        raise ValueError("Positive training size and worker count required")
    if not (REF32 / "background32_renderer.so").is_file():
        raise RuntimeError("Compile the unchanged native renderer with make -C reference32")
    started = time.time()
    jobs = [(phase, di, mu, start, min(32, n - start))
            for di in range(2) for mu in [0, 4] for start in range(0, n, 32)]
    shape = (len(POPS), len(WIDTHS), len(LAWS))
    sums = np.zeros(shape + (N_PIXELS,))
    second = np.zeros(shape + (N_PIXELS, N_PIXELS))
    nshape = (len(POPS), len(WIDTHS), len(RADII))
    near_sums = np.zeros(nshape + (N_PIXELS,))
    near_second = np.zeros(nshape + (N_PIXELS, N_PIXELS))
    near_far_second = np.zeros_like(near_second)
    raw = np.empty((len(POPS), n, len(WIDTHS), len(LAWS), N_SLOTS, N_PIXELS), dtype=np.float32)
    field_mean = np.empty((len(POPS), n, len(WIDTHS), len(LAWS), N_PIXELS))
    near_counts = np.empty((len(POPS), n, len(RADII), N_SLOTS), dtype=np.int32)
    full_counts = np.empty((len(POPS), n, N_SLOTS), dtype=np.int32)
    reconstruction = np.empty((len(POPS), n, len(RADII), len(WIDTHS)))
    quantization = np.empty_like(reconstruction)
    branch = np.empty((len(POPS), n, N_SLOTS), dtype=np.int8)
    delta = np.empty((len(POPS), n, N_SLOTS))
    eta = np.empty((len(POPS), n))
    pointing = np.empty((len(POPS), n, N_SLOTS, 2))
    attempts = np.empty((len(POPS), n), dtype=np.int32)
    catalogs = np.empty_like(attempts)
    eligible = np.empty_like(attempts)
    completed = np.zeros((len(POPS), n), dtype=bool)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, values, elapsed in pool.map(chunk, jobs):
            _, di, mu, start, count = key
            sl = slice(start, start + count)
            for v in range(values["B"].shape[1]):
                p = POPS.index((di, mu, v))
                assert not completed[p, sl].any()
                completed[p, sl] = True
                sums[p] += values["sums"][v]
                second[p] += values["second"][v]
                near_sums[p] += values["near_sums"][v]
                near_second[p] += values["near_second"][v]
                near_far_second[p] += values["near_far_second"][v]
                for dest, source in [(raw, "B"), (field_mean, "field_mean"),
                                     (near_counts, "near_counts"), (full_counts, "full_counts"),
                                     (reconstruction, "reconstruction_error"), (quantization, "quantization_error"),
                                     (branch, "branch"), (delta, "delta"), (eta, "eta"), (pointing, "pointing")]:
                    dest[p, sl] = values[source][:, v]
                attempts[p, sl] = values["attempts"]
                catalogs[p, sl] = values["catalog_size"]
                eligible[p, sl] = values["eligible_pairs"]
            print("BACKGROUND33", key, "seconds", round(elapsed, 2), flush=True)
    assert completed.all()
    count = n * N_SLOTS
    mean, raw_second = sums / count, second / count
    cov = raw_second - mean[..., :, None] * mean[..., None, :]
    near_mean = near_sums / count
    near_cov = near_second / count - near_mean[..., :, None] * near_mean[..., None, :]
    near_far_cov = near_far_second / count - near_mean[..., :, None] * mean[:, :, 1:, None, :]
    pooled_mean = mean.mean(0)
    pooled_cov = raw_second.mean(0) - pooled_mean[..., :, None] * pooled_mean[..., None, :]
    pooled_near_mean = near_mean.mean(0)
    pooled_near_cov = (near_second / count).mean(0) - pooled_near_mean[..., :, None] * pooled_near_mean[..., None, :]
    pooled_near_far_cov = (near_far_second / count).mean(0) - pooled_near_mean[..., :, None] * pooled_mean[:, 1:, None, :]
    # These identities use empirical raw second moments, including variation
    # between population means. No independence is inserted into the sum.
    closure = cov[:, :, :1] - near_cov - cov[:, :, 1:] - near_far_cov - near_far_cov.swapaxes(-1, -2)
    pooled_closure = pooled_cov[:, :1] - pooled_near_cov - pooled_cov[:, 1:] - pooled_near_far_cov - pooled_near_far_cov.swapaxes(-1, -2)
    assert np.max(np.abs(closure)) < 2.e-12
    assert np.max(np.abs(pooled_closure)) < 2.e-12
    common = dict(populations=np.asarray(POPS), widths=np.asarray(WIDTHS), laws=LAWS,
                  radii=RADII, split_origin=SPLIT_ORIGIN, phase=phase, n_fields=n,
                  trial_ids=np.arange(n), split_rule=np.array("detector radius < R; equality is far"),
                  source_support=np.array("inherited 24 pixels about true photocenter"))
    model = ST / f"background33_phase{phase}.npz"
    rawpath = ST / f"background33_phase{phase}_raw.npz"
    atomic_npz(model, mean=mean, cov=cov, pooled_mean=pooled_mean, pooled_cov=pooled_cov,
               near_mean=near_mean, near_cov=near_cov, near_far_cov=near_far_cov,
               pooled_near_mean=pooled_near_mean, pooled_near_cov=pooled_near_cov,
               pooled_near_far_cov=pooled_near_far_cov, field_mean=field_mean,
               near_counts=near_counts, full_counts=full_counts,
               rejected_attempts=(attempts - 1).sum(1), reconstruction_error=reconstruction,
               quantization_error=quantization, covariance_closure_max=np.max(np.abs(closure)),
               pooled_covariance_closure_max=np.max(np.abs(pooled_closure)), **common)
    atomic_npz(rawpath, B=raw, near_counts=near_counts, full_counts=full_counts,
               branch=branch, delta=delta, true_eta=eta, pointing_offsets=pointing,
               attempts=attempts, catalog_size=catalogs, eligible_pairs=eligible,
               reconstruction_error=reconstruction, quantization_error=quantization, **common)
    report = dict(phase=phase, n_fields_per_population=n, slots_per_field=N_SLOTS,
                  populations=np.asarray(POPS).tolist(), widths=WIDTHS, laws=LAWS.tolist(),
                  radii=RADII.tolist(), split_origin=SPLIT_ORIGIN.tolist(),
                  source_sha256=source_digests(), model=model.name, raw=rawpath.name,
                  model_sha256=sha256(model), raw_sha256=sha256(rawpath),
                  exact_renderer_partition_max_abs_error=float(reconstruction.max()),
                  stored_float32_partition_max_abs_error=float(quantization.max()),
                  covariance_closure_max_abs_error=float(np.max(np.abs(closure))),
                  pooled_covariance_closure_max_abs_error=float(np.max(np.abs(pooled_closure))),
                  elapsed_seconds=time.time() - started,
                  notes=["Same selected fields for full and both far-only laws.",
                         "Equal field, slot and population weights; mixture covariance includes between-population means.",
                         "Stored near samples for moment calculations are full minus far after float32 storage.",
                         "Widths are acquisition settings; background moments marginalize the shared PSF perturbation.",
                         "The near/far source split is exact but their independence or Gaussianity is not asserted."])
    (ST / f"background33_phase{phase}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("TRAINED33", str(model), "seconds", round(report["elapsed_seconds"], 2), flush=True)
    return model


def metric(path, w, E, law="full", side=13, shrink=0.0):
    """Return a fixed, label-free metric with the Pilot32 scaling convention."""
    if law not in LAWS:
        raise ValueError(f"Unknown background law: {law}")
    result = _metric32(path, w, E, law=law, side=side, shrink=shrink)
    result["logdet"] = float(np.log(result["eigenvalues"]).sum())
    result["radius"] = None if law == "full" else float(law.removeprefix("far_R"))
    result["split_origin"] = SPLIT_ORIGIN.copy()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--phase", type=int, default=401)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    train(options.n, options.phase, options.workers)
