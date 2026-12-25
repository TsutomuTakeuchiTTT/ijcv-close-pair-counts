"""Marked Poisson and Thomas Cox populations on a 256-pixel square torus."""
import numpy as np
from scipy.spatial import cKDTree

BOX = 256.0
AREA = BOX**2
CLUSTER_WIDTH = 2.0
W = 1.6 * np.sqrt(8.0 * np.log(2.0))
RADIUS = .45 * W


def parameters(density, mu=0):
    density = float(density)
    mu = float(mu)
    if density <= 0 or mu < 0 or (mu != 0 and mu < 2):
        raise ValueError("Positive density and mu=0 or mu>=2 are required")
    lc = 0.0 if mu == 0 else 2 * density / mu
    kappa = 0.0 if mu == 0 else lc / mu
    return density - lc, lc, kappa


def catalog(rng, density, mu=0):
    """Return contiguous xy[N,2] and a Boolean parent-cluster membership flag."""
    lb, lc, kp = parameters(density, mu)
    nb = rng.poisson(lb * AREA)
    bg = rng.uniform(0.0, BOX, (nb, 2))
    if mu == 0:
        return np.ascontiguousarray(bg), np.zeros(nb, dtype=bool)
    np0 = rng.poisson(kp * AREA)
    parents = rng.uniform(0.0, BOX, (np0, 2))
    offspring = rng.poisson(mu, np0)
    pts = np.repeat(parents, offspring, axis=0)
    pts += rng.normal(0.0, CLUSTER_WIDTH, pts.shape)
    pts %= BOX
    xy = np.concatenate([bg, pts])
    cluster = np.arange(len(xy)) >= nb
    return np.ascontiguousarray(xy), cluster


def marks(rng, cluster, density, mu, coupled=False):
    """Flux .3 or 1.0, with marginal intensity of each mark equal to density/2."""
    cluster = np.asarray(cluster, dtype=bool)
    lb, lc, kp = parameters(density, mu)
    p = .5
    if coupled and mu:
        if lb == 0:
            raise ValueError("The coupled model requires a nonzero background")
        pbg = (.5 * density - .8 * lc) / lb
        if not 0 <= pbg <= 1:
            raise ValueError("The requested coupling has invalid probabilities")
        p = np.where(cluster, .8, pbg)
    bright = rng.random(cluster.size) < p
    return np.ascontiguousarray(np.where(bright, 1.0, .3))


def nearest(xy):
    """Periodic tree, nearest other-point indices and distances for every source."""
    xy = np.asarray(xy, dtype=float)
    tree = cKDTree(xy, boxsize=BOX)
    if len(xy) < 2:
        return tree, np.full(len(xy), -1, dtype=int), np.full(len(xy), np.inf)
    dd, jj = tree.query(xy, k=2, workers=1)
    return tree, jj[:, 1], dd[:, 1]


def eligible_pairs(jj, dd):
    """Unordered mutual-nearest pairs in the fixed [.40 W,.50 W] annulus."""
    ix = np.arange(len(jj))
    if len(jj) < 2:
        return np.empty((0, 2), dtype=np.int64), np.empty(0)
    ok = (ix < jj) & (jj[jj] == ix) & (dd >= .40 * W) & (dd <= .50 * W)
    pair = np.column_stack([ix[ok], jj[ok]])
    return np.ascontiguousarray(pair), np.ascontiguousarray(dd[ok])


def pairs(xy):
    """Return (indices[M,2], distances[M]) in pixels, one row per eligible pair."""
    _, jj, dd = nearest(xy)
    return eligible_pairs(jj, dd)


def displacement(x, origin):
    """Signed nearest-image displacement x-origin on the torus."""
    return (np.asarray(x) - origin + BOX / 2) % BOX - BOX / 2


if __name__ == '__main__':
    for density in (.04, .08):
        for mu in (0, 4, 16):
            rng = np.random.default_rng([261214310711, int(100*density), mu])
            xy, cl = catalog(rng, density, mu)
            pp, dd = pairs(xy)
            print(density, mu, len(xy), len(pp), dd.min() / W)
