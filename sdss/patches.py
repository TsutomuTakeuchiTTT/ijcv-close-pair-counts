"""Build the 19 x 81 patch bank from the pinned SDSS FITS cutouts."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE / "fields.csv").open(encoding="utf-8", newline="") as stream:
    FIELDS = list(csv.DictReader(stream))
SOURCE = "lewisfish/PawlikMorph-LSST"
REVISION = "f6e57d44b7824828f15dafd4b33b093c5f069bb9"
BANK_HASH = "a32eb544c80f15a028d41948c05906c6e2a6b64f33e9b2a2f70ad9c516d52f81"
SCALE = 5.930408874022408


def verify(x, ids, runs):
    if (list(ids) != [r["id"] for r in FIELDS] or
            list(runs) != [int(r["run"]) for r in FIELDS] or
            x.dtype.kind != "u" or x.dtype.itemsize != 2 or
            x.shape != (19, 81, 25, 25) or
            sha256(x.astype("<u2").tobytes()).hexdigest() != BANK_HASH):
        raise ValueError("Patch contents or cutout order differ from the study.")
    return x


def read_bank(path):
    with np.load(path, allow_pickle=False) as z:
        return verify(z["x"], z["name"], z["run"])


def split():
    groups = dict(A=[], B=[], C=[])
    for run in (756, 2141):
        ordered = sorted((r["id"], i) for i, r in enumerate(FIELDS) if int(r["run"]) == run)
        for k, (_, i) in enumerate(ordered):
            groups["ABC"[k % 3]].append(i)
    if sorted(sum(groups.values(), [])) != list(range(19)):
        raise ValueError("Unexpected field assignments.")
    return groups


def read_frame(raw, row):
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Unexpected FITS content for {row['id']}")
    frame = np.frombuffer(raw, offset=int(row["offset"]), dtype=">f4",
                          count=231 ** 2).reshape(231, 231)
    if not np.isfinite(frame).all() or not np.array_equal(frame, frame.astype("uint16")):
        raise ValueError("Invalid DN in pinned cutout.")
    return frame[3:228, 3:228].astype("uint16").reshape(
        9, 25, 9, 25).transpose(0, 2, 1, 3).reshape(81, 25, 25)


def normalize(x):
    y, z = np.mgrid[-12:13, -12:13]
    ring = np.maximum(abs(y), abs(z)) >= 9
    raw = x.astype(np.float64)
    med = np.median(raw[..., ring], axis=-1)
    return ((raw[..., 6:19, 6:19] - med[..., None, None]) / SCALE).reshape(*x.shape[:-2], 169)


def build(directory, fetch):
    directory.mkdir(parents=True, exist_ok=True)
    patches = []
    for row in FIELDS:
        path = directory / (row["id"] + "r.fits")
        if path.is_file():
            raw = path.read_bytes()
        elif fetch:
            prefix = f"https://github.com/{SOURCE}/blob/{REVISION}/sample/"
            if not row["url"].startswith(prefix):
                raise ValueError("Unexpected source revision.")
            url = f"https://raw.githubusercontent.com/{SOURCE}/{REVISION}/sample/" + row["url"][len(prefix):]
            with urlopen(url, timeout=60) as response:
                raw = response.read(1_000_000)
        else:
            raise FileNotFoundError(f"Missing {path}. Use --fetch to download the sample.")
        patches.append(read_frame(raw, row))
        if not path.exists():
            path.write_bytes(raw)
    names = [r["id"] for r in FIELDS]
    runs = [int(r["run"]) for r in FIELDS]
    x = verify(np.stack(patches), names, runs)
    np.savez_compressed(directory / "patches.npz", x=x, name=names, run=runs)
    print("Verified 19 FITS files and all 1,539 ordered patches.", directory / "patches.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("work/sdss"))
    p.add_argument("--fetch", action="store_true", help="Fetch missing originals from the pinned tree.")
    args = p.parse_args()
    build(args.directory, args.fetch)
