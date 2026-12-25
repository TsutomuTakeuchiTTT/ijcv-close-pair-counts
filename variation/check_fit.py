"""Called in separate processes so each experiment owns its model cache."""
from pathlib import Path
import sys

import numpy as np

from check_counts import load_counts

case = sys.argv[1]
sys.path.insert(0, str(Path.cwd() / f"exp{case}"))
import run

counts = load_counts()
fast = "--fast" in sys.argv
if case == "B":
    run.prepare(fast)
    field = run.compute((0, 5))
    fits = (field["delta"][:, 1:, :] < .45).sum(-1).ravel()
    labels = ["B_" + name for name in run.plan["methods"]]
else:
    run.prep(fast)
    run.seq = [1., 0.]
    _, _, field = run.task((0, 5))
    fits = (field["delta"] < .45).sum(-1).ravel()
    labels = [f"A{pct}_{name}" for pct in (100, 0) for name in run.plan["methods"]]
assert (field["truth"] < .45).sum() == counts[case + "_truth"][0, 5]
np.testing.assert_array_equal(fits, [counts[label][0, 5] for label in labels])
print(f"Experiment {case}, trial 0, C08. Verified counts {fits.tolist()}")
