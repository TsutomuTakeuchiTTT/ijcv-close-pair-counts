"""Use the same native simulation and estimation code as the primary study."""
import hashlib
import json
import sys
from pathlib import Path

synthetic = Path(__file__).resolve().parents[1] / "synthetic"
code = synthetic / "d1" / "p75"
sys.path.insert(0, str(code))
import survey34 as sv
import controls34 as ct

spec = json.loads((synthetic / "SC_D1.json").read_text())
cfg = spec["fit_config"]
assert spec["seed"] == sv.SEED
assert spec["laws"] == [list(law) for law in sv.POPS]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
