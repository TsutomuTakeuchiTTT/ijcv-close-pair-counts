"""Render and fit the first low-density Poisson field from the primary evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from run_ijcv import MODEL, ct, fit_field, hashlib, nn, np, render, root, sha, verify


def moments():
    """Restore the exact training-only statistics used for the two fits in this test."""
    fixture = root / "fixtures" / "background401.npz"
    assert sha(fixture) == "43417e4d404cda5130ea4c787a5ed76393d85d02a10559ae5595669426239891"
    with np.load(fixture) as z:
        mean = z["mean"]
        cov = np.empty((2, 169, 169))
        i, j = np.tril_indices(169)
        cov[:, i, j] = cov[:, j, i] = z["lower"]
    if MODEL.exists():
        with np.load(MODEL) as bank:
            np.testing.assert_allclose(bank["pooled_mean"][0, :2], mean, rtol=1.e-8, atol=1.e-12)
            np.testing.assert_allclose(bank["pooled_cov"][0, :2], cov, rtol=1.e-8, atol=1.e-12)
    return dict(widths=[0.5], laws=["full", "far_R3"], pooled_mean=mean[None], pooled_cov=cov[None])


def main():
    verify()
    pixels, info, eta = render(2102, 0, 0)
    # Only redirect the working moment paths in this process. Keep the original libraries.
    ct.gls33.library()
    with TemporaryDirectory() as d:
        tmp = Path(d) / "study" / MODEL.name
        tmp.parent.mkdir()
        np.savez(tmp, **moments())
        with patch.object(ct.gls33, "ROOT", Path(d)), patch.object(ct.hybrid33, "DEFAULT_MODEL", tmp):
            result = fit_field(pixels)
    fixture = root / "fixtures" / "field2102.npz"
    assert sha(fixture) == "ade048588bf2a351e01275e66cb4c12ead606a57f020b92bc204057f0c201cdd"
    with np.load(fixture) as z:
        np.testing.assert_allclose(info["delta"], z["truth"], rtol=0, atol=1.e-12)
        np.testing.assert_allclose(eta, z["eta0"], rtol=0, atol=1.e-12)
        np.testing.assert_allclose(result["probs"], z["probs"], rtol=0, atol=1.e-8)
        for k in ("pred", "eta"):
            np.testing.assert_allclose(result[k], z[k], rtol=0, atol=1.e-5)
        np.testing.assert_array_equal(result["pred"] < 0.45, z["pred"] < 0.45)
        np.testing.assert_array_equal(result["shared"][:, 2:5], z["shared"][:, 2:5])
        np.testing.assert_array_equal(result["budget"][:, :5], z["budget"][:, :5])
        exact = hashlib.sha256(pixels.tobytes()).hexdigest() == str(z["pixel_hash"])
        print("Pixel SHA-256 matches the original compiler target:", exact)
        print("Maximum absolute separation difference:", np.abs(result["pred"] - z["pred"]).max())
        print("Passed. True count, six optical counts and two learned counts:",
              (info["delta"] < .45).sum(), (result["pred"] < .45).sum(1), nn.count(result["probs"]))


if __name__ == "__main__":
    main()
