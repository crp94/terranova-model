import os
import numpy as np
import pytest
from tests.conftest import needs_weights

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "reference.npz")


@needs_weights
def test_release_matches_original():
    from terranova import TerraNova
    ref = np.load(FIX, allow_pickle=False)
    m = TerraNova.from_pretrained(os.environ["TERRANOVA_WEIGHTS"], device="cpu")
    coords, isos = ref["coords"], [str(s) for s in ref["iso3"]]
    tol = dict(atol=1e-5, rtol=1e-4)
    for i, y in enumerate(ref["years_c"]):
        np.testing.assert_allclose(m.embed(coords=coords, year=int(y), space="spatial"), ref["spatial"][i], **tol)
        np.testing.assert_allclose(m.embed(coords=coords, year=int(y), space="spatiotemporal"), ref["spatiotemporal"][i], **tol)
        np.testing.assert_allclose(m.embed(year=int(y), space="time")[0], ref["time_c"][i], **tol)
    for i, y in enumerate(ref["years_k"]):
        np.testing.assert_allclose(m.embed(countries=isos, year=int(y), space="country"), ref["country"][i], **tol)
        np.testing.assert_allclose(m.embed(countries=isos, year=int(y), space="spatiotemporal"), ref["country_st"][i], **tol)
    for j, t in enumerate(ref["task_ids"]):
        t = str(t)
        p = m.predict(t, coords=coords, year=2015)
        np.testing.assert_allclose(np.stack([p.mu, p.nu, p.alpha, p.beta], 1), ref["nig_coord"][j], **tol)
        q = m.predict(t, countries=isos, year=2000)
        np.testing.assert_allclose(np.stack([q.mu, q.nu, q.alpha, q.beta], 1), ref["nig_country"][j], **tol)
        np.testing.assert_allclose(m.embed(space="task", task=t), ref["task_rows"][j], **tol)
    assert m.meta["config"]["provenance"]["source_sha256"] == str(ref["source_sha256"])


@needs_weights
def test_adapter_matches_original():
    from terranova import TerraNova, Adapter
    ref = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "adapter_reference.npz"))
    m = TerraNova.from_pretrained(os.environ["TERRANOVA_WEIGHTS"], device="cpu")
    ad = Adapter.fit(m, "adapt_ref", coords=ref["coords"], year=ref["years"], values=ref["values"],
                     mode="miss", rank=4, steps=int(ref["steps"]), batch_size=64, seed=int(ref["seed"]))
    np.testing.assert_allclose(ad.predict(coords=ref["query"], year=2015).mean, ref["mu"], atol=1e-4, rtol=1e-4)
