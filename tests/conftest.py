import os
import numpy as np
import pytest
import torch

from terranova.config import ArchConfig

WEIGHTS = os.environ.get("TERRANOVA_WEIGHTS")


@pytest.fixture
def tiny_cfg():
    return ArchConfig.tiny()


@pytest.fixture
def tiny_net(tiny_cfg):
    from terranova.nn.model import TerraNovaNet
    torch.manual_seed(0)
    net = TerraNovaNet(tiny_cfg).eval()
    net.set_task_ids([f"reconstruction__gridded__g{i}" for i in range(3)]
                     + [f"reconstruction__country__c{i}" for i in range(3)])
    net.set_country_codes(["ITA", "KEN", "BRA", "JPN", "OCN"])
    return net


@pytest.fixture
def coords():
    rng = np.random.default_rng(0)
    return np.column_stack([rng.uniform(-180, 180, 20), rng.uniform(-90, 90, 20)]).astype(np.float32)


needs_weights = pytest.mark.skipif(WEIGHTS is None, reason="set TERRANOVA_WEIGHTS to the export dir")
