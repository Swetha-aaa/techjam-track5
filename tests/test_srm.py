import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from srm import SRMBranch


def test_srm_branch_output_shape():
    branch = SRMBranch(feat_dim=128)
    x = torch.rand(4, 3, 64, 64)
    out = branch(x)
    assert out.shape == (4, 128)


def test_srm_branch_no_nans():
    branch = SRMBranch(feat_dim=128)
    x = torch.rand(2, 3, 32, 32)
    out = branch(x)
    assert not torch.isnan(out).any()
