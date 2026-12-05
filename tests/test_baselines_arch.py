"""Baselines (PLayer-FL, FedProx, Ditto, FedRep-style, centralized), the network
controls (SegResNet, batch norm, late fusion) and the size-experiment controls."""
import csv
import json

import numpy as np
import pytest
import torch

from pflseg.model import (block_of, build_model, is_norm_param, model_label, norm_state_names,
                          state_tensors)
from pflseg.splits import all_splits

CONFIGS = [("dynunet", "instance", "early"), ("dynunet", "batch", "early"), ("segresnet", "instance", "early"),
           ("segresnet", "batch", "early"), ("dynunet", "instance", "late"), ("dynunet", "batch", "late")]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_every_network_maps_onto_blocks(cfg):
    net = build_model(4, 3, *cfg)
    st = state_tensors(net)
    assert all(block_of(n) for n in st)                         # every tensor has a block
    assert {n for n in st if is_norm_param(n)} == set(norm_state_names(net)) & set(st)
    blocks = {block_of(n) for n in st}
    assert blocks >= {"stem", "enc1", "enc2", "enc3", "bottleneck", "dec1", "dec2", "dec3", "dec4", "head"}
    assert ("fusion" in blocks) == (cfg[2] == "late")


def test_fedbn_keeps_running_statistics_local():
    net = build_model(4, 3, "segresnet", "batch")
    st, norms = list(state_tensors(net)), norm_state_names(net)
    S = all_splits()
    loc = S["norm_local"].local_names(st, norms)
    assert any(n.endswith("running_mean") for n in loc) and any(n.endswith("running_var") for n in loc)
    assert not any("running" in n for n in S["norm_local"].shared_names(st, norms))
    assert any("running" in n for n in S["fedavg"].shared_names(st, norms))   # FedAvg averages them
    assert not any("num_batches_tracked" in n for n in st)


def test_late_fusion_matches_early_size_and_ignores_absent_sequences():
    early, late = build_model(4, 3), build_model(4, 3, fusion="late")
    n_e = sum(p.numel() for p in early.parameters())
    n_l = sum(p.numel() for p in late.parameters())
    assert abs(n_l - n_e) / n_e < 0.01
    torch.manual_seed(0)
    late.eval()
    x = torch.randn(1, 4, 32, 32, 32)
    x[:, 3] = 0                                                  # sequence 4 missing
    with torch.no_grad():
        y0 = late(x)
        for p in late.input_block[3].parameters():
            p.add_(1.0)                                          # its encoder must not matter
        y1 = late(x)
    assert torch.allclose(y0, y1)
    assert late(torch.zeros(1, 4, 32, 32, 32)).shape == (1, 3, 32, 32, 32)  # empty window


def test_prefix_space_and_names():
    S = all_splits()
    blocks = ("stem", "enc1", "enc2", "enc3", "bottleneck", "dec1", "dec2", "dec3", "dec4", "head")
    for k in range(1, 10):
        assert S[f"out_local_{k}"].local_blocks == frozenset(blocks[10 - k:])
    from pflseg.train import parse_args, run_name
    base = ["--data_dir", "x", "--partition", "y", "--split", "fedavg"]
    assert run_name(parse_args(base)) == "site__fedavg__f0__s0"
    assert run_name(parse_args(base + ["--arch", "segresnet", "--norm", "batch"])) == "segresnet-bn__site__fedavg__f0__s0"
    assert run_name(parse_args(base + ["--fusion", "late"])) == "dynunet-late__site__fedavg__f0__s0"
    assert run_name(parse_args(base + ["--norm", "batch"])) == "dynunet-bn__site__fedavg__f0__s0"
    assert run_name(parse_args(base + ["--algo", "ditto", "--prox_mu", "0.1"])) == "site__ditto0.1__f0__s0"
    assert run_name(parse_args(base + ["--algo", "centralized", "--finetune_epochs", "30"])) == \
        "site__centralized+ft30__f0__s0"
    assert run_name(parse_args(base + ["--algo", "fedprox"])) == "site__fedprox0.01__f0__s0"
    assert run_name(parse_args(["--data_dir", "x", "--partition", "y", "--split", "out_local_1", "--alternate"])) \
        == "site__out_local_1+alt__f0__s0"
    assert run_name(parse_args(base + ["--client_cap", "5", "--cap_sites", "site01", "--cap_control", "both"])) \
        == "site__fedavg__cap5@site01~both__f0__s0"
    assert model_label() == ""


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(12):
        img = rng.normal(size=(4, 32, 32, 32)).astype(np.float16)
        seg = np.zeros((32, 32, 32), np.uint8)
        seg[10:20, 10:20, 10:20] = 2
        seg[13:17, 13:17, 13:17] = 4
        img[:, seg > 0] += 2
        np.save(d / f"C{i}_img.npy", img)
        np.save(d / f"C{i}_seg.npy", seg)
        rows.append([f"C{i}", 32, 32, 32])
    with open(d / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "D", "H", "W"]] + rows)
    with open(d / "part.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Partition_ID", "Subject_ID"]]
                                + [[1 if i < 8 else 2, f"C{i}"] for i in range(12)])
    return d


def _run(data, tmp_path, *extra):
    from pflseg.train import main
    run = main(["--data_dir", str(data), "--partition", str(data / "part.csv"), "--rounds", "2",
                "--val_every", "1", "--patch", "32", "--batch", "2", "--workers", "0",
                "--out", str(tmp_path), *extra])
    rows = list(csv.DictReader(open(run / "test_cases.csv")))
    assert rows and all(0.0 <= float(r["dice_mean"]) <= 1.0 for r in rows)
    return run, rows, json.loads((run / "config.json").read_text())


@pytest.mark.parametrize("extra,method", [
    (["--split", "fedavg", "--algo", "fedprox", "--prox_mu", "0.1"], "fedprox0.1"),
    (["--split", "fedavg", "--algo", "ditto", "--prox_mu", "0.1"], "ditto0.1"),
    (["--split", "out_local_1", "--alternate"], "out_local_1+alt"),
    (["--split", "fedavg", "--algo", "centralized", "--het", "site_modality"], "centralized"),
    (["--split", "norm_local", "--arch", "segresnet", "--norm", "batch"], "norm_local"),
    (["--split", "fusion_local", "--fusion", "late", "--het", "site_modality"], "fusion_local"),
    (["--split", "in_local_1", "--norm", "batch", "--fusion", "late", "--het", "modality"], "in_local_1"),
])
def test_methods_run(data, tmp_path, extra, method):
    run, rows, cfg = _run(data, tmp_path, *extra)
    assert {r["method"] for r in rows} == {method}
    assert rows[0]["model"] == cfg["model"]


def test_playerfl_chooses_a_prefix(data, tmp_path):
    run, rows, cfg = _run(data, tmp_path, "--split", "playerfl", "--het", "site_modality")
    sel = json.loads((run / "playerfl.json").read_text())
    order = list(sel["cumulative"])
    loc = sel["local_blocks"]
    assert loc == order[len(order) - len(loc):]                  # a suffix is local: prefix federated
    assert set(sel["choice_by_threshold"]) == {"1.5", "2.0", "3.0", "5.0"}
    assert cfg["playerfl"]["last_shared_block"] == sel["last_shared_block"]
    assert rows[0]["method"] == "playerfl"


def test_cap_controls(data, tmp_path):
    base = ["--split", "fedavg", "--client_cap", "2", "--cap_sites", "site01", "--rounds", "1"]
    _, _, c0 = _run(data, tmp_path, *base)
    _, rows, c1 = _run(data, tmp_path, *base, "--cap_control", "both")
    s0, s1 = c0["clients"]["site01"], c1["clients"]["site01"]
    assert s0["n_train"] == s1["n_train"] == 2 and s1["n_train_uncapped"] > 2
    assert s0["weight"] == 2 and s1["weight"] == s1["n_train_uncapped"]
    assert s0["steps_per_epoch"] == 1 and s1["steps_per_epoch"] == -(-s1["n_train_uncapped"] // 2)
    assert c1["clients"]["site02"] == {**c0["clients"]["site02"]}
    assert rows[0]["cap_control"] == "both"
