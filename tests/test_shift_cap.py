import csv
import json

import numpy as np
import torch

from pflseg.shift import apply_intensity, apply_label, site_params


def test_intensity_shift_keeps_background():
    x = torch.zeros(1, 4, 8, 8, 8)
    x[:, :, 2:6, 2:6, 2:6] = 1.0
    p = site_params(["a"], "intensity", 0.5, 4)["a"]
    y = apply_intensity(x, p)
    assert torch.all(y[:, :, 0] == 0)
    assert torch.allclose(y[0, :, 3, 3, 3], torch.as_tensor(p[0] + p[1], dtype=torch.float32))


def test_label_shift_dilates_erodes_and_keeps_nesting():
    y = torch.zeros(1, 3, 20, 20, 20, dtype=torch.bool)
    y[:, 0, 5:15, 5:15, 5:15] = True   # WT
    y[:, 1, 7:13, 7:13, 7:13] = True   # TC inside WT
    y[:, 2, 8:12, 8:12, 8:12] = True   # ET inside TC
    big, small = apply_label(y, 2), apply_label(y, -1)
    assert big[:, 0].sum() > y[:, 0].sum() > small[:, 0].sum()
    for z in (big, small):
        assert torch.all(z[:, 1] <= z[:, 0]) and torch.all(z[:, 2] <= z[:, 1])


def test_site_params_fixed_and_spread():
    names = [f"s{i}" for i in range(23)]
    a = site_params(names, "label", 4, 4, seed=0)
    assert a == site_params(names, "label", 4, 4, seed=0)
    assert set(a.values()) <= set(range(-4, 5)) and len(set(a.values())) > 3


def test_shift_and_cap_runs(tmp_path):
    from pflseg.train import main
    d = tmp_path / "syn"
    d.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(9):
        img = rng.normal(size=(4, 32, 32, 32)).astype(np.float16)
        seg = np.zeros((32, 32, 32), np.uint8)
        seg[10:20, 10:20, 10:20] = 2
        seg[13:17, 13:17, 13:17] = 4
        np.save(d / f"C{i}_img.npy", img)
        np.save(d / f"C{i}_seg.npy", seg)
        rows.append([f"C{i}", 32, 32, 32])
    with open(d / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "D", "H", "W"]] + rows)
    with open(d / "part.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Partition_ID", "Subject_ID"]] + [[1 if i < 6 else 2, f"C{i}"] for i in range(9)])
    base = ["--data_dir", str(d), "--partition", str(d / "part.csv"), "--rounds", "1", "--patch", "32",
            "--batch", "2", "--workers", "0", "--out", str(tmp_path / "runs")]
    run = main(base + ["--split", "out_local_1", "--het", "shuffled", "--shift", "label", "--shift_strength", "2"])
    assert run.name.endswith("__label2__f0__s0")
    row = next(csv.DictReader(open(run / "test_cases.csv")))
    assert row["shift"] == "label" and row["het"] == "shuffled"
    run = main(base + ["--split", "norm_local", "--het", "shuffled", "--shift", "intensity", "--shift_strength", "0.5"])
    cfg = json.loads((run / "config.json").read_text())
    assert all("scale" in c["shift"] for c in cfg["clients"].values())
    run = main(base + ["--split", "fedavg", "--client_cap", "2", "--cap_sites", "site01"])
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["clients"]["site01"]["n_train"] == 2 and cfg["clients"]["site02"]["n_train"] >= 1
    assert "__cap2@site01" in run.name


def test_parameter_matched_norm_splits():
    from pflseg.model import build_unet
    from pflseg.splits import all_splits
    net = build_unet()
    sizes = {n: p.numel() for n, p in net.named_parameters()}
    S = all_splits()
    a = S["norm_only_stem"].local_names(sizes)
    b = S["norm_only_dec4"].local_names(sizes)
    assert sum(sizes[n] for n in a) == sum(sizes[n] for n in b) == 128
    assert not a & b
    # 25 names; on DynUNet fusion_local equals fedavg, encoder_local in_local_5, decoder_local out_local_5
    assert len({frozenset(s.local_names(sizes)) for s in S.values()}) == 22


def test_modality_seed_changes_only_the_assignment_and_name():
    from pflseg.data import assign_modalities
    from pflseg.train import parse_args, run_name
    names = [f"site{i:02d}" for i in range(1, 24)]
    assert assign_modalities(names, "site_modality", seed=1) != assign_modalities(names, "site_modality", seed=0)
    base = ["--data_dir", "x", "--partition", "y", "--split", "fedavg", "--het", "site_modality"]
    assert run_name(parse_args(base)) == "site_modality__fedavg__f0__s0"
    assert run_name(parse_args(base + ["--modality_seed", "2"])) == "site_modality__fedavg__ms2__f0__s0"
