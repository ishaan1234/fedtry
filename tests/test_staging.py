"""scripts/hpg_train.sbatch with node-local staging, run outside Slurm on synthetic data."""
import csv
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_sync_run_copies_newer_files_atomically_and_drops_finished_checkpoint(tmp_path):
    src, dst = tmp_path / "local", tmp_path / "blue"
    src.mkdir()
    dst.mkdir()
    for name, text in (("train_log.csv", "a"), ("ckpt.pt", "c"), ("lock", "mine")):
        (src / name).write_text(text)
    (dst / "lock").write_text("blue lock")
    (dst / ".ckpt.pt.part").write_text("half")
    sync = ["bash", str(ROOT / "scripts/sync_run.sh"), str(src), str(dst)]
    subprocess.run(sync, check=True)
    assert (dst / "ckpt.pt").read_text() == "c" and (dst / "lock").read_text() == "blue lock"
    assert not (dst / ".ckpt.pt.part").exists()
    (src / "ckpt.pt").unlink()                         # run finished: checkpoint removed locally
    subprocess.run(sync, check=True)
    assert not (dst / "ckpt.pt").exists() and (dst / "train_log.csv").exists()


def test_job_script_stages_trains_syncs_and_skips(tmp_path):
    repo = tmp_path / "repo"
    for d in ("pflseg", "scripts"):
        shutil.copytree(ROOT / d, repo / d)
    (repo / "env/bin").mkdir(parents=True)
    (repo / "env/bin/activate").write_text("")
    (repo / "scripts/push_results.sh").write_text('echo "push: $1"\n')
    (repo / "logs").mkdir()
    data = repo / "data/fets2022_prep"
    data.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(6):
        seg = np.zeros((32, 32, 32), np.uint8)
        seg[10:20, 10:20, 10:20] = 2
        np.save(data / f"C{i}_img.npy", rng.normal(size=(4, 32, 32, 32)).astype(np.float16))
        np.save(data / f"C{i}_seg.npy", seg)
    with open(data / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "D", "H", "W"]] + [[f"C{i}", 32, 32, 32] for i in range(6)])
    (repo / "partitions/fets2022").mkdir(parents=True)
    with open(repo / "partitions/fets2022/partitioning_1.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Partition_ID", "Subject_ID"]] + [[1 + i // 3, f"C{i}"] for i in range(6)])
    (repo / "experiments").mkdir()
    (repo / "experiments/t.txt").write_text("--split fedavg --rounds 2 --val_every 1 --patch 32 --batch 2 --device cpu\n")
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(repo), SLURM_ARRAY_TASK_ID="0", SLURM_JOB_ID="11",
               SLURM_CPUS_PER_TASK="1", GRID="experiments/t.txt", SYNC_EVERY="1",
               PYTHONPATH=str(repo))
    local = tmp_path / "node_tmp"
    local.mkdir()
    env["TMPDIR"] = str(local)
    script = ["bash", str(repo / "scripts/hpg_train.sbatch")]
    r = subprocess.run(script, env=env, cwd=repo, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    run = repo / "runs/site__fedavg__f0__s0"
    assert "staged data/fets2022_prep" in r.stdout or "only" in r.stdout   # small test disks may fall back
    assert (run / "summary.json").exists() and (run / "test_cases.csv").exists()
    assert not (run / "lock").exists() and not (run / "ckpt.pt").exists()
    r = subprocess.run(script, env=dict(env, SLURM_JOB_ID="12"), cwd=repo, capture_output=True, text=True, timeout=300)
    assert "[skip]" in r.stdout
