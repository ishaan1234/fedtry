"""A training task restarted by Slurm under the same job ID takes its own run lock back."""


def test_requeued_job_takes_its_own_lock_back(tmp_path, monkeypatch):
    import csv

    import numpy as np

    from pflseg.train import main, parse_args, run_name
    d = tmp_path / "syn"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        seg = np.zeros((32, 32, 32), np.uint8)
        seg[10:20, 10:20, 10:20] = 2
        np.save(d / f"C{i}_img.npy", rng.normal(size=(4, 32, 32, 32)).astype(np.float16))
        np.save(d / f"C{i}_seg.npy", seg)
    with open(d / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "D", "H", "W"]] + [[f"C{i}", 32, 32, 32] for i in range(6)])
    with open(d / "part.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Partition_ID", "Subject_ID"]] + [[1 + i // 3, f"C{i}"] for i in range(6)])
    argv = ["--data_dir", str(d), "--partition", str(d / "part.csv"), "--split", "fedavg", "--rounds", "1",
            "--patch", "32", "--batch", "2", "--workers", "0", "--out", str(tmp_path / "runs")]
    run = tmp_path / "runs" / run_name(parse_args(argv))
    run.mkdir(parents=True)
    (run / "lock").write_text("777 node1\n")
    monkeypatch.setenv("SLURM_JOB_ID", "555")
    main(argv)
    assert not (run / "summary.json").exists()           # another job's fresh lock: left alone
    monkeypatch.setenv("SLURM_JOB_ID", "777")
    main(argv)
    assert (run / "summary.json").exists()               # the same job, requeued: resumes


def test_unreadable_checkpoint_starts_the_run_over(tmp_path):
    import csv

    import numpy as np

    from pflseg.train import main, parse_args, run_name
    d = tmp_path / "syn"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        seg = np.zeros((32, 32, 32), np.uint8)
        seg[10:20, 10:20, 10:20] = 2
        np.save(d / f"C{i}_img.npy", rng.normal(size=(4, 32, 32, 32)).astype(np.float16))
        np.save(d / f"C{i}_seg.npy", seg)
    with open(d / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case_id", "D", "H", "W"]] + [[f"C{i}", 32, 32, 32] for i in range(6)])
    with open(d / "part.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Partition_ID", "Subject_ID"]] + [[1 + i // 3, f"C{i}"] for i in range(6)])
    argv = ["--data_dir", str(d), "--partition", str(d / "part.csv"), "--split", "playerfl", "--rounds", "1",
            "--patch", "32", "--batch", "2", "--workers", "0", "--out", str(tmp_path / "runs")]
    run = tmp_path / "runs" / run_name(parse_args(argv))
    run.mkdir(parents=True)
    (run / "ckpt.pt").write_bytes(b"truncated")
    (run / "playerfl.json").write_text('{"local_blocks": [')
    main(argv)
    assert (run / "summary.json").exists()
    argv[argv.index("playerfl")] = "fedavg"                      # damaged checkpoint alone
    run = tmp_path / "runs" / run_name(parse_args(argv))
    run.mkdir(parents=True)
    (run / "ckpt.pt").write_bytes(b"truncated")
    main(argv)
    assert (run / "summary.json").exists() and (run / "ckpt.bad").exists()
