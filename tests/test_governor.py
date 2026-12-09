"""scripts/gpu_governor.sh against a fake Slurm (squeue/scontrol replaced by scripts)."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SQUEUE = r'''#!/usr/bin/env python3
import json, os, sys
jobs = json.load(open(os.environ["FAKE_STATE"]))
a = sys.argv[1:]; opt = {}; i = 0
while i < len(a):
    if a[i] in ("-h", "-r"): i += 1; continue
    opt[a[i]] = a[i + 1]; i += 2
out = []
for j in jobs:
    if "-A" in opt and j["acct"] != opt["-A"]: continue
    if "-u" in opt and j["user"] != opt["-u"]: continue
    if "-j" in opt and j["base"] != opt["-j"]: continue
    if "-t" in opt and j["state"] != opt["-t"]: continue
    f = opt.get("-o", "%i")
    for k, v in (("%i", j["id"]), ("%u", j["user"]), ("%q", j["qos"]), ("%r", j["reason"]),
                 ("%b", j["gres"]), ("%F", j["base"]), ("%S", j["start"])):
        f = f.replace(k, v)
    out.append(f)
print("\n".join(out))
'''

SCONTROL = r'''#!/usr/bin/env python3
import json, os, sys
p = os.environ["FAKE_STATE"]; jobs = json.load(open(p))
open(os.environ["FAKE_LOG"], "a").write(" ".join(sys.argv[1:]) + "\n")
cmd, arg = sys.argv[1], sys.argv[2]
for j in jobs:
    if cmd in ("requeue", "requeuehold") and j["id"] == arg:
        j["state"], j["reason"], j["start"] = "PENDING", ("JobHeldUser" if cmd == "requeuehold" else "BeginTime"), "N/A"
json.dump(jobs, open(p, "w"))
'''


def job(id_, base, user="me", state="RUNNING", gres="gres/gpu:b200:1", start="2026-12-08T10:00:00",
        qos="gaitor_club", reason="None"):
    return dict(id=id_, base=base, user=user, acct="gaitor_club", state=state, gres=gres, start=start,
                qos=qos, reason=reason)


def run(tmp_path, jobs, *arrays, **env):
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    for name, src in (("squeue", SQUEUE), ("scontrol", SCONTROL)):
        (b / name).write_text(src)
        (b / name).chmod(0o755)
    state, log = tmp_path / "state.json", tmp_path / "log.txt"
    state.write_text(json.dumps(jobs))
    log.write_text("")
    e = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", FAKE_STATE=str(state), FAKE_LOG=str(log), USER="me")
    e.update({"EVERY": "0", "LOOPS": "1", "COOLDOWN": "0", "STUCK_EVERY": "0", **env})
    r = subprocess.run(["bash", str(ROOT / "scripts/gpu_governor.sh"), *arrays], env=e, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    cmds = [c for c in log.read_text().splitlines() if not c.startswith("update JobId=100 Requeue")]
    return cmds, json.loads(state.read_text())


def array(n_run, n_pend, base="100"):
    return ([job(f"{base}_{i}", base, start=f"2026-12-08T{10 + i:02d}:00:00") for i in range(n_run)]
            + [job(f"{base}_{n_run + i}", base, state="PENDING", start="N/A") for i in range(n_pend)])


def test_alone_grows_to_8(tmp_path):
    cmds, _ = run(tmp_path, array(3, 20), "100")
    assert "update JobId=100 ArrayTaskThrottle=8" in cmds
    assert not any(c.startswith("requeue") for c in cmds)


def test_someone_waiting_shrinks_to_3_and_requeues_newest(tmp_path):
    jobs = array(8, 20) + [job("900", "900", user="bob", state="PENDING", reason="QOSGrpGRES", start="N/A")]
    cmds, st = run(tmp_path, jobs, "100")
    assert "update JobId=100 ArrayTaskThrottle=3" in cmds
    assert sorted(c for c in cmds if c.startswith("requeue ")) == [f"requeue 100_{i}" for i in range(3, 8)]
    assert sum(j["state"] == "RUNNING" and j["base"] == "100" for j in st) == 3


def test_others_running_gpu_counts_and_my_other_arrays_use_the_budget(tmp_path):
    jobs = array(3, 20) + array(2, 0, base="200") + [job("901", "901", user="bob")]
    cmds, _ = run(tmp_path, jobs, "100")
    assert "update JobId=100 ArrayTaskThrottle=1" in cmds          # 3 - my 2 unmanaged GPUs
    assert len([c for c in cmds if c.startswith("requeue ")]) == 2


def test_dependency_hold_and_burst_jobs_of_others_do_not_count(tmp_path):
    jobs = array(3, 20) + [job("902", "902", user="bob", state="PENDING", reason="Dependency", start="N/A"),
                           job("903", "903", user="bob", state="PENDING", qos="gaitor_club-b", reason="Priority",
                               start="N/A"),
                           job("904", "904", user="bob", gres="N/A")]          # a running CPU-only job
    cmds, _ = run(tmp_path, jobs, "100")
    assert "update JobId=100 ArrayTaskThrottle=8" in cmds


def test_no_budget_holds_pending_and_requeueholds_running(tmp_path):
    jobs = array(2, 5) + array(3, 0, base="200") + [job("900", "900", user="bob", state="PENDING",
                                                         reason="Priority", start="N/A")]
    cmds, _ = run(tmp_path, jobs, "100")
    assert "hold 100" in cmds
    assert sorted(c for c in cmds if c.startswith("requeuehold")) == ["requeuehold 100_0", "requeuehold 100_1"]
    assert not any("ArrayTaskThrottle=0" in c for c in cmds)


def test_cooldown_keeps_low_after_others_leave(tmp_path):
    cmds, _ = run(tmp_path, array(3, 20), "100", COOLDOWN="600")
    # nobody else now, and nobody seen yet: the cooldown runs from the epoch, so 8
    assert "update JobId=100 ArrayTaskThrottle=8" in cmds


def test_finished_arrays_end_the_governor(tmp_path):
    cmds, _ = run(tmp_path, [job("900", "900", user="bob")], "100", LOOPS="0")
    assert cmds == []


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


def test_my_other_array_between_tasks_keeps_its_gpu(tmp_path):
    jobs = array(6, 20) + array(1, 0, base="200") + [
        job("300_[2-4%1]", "300", state="PENDING", reason="None", start="N/A"),          # next task, about to start
        job("200_[5-9%1]", "200", state="PENDING", reason="JobArrayTaskLimit", start="N/A")]  # throttled: no
    cmds, _ = run(tmp_path, jobs, "100")
    assert "update JobId=100 ArrayTaskThrottle=6" in cmds          # 8 - 1 running - 1 about to start


def test_stuck_tasks_requeues_stalled_and_cancels_finished(tmp_path):
    import shutil
    import time
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/stuck_tasks.sh", tmp_path / "scripts/stuck_tasks.sh")
    b = tmp_path / "bin"
    b.mkdir()
    (b / "squeue").write_text("#!/bin/bash\nprintf '1001 500_1 1:00:00\\n1002 500_2 2:00:00\\n1003 500_3 0:30:00\\n'\n")
    for name in ("scontrol", "scancel"):
        (b / name).write_text(f"#!/bin/bash\necho {name} \"$@\" >> {tmp_path}/log.txt\n")
    for f in b.iterdir():
        f.chmod(0o755)
    old = time.time() - 30 * 60
    for i, (lock_age, done) in {1: (20, False), 2: (None, True), 3: (1, False)}.items():
        (tmp_path / "logs").mkdir(exist_ok=True)
        (tmp_path / "logs" / f"fedtry-train-500_{i}.out").write_text(f"task {i}: x\nrun r{i}: 5 sites\n")
        d = tmp_path / "runs" / f"r{i}"
        d.mkdir(parents=True)
        if lock_age is not None:
            (d / "lock").write_text("x")
            os.utime(d / "lock", (time.time() - lock_age * 60,) * 2)
        if done:
            (d / "summary.json").write_text("{}")
            os.utime(d / "summary.json", (old, old))
    e = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", USER="me")
    out = subprocess.run(["bash", str(tmp_path / "scripts/stuck_tasks.sh"), "--fix"], env=e, capture_output=True,
                         text=True, timeout=60).stdout
    log = (tmp_path / "log.txt").read_text().splitlines()
    assert "500_1 (1001)" in out and "500_2 (1002)" in out and "500_3" not in out
    assert "scontrol requeue 1001" in log and "scancel 1002" in log
    assert not any("1003" in line for line in log)
