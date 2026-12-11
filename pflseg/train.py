"""Federated training with partial sharing, then per-site testing.

One run = one split x one heterogeneity setting x one fold. Each site ends with
its own model: the shared blocks from the server plus its own local blocks,
taken from the round where its validation Dice was best. Optionally each site
then fine-tunes the whole model locally (the "+ft" baseline).

    python -m pflseg.train --data_dir data/fets2022_prep \
        --partition partitions/fets2022/partitioning_1.csv \
        --split decoder_local --het site --fold 0

Outputs in runs/<run name>/: config.json, train_log.csv, val_log.csv,
test_cases.csv (per case, per region Dice and HD95) and summary.json.
Interrupted runs resume from runs/<run name>/ckpt.pt.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceLoss
from torch.utils.data import DataLoader

from .data import (PatchDataset, RoundBatches, VolumeCache, cache_by_default,
                   assign_modalities, augment, cap_training, channel_mask,
                   labels_to_regions, load_index, make_clients, split_folds)
from .datasets import get as get_dataset
from .evaluate import dice_scores, hd95_scores, predict_regions
from .shift import apply_intensity, apply_label, site_params
from .model import ALL_BLOCKS, block_of, build_model, model_label, norm_state_names, state_tensors
from .splits import Split, all_splits


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="brats", choices=["brats", "hecktor", "kits", "isles"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--partition", required=True)
    ap.add_argument("--split", required=True, choices=sorted(all_splits()) + ["playerfl"],
                    help="playerfl: choose a prefix split with PLayer-FL's one-epoch rule")
    ap.add_argument("--algo", default="split", choices=["split", "fedprox", "ditto", "centralized"],
                    help="split: partial sharing; fedprox: proximal term on shared weights; "
                         "ditto: FedAvg global model plus a personal model per client; "
                         "centralized: one model trained on the pooled data (reference, --split fedavg)")
    ap.add_argument("--arch", default="dynunet", choices=["dynunet", "segresnet"])
    ap.add_argument("--norm", default="instance", choices=["instance", "batch"])
    ap.add_argument("--fusion", default="early", choices=["early", "late"],
                    help="early: sequences stacked at the input; late: one encoder per sequence")
    ap.add_argument("--prox_mu", type=float, default=0.01, help="FedProx mu or Ditto lambda")
    ap.add_argument("--alternate", action="store_true",
                    help="FedRep-style: train local weights (shared frozen), then shared (local frozen)")
    ap.add_argument("--alt_local_epochs", type=int, default=1,
                    help="epochs on the local weights per round when --alternate")
    ap.add_argument("--playerfl_t", type=float, default=2.0,
                    help="PLayer-FL threshold on the cumulative-sensitivity ratio")
    ap.add_argument("--het", default="site", choices=["site", "modality", "site_modality", "shuffled"])
    ap.add_argument("--shift", default="none", choices=["none", "intensity", "label"],
                    help="inject hospital-specific heterogeneity (see pflseg/shift.py)")
    ap.add_argument("--shift_strength", type=float, default=0.0)
    ap.add_argument("--cap_sites", default="",
                    help="comma-separated sites that --client_cap applies to (default: all)")
    ap.add_argument("--cap_control", default="none", choices=["none", "steps", "weight", "both"],
                    help="capped sites keep their uncapped number of SGD steps per epoch (steps), "
                         "their uncapped aggregation weight (weight), or both")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--data_seed", type=int, default=0,
                    help="seed for folds, random partitions and modality assignment")
    ap.add_argument("--modality_seed", type=int, default=-1,
                    help="seed for which client holds which sequences only (default: --data_seed)")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--local_epochs", type=int, default=1, help="passes over local data per round")
    ap.add_argument("--fg_prob", type=float, default=0.0,
                    help="share of training patches centred on a labelled structure")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lr_decay", type=float, default=0.995, help="per round")
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=12.0)
    ap.add_argument("--val_every", type=int, default=10)
    ap.add_argument("--val_overlap", type=float, default=0.25)
    ap.add_argument("--test_overlap", type=float, default=0.5)
    ap.add_argument("--finetune_epochs", type=int, default=0)
    ap.add_argument("--finetune_lr", type=float, default=1e-3)
    ap.add_argument("--client_cap", type=int, default=0,
                    help="cap on training cases per site (0 = no cap)")
    ap.add_argument("--min_cases", type=int, default=0,
                    help="drop sites with fewer cases than this")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    ap.add_argument("--no_hd95", action="store_true")
    ap.add_argument("--cache", choices=["auto", "on", "off"], default="auto",
                    help="keep validation/test volumes in RAM; auto = off under SLURM below 24 GB")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    return ap.parse_args(argv)


LOCK_STALE = 1800  # seconds


def method_name(a) -> str:
    """Method label without fine-tuning: the split, or the algorithm for FedProx/Ditto."""
    if a.algo == "centralized":
        m = "centralized"
    elif a.algo == "fedprox":
        m = f"fedprox{a.prox_mu:g}" + ("" if a.split == "fedavg" else f"@{a.split}")
    elif a.algo == "ditto":
        m = f"ditto{a.prox_mu:g}"
    else:
        m = a.split
    if a.alternate:
        m += "+alt" + (f"{a.alt_local_epochs}" if a.alt_local_epochs != 1 else "")
    if a.split == "playerfl" and a.playerfl_t != 2.0:
        m += f"t{a.playerfl_t:g}"
    return m


def run_name(a) -> str:
    m = method_name(a) + (f"+ft{a.finetune_epochs}" if a.finetune_epochs else "")
    cap = f"__cap{a.client_cap}" if a.client_cap else ""
    if a.client_cap and a.cap_sites:
        cap += "@" + "+".join(s.strip() for s in a.cap_sites.split(","))
    if a.client_cap and a.cap_control != "none":
        cap += f"~{a.cap_control}"
    if a.shift != "none":
        cap += f"__{a.shift}{a.shift_strength:g}"
    if a.modality_seed >= 0 and a.modality_seed != a.data_seed:
        cap += f"__ms{a.modality_seed}"
    tag = f"__{a.tag}" if a.tag else ""
    ds = "" if a.dataset == "brats" else f"{a.dataset}__"
    ml = model_label(a.arch, a.norm, a.fusion)
    ds += f"{ml}__" if ml else ""
    return f"{ds}{a.het}__{m}{cap}__f{a.fold}__s{a.seed}{tag}"


def _append(path: Path, row: dict):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv=None):
    a = parse_args(argv)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                       if a.device == "auto" else a.device)
    amp = a.amp == "bf16" and dev.type == "cuda"
    torch.backends.cudnn.benchmark = dev.type == "cuda"
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    run_dir = Path(a.out) / run_name(a)
    if (run_dir / "summary.json").exists():
        print(f"[skip] {run_dir} already finished")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    # Refuse to run if another job is working on this run right now. The lock is
    # refreshed every step; one untouched for LOCK_STALE seconds is from a dead job.
    # A job requeued by Slurm keeps its job ID and takes its own lock back.
    lock = run_dir / "lock"
    if lock.exists() and time.time() - lock.stat().st_mtime < LOCK_STALE:
        owner = (lock.read_text().split() or [""])[0]
        if not (os.environ.get("SLURM_JOB_ID") and owner == os.environ["SLURM_JOB_ID"]):
            print(f"[busy] {run_dir} is being run by another job ({lock.read_text().strip()})")
            return run_dir
        print(f"[requeued] {run_dir}: resuming this job's own run")
    lock.write_text(f"{os.environ.get('SLURM_JOB_ID', 'local')} {os.uname().nodename}\n")

    def touch():
        os.utime(lock)

    # ---------------------------------------------------------------- setup
    index = load_index(a.data_dir)
    clients = make_clients(a.partition, index, a.het, seed=a.data_seed)
    if a.min_cases:
        clients = {k: v for k, v in clients.items() if len(v) >= a.min_cases}
    splits = split_folds(clients, a.fold, a.n_folds, seed=a.data_seed)
    n_full = {k: len(s.train) for k, s in splits.items()}   # before any cap
    cap_training(splits, a.client_cap, seed=a.data_seed,
                 sites={s.strip() for s in a.cap_sites.split(",") if s.strip()} or None)
    splits = {k: s for k, s in splits.items() if s.train}
    names = list(splits)
    spec = get_dataset(a.dataset)
    MODALITIES, REGIONS, nch = spec.channels, spec.regions, len(spec.channels)
    meta = Path(a.data_dir) / "meta.json"
    spacing_mm = float(json.loads(meta.read_text()).get("spacing_mm", spec.spacing_mm)) if meta.exists() \
        else spec.spacing_mm
    if nch == 1 and a.het != "site":
        raise SystemExit(f"{a.dataset} has a single input channel: only --het site applies")
    mod_seed = a.data_seed if a.modality_seed < 0 else a.modality_seed
    mods = assign_modalities(names, a.het, seed=mod_seed, n_channels=nch)
    masks = {k: channel_mask(mods[k], dev, nch) for k in names}
    shift = site_params(names, a.shift, a.shift_strength, nch, seed=a.data_seed)
    x_shift = {k: shift[k] if a.shift == "intensity" else None for k in names}
    y_shift = {k: shift[k] if a.shift == "label" else 0 for k in names}
    ctl_w, ctl_s = a.cap_control in ("weight", "both"), a.cap_control in ("steps", "both")
    weights = {k: float(n_full[k] if ctl_w else len(splits[k].train)) for k in names}
    if a.algo in ("ditto", "centralized") and a.split != "fedavg":
        raise SystemExit(f"{a.algo} trains one global model: use --split fedavg")
    if a.fusion == "late" and nch == 1:
        raise SystemExit("late fusion needs more than one input channel")
    split = all_splits().get(a.split)  # None for playerfl: chosen after one epoch below

    cfg = dict(vars(a), run_name=run_name(a), device=str(dev),
               model=model_label(a.arch, a.norm, a.fusion) or "dynunet",
               clients={k: dict(n_train=len(s.train), n_train_uncapped=n_full[k], weight=weights[k],
                                steps_per_epoch=-(-(n_full[k] if ctl_s else len(s.train)) // a.batch),
                                n_val=len(s.val), n_test=len(s.test),
                                modalities=[MODALITIES[i] for i in mods[k]],
                                shift=None if shift[k] is None else
                                (shift[k] if isinstance(shift[k], int) else
                                 {"scale": [round(float(v), 4) for v in shift[k][0]],
                                  "offset": [round(float(v), 4) for v in shift[k][1]]}))
                        for k, s in splits.items()})
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"run {run_dir.name}: {len(names)} sites, "
          f"{sum(len(s.train) for s in splits.values())} train / "
          f"{sum(len(s.val) for s in splits.values())} val / "
          f"{sum(len(s.test) for s in splits.values())} test cases, device {dev}")

    if not a.no_hd95:   # load the HD95 code now (it imports lazily), not mid-run from shared storage
        try:
            hd95_scores(torch.ones(1, 8, 8, 8, dtype=torch.bool), torch.ones(1, 8, 8, 8, dtype=torch.bool))
        except Exception:
            pass
    net = build_model(nch, len(REGIONS), a.arch, a.norm, a.fusion).to(dev)
    params = dict(net.named_parameters())        # trainable weights
    live = state_tensors(net)                     # weights + batch-norm running statistics
    pnames = list(params)
    snames = list(live)
    norm_names = norm_state_names(net)
    init = {n: t_.detach().clone() for n, t_ in live.items()}
    print(f"model {cfg['model']}: {sum(q.numel() for q in params.values()) / 1e6:.1f}M parameters, "
          f"{len(snames) - len(pnames)} running-statistics buffers")

    train_cases = sorted({c for s in splits.values() for c in s.train})
    pos = {c: i for i, c in enumerate(train_cases)}
    sampler = RoundBatches()
    loader = DataLoader(PatchDataset(a.data_dir, train_cases, a.patch, fg_prob=a.fg_prob), batch_sampler=sampler,
                        num_workers=a.workers, persistent_workers=a.workers > 0,
                        pin_memory=dev.type == "cuda",
                        prefetch_factor=4 if a.workers > 0 else None)
    use_cache = {"on": True, "off": False}.get(a.cache, cache_by_default())
    cache = VolumeCache(a.data_dir, enabled=use_cache)
    dice_loss = DiceLoss(sigmoid=True, smooth_nr=1.0, smooth_dr=1.0)
    bce = torch.nn.BCEWithLogitsLoss()

    def load_model(full: dict):
        with torch.no_grad():
            for n, p in live.items():
                p.copy_(full[n])

    def snapshot() -> dict:
        return {n: p.detach().clone() for n, p in live.items()}

    def site_model(k) -> dict:
        if a.algo == "ditto":
            return personal[k]
        m = dict(global_shared)
        m.update(client_local[k])
        return m

    def epoch_plan(k, epochs: int = 1) -> list[tuple[str, list[int]]]:
        out = []
        for _ in range(epochs):
            idx = [pos[c] for c in splits[k].train]
            random.shuffle(idx)
            if ctl_s and n_full[k] > len(idx):   # capped site: as many steps as uncapped
                more = []
                while len(idx) + len(more) < n_full[k]:
                    nxt = [pos[c] for c in splits[k].train]
                    random.shuffle(nxt)
                    more += nxt
                idx = (idx + more)[:n_full[k]]
            out += [(k, idx[i:i + a.batch]) for i in range(0, len(idx), a.batch)]
        return out

    def run_plan(plan, lr, on_end, prox=None, continuous=False):
        """Train through a schedule of (site, batch[, phase]) in order; returns mean loss.

        phase "all" trains every weight, "local" only the client's local weights,
        "shared" only the shared ones (FedRep-style alternation). prox = (ref(k), mu)
        adds mu/2 * ||w - ref||^2 over the weights in ref(k) (FedProx, Ditto).
        continuous: one model throughout, batches from any site (centralized training);
        on_end is called once, with the last site.
        """
        sampler.batches = [it[1] for it in plan]
        owners = [(it[0], it[2] if len(it) > 2 else "all") for it in plan]
        losses, cur, cur_phase, opt, ref = [], None, None, None, None
        net.train()
        for (x, y), (k, phase) in zip(loader, owners):
            if continuous and cur is not None:
                cur = k
            elif k != cur or phase != cur_phase:
                if k != cur:
                    if cur is not None:
                        on_end(cur)
                    load_model(start_of[k])
                    ref = ({n: t.detach() for n, t in prox[0](k).items() if n in params}
                           if prox else None)
                cur, cur_phase = k, phase
                train_set = set(pnames) if phase == "all" else \
                    set(local if phase == "local" else shared) & set(pnames)
                for n, q in net.named_parameters():
                    q.requires_grad_(n in train_set)
                opt = torch.optim.SGD([q for n, q in net.named_parameters() if n in train_set], lr=lr,
                                      momentum=a.momentum, nesterov=a.momentum > 0, weight_decay=a.wd)
            x = apply_intensity(x.to(dev, non_blocking=True).float(), x_shift[k])
            y = apply_label(labels_to_regions(y.to(dev, non_blocking=True), a.dataset).float(), y_shift[k])
            x, y = augment(x, y)
            x = x * masks[k]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = net(x)
            loss = dice_loss(logits.float(), y) + bce(logits.float(), y)
            if ref:
                loss = loss + prox[1] / 2 * sum(((params[n] - r_) ** 2).sum() for n, r_ in ref.items()
                                               if params[n].requires_grad)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
            opt.step()
            losses.append(loss.item())
            touch()
        if cur is not None:
            on_end(cur)
        for q in net.parameters():
            q.requires_grad_(True)
        return float(np.mean(losses)) if losses else float("nan")

    def evaluate_cases(k, model: dict, cases, overlap, with_hd):
        load_model(model)
        rows = []
        for c in cases:
            touch()
            img, seg = cache.get(c)
            x = apply_intensity(torch.from_numpy(img).to(dev).float()[None], x_shift[k]) * masks[k]
            gt = apply_label(labels_to_regions(torch.from_numpy(seg).to(dev)[None], a.dataset), y_shift[k])[0]
            pred = predict_regions(net, x, a.patch, overlap, amp)
            d = dice_scores(pred, gt)
            h = hd95_scores(pred, gt, spacing_mm) if with_hd else [float("nan")] * len(REGIONS)
            rows.append((c, d, h))
        return rows

    def val_score(k, model) -> float | None:
        if not splits[k].val:
            return None
        rows = evaluate_cases(k, model, splits[k].val, a.val_overlap, False)
        return float(np.mean([np.mean(d) for _, d, _ in rows]))

    # ---------------------------------------------------------------- PLayer-FL split choice
    if a.split == "playerfl":
        sel_path = run_dir / "playerfl.json"
        sel = None
        if sel_path.exists():                      # resumed run: keep the original choice
            try:
                sel = json.loads(sel_path.read_text())
            except ValueError:                     # damaged: choose again, and drop the checkpoint built on it
                print("[warn] unreadable playerfl.json; choosing again and starting the run over")
                sel_path.unlink()
                (run_dir / "ckpt.pt").unlink(missing_ok=True)
        if sel is None:
            shared, local = list(pnames), []       # one epoch of independent local training
            order = [b for b in ALL_BLOCKS if any(block_of(n) == b for n in pnames)]
            imp_sum = {b: 0.0 for b in order}
            numel = {b: 0 for b in order}
            for n in pnames:
                numel[block_of(n)] += params[n].numel()
            for k in names:
                start_of = {k: dict(init)}
                run_plan(epoch_plan(k, 1), a.lr, lambda kk: None)
                # gradient on random training batches at the one-epoch weights (PLayer-FL)
                idx = [pos[c] for c in splits[k].train]
                sampler.batches = [random.sample(idx, min(a.batch, len(idx))) for _ in range(4)]
                net.train()
                net.zero_grad(set_to_none=True)
                for x, y in loader:
                    x = apply_intensity(x.to(dev).float(), x_shift[k]) * masks[k]
                    y = apply_label(labels_to_regions(y.to(dev), a.dataset).float(), y_shift[k])
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                        logits = net(x)
                    (dice_loss(logits.float(), y) + bce(logits.float(), y)).backward()
                for n, q in net.named_parameters():
                    if q.grad is not None:
                        imp_sum[block_of(n)] += float((q.detach() * q.grad).pow(2).sum()) / numel[block_of(n)]
            # cumulative sensitivity in forward order; first jump by more than a factor t
            cum = np.cumsum([imp_sum[b] / max(imp_sum[order[0]], 1e-30) for b in order])

            def choose(t_):
                for i in range(len(order) - 1):
                    if cum[i + 1] / cum[i] > t_:
                        return i
                return len(order) - 1
            p_ = choose(a.playerfl_t)
            sel = dict(importance={b: imp_sum[b] for b in order}, cumulative=dict(zip(order, cum.tolist())),
                       threshold=a.playerfl_t, last_shared_block=order[p_], local_blocks=list(order[p_ + 1:]),
                       choice_by_threshold={str(t_): order[choose(t_)] for t_ in (1.5, 2.0, 3.0, 5.0)})
            sel_path.write_text(json.dumps(sel, indent=2))
        split = Split("playerfl", local_blocks=frozenset(sel["local_blocks"]))
        cfg["playerfl"] = sel
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"PLayer-FL: share up to {sel['last_shared_block']}, local {sel['local_blocks']}")

    shared = sorted(split.shared_names(snames, norm_names))
    local = sorted(split.local_names(snames, norm_names))
    print(f"split {a.split}: {len(shared)} shared tensors, {len(local)} local tensors")

    # ---------------------------------------------------------------- state
    global_shared = {n: init[n].clone() for n in shared}
    client_local = {k: {n: init[n].clone() for n in local} for k in names}
    personal = {k: {n: init[n].clone() for n in snames} for k in names} if a.algo == "ditto" else {}
    best = {k: None for k in names}
    best_score = {k: -1.0 for k in names}
    best_round = {k: -1 for k in names}
    start_round = 0
    ckpt = run_dir / "ckpt.pt"
    st = None
    if ckpt.exists():
        try:
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
        except Exception as e:  # e.g. cut off by a storage outage: start this run over
            print(f"[warn] unreadable checkpoint ({type(e).__name__}: {e}); starting the run over")
            os.replace(ckpt, ckpt.with_suffix(".bad"))
    if st is not None:
        start_round = st["round"]
        global_shared = {n: t.to(dev) for n, t in st["global_shared"].items()}
        client_local = {k: {n: t.to(dev) for n, t in v.items()} for k, v in st["client_local"].items()}
        best, best_score, best_round = st["best"], st["best_score"], st["best_round"]
        personal = {k: {n: t.to(dev) for n, t in v.items()} for k, v in st.get("personal", {}).items()} or personal
        print(f"resumed from round {start_round}")

    def save_ckpt(r):
        st = dict(round=r,
                  global_shared={n: t.cpu() for n, t in global_shared.items()},
                  client_local={k: {n: t.cpu() for n, t in v.items()} for k, v in client_local.items()},
                  best=best, best_score=best_score, best_round=best_round,
                  personal={k: {n: t.cpu() for n, t in v.items()} for k, v in personal.items()})
        tmp = ckpt.with_suffix(".tmp")
        torch.save(st, tmp)
        os.replace(tmp, ckpt)

    # ---------------------------------------------------------------- federated rounds
    W = sum(weights.values())
    t0 = time.time()
    for r in range(start_round, a.rounds):
        tr = time.time()
        lr = a.lr * a.lr_decay ** r
        if a.algo == "ditto":
            start_of = {k: dict(global_shared) for k in names}
        else:
            start_of = {k: site_model(k) for k in names}
        round_global = {n: t.clone() for n, t in global_shared.items()}
        acc = {n: torch.zeros_like(t) for n, t in global_shared.items()}

        def end_fl(k):
            p = {n: q.detach() for n, q in live.items()}
            for n in shared:
                acc[n].add_(p[n], alpha=weights[k] / W)
            client_local[k] = {n: p[n].clone() for n in local}

        if a.algo == "centralized":   # one model, every site's batches in random order
            plan = [b for k in names for b in epoch_plan(k, a.local_epochs)]
            random.shuffle(plan)
            start_of = {plan[0][0]: dict(global_shared)}

            def end_central(k):
                acc.update(snapshot())
            loss = run_plan(plan, lr, end_central, continuous=True)
        elif a.alternate and local:
            plan = []
            for k in names:
                plan += [(k, idx, "local") for _, idx in epoch_plan(k, a.alt_local_epochs)]
                if shared:
                    plan += [(k, idx, "shared") for _, idx in epoch_plan(k, a.local_epochs)]
        else:
            plan = [b for k in names for b in epoch_plan(k, a.local_epochs)]
        if a.algo != "centralized":
            prox = ((lambda k: {n: round_global[n] for n in shared}), a.prox_mu) if a.algo == "fedprox" else None
            loss = run_plan(plan, lr, end_fl, prox=prox)
        if shared:
            global_shared = acc
        if a.algo == "ditto":   # personal step, pulled towards this round's global model
            start_of = {k: personal[k] for k in names}

            def end_personal(k):
                personal[k] = snapshot()
            run_plan([b for k in names for b in epoch_plan(k, a.local_epochs)], lr, end_personal,
                     prox=((lambda k: round_global), a.prox_mu))

        last = r == a.rounds - 1
        if (r + 1) % a.val_every == 0 or last:
            for k in names:
                m = site_model(k)
                s = val_score(k, m)
                score = -0.5 if s is None else s  # no val cases: keep the latest model
                if score >= best_score[k]:
                    best_score[k], best_round[k] = score, r + 1
                    best[k] = {n: t.cpu().clone() for n, t in m.items()}
                _append(run_dir / "val_log.csv",
                        dict(round=r + 1, site=k, val_dice=s if s is not None else ""))
            save_ckpt(r + 1)
        el = time.time() - tr
        _append(run_dir / "train_log.csv", dict(round=r + 1, lr=lr, loss=loss, seconds=round(el, 1)))
        done = r + 1 - start_round
        eta = (time.time() - t0) / done * (a.rounds - r - 1) / 3600
        print(f"round {r + 1}/{a.rounds} loss {loss:.4f} {el:.0f}s  eta {eta:.1f}h", flush=True)

    # ---------------------------------------------------------------- local fine-tuning
    finetuned = {}
    if a.finetune_epochs:
        for k in names:
            m0 = {n: t.to(dev) for n, t in best[k].items()}
            s0 = val_score(k, m0)
            if s0 is None:
                continue  # nothing to select with: keep the federated model
            cur_best, cur_score, cur_ep = best[k], s0, 0
            state = {"m": m0}
            for ep in range(1, a.finetune_epochs + 1):
                start_of = {k: state["m"]}

                def end_ft(kk):
                    state["m"] = snapshot()

                run_plan(epoch_plan(k), a.finetune_lr, end_ft)
                s = val_score(k, state["m"])
                _append(run_dir / "finetune_log.csv", dict(site=k, epoch=ep, val_dice=s))
                if s > cur_score:
                    cur_best = {n: t.cpu().clone() for n, t in state["m"].items()}
                    cur_score, cur_ep = s, ep
            best[k], finetuned[k] = cur_best, cur_ep
            print(f"finetune {k}: best epoch {cur_ep}, val {cur_score:.4f} (start {s0:.4f})")

    # ---------------------------------------------------------------- test
    test_path = run_dir / "test_cases.csv"
    if test_path.exists():
        test_path.unlink()
    all_rows = []
    for k in names:
        if not splits[k].test:
            continue
        m = {n: t.to(dev) for n, t in best[k].items()}
        for c, d, h in evaluate_cases(k, m, splits[k].test, a.test_overlap, not a.no_hd95):
            row = dict(case=c, site=k, dataset=a.dataset, model=cfg["model"], tag=a.tag, het=a.het,
                       split=a.split, cap_control=a.cap_control,
                       shift=a.shift, shift_strength=a.shift_strength, client_cap=a.client_cap,
                       hd95_units="mm", voxel_mm=spacing_mm,
                       modality_seed=mod_seed,
                       shift_param=str(shift[k]) if shift[k] is not None else "",
                       method=method_name(a) + ("+ft" if a.finetune_epochs else ""),
                       fold=a.fold, seed=a.seed, n_train_site=len(splits[k].train),
                       modalities="+".join(MODALITIES[i] for i in mods[k]),
                       best_round=best_round[k], finetune_epoch=finetuned.get(k, 0))
            for reg, v in zip(REGIONS, d):
                row[f"dice_{reg}"] = v
            for reg, v in zip(REGIONS, h):
                row[f"hd95_{reg}"] = v
            row["dice_mean"] = float(np.mean(d))
            _append(test_path, row)
            all_rows.append(row)

    summary = dict(run_name=run_dir.name, n_test_cases=len(all_rows),
                   hours=round((time.time() - t0) / 3600, 2),
                   **{f"dice_{reg}": float(np.mean([r[f"dice_{reg}"] for r in all_rows]))
                      for reg in REGIONS},
                   dice_mean=float(np.mean([r["dice_mean"] for r in all_rows])))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if ckpt.exists():
        ckpt.unlink()
    lock.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))
    return run_dir


if __name__ == "__main__":
    main()
