"""E000042: adversarial robustness (FGSM, PGD, temperature-scaled PGD, transfer) of dense / ternary / WHT / ternary-WHT heads on CIFAR-10.

python -m src.main --stage smoke           # 1 epoch, 1 seed, 200 images, only to check the code
python -m src.main --stage train           # 4 arms x 10 seeds, 30 epochs, saves models (not committed) and clean accuracy
python -m src.main --stage attack          # all attacks on the saved models
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import ARMS, Net

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
DEV = "cuda"
MEAN, STD = data.MEAN.to(DEV), data.STD.to(DEV)
LO, HI = (0 - MEAN) / STD, (1 - MEAN) / STD


def cfg_of(arm):
    return yaml.safe_load(open(ROOT / "configs" / "borrowed" / f"best_{arm}.yaml", encoding="utf-8"))


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct = 0
    for k in range(0, len(x), 500):
        correct += (model(x[k:k + 500]).argmax(1) == y[k:k + 500]).sum().item()
    return 100.0 * correct / len(x)


def train_one(arm, seed, epochs, d):
    cfg = cfg_of(arm)
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    xtr, ytr = d["train"]
    model = Net(arm, cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = P["batch_size"]
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.monotonic(); diverged = False
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=DEV, generator=gen)
        for k in range(len(xtr) // bs):
            idx = perm[k * bs:(k + 1) * bs]
            xb = data.augment(xtr[idx], gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if not math.isfinite(loss.item()):
            diverged = True
            break
    torch.cuda.synchronize()
    return model, {"train_seconds": time.monotonic() - t0, "diverged": diverged, "final_loss": float(loss.item())}


def _loss(model, x, y, T):
    return F.cross_entropy(model(x) / T, y, reduction="sum")


def fgsm(model, x, y, eps, T=1.0):
    x = x.clone().requires_grad_(True)
    g, = torch.autograd.grad(_loss(model, x, y, T), x)
    return torch.min(torch.max(x + eps * g.sign(), LO), HI).detach()


def pgd_once(model, x, y, eps, steps, factor, T=1.0):
    step = factor * eps / steps
    xa = torch.min(torch.max(x + (torch.rand_like(x) * 2 - 1) * eps, LO), HI)
    for _ in range(steps):
        xa.requires_grad_(True)
        g, = torch.autograd.grad(_loss(model, xa, y, T), xa)
        xa = xa.detach() + step * g.sign()
        xa = torch.min(torch.max(torch.min(torch.max(xa, x - eps), x + eps), LO), HI)
    return xa.detach()


def pgd(model, x, y, eps, steps, restarts, factor, T=1.0, eval_model=None):
    """Worst case over restarts per image: an image counts as robust only if it is classified correctly under every restart.
    eval_model (default: the attacked model) classifies the adversarial examples (transfer attacks use another model)."""
    em = eval_model or model
    robust = torch.ones(len(x), dtype=torch.bool, device=x.device)
    for _ in range(restarts):
        for k in range(0, len(x), 500):
            xa = pgd_once(model, x[k:k + 500], y[k:k + 500], eps, steps, factor, T)
            with torch.no_grad():
                robust[k:k + 500] &= em(xa).argmax(1) == y[k:k + 500]
    return 100.0 * robust.float().mean().item()


def attack_arm(arm, models, x, y, seed):
    """All attacks for the model of `arm`; `models` holds the models of the same seed (for the transfer source)."""
    A = P["attack"]; m = models[arm]; out = {"clean": evaluate(m, x, y)}
    for p in m.parameters():
        p.requires_grad_(False)
    torch.manual_seed(10_000 + seed)
    for e in A["eps_255"]:
        eps = (e / 255.0) / STD                                  # per-channel radius in normalized units
        if A["fgsm"]:
            xa = torch.cat([fgsm(m, x[k:k + 500], y[k:k + 500], eps) for k in range(0, len(x), 500)])
            out[f"fgsm_{e}"] = evaluate(m, xa, y)
        out[f"pgd_{e}"] = pgd(m, x, y, eps, A["pgd"]["steps"], A["pgd"]["restarts"], A["pgd"]["step_factor"])
    for e in A["temperature"]["eps_255"]:
        eps = (e / 255.0) / STD
        out[f"pgdT_{e}"] = pgd(m, x, y, eps, A["pgd"]["steps"], A["pgd"]["restarts"], A["pgd"]["step_factor"], T=A["temperature"]["T"])
    src = models[A["transfer"]["source"]]
    for e in A["transfer"]["eps_255"]:
        eps = (e / 255.0) / STD
        out[f"transfer_{e}"] = pgd(src, x, y, eps, A["pgd"]["steps"], A["pgd"]["restarts"], A["pgd"]["step_factor"], eval_model=m)
    return out


def run_logged(name, fn):
    info = runlog.start_info(); t0 = time.monotonic(); status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "train", "attack"], required=True)
    args = ap.parse_args()
    d = data.load(DEV)
    for sub in ("final", "attack", "models"):
        (RES / sub).mkdir(parents=True, exist_ok=True)
    if args.stage == "smoke":
        models = {}
        for arm in P["arms"]:
            box = {}
            def job():
                box["m"], r = train_one(arm, 0, 1, d)
                return {"acc": 0, **r}
            run_logged(f"smoke-train-{arm}", job)
            models[arm] = box["m"]
        x, y = d["test"][0][:200], d["test"][1][:200]
        P["attack"]["pgd"]["steps"], P["attack"]["pgd"]["restarts"] = 5, 1
        for arm in P["arms"]:
            print(arm, run_logged(f"smoke-attack-{arm}", lambda: attack_arm(arm, models, x, y, 0)), flush=True)
    elif args.stage == "train":
        for seed in P["seeds"]:
            for arm in P["arms"]:
                out = RES / "final" / f"{arm}_seed{seed}.json"
                if out.exists():
                    continue
                def job():
                    model, r = train_one(arm, seed, P["epochs"], d)
                    acc = 10.0 if r["diverged"] else evaluate(model, *d["test"])
                    torch.save(model.state_dict(), RES / "models" / f"{arm}_seed{seed}.pt")
                    return {"acc": acc, **r}
                r = run_logged(f"train-{arm}-s{seed}", job)
                out.write_text(json.dumps({"arm": arm, "seed": seed, **r}, indent=1), encoding="utf-8")
                print(arm, seed, r, flush=True)
    else:
        n = P["attack"]["n_images"]
        x, y = d["test"][0][:n], d["test"][1][:n]
        for seed in P["seeds"]:
            models = {}
            for arm in P["arms"]:
                m = Net(arm, cfg_of(arm)["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
                m.load_state_dict(torch.load(RES / "models" / f"{arm}_seed{seed}.pt")); m.eval()
                models[arm] = m
            for arm in P["arms"]:
                out = RES / "attack" / f"{arm}_seed{seed}.json"
                if out.exists():
                    continue
                r = run_logged(f"attack-{arm}-s{seed}", lambda: attack_arm(arm, models, x, y, seed))
                out.write_text(json.dumps({"arm": arm, "seed": seed, **r}, indent=1), encoding="utf-8")
                print(arm, seed, r, flush=True)


if __name__ == "__main__":
    main()
