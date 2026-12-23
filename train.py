import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

import test as T


def standardize(delta: np.ndarray):
    mean = delta.mean(axis=0)
    std = delta.std(axis=0) + 1e-6
    return (delta - mean[None, :, :]) / std[None, :, :], mean.astype(np.float32), std.astype(np.float32)


def layer_weights(standardized: np.ndarray, labels: np.ndarray, eps: float = 1e-6):
    real = standardized[labels == 0]
    fake = standardized[labels == 1]
    between = np.linalg.norm(fake.mean(axis=0) - real.mean(axis=0), axis=1)
    within = np.sqrt(real.var(axis=0).mean(axis=1))
    within += np.sqrt(fake.var(axis=0).mean(axis=1)) + eps
    alpha = between / within
    return alpha.astype(np.float32), (alpha / (alpha.mean() + eps)).astype(np.float32)


def flatten(standardized: np.ndarray, alpha_norm: np.ndarray):
    features = (standardized * alpha_norm[None, :, None]).reshape(len(standardized), -1).astype(np.float32)
    return features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)


def fit(ds, names, run, x, real, mode, C, folder):
    y = np.repeat([0, 1], 10)
    for j, name in enumerate(names, 1):
        fake = x[j * 10:(j + 1) * 10].astype(np.float32)
        s, mu, std = standardize(np.concatenate([real, fake]))
        alpha = layer_weights(s, y)[1] if mode == "support" else np.ones(23, np.float32)
        h = flatten(s, alpha).astype(np.float64)
        clf = LogisticRegression(C=C, solver="liblinear", class_weight="balanced",
                                 max_iter=1000, random_state=42).fit(h, y)
        p = clf.predict_proba(h)[:, 1].astype(np.float32)
        obj = dict(
            dataset=ds, run=run, k=10, generator=name, sglr_weight_mode=mode, detector_C=C,
            delta_mean=torch.from_numpy(mu), delta_std=torch.from_numpy(std),
            alpha_norm=torch.from_numpy(alpha),
            classifier_weight=torch.tensor(clf.coef_, dtype=torch.float32),
            classifier_bias=torch.tensor(clf.intercept_, dtype=torch.float32),
            mu_real_score=float(p[:10].mean()), mu_fake_score=float(p[10:].mean())
        )
        torch.save(obj, folder / f"{ds}_{name}_detector.pt")


def draw(key, cfg, root, rng):
    txt = T.ROOT / "splits" / (key + ".txt")
    names = ["real", *cfg["generator_order"]]
    with txt.open(encoding="utf-8") as f:
        lines = list(f)
    rng.shuffle(lines)
    for line in lines:
        row = json.loads(line)
        if set(row) != set(names) or any(len(row[n]) != 10 for n in names):
            raise ValueError(f"Invalid support in {txt}")
        paths = [p for name in names for p in row[name]]
        if len(set(paths)) != len(paths) or any(Path(p).is_absolute() or ".." in Path(p).parts or
                "train" not in Path(p).parts for p in paths):
            raise ValueError(f"Unexpected training path in {txt}")
        if all((root / p).is_file() for p in paths):
            return paths
    raise FileNotFoundError(f"No complete {key} support available at {root}")


@torch.inference_mode()
def extract(model, root, paths, args, dataset_key=None):
    ids = np.arange(len(paths))
    loader = DataLoader(T.Images(root, paths, ids, ids, dataset_key), batch_size=args.batch,
                        num_workers=args.workers, shuffle=False)
    hooks = [T.Hook(block) for block in model.visual.transformer.resblocks]
    blocks = []
    try:
        for images, _, _ in loader:
            model.encode_image(images.to(args.device))
            cls = torch.stack([hook.output for hook in hooks], dim=1).half().float()
            blocks.append((cls[:, 1:] - cls[:, :-1]).half().cpu().numpy())
    finally:
        for hook in hooks:
            hook.close()
    return np.concatenate(blocks)


def build(cfg, paths, delta, models, folder, device):
    _, rpc, beta = models
    rpc.beta = beta * cfg["rpc_eval_beta_scale"]
    ds, names = cfg["dataset"], cfg["generator_order"]
    with torch.inference_mode():
        real = rpc(torch.from_numpy(delta[:10]).to(device).float()).cpu().numpy()
    fit(ds, names, 0, delta, real, cfg["sglr_weight_mode"], cfg["C"], folder)
    n = len(paths)
    return dict(dataset=np.repeat(ds,n), run=np.zeros(n,dtype=int), k=np.full(n,10),
                role=np.where(np.arange(n)<10,"real","fake"), delta=delta,
                generator=np.repeat(["GLOBAL"]+names,10), path=np.array(paths),
                source_block=np.repeat("clean",n))


def main():
    args = T.options(training=True)
    rng = random.Random(args.seed)
    selections = {}
    for key in T.keys(args):
        cfg = T.config(T.ROOT, key)
        root = Path(getattr(args,key)).expanduser().resolve()
        paths = draw(key, cfg, root, rng)
        selections[key] = (cfg,root,paths)
    if args.check:
        return
    if args.out:
        out = args.out.expanduser().resolve()
        out.mkdir(parents=True,exist_ok=False)
    else:
        runs = T.ROOT / "runs"
        runs.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=runs,prefix="train_"))
    weights = out / "weights"
    weights.mkdir()
    (out / "config").mkdir()
    models = T.load_models(args)
    for key,(cfg,root,paths) in selections.items():
        cfg["run_indices"] = [0]
        delta = extract(models[0], root, paths, args, key)
        folder = weights / cfg["dataset"]
        folder.mkdir()
        bank = build(cfg, paths, delta, models, folder, args.device)
        target = folder / f"{cfg['dataset']}_support.npz"
        np.savez_compressed(target, format_version="route_support_features_v1", **bank)
        (out / "config" / (key + ".json")).write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    T.run(args,out,models)


if __name__ == "__main__":
    main()
