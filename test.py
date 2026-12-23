from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

from rpc import load_rpc_adapter


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "genimage": {
        "name": "GenImage",
        "default_root": str(ROOT / "datasets" / "GenImage"),
    },
    "wildfake": {
        "name": "WildFake",
        "default_root": str(ROOT / "datasets" / "WildFake"),
    },
}
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
ImageFile.LOAD_TRUNCATED_IMAGES = True


def clip_path(path):
    if path:
        return path
    local = ROOT / "weights" / "ViT-L-14.pt"
    return str(local) if local.is_file() else "ViT-L/14"


def options(training=False):
    parser = argparse.ArgumentParser(description="Test GenImage, WildFake, or both.")
    parser.add_argument("dataset", nargs="?", choices=["all", "genimage", "wildfake"], default="all")
    if training:
        parser.add_argument("--seed", type=int, help="Repeat a random draw")
        parser.add_argument("--out", type=Path, help="New output folder for the trained model")
    else:
        parser.add_argument("--model", type=Path, default=ROOT, help="Model folder with weights/ and config/")
    parser.add_argument("--genimage", default=os.environ.get("GENIMAGE_ROOT", DATASETS["genimage"]["default_root"]))
    parser.add_argument("--wildfake", default=os.environ.get("WILDFAKE_ROOT", DATASETS["wildfake"]["default_root"]))
    parser.add_argument("--clip", default=os.environ.get("CLIP_MODEL"), help="CLIP checkpoint file or cache directory")
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    parser.add_argument("--batch", type=int, default=int(os.environ.get("BATCH_SIZE", "128")), help="Images per batch (default 128)")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("NUM_WORKERS", "4")))
    parser.add_argument("--limit", type=int, default=0, help="Images per class; 0 tests the complete query.")
    parser.add_argument("--check", action="store_true", help="Check files without running inference.")
    args = parser.parse_args()
    if args.limit < 0 or args.batch < 1 or args.workers < 0:
        parser.error("Use a positive batch size and nonnegative workers and limit")
    for key in ("genimage", "wildfake"):
        setattr(args, key, Path(getattr(args, key)).expanduser().resolve())
    return args


def need(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {resolved}")
    return resolved


def load_pt(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".jfif", ".ppm", ".pgm", ".avif"}
WILDFAKE_GROUPS = {
    "real": ("afhq", "celebahq", "church", "coco", "ffhq", "imagenet", "laion5b"),
    "COM": ("DALLE", "Imagen", "Midjourney", "SD"),
    "DD": ("ADM", "DDIM", "DDPM"),
    "VQD": ("VQDM",),
    "VQV": ("VQVAE",),
    "Big": ("BigGAN",),
    "Sty": ("styleGAN",),
    "Sta": ("starGAN",),
    "DF": ("DF-GAN",),
    "GA": ("GALIP",),
    "Gi": ("GigaGAN",),
}


def class_dirs(root, expected, excluded=()):
    folders = {}
    for path in sorted(root.iterdir(), key=lambda p: p.name):
        if not path.is_dir():
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                raise ValueError(f"Image outside a class directory: {path}")
            continue
        name = path.name.casefold()
        if name in excluded:
            continue
        if name not in expected:
            raise ValueError(f"Unknown class directory: {path}")
        if name in folders:
            raise ValueError(f"Duplicate class directories: {folders[name]} and {path}")
        folders[name] = path
    missing = sorted(set(expected) - folders.keys())
    if missing:
        raise FileNotFoundError(f"Missing directories under {root}: {', '.join(missing)}")
    return folders


def query_dirs(root, key, generators):
    if key == "genimage":
        folders = class_dirs(root, {name.casefold() for name in generators})
        splits = {name: class_dirs(path / "val", ("ai", "nature"), ("0_real", "1_fake")) for name, path in folders.items()}
        for split in splits.values():
            yield split["nature"], "real"
        for name in generators:
            yield splits[name.casefold()]["ai"], name
    else:
        sources = {folder.casefold(): group for group, folders in WILDFAKE_GROUPS.items() for folder in folders}
        if set(generators) != set(WILDFAKE_GROUPS) - {"real"}:
            raise ValueError("WildFake generator order does not match the evaluation groups")
        folders = class_dirs(root / "test", sources, ("vqgan",))
        for name in sorted(folders):
            yield folders[name], sources[name]


def image_paths(folder):
    def fail(error):
        raise error

    for parent, dirs, files in os.walk(folder, onerror=fail):
        dirs.sort()
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                yield Path(parent) / name


def load_query(root, dataset_key, generators, max_per_class=0):
    ids = {name: i for i, name in enumerate(generators)}
    ids["real"] = -1
    counts = dict.fromkeys(ids, 0)
    paths, classes = [], []
    for folder, name in query_dirs(root, dataset_key, generators):
        found = False
        for path in image_paths(folder):
            found = True
            if max_per_class and counts[name] >= max_per_class:
                break
            paths.append(path.relative_to(root).as_posix())
            classes.append(ids[name])
            counts[name] += 1
        if not found:
            raise ValueError(f"No test images in {folder}")
    class_ids = np.asarray(classes, dtype=np.int16)
    return paths, (class_ids >= 0).astype(np.int8), class_ids


class Images(Dataset):
    def __init__(self, data_root: Path, paths: Sequence[str], labels: np.ndarray, class_ids: np.ndarray, dataset_key=None):
        self.data_root = data_root
        self.paths = list(paths)
        self.labels = labels
        self.class_ids = class_ids
        self.transform = transforms.Compose(
            [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC)
                if dataset_key == "genimage" else transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image_path = self.data_root / self.paths[index]
        try:
            with Image.open(image_path) as image:
                tensor = self.transform(image.convert("RGB"))
        except OSError as exc:
            raise OSError(f"Failed to read image: {image_path}") from exc
        return tensor, int(self.labels[index]), int(self.class_ids[index])


class Hook:
    def __init__(self, module):
        self.output = None
        self.handle = module.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        tokens = output[0] if isinstance(output, tuple) else output

        self.output = tokens[0].clone()

    def close(self) -> None:
        self.handle.remove()


def weight_dir(folder: Path, name: str) -> Path:
    subdir = folder / name
    return subdir if subdir.is_dir() else folder


def rpc_file() -> Path:
    return need(weight_dir(ROOT / "weights", "RPC") / "rpc.pth", "RPC checkpoint")


def detector_file(folder: Path, dataset: str, generator: str) -> Path:
    folder = weight_dir(folder, dataset)
    return need(folder / f"{dataset}_{generator}_detector.pt", "detector")


def support_file(folder: Path, dataset: str) -> Path:
    folder = weight_dir(folder, dataset)
    path = folder / f"{dataset}_support.npz"
    if path.is_file():
        return path
    merged = folder / "support.npz"
    if merged.is_file():
        return merged
    raise FileNotFoundError(f"Missing {path}. Extract {dataset}.zip into the project root.")


def check_support(path: Path, configs: Dict[str, dict]) -> int:
    with np.load(path, allow_pickle=False) as data:
        required = {"format_version", "delta", "dataset", "run", "k", "role", "generator", "path", "source_block"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Support file is missing fields: {sorted(missing)}")
        delta = data["delta"]
        if delta.ndim != 3 or delta.shape[1:] != (23, 1024) or delta.dtype != np.float16:
            raise ValueError(f"Unexpected support feature array: shape={delta.shape}, dtype={delta.dtype}")
        datasets = data["dataset"]
        runs = data["run"]
        roles = data["role"]
        generators = data["generator"]
        selected_rows = 0
        for dataset_key, config in configs.items():
            dataset_name = DATASETS[dataset_key]["name"]
            for run in map(int, config["run_indices"]):
                run_mask = (datasets == dataset_name) & (runs == run)
                selected_rows += int(run_mask.sum())
                real_count = int((run_mask & (roles == "real")).sum())
                if real_count != int(config["k"]):
                    raise ValueError(f"{dataset_name} run{run} real support count={real_count}")
                for generator in config["generator_order"]:
                    fake_count = int(
                        (run_mask & (roles == "fake") & (generators == generator)).sum()
                    )
                    if fake_count != int(config["k"]):
                        raise ValueError(f"{dataset_name} run{run} {generator} support count={fake_count}")
        return selected_rows


class Detectors:


    def __init__(
        self,
        detector_root: Path,
        dataset_name: str,
        runs: Sequence[int],
        generators: Sequence[str],
        k: int,
        expected_weight_mode: str,
        device: torch.device,
    ):
        self.runs = list(runs)
        self.generators = list(generators)
        payloads = []
        for run in self.runs:
            for generator in self.generators:
                path = detector_file(detector_root, dataset_name, generator)
                payload = load_pt(path)
                if int(payload["run"]) != run or int(payload["k"]) != k or str(payload["generator"]) != generator:
                    raise ValueError(f"Detector metadata mismatch: {path}")
                if str(payload.get("sglr_weight_mode", "")) != expected_weight_mode:
                    raise ValueError(f"Detector SGLR mode mismatch: {path}")
                payloads.append(payload)

        numerator_weights = []
        numerator_constants = []
        norm_x2_weights = []
        norm_x_weights = []
        norm_constants = []
        classifier_biases = []
        calibration_real = []
        calibration_span = []
        for payload in payloads:
            mu = payload["delta_mean"].float().reshape(-1)
            std = payload["delta_std"].float().reshape(-1)
            alpha = payload["alpha_norm"].float().repeat_interleave(mu.numel() // payload["alpha_norm"].numel())
            weight = payload["classifier_weight"].float().reshape(-1)
            if not (mu.shape == std.shape == alpha.shape == weight.shape):
                raise ValueError("Frozen detector tensor shapes are inconsistent")
            alpha_over_std = alpha / std
            alpha2_over_std2 = alpha_over_std.square()
            numerator_weights.append(weight * alpha_over_std)
            numerator_constants.append(-(mu * weight * alpha_over_std).sum())
            norm_x2_weights.append(alpha2_over_std2)
            norm_x_weights.append(mu * alpha2_over_std2)
            norm_constants.append((mu.square() * alpha2_over_std2).sum())
            classifier_biases.append(payload["classifier_bias"].float().reshape(()))
            real_mean = float(payload["mu_real_score"])
            fake_mean = float(payload["mu_fake_score"])
            calibration_real.append(real_mean)
            calibration_span.append(fake_mean - real_mean + 1e-6)

        self.num_w = torch.stack(numerator_weights).to(device=device)
        self.num_c = torch.stack(numerator_constants).to(device=device)
        self.norm_x2_w = torch.stack(norm_x2_weights).to(device=device)
        self.norm_x_w = torch.stack(norm_x_weights).to(device=device)
        self.norm_c = torch.stack(norm_constants).to(device=device)
        self.bias = torch.stack(classifier_biases).to(device=device)
        self.cal_real = torch.tensor(calibration_real, dtype=torch.float32, device=device)
        self.cal_span = torch.tensor(calibration_span, dtype=torch.float32, device=device)

    @torch.inference_mode()
    def calibrated_scores(self, delta: torch.Tensor) -> torch.Tensor:
        flat = delta.float().flatten(1)
        numerator = flat @ self.num_w.t() + self.num_c
        norm_sq = flat.square() @ self.norm_x2_w.t()
        norm_sq.add_(-2.0 * (flat @ self.norm_x_w.t())).add_(self.norm_c)
        norm = norm_sq.clamp_min_(0.0).sqrt_().add_(1e-12)
        probability = torch.sigmoid(numerator / norm + self.bias)
        calibrated = (probability - self.cal_real) / self.cal_span
        return calibrated.view(flat.shape[0], len(self.runs), len(self.generators)).mean(dim=1)


class Retrieval:


    def __init__(
        self,
        support_path: Path,
        dataset_name: str,
        run: int,
        generators: Sequence[str],
        k: int,
        weight_mode: str,
        topk: int,
        image_weight: float,
        device: torch.device,
        layer_power: float = 1.0,
        std_power: float = 1.0,
    ):
        with np.load(support_path, allow_pickle=False) as data:
            mask = (
                (data["dataset"] == dataset_name)
                & (data["run"] == run)
                & (data["role"] == "fake")
            )
            delta = data["delta"][mask].astype(np.float32)
            names = data["generator"][mask]

        blocks = []
        labels = []
        for index, generator in enumerate(generators):
            block = delta[names == generator]
            if len(block) != k:
                raise ValueError(f"{dataset_name} {generator} retrieval support count={len(block)}")
            blocks.append(block)
            labels.extend([index] * len(block))
        support = np.concatenate(blocks, axis=0)
        label_array = np.asarray(labels, dtype=np.int64)
        mean = support.mean(axis=0)
        std = support.std(axis=0) + 1e-6
        if std_power != 1.0:
            std = std ** std_power
        standardized = (support - mean[None, :, :]) / std[None, :, :]

        if weight_mode == "uniform":
            alpha = np.ones(standardized.shape[1], dtype=np.float32)
        elif weight_mode == "support":
            class_means = []
            class_vars = []
            for index in range(len(generators)):
                block = standardized[label_array == index]
                class_means.append(block.mean(axis=0))
                class_vars.append(block.var(axis=0).mean(axis=1))
            class_means = np.stack(class_means, axis=0)
            global_mean = class_means.mean(axis=0)
            between = np.square(class_means - global_mean[None, :, :]).sum(axis=2).mean(axis=0)
            within = np.stack(class_vars, axis=0).mean(axis=0) + 1e-6
            alpha = between / within
            alpha = alpha / (alpha.mean() + 1e-6)
        else:
            raise ValueError(f"Unknown SGLR mode for retrieval: {weight_mode}")

        if layer_power != 1.0:
            alpha = alpha ** layer_power
        embedding = (standardized * alpha[None, :, None]).reshape(len(support), -1)
        embedding /= np.linalg.norm(embedding, axis=1, keepdims=True) + 1e-12

        expected = k * len(generators)
        if mean.shape != (23, 1024) or std.shape != (23, 1024) or alpha.shape != (23,):
            raise ValueError(f"{dataset_name} retrieval statistics have invalid shapes")
        if embedding.shape != (expected, 23 * 1024) or label_array.shape != (expected,):
            raise ValueError(f"{dataset_name} retrieval bank has invalid shapes")
        if not np.array_equal(np.bincount(label_array, minlength=len(generators)), np.full(len(generators), k)):
            raise ValueError(f"{dataset_name} retrieval bank is not balanced at K={k}")
        if not all(np.isfinite(value).all() for value in (mean, std, alpha, embedding)):
            raise ValueError(f"{dataset_name} retrieval bank contains non-finite values")
        self.mean = torch.from_numpy(mean).to(device=device)
        self.std = torch.from_numpy(std).to(device=device)
        self.alpha = torch.from_numpy(alpha.astype(np.float32)).to(device=device)
        self.bank = torch.from_numpy(embedding.astype(np.float32)).to(device=device)
        self.labels = torch.from_numpy(label_array).to(device=device)
        self.ranks = torch.arange(1, len(label_array) + 1, dtype=torch.float32, device=device)
        self.k = int(k)
        self.topk = min(max(int(topk), 0), self.k)
        self.image_weight = float(image_weight)
        self.ridge = 0.0
        self.transforms = {}

    def adjust(self, similarity, ridge):
        if not ridge:
            return similarity

        if ridge not in self.transforms:
            gram = self.bank @ self.bank.t()
            gram.diagonal().add_(ridge)
            self.transforms[ridge] = torch.linalg.inv(gram)
        return similarity @ self.transforms[ridge]

    @torch.inference_mode()
    def similarity(self, delta: torch.Tensor) -> torch.Tensor:
        standardized = (delta.float() - self.mean[None, :, :]) / self.std[None, :, :]
        embedding = (standardized * self.alpha[None, :, None]).flatten(1)
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=1, eps=1e-12)
        return embedding @ self.bank.t()

    def metrics(self, delta, truth):
        return self.rank(self.adjust(self.similarity(delta), self.ridge), truth)

    def rank(self, similarity, truth):
        if self.topk:
            class_scores = []
            for class_index in range(int(self.labels.max().item()) + 1):
                values = similarity[:, self.labels == class_index]
                class_scores.append(values.topk(self.topk, dim=1).values.mean(dim=1))
            class_scores = torch.stack(class_scores, dim=1)
            similarity = self.image_weight * similarity + (1.0 - self.image_weight) * class_scores[:, self.labels]
        order = torch.argsort(similarity, dim=1, descending=True, stable=True)
        ranked_labels = self.labels[order]
        truth = truth.to(device=ranked_labels.device, dtype=torch.long)
        relevant = ranked_labels.eq(truth[:, None])
        precision = relevant.cumsum(dim=1) / self.ranks[None, :]
        average_precision = (precision * relevant).sum(dim=1) / float(self.k)
        return ranked_labels[:, 0].cpu().numpy(), average_precision.cpu().numpy()


def show(rows: Iterable[Sequence[str]]) -> None:
    materialized = [list(map(str, row)) for row in rows]
    widths = [max(len(row[col]) for row in materialized) for col in range(len(materialized[0]))]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    print(border)
    for index, row in enumerate(materialized):
        print("| " + " | ".join(value.ljust(widths[col]) for col, value in enumerate(row)) + " |")
        if index == 0:
            print(border)
    print(border)


def config(folder, key):
    cfg = json.loads((folder / "config" / (key + ".json")).read_text(encoding="utf-8"))
    if not (cfg["dataset"] == DATASETS[key]["name"] and cfg["k"] == 10
            and cfg["threshold"] == .5 and 0 < cfg["margin"] < 1
            and 1 <= cfg["retrieval_topk"] <= 10 and 0 < cfg["retrieval_image_weight"] < 1):
        raise ValueError("Invalid ROUTE configuration")
    return cfg


def detect(top2, margin, threshold=0.5):
    score = top2[:, 0] - margin * (top2[:, 0] - top2[:, 1])
    return score >= threshold


class Results:
    def __init__(self, config, detector_root, support_path, device):
        self.names = generators = config["generator_order"]
        dataset_name = config["dataset"]
        k = config["k"]
        runs = config["run_indices"]
        self.detector_bank = Detectors(
            detector_root,
            dataset_name,
            runs,
            generators,
            k,
            str(config["sglr_weight_mode"]),
            device,
        )
        self.retrieval = Retrieval(
            support_path,
            dataset_name,
            runs[0],
            generators,
            k,
            str(config["sglr_weight_mode"]),
            int(config.get("retrieval_topk", 0)),
            float(config.get("retrieval_image_weight", 1.0)),
            device,
            config.get("layer_power", 1.0),
            config.get("std_power", 1.0),
        )
        self.retrieval.ridge = float(config.get("ridge", 0.0))
        biases = torch.zeros(len(generators), dtype=torch.float32, device=device)
        generator_biases = dict(config.get("generator_biases", {}))
        if "vqv_bias" in config:
            generator_biases.setdefault("VQV", config["vqv_bias"])
        if "sty_bias" in config:
            generator_biases.setdefault("Sty", config["sty_bias"])
        for generator, value in generator_biases.items():
            biases[generators.index(generator)] = float(value)
        self.biases = biases
        self.threshold = float(config["threshold"])
        self.margin = float(config.get("margin", 0.0))

        self.totals = np.zeros(len(generators) + 1, dtype=np.int64)
        self.correct = np.zeros_like(self.totals)
        self.hits = np.zeros(len(generators), dtype=np.int64)
        self.ap = np.zeros(len(generators), dtype=np.float64)

    @torch.inference_mode()
    def add(self, delta, labels, classes):
        matrix = self.detector_bank.calibrated_scores(delta) + self.biases
        prediction = detect(matrix.topk(2, dim=1).values, self.margin, self.threshold)
        fake = labels.numpy().astype(bool, copy=False)
        ids = classes.numpy() + 1
        prediction = prediction.cpu().numpy()
        n = len(self.names) + 1
        self.totals += np.bincount(ids, minlength=n)
        self.correct += np.bincount(ids[prediction == fake], minlength=n)

        keep = fake & prediction
        if keep.any():
            truth = classes[torch.from_numpy(keep)]
            pred, ap = self.retrieval.metrics(delta[torch.as_tensor(keep, device=delta.device)], truth)
            y = truth.numpy()
            self.hits += np.bincount(y[pred == y], minlength=n - 1)
            self.ap += np.bincount(y, weights=ap, minlength=n - 1)

    def report(self, dataset_name):
        generators = self.names
        totals, correct = self.totals, self.correct
        retrieval_correct, retrieval_ap = self.hits, self.ap
        rates = correct / np.maximum(totals, 1)
        real_acc = float(rates[0])
        overall_correct = int(correct.sum())
        overall_total = int(totals.sum())
        overall_accuracy = overall_correct / max(overall_total, 1)
        rank1 = retrieval_correct / np.maximum(totals[1:], 1)
        mean_ap = retrieval_ap / np.maximum(totals[1:], 1)
        macro_rank1 = float(rank1.mean())
        macro_map = float(mean_ap.mean())

        table = [["Category", "Samples", "Detection", "R@1", "mAP"]]
        table.append(["Real", str(totals[0]), f"{100.0 * real_acc:.2f}%", "-", "-"])
        for index, name in enumerate(generators, start=1):
            source_index = index - 1
            table.append([
                name,
                str(totals[index]),
                f"{100.0 * rates[index]:.2f}%",
                f"{100.0 * rank1[source_index]:.2f}%",
                f"{100.0 * mean_ap[source_index]:.2f}%",
            ])
        table.append(["Source average", str(int(totals[1:].sum())), "-", f"{100.0 * macro_rank1:.2f}%", f"{100.0 * macro_map:.2f}%"])
        table.append(["Overall binary", str(overall_total), f"{100.0 * overall_accuracy:.2f}%", "-", "-"])
        table[0][0] = dataset_name
        show(table)
        return overall_accuracy, macro_rank1, macro_map


def batches(dataset_key, generators, args, model, hooks, device):
    data_root = getattr(args, dataset_key)
    paths, labels, class_ids = load_query(data_root, dataset_key, generators, args.limit)
    dataset = Images(data_root, paths, labels, class_ids, dataset_key)
    loader = DataLoader(
        dataset,
        batch_size=max(1, args.batch),
        shuffle=False,
        num_workers=max(0, args.workers),
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    with torch.inference_mode():
        for images, batch_labels, batch_class_ids in loader:
            images = images.to(device=device, non_blocking=True)
            _ = model.encode_image(images)
            cls_tokens = []
            for hook in hooks:
                if hook.output is None:
                    raise RuntimeError("CLIP layer hook did not receive an output")
                cls_tokens.append(hook.output)
            cls = torch.stack(cls_tokens, dim=1).to(torch.float16).float()
            raw_delta = cls[:, 1:, :] - cls[:, :-1, :]
            if dataset_key == "genimage":
                raw_delta = raw_delta.half().float()
            yield raw_delta, batch_labels, batch_class_ids


def evaluate(dataset_key, config, args, model, hooks, rpc, rpc_train_beta,
             detector_root, support_path, device):
    rpc.beta = rpc_train_beta * float(config["rpc_eval_beta_scale"])
    results = Results(config, detector_root, support_path, device)
    for raw, labels, classes in batches(dataset_key, results.names, args, model, hooks, device):
        with torch.inference_mode():
            results.add(rpc(raw), labels, classes)
    return results.report(config["dataset"])


def keys(args):
    return list(DATASETS) if args.dataset == "all" else [args.dataset]


def load_models(args):
    from models.clip import clip
    device = torch.device(args.device)
    model, _ = clip.load(clip_path(args.clip), device=device)
    model.eval().requires_grad_(False)
    if len(model.visual.transformer.resblocks) != 24:
        raise ValueError("Expected CLIP ViT-L/14")
    rpc, meta = load_rpc_adapter(rpc_file(), device=device)
    return model, rpc.eval().requires_grad_(False), float(meta.get("beta", rpc.beta))


def run(args, folder, models=None):
    weights = folder / "weights"
    configs = {key: config(folder, key) for key in keys(args)}
    supports = {}
    for key, cfg in configs.items():
        supports[key] = support_file(weights, cfg["dataset"])
        check_support(supports[key], {key: cfg})
        if args.check:
            load_query(getattr(args, key), key, cfg["generator_order"], args.limit)
            Results(cfg, weights, supports[key], torch.device("cpu"))
    if args.check:
        load_rpc_adapter(rpc_file(), "cpu")
        return
    model, rpc, beta = models or load_models(args)
    hooks = [Hook(b) for b in model.visual.transformer.resblocks]
    try:
        for key, cfg in configs.items():
            evaluate(key, cfg, args, model, hooks, rpc, beta, weights, supports[key], torch.device(args.device))
    finally:
        for hook in hooks:
            hook.close()


if __name__ == "__main__":
    args = options()
    run(args, args.model.expanduser().resolve())
