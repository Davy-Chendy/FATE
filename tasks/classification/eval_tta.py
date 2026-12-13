"""ImageNet/ImageNet-C classification evaluation and test-time adaptation."""

import argparse
import copy
import json
import os
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
import math
import time

import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from datasets.imagenet_c_dataset import prepare_test_data
from models.dinov3_classifier import DinoV3Classifier
from models.vfm_classifier import SUPPORTED_VFMS, VFMImageNetClassifier
from tta_library import consistency, eata, sar, spa, tent
from tta_library.sam import SAM
from utils.logger import get_logger
from utils.metrics import AverageMeter, ECELoss, ProgressMeter, accuracy

os.environ.setdefault("TORCH_HOME", "checkpoints")


def get_args():
    parser = argparse.ArgumentParser(description="DINOv3 ImageNet-C Evaluation")
    parser.add_argument("--data", default="data/imagenet", help="ImageNet directory")
    parser.add_argument("--data_corruption", default="data/imagenet-c", help="ImageNet-C directory")
    parser.add_argument("--output", default="./dinov3_results", help="Log directory")
    parser.add_argument("--model", default="dinov3", type=str, help="dinov3")
    parser.add_argument(
        "--method", default="tent", type=str, help="no_adapt, tent, eata, sar, spa, consistency"
    )
    parser.add_argument(
        "--exp_type",
        default="label_shifts",
        type=str,
        help="normal, continual, mix_shifts, bs1, label_shifts",
    )
    parser.add_argument("--gpu", default=0, type=int, help="CUDA device index")
    parser.add_argument("--seed", default=2020, type=int)

    # SAR parameters
    parser.add_argument(
        "--sar_margin_e0",
        default=math.log(1000) * 0.40,
        type=float,
        help="the threshold for reliable minimization in SAR, Eqn. (2)",
    )
    parser.add_argument(
        "--imbalance_ratio",
        default=500000,
        type=float,
        help="imbalance ratio for label shift exps, selected from [1, 1000, 2000, 3000, 4000, 5000, 500000], 1  denotes totally uniform and 500000 denotes (almost the same to Pure Class Order). See Section 4.3 for details;",
    )

    # eata settings
    parser.add_argument(
        "--fisher_size",
        default=2000,
        type=int,
        help="number of samples to compute fisher information matrix.",
    )
    parser.add_argument(
        "--fisher_alpha",
        type=float,
        default=2000.0,
        help="the trade-off between entropy and regularization loss, in Eqn. (8)",
    )
    parser.add_argument(
        "--e_margin",
        type=float,
        default=math.log(1000) * 0.40,
        help="entropy margin E_0 in Eqn. (3) for filtering reliable samples",
    )
    parser.add_argument(
        "--d_margin", type=float, default=0.05, help="EATA similarity threshold for redundant samples"
    )

    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--test_batch_size", default=64, type=int)
    parser.add_argument("--if_shuffle", default=True, type=bool)
    parser.add_argument("--level", default=5, type=int)
    parser.add_argument(
        "--corruptions",
        default="common",
        type=str,
        help="common/all or comma-separated names, e.g. gaussian_noise,shot_noise",
    )
    parser.add_argument(
        "--max-batches",
        default=0,
        type=int,
        help="stop each corruption after this many batches; 0 means full evaluation",
    )
    parser.add_argument(
        "--print-freq", default=500, type=int, help="print evaluation progress every N batches"
    )
    parser.add_argument("--tag1", default="", type=str, help="experiment tag")
    parser.add_argument("--tag2", default="", type=str, help="detailed tag")
    parser.add_argument(
        "--drop_path_rate",
        default=-1.0,
        type=float,
        help="runtime drop_path_rate; negative keeps the legacy per-method default",
    )
    parser.add_argument(
        "--head_type",
        default="official",
        type=str,
        choices=["official", "linear_random"],
        help="head type used when no checkpoint is supplied",
    )
    parser.add_argument(
        "--head_ckpt", default=None, type=str, help="linear head checkpoint for head-only experiments"
    )
    parser.add_argument(
        "--full_ckpt",
        default=None,
        type=str,
        help="full finetuned checkpoint containing backbone and linear_head",
    )
    parser.add_argument(
        "--source_ckpt",
        default=None,
        type=str,
        help="neutral VFM source checkpoint bundle for non-DINOv3 classifiers",
    )
    parser.add_argument(
        "--consistency_lr",
        "--consistency-lr",
        dest="consistency_lr",
        default=-1.0,
        type=float,
        help="SGD lr for consistency TTA; negative keeps legacy (0.01 / 64) * batch_size",
    )
    parser.add_argument(
        "--consistency-momentum",
        default=0.9,
        type=float,
        help="SGD momentum for consistency TTA",
    )
    parser.add_argument(
        "--consistency-independent-drop-path",
        action="store_true",
        help="use per-sample Bernoulli stochastic depth; required for a real drop-path signal at batch size one",
    )
    parser.add_argument(
        "--baseline-lr",
        default=-1.0,
        type=float,
        help="explicit LR for Tent/EATA/SAR; negative keeps the legacy batch-scaled LR",
    )
    parser.add_argument(
        "--baseline-momentum",
        default=0.9,
        type=float,
        help="SGD momentum for Tent/EATA/SAR",
    )
    parser.add_argument("--spa-norm-lr", type=float, default=0.01)
    parser.add_argument("--spa-projector-lr", type=float, default=0.05)
    parser.add_argument("--spa-noise-lr", type=float, default=1.0)
    parser.add_argument("--spa-momentum", type=float, default=0.9)
    parser.add_argument("--spa-alpha", type=float, default=0.2)
    parser.add_argument("--spa-mask-ratio", type=float, default=0.2)
    parser.add_argument("--spa-gamma", type=float, default=0.4)
    parser.add_argument(
        "--label-shift-indices-root",
        default="data/imagenet",
        type=str,
        help="directory containing SAR label-shift sample-index files",
    )
    parser.add_argument("--label-shift-total", default=100000, type=int)
    parser.add_argument(
        "--skip-ece", action="store_true", help="avoid retaining all logits for large wild streams"
    )
    parser.add_argument(
        "--analysis-trace-path",
        default=None,
        type=str,
        help="optional JSONL path for collapse/analysis traces",
    )
    parser.add_argument(
        "--analysis-trace-every",
        default=50,
        type=int,
        help="write one trace record every N batches when analysis tracing is enabled",
    )
    parser.add_argument(
        "--analysis-trace-max-records",
        default=0,
        type=int,
        help="maximum trace records per stream; 0 means no limit",
    )
    return parser.parse_args()


def resolve_corruptions(spec, common_corruptions):
    spec = (spec or "common").strip()
    if spec in ("common", "all"):
        return list(common_corruptions)
    names = [name.strip() for name in spec.split(",") if name.strip()]
    valid = set(common_corruptions) | {"original"}
    unknown = [name for name in names if name not in valid]
    if unknown:
        raise ValueError(f"Unknown corruption(s): {unknown}. Valid names: {sorted(valid)}")
    return names


def get_energy(x):
    return -torch.log(torch.exp(x).sum(1))


def get_entropy_score(logits: torch.Tensor, eps=1e-6) -> torch.Tensor:
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1) / math.log(logits.size(-1))


def unwrap_adapt_model(model):
    return getattr(model, "model", model)


def compute_update_l2(model, reference_params):
    if not reference_params:
        return None
    total = torch.tensor(0.0, device=next(model.parameters()).device)
    count = 0
    for name, param in model.named_parameters():
        ref = reference_params.get(name)
        if ref is None:
            continue
        total = total + (param.detach() - ref).float().pow(2).sum()
        count += param.numel()
    return {
        "param_l2": float(total.sqrt().item()),
        "param_count": int(count),
    }


def make_trace_reference_params(model):
    base_model = unwrap_adapt_model(model)
    return {
        name: param.detach().clone() for name, param in base_model.named_parameters() if param.requires_grad
    }


def trace_record(
    path,
    *,
    stream_name,
    batch_idx,
    images,
    target,
    output,
    source_output,
    model,
    reference_params,
):
    source_prob = source_output.softmax(dim=1)
    current_prob = output.softmax(dim=1)
    kl_current_to_source = F.kl_div(
        output.log_softmax(dim=1),
        source_prob.detach(),
        reduction="batchmean",
    )
    kl_source_to_current = F.kl_div(
        source_output.log_softmax(dim=1),
        current_prob.detach(),
        reduction="batchmean",
    )
    entropy = get_entropy_score(output)
    source_entropy = get_entropy_score(source_output)
    pred = output.argmax(dim=1)
    source_pred = source_output.argmax(dim=1)
    update = compute_update_l2(unwrap_adapt_model(model), reference_params)
    record = {
        "stream": stream_name,
        "batch_idx": int(batch_idx),
        "batch_size": int(images.size(0)),
        "top1_batch": float((pred == target).float().mean().item() * 100.0),
        "source_top1_batch": float((source_pred == target).float().mean().item() * 100.0),
        "kl_current_to_source": float(kl_current_to_source.item()),
        "kl_source_to_current": float(kl_source_to_current.item()),
        "entropy": float(entropy.mean().item()),
        "source_entropy": float(source_entropy.mean().item()),
        "confidence": float(current_prob.max(dim=1).values.mean().item()),
        "source_confidence": float(source_prob.max(dim=1).values.mean().item()),
        "logit_norm": float(output.norm(p=2, dim=1).mean().item()),
        "source_logit_norm": float(source_output.norm(p=2, dim=1).mean().item()),
    }
    if update is not None:
        record.update(update)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def validate(model, val_loader, args, source_model=None, trace_reference_params=None, stream_name=None):
    batch_time = AverageMeter("Time", ":6.3f")
    top1 = AverageMeter("Acc@1", ":6.2f")
    top5 = AverageMeter("Acc@5", ":6.2f")
    energy = AverageMeter("Energy", ":6.2f")
    confidence = AverageMeter("Confidence", ":6.3f")
    normVal = AverageMeter("Norm", ":6.2f")
    Enp = AverageMeter("Enp", ":6.2f")
    logit_mean = AverageMeter("Logit_Mean", ":6.3f")
    logit_std = AverageMeter("Logit_Std", ":6.3f")
    total_batches = len(val_loader)
    if args.max_batches > 0:
        total_batches = min(total_batches, args.max_batches)
    progress = ProgressMeter(
        total_batches,
        [batch_time, top1, energy, confidence, normVal, Enp, logit_mean, logit_std],
        prefix="Test: ",
    )

    outputs_list, targets_list = [], []
    collect_ece = not args.skip_ece
    trace_path = args.analysis_trace_path
    trace_every = max(1, args.analysis_trace_every)
    trace_count = 0
    continual_domain_names = getattr(args, "continual_domain_names", None)
    continual_domain_sizes = getattr(args, "continual_domain_sizes", None)
    continual_domain_metrics = []
    continual_domain_correct = None
    continual_domain_seen = None
    continual_domain_offsets = None
    continual_domain_completed = set()
    continual_domain_metrics_path = None
    stream_samples_seen = 0
    if continual_domain_names is not None:
        if continual_domain_sizes is None or len(continual_domain_names) != len(continual_domain_sizes):
            raise ValueError("Continual domain names/sizes are inconsistent")
        continual_domain_correct = [0 for _ in continual_domain_names]
        continual_domain_seen = [0 for _ in continual_domain_names]
        continual_domain_offsets = [0]
        for size in continual_domain_sizes:
            continual_domain_offsets.append(continual_domain_offsets[-1] + int(size))
        continual_domain_metrics_path = (
            Path(args.output) / args.tag1 / args.tag2 / "continual_domain_metrics.jsonl"
        )
        continual_domain_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        continual_domain_metrics_path.unlink(missing_ok=True)
    # model.eval()

    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            images = images.cuda()
            target = target.cuda()

            source_output = None
            should_trace = (
                trace_path is not None
                and source_model is not None
                and i % trace_every == 0
                and (args.analysis_trace_max_records <= 0 or trace_count < args.analysis_trace_max_records)
            )
            if should_trace:
                source_model.eval()
                source_output = source_model(images)

            output = model(images)
            if collect_ece:
                outputs_list.append(output.cpu())
                targets_list.append(target.cpu())

            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            if continual_domain_names is not None:
                batch_correct = output.argmax(dim=1).eq(target)
                batch_start = stream_samples_seen
                batch_end = batch_start + int(images.size(0))
                for domain_idx in range(len(continual_domain_names)):
                    domain_start = continual_domain_offsets[domain_idx]
                    domain_end = continual_domain_offsets[domain_idx + 1]
                    overlap_start = max(batch_start, domain_start)
                    overlap_end = min(batch_end, domain_end)
                    if overlap_start >= overlap_end:
                        continue
                    local_start = overlap_start - batch_start
                    local_end = overlap_end - batch_start
                    continual_domain_correct[domain_idx] += int(
                        batch_correct[local_start:local_end].sum().item()
                    )
                    continual_domain_seen[domain_idx] += int(local_end - local_start)
                stream_samples_seen = batch_end
                for domain_idx, domain_size in enumerate(continual_domain_sizes):
                    if domain_idx in continual_domain_completed or continual_domain_seen[domain_idx] < int(
                        domain_size
                    ):
                        continue
                    domain_record = {
                        "domain_index": int(domain_idx),
                        "corruption": continual_domain_names[domain_idx],
                        "num_samples": int(continual_domain_seen[domain_idx]),
                        "top1": float(
                            100.0 * continual_domain_correct[domain_idx] / continual_domain_seen[domain_idx]
                        ),
                        "stream_samples_seen": int(stream_samples_seen),
                        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    }
                    with continual_domain_metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(domain_record, sort_keys=True) + "\n")
                    print(
                        "CONTINUAL_DOMAIN_RESULT " + json.dumps(domain_record, sort_keys=True),
                        flush=True,
                    )
                    continual_domain_completed.add(domain_idx)
            ene = get_energy(output)
            conf = output.softmax(1).max(1)[0]
            norm_val = torch.norm(output, p=2, dim=1)

            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))
            energy.update(ene.mean(), images.size(0))
            confidence.update(conf.mean(), images.size(0))
            normVal.update(norm_val.mean(), images.size(0))
            Enp.update(get_entropy_score(output).mean(), images.size(0))
            logit_mean.update(output.mean(), images.size(0))
            logit_std.update(output.std(), images.size(0))

            if should_trace:
                trace_record(
                    trace_path,
                    stream_name=stream_name or args.corruption,
                    batch_idx=i,
                    images=images,
                    target=target,
                    output=output,
                    source_output=source_output,
                    model=model,
                    reference_params=trace_reference_params,
                )
                trace_count += 1

            batch_time.update(time.time() - end)
            end = time.time()

            if i % (args.print_freq) == 0:
                progress.display(i)
            if args.max_batches > 0 and i + 1 >= args.max_batches:
                break

        if collect_ece:
            outputs_list = torch.cat(outputs_list, dim=0).numpy()
            targets_list = torch.cat(targets_list, dim=0).numpy()
            ece_avg = ECELoss().loss(outputs_list, targets_list)
        else:
            ece_avg = float("nan")

    if continual_domain_names is not None:
        continual_domain_metrics = [
            {
                "corruption": name,
                "num_samples": int(seen),
                "top1": float(100.0 * correct / seen),
            }
            for name, correct, seen in zip(
                continual_domain_names,
                continual_domain_correct,
                continual_domain_seen,
            )
            if seen > 0
        ]
    return top1.avg, top5.avg, ece_avg, continual_domain_metrics


def make_loader(dataset, args, *, shuffle=None):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=args.test_batch_size,
        shuffle=args.if_shuffle if shuffle is None else shuffle,
        num_workers=args.workers,
        pin_memory=True,
    )


def label_shift_indices_path(args):
    root = Path(args.label_shift_indices_root)
    if args.seed == 2021:
        name = f"total_{args.label_shift_total}_ir_{args.imbalance_ratio:g}_class_order_shuffle_yes.npy"
    else:
        name = (
            f"seed{args.seed}_total_{args.label_shift_total}_ir_{args.imbalance_ratio:g}"
            "_class_order_shuffle_yes.npy"
        )
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def prepare_evaluation_streams(args, selected_corruptions, logger):
    if args.exp_type == "bs1":
        args.test_batch_size = 1
        logger.info("Wild setting bs1: forcing test_batch_size=1")
    if args.exp_type == "label_shifts":
        args.if_shuffle = False
        args.skip_ece = True
        indices_path = label_shift_indices_path(args)
        indices = np.load(indices_path).astype(int)
        logger.info(
            "Wild setting label_shifts: indices=%s samples_per_corruption=%d ir=%s",
            indices_path,
            len(indices),
            args.imbalance_ratio,
        )
        streams = []
        for corruption in selected_corruptions:
            args.corruption = corruption
            dataset, _ = prepare_test_data(args)
            if indices.min() < 0 or indices.max() >= len(dataset.original_samples):
                raise IndexError(
                    f"Label-shift indices outside dataset range: "
                    f"min={indices.min()} max={indices.max()} size={len(dataset.original_samples)}"
                )
            dataset.set_specific_subset(indices.tolist())
            streams.append((corruption, make_loader(dataset, args, shuffle=False)))
        return streams
    if args.exp_type == "mix_shifts":
        args.skip_ece = True
        datasets = []
        for corruption in selected_corruptions:
            args.corruption = corruption
            dataset, _ = prepare_test_data(args)
            datasets.append(dataset)
        mixed = torch.utils.data.ConcatDataset(datasets)
        logger.info(
            "Wild setting mix_shifts: corruptions=%d samples=%d shuffle=%s",
            len(datasets),
            len(mixed),
            args.if_shuffle,
        )
        return [("mix_shifts", make_loader(mixed, args))]
    if args.exp_type == "continual":
        args.skip_ece = True
        datasets = []
        domain_sizes = []
        generator = torch.Generator()
        generator.manual_seed(args.seed)
        for corruption in selected_corruptions:
            args.corruption = corruption
            dataset, _ = prepare_test_data(args)
            permutation = torch.randperm(len(dataset), generator=generator).tolist()
            datasets.append(torch.utils.data.Subset(dataset, permutation))
            domain_sizes.append(len(dataset))
        continual = torch.utils.data.ConcatDataset(datasets)
        args.continual_domain_names = list(selected_corruptions)
        args.continual_domain_sizes = domain_sizes
        args.continual_shuffle_mode = "seeded_within_domain"
        logger.info(
            "Continual stream: corruptions=%s samples=%d "
            "shuffle=seeded_within_domain global_domain_shuffle=False "
            "reset_at_corruption_boundary=False",
            selected_corruptions,
            len(continual),
        )
        return [("continual", make_loader(continual, args, shuffle=False))]
    if args.exp_type not in ("normal", "bs1"):
        raise ValueError(f"Unsupported exp_type: {args.exp_type}")
    streams = []
    for corruption in selected_corruptions:
        args.corruption = corruption
        dataset, _ = prepare_test_data(args)
        streams.append((corruption, make_loader(dataset, args)))
    return streams


if __name__ == "__main__":
    args = get_args()
    if not os.path.exists(args.output):  # and args.local_rank == 0
        os.makedirs(args.output, exist_ok=True)

    tag1_folder = os.path.join(args.output, args.tag1)
    if not os.path.exists(tag1_folder):
        os.makedirs(tag1_folder, exist_ok=True)
    print(tag1_folder)

    tag2_folder = os.path.join(tag1_folder, args.tag2)
    if not os.path.exists(tag2_folder):
        os.makedirs(tag2_folder, exist_ok=True)
    print(tag2_folder)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.logger_name = time.strftime(
        "%Y-%m-%d-%H-%M-%S", time.localtime()
    ) + "-{}-{}-seed{}-{}-{}-level{}.txt".format(
        args.method, args.exp_type, args.seed, args.tag2, args.model, args.level
    )
    logger = get_logger(
        name="project", output_directory=tag2_folder, log_name=args.logger_name, debug=False
    )
    logger.info(args)

    common_corruptions = [
        "gaussian_noise",
        "shot_noise",
        "impulse_noise",
        "defocus_blur",
        "glass_blur",
        "motion_blur",
        "zoom_blur",
        "snow",
        "frost",
        "fog",
        "brightness",
        "contrast",
        "elastic_transform",
        "pixelate",
        "jpeg_compression",
    ]

    selected_corruptions = resolve_corruptions(args.corruptions, common_corruptions)
    logger.info(f"Selected corruptions: {selected_corruptions}")
    if args.max_batches > 0:
        logger.info(f"Fast validation mode: max_batches={args.max_batches} per corruption")
    if (
        args.exp_type == "bs1"
        and args.model == "dinov3"
        and args.method == "consistency"
        and not args.consistency_independent_drop_path
    ):
        raise ValueError(
            "DINOv3 fixed-count sample drop has no stochastic signal at batch size one. "
            "Use --consistency-independent-drop-path for KL bs1 evaluation."
        )

    streams = prepare_evaluation_streams(args, selected_corruptions, logger)
    if args.analysis_trace_path is not None:
        trace_path = Path(args.analysis_trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text("", encoding="utf-8")
        logger.info("Analysis trace JSONL: %s", trace_path)

    acc1s, acc5s, eces = [], [], []
    evaluated_num_samples = []
    evaluated_names = []
    effective_lrs = []
    effective_drop_path_rates = []
    spa_stats = []
    continual_domain_metrics = []
    for corrupt, val_loader in streams:
        args.corruption = corrupt
        bs = args.test_batch_size
        print(bs)
        args.print_freq = max(1, args.print_freq)
        logger.info(
            f"\n=== Evaluating {corrupt} (level {args.level if corrupt != 'original' else 'N/A'}) ==="
        )

        if args.drop_path_rate >= 0:
            drop_path_rate = args.drop_path_rate
        elif args.method == "consistency":
            drop_path_rate = 0.1
        else:
            drop_path_rate = 0.0

        if args.model == "dinov3":
            print(f"use drop_path_rate={drop_path_rate}")
            model = DinoV3Classifier(
                drop_path_rate=drop_path_rate,
                head_type=args.head_type,
                head_ckpt=args.head_ckpt,
                full_ckpt=args.full_ckpt,
            ).cuda()
            trace_source_model = None
            if args.analysis_trace_path is not None:
                trace_source_model = copy.deepcopy(model).eval()
                trace_source_model.requires_grad_(False)
            # model = timm.create_model('vit_base_patch16_224', pretrained=True).cuda()
            # model = DinoV3TimmClassifier().cuda()
            args.lr = (0.001 / 64) * bs
            if args.baseline_lr >= 0 and args.method in ("tent", "eata", "sar"):
                args.lr = args.baseline_lr
        elif args.model in SUPPORTED_VFMS:
            print(f"use drop_path_rate={drop_path_rate}")
            model = VFMImageNetClassifier(
                args.model,
                drop_path_rate=drop_path_rate,
                source_ckpt=args.source_ckpt,
            ).cuda()
            trace_source_model = None
            if args.analysis_trace_path is not None:
                trace_source_model = copy.deepcopy(model).eval()
                trace_source_model.requires_grad_(False)
            args.lr = (0.001 / 64) * bs
            if args.baseline_lr >= 0 and args.method in ("tent", "eata", "sar"):
                args.lr = args.baseline_lr
        else:
            raise ValueError(f"Unsupported classification model: {args.model}")

        if args.method == "no_adapt":
            # model.train()
            print("no_adapt")

        elif args.method == "tent":
            model = tent.configure_model(model)
            params, param_names = tent.collect_params(model)
            logger.info(param_names)
            optimizer = torch.optim.SGD(params, args.lr, momentum=args.baseline_momentum)
            model = tent.Tent(model, optimizer)

        elif args.method == "sar":
            model = sar.configure_model(model)
            params, param_names = sar.collect_params(model)
            base_optimizer = torch.optim.SGD
            optimizer = SAM(params, base_optimizer, lr=args.lr, momentum=args.baseline_momentum)
            model = sar.SAR(model, optimizer, margin_e0=args.sar_margin_e0)

        elif args.method == "spa":
            patch_size = getattr(model.backbone, "patch_size", None)
            if patch_size is None:
                patch_size = getattr(getattr(model.backbone, "patch_embed", None), "patch_size", 16)
            model = spa.ClassificationSPA(
                model,
                image_size=(224, 224),
                patch_size=patch_size,
                alpha=args.spa_alpha,
                mask_ratio=args.spa_mask_ratio,
                gamma=args.spa_gamma,
                norm_lr=args.spa_norm_lr,
                projector_lr=args.spa_projector_lr,
                noise_lr=args.spa_noise_lr,
                momentum=args.spa_momentum,
            )
            args.lr = args.spa_norm_lr
            logger.info(
                "SPA classification: norm_lr=%s projector_lr=%s noise_lr=%s "
                "alpha=%s mask_ratio=%s gamma=%s patch_size=%s params=%s",
                args.spa_norm_lr,
                args.spa_projector_lr,
                args.spa_noise_lr,
                args.spa_alpha,
                args.spa_mask_ratio,
                args.spa_gamma,
                patch_size,
                len(model.param_names),
            )

        elif args.method == "eata":
            # compute fisher informatrix
            target_corruption = args.corruption
            args.corruption = "original"
            fisher_dataset, fisher_loader = prepare_test_data(args)
            fisher_dataset.set_dataset_size(args.fisher_size)

            model = eata.configure_model(model)
            params, param_names = eata.collect_params(model)
            logger.info(param_names)
            # fishers = None
            ewc_optimizer = torch.optim.SGD(params, 0.001)
            fishers = {}
            train_loss_fn = nn.CrossEntropyLoss().cuda()
            for iter_, (images, targets) in enumerate(fisher_loader, start=1):
                if args.gpu is not None:
                    images = images.cuda(non_blocking=True)
                if torch.cuda.is_available():
                    targets = targets.cuda(non_blocking=True)
                outputs = model(images)
                _, targets = outputs.max(1)
                loss = train_loss_fn(outputs, targets)
                loss.backward()
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        if iter_ > 1:
                            fisher = param.grad.data.clone().detach() ** 2 + fishers[name][0]
                        else:
                            fisher = param.grad.data.clone().detach() ** 2
                        if iter_ == len(fisher_loader):
                            fisher = fisher / iter_
                        fishers.update({name: [fisher, param.data.clone().detach()]})
                ewc_optimizer.zero_grad()
            logger.info("compute fisher matrices finished")
            del ewc_optimizer
            args.corruption = target_corruption

            optimizer = torch.optim.SGD(params, args.lr, momentum=args.baseline_momentum)
            model = eata.EATA(
                model, optimizer, fishers, args.fisher_alpha, e_margin=args.e_margin, d_margin=args.d_margin
            )

        elif args.method == "consistency":
            model = consistency.configure_model(
                model,
                independent_drop_path=args.consistency_independent_drop_path,
            )
            params, param_names = consistency.collect_params(model)
            consistency_lr = args.consistency_lr if args.consistency_lr > 0 else (0.01 / 64) * bs
            logger.info(
                "Consistency params: lr=%s momentum=%s independent_drop_path=%s "
                "prediction_path=full anchor_mode=%s stopgrad_anchor=%s loss=teacher_student_kl",
                consistency_lr,
                args.consistency_momentum,
                args.consistency_independent_drop_path,
                "full",
                True,
            )
            optimizer = torch.optim.SGD(
                params,
                consistency_lr,
                momentum=args.consistency_momentum,
            )
            model = consistency.ConsistencyTTA(model, optimizer)

        trace_reference_params = None
        if args.analysis_trace_path is not None:
            trace_reference_params = make_trace_reference_params(model)

        top1, top5, ece, stream_domain_metrics = validate(
            model,
            val_loader,
            args,
            source_model=trace_source_model,
            trace_reference_params=trace_reference_params,
            stream_name=corrupt,
        )
        if stream_domain_metrics:
            continual_domain_metrics = stream_domain_metrics
            for domain_metric in stream_domain_metrics:
                logger.info(
                    "Continual domain result: %s Top-1 %.4f%% samples=%d",
                    domain_metric["corruption"],
                    domain_metric["top1"],
                    domain_metric["num_samples"],
                )

        logger.info(f"Result: Top-1 {top1:.4f}% | Top-5 {top5:.4f}% | ECE {ece:.4f}")
        acc1s.append(top1)
        acc5s.append(top5)
        eces.append(ece)
        evaluated_names.append(corrupt)
        planned_samples = len(val_loader.dataset)
        if args.max_batches > 0:
            planned_samples = min(planned_samples, args.max_batches * args.test_batch_size)
        evaluated_num_samples.append(int(planned_samples))
        effective_lrs.append(float(args.lr) if args.method != "no_adapt" else 0.0)
        effective_drop_path_rates.append(float(drop_path_rate))
        if args.method == "spa":
            spa_stats.append({"condition": corrupt, **model.stats})

    logger.info("\n=== Final Summary ===")

    corruption_list = [f"'{c}'" for c in evaluated_names]
    acc1_list = [f"{acc:.4f}" for acc in acc1s]
    acc5_list = [f"{acc:.4f}" for acc in acc5s]
    ece_list = [f"{ece:.4f}" for ece in eces]

    corruption_str = f"Corruption: [{', '.join(corruption_list)}]"
    acc1_str = f"Top1: [{', '.join(acc1_list)}]"
    acc5_str = f"Top5: [{', '.join(acc5_list)}]"
    ece_str = f"ECE: [{', '.join(ece_list)}]"

    logger.info(corruption_str)
    logger.info(acc1_str)
    logger.info(acc5_str)
    logger.info(ece_str)

    logger.info(f"Average Top-1: {sum(acc1s) / len(acc1s):.2f}%")
    summary = {
        "method": args.method,
        "exp_type": args.exp_type,
        "seed": args.seed,
        "batch_size": args.test_batch_size,
        "imbalance_ratio": args.imbalance_ratio if args.exp_type == "label_shifts" else None,
        "corruptions": evaluated_names,
        "num_samples": int(sum(evaluated_num_samples)),
        "per_stream_num_samples": evaluated_num_samples,
        "top1": [float(value) for value in acc1s],
        "top5": [float(value) for value in acc5s],
        "ece": [float(value) for value in eces],
        "average_top1": float(sum(acc1s) / len(acc1s)),
        "full_checkpoint": args.full_ckpt,
        "source_checkpoint": args.source_ckpt,
        "model": args.model,
        "consistency_lr": args.consistency_lr,
        "consistency_momentum": args.consistency_momentum,
        "consistency_independent_drop_path": args.consistency_independent_drop_path,
        "consistency_anchor_mode": "full",
        "consistency_stopgrad_anchor": True,
        "consistency_prediction_path": "full",
        "baseline_lr": args.baseline_lr,
        "baseline_momentum": args.baseline_momentum,
        "effective_lrs": effective_lrs,
        "effective_drop_path_rates": effective_drop_path_rates,
        "spa_protocol": {
            "paper_section": "image_classification",
            "alpha": args.spa_alpha,
            "mask_ratio": args.spa_mask_ratio,
            "gamma": args.spa_gamma,
            "norm_lr": args.spa_norm_lr,
            "projector_lr": args.spa_projector_lr,
            "noise_lr": args.spa_noise_lr,
            "momentum": args.spa_momentum,
            "prediction_timing": "pre_update",
            "empty_selection": "no_op",
        }
        if args.method == "spa"
        else None,
        "spa_stats": spa_stats if args.method == "spa" else None,
        "analysis_trace_path": args.analysis_trace_path,
        "analysis_trace_every": args.analysis_trace_every,
        "analysis_trace_max_records": args.analysis_trace_max_records,
        "continual_corruption_order": (
            list(selected_corruptions) if args.exp_type == "continual" else None
        ),
        "continual_domain_metrics": continual_domain_metrics,
        "continual_shuffle_mode": getattr(args, "continual_shuffle_mode", None),
        "reset_at_corruption_boundary": args.exp_type not in ("continual", "mix_shifts"),
        "stream_shuffle": (
            "seeded_within_domain" if args.exp_type == "continual" else bool(args.if_shuffle)
        ),
    }
    summary_path = Path(tag2_folder) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Summary JSON: %s", summary_path)
