import argparse
import glob
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

from core.attacks import DetMOSPGDAttack
from core.loss_funcs import DetBoxAreaLoss, DetClassScoreLoss, DetScoreVarianceLoss, YOLOv8TrainLossObjective


def _parse_csv_float_list(csv_text: str):
    if csv_text is None or csv_text.strip() == "":
        return None
    return [float(x.strip()) for x in csv_text.split(",") if x.strip() != ""]


def _parse_csv_direction_list(csv_text: str):
    if csv_text is None or csv_text.strip() == "":
        return None
    values = [int(x.strip()) for x in csv_text.split(",") if x.strip() != ""]
    for value in values:
        if value not in (-1, 1):
            raise ValueError("objective_directions only supports -1 or 1")
    return values


def _parse_csv_int_list(csv_text: str):
    if csv_text is None or csv_text.strip() == "":
        return None
    return [int(x.strip()) for x in csv_text.split(",") if x.strip() != ""]


def _parse_csv_str_list(csv_text: str):
    if csv_text is None or csv_text.strip() == "":
        return None
    return [x.strip() for x in csv_text.split(",") if x.strip() != ""]


def _load_image_paths(images_dir: str) -> List[str]:
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(images_dir, ext)))
    return sorted(paths)


def _load_coco_filename_set(coco_ann_path: str):
    with open(coco_ann_path, "r", encoding="utf-8") as f:
        ann = json.load(f)
    images = ann.get("images", [])
    return {item.get("file_name") for item in images if item.get("file_name") is not None}


def _load_coco_annotations(coco_ann_path: str) -> Dict[str, Dict]:
    with open(coco_ann_path, "r", encoding="utf-8") as f:
        ann = json.load(f)

    categories = ann.get("categories", [])
    cat_id_to_idx = {cat["id"]: idx for idx, cat in enumerate(sorted(categories, key=lambda x: x["id"]))}

    images_by_id = {
        item["id"]: {
            "file_name": item["file_name"],
            "width": item["width"],
            "height": item["height"],
            "anns": [],
        }
        for item in ann.get("images", [])
    }

    for item in ann.get("annotations", []):
        if item.get("iscrowd", 0) == 1:
            continue
        image_meta = images_by_id.get(item["image_id"])
        if image_meta is None:
            continue
        image_meta["anns"].append({
            "bbox": item["bbox"],
            "cls": cat_id_to_idx[item["category_id"]],
        })

    return {meta["file_name"]: meta for meta in images_by_id.values()}


def _build_yolo_batch_from_coco(image_meta: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    anns = image_meta.get("anns", [])
    width = float(image_meta["width"])
    height = float(image_meta["height"])

    if len(anns) == 0:
        return {
            "batch_idx": torch.zeros((0,), dtype=torch.int64, device=device),
            "cls": torch.zeros((0,), dtype=torch.float32, device=device),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
        }

    classes = []
    bboxes = []
    for ann in anns:
        x, y, w, h = ann["bbox"]
        cx = (x + w / 2.0) / width
        cy = (y + h / 2.0) / height
        nw = w / width
        nh = h / height
        classes.append(float(ann["cls"]))
        bboxes.append([cx, cy, nw, nh])

    return {
        "batch_idx": torch.zeros((len(anns),), dtype=torch.int64, device=device),
        "cls": torch.tensor(classes, dtype=torch.float32, device=device),
        "bboxes": torch.tensor(bboxes, dtype=torch.float32, device=device),
    }


def _read_image_as_tensor(image_path: str, imgsz: int, device: torch.device) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image).astype(np.float32) / 255.0
    image_t = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
    image_t = F.interpolate(image_t, size=(imgsz, imgsz), mode="bilinear", align_corners=False)
    return image_t.to(device)


def _run_raw_model(model, x):
    return model.model(x)


def _extract_main_tensor(outputs):
    return DetMOSPGDAttack._extract_main_tensor(outputs)


def _scalarized_loss(
    pred_tensor: torch.Tensor,
    outputs,
    batch,
    loss_fns,
    objective_weights,
    objective_directions,
    p_ref,
    z_ref,
) -> torch.Tensor:
    per_loss = []
    for loss_fn in loss_fns:
        try:
            loss_val = loss_fn(pred_tensor=pred_tensor, outputs=outputs, batch=batch)
        except TypeError:
            loss_val = loss_fn(pred_tensor)
        if loss_val.ndim == 0:
            loss_val = loss_val.unsqueeze(0)
        per_loss.append(loss_val)

    loss_matrix = torch.stack(per_loss, dim=0)
    num_obj = loss_matrix.shape[0]

    if objective_weights is None:
        ow = torch.ones(num_obj, device=loss_matrix.device)
    else:
        ow = torch.as_tensor(objective_weights, dtype=loss_matrix.dtype, device=loss_matrix.device)
        if ow.numel() != num_obj:
            raise ValueError(f"objective_weights length {ow.numel()} != objectives {num_obj}")

    if objective_directions is None:
        od = torch.ones(num_obj, device=loss_matrix.device)
    else:
        od = torch.as_tensor(objective_directions, dtype=loss_matrix.dtype, device=loss_matrix.device)
        if od.numel() != num_obj:
            raise ValueError(f"objective_directions length {od.numel()} != objectives {num_obj}")

    transformed = ow.unsqueeze(-1) * od.unsqueeze(-1) * loss_matrix

    pref = p_ref.to(loss_matrix.device)
    z = z_ref.to(loss_matrix.device)

    scalarized = (pref.unsqueeze(-1) * (transformed - z.unsqueeze(-1))).amax(dim=0)
    return scalarized.mean()


def _infer_detections(model, x, conf: float, iou: float, max_det: int):
    results = model.predict(
        source=x,
        conf=conf,
        iou=iou,
        max_det=max_det,
        verbose=False,
    )
    boxes = results[0].boxes
    if boxes is None or boxes.xyxy is None or boxes.xyxy.numel() == 0:
        return {
            "xyxy": torch.zeros((0, 4), dtype=torch.float32, device=x.device),
            "conf": torch.zeros((0,), dtype=torch.float32, device=x.device),
            "cls": torch.zeros((0,), dtype=torch.int64, device=x.device),
        }
    return {
        "xyxy": boxes.xyxy.detach(),
        "conf": boxes.conf.detach(),
        "cls": boxes.cls.detach().to(dtype=torch.int64),
    }


def _yolo_batch_to_gt_xyxy(yolo_batch: Dict[str, torch.Tensor], imgsz: int):
    gt_bboxes = yolo_batch["bboxes"]
    if gt_bboxes.numel() == 0:
        return (
            torch.zeros((0, 4), dtype=torch.float32, device=gt_bboxes.device),
            torch.zeros((0,), dtype=torch.int64, device=gt_bboxes.device),
        )

    cx = gt_bboxes[:, 0]
    cy = gt_bboxes[:, 1]
    w = gt_bboxes[:, 2]
    h = gt_bboxes[:, 3]
    x1 = (cx - w / 2.0) * imgsz
    y1 = (cy - h / 2.0) * imgsz
    x2 = (cx + w / 2.0) * imgsz
    y2 = (cy + h / 2.0) * imgsz
    gt_xyxy = torch.stack([x1, y1, x2, y2], dim=1).clamp_(0.0, float(imgsz))
    gt_cls = yolo_batch["cls"].to(dtype=torch.int64)
    return gt_xyxy, gt_cls


def _pairwise_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32, device=boxes1.device)

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-8)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.shape[0] - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _compute_map50(
    detections_by_image: Dict[int, Dict[str, torch.Tensor]],
    gt_by_image: Dict[int, Dict[str, torch.Tensor]],
    num_classes: int,
    iou_thr: float = 0.5,
) -> float:
    aps = []
    for cls_id in range(num_classes):
        cls_dets = []
        npos = 0
        matched_gt = {}

        for img_idx, gt_data in gt_by_image.items():
            gt_cls = gt_data["cls"]
            gt_xyxy = gt_data["xyxy"]
            gt_mask = gt_cls == cls_id
            gt_boxes_cls = gt_xyxy[gt_mask]
            gt_count = int(gt_boxes_cls.shape[0])
            npos += gt_count
            matched_gt[img_idx] = torch.zeros((gt_count,), dtype=torch.bool)

        for img_idx, det_data in detections_by_image.items():
            det_cls = det_data["cls"]
            det_xyxy = det_data["xyxy"]
            det_conf = det_data["conf"]
            det_mask = det_cls == cls_id
            for i in torch.where(det_mask)[0].tolist():
                cls_dets.append((img_idx, float(det_conf[i].item()), det_xyxy[i].detach().cpu()))

        if npos == 0:
            continue

        if len(cls_dets) == 0:
            aps.append(0.0)
            continue

        cls_dets.sort(key=lambda x: x[1], reverse=True)
        tp = np.zeros((len(cls_dets),), dtype=np.float32)
        fp = np.zeros((len(cls_dets),), dtype=np.float32)

        for i, (img_idx, _conf, det_box_cpu) in enumerate(cls_dets):
            gt_data = gt_by_image[img_idx]
            gt_mask = gt_data["cls"] == cls_id
            gt_boxes_cls = gt_data["xyxy"][gt_mask]

            if gt_boxes_cls.shape[0] == 0:
                fp[i] = 1.0
                continue

            det_box = det_box_cpu.unsqueeze(0).to(dtype=torch.float32)
            gt_boxes = gt_boxes_cls.to(dtype=torch.float32)
            ious = _pairwise_iou(det_box, gt_boxes).squeeze(0).cpu().numpy()
            best_gt = int(np.argmax(ious))
            best_iou = float(ious[best_gt])

            if best_iou >= iou_thr and not matched_gt[img_idx][best_gt]:
                tp[i] = 1.0
                matched_gt[img_idx][best_gt] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(float(npos), 1e-8)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
        aps.append(_compute_ap(recalls, precisions))

    if len(aps) == 0:
        return 0.0
    return float(np.mean(aps))


def _all_gt_bboxes_xyxy(yolo_batch: Dict[str, torch.Tensor], imgsz: int) -> torch.Tensor:
    bboxes = yolo_batch["bboxes"]
    if bboxes.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.float32, device=bboxes.device)

    cx = bboxes[:, 0]
    cy = bboxes[:, 1]
    w = bboxes[:, 2]
    h = bboxes[:, 3]
    x1 = (cx - w / 2.0) * imgsz
    y1 = (cy - h / 2.0) * imgsz
    x2 = (cx + w / 2.0) * imgsz
    y2 = (cy + h / 2.0) * imgsz
    return torch.stack([x1, y1, x2, y2], dim=1).clamp_(0.0, float(imgsz))


def _select_target_bboxes(
    yolo_batch: Dict[str, torch.Tensor],
    imgsz: int,
    mode: str,
    max_targets: int,
    step_seed: int,
    deterministic: bool,
    priority_classes: List[int],
    priority_prob: float,
    area_stratified: bool,
    area_small_thr: float,
    area_medium_thr: float,
    area_mix_weights: List[float],
) -> torch.Tensor:
    boxes = _all_gt_bboxes_xyxy(yolo_batch, imgsz)
    if boxes.shape[0] == 0:
        return boxes

    bboxes_norm = yolo_batch["bboxes"]
    cls_ids = yolo_batch["cls"].to(dtype=torch.int64)
    area_norm = (bboxes_norm[:, 2] * bboxes_norm[:, 3]).clamp(min=0.0)

    area_px = (boxes[:, 2] - boxes[:, 0]).clamp(min=0.0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0.0)
    order = torch.argsort(area_px, descending=True)
    boxes_sorted = boxes[order]
    cls_sorted = cls_ids[order]
    area_norm_sorted = area_norm[order]

    k = max(1, int(max_targets))
    k = min(k, boxes_sorted.shape[0])
    use_mode = mode
    if deterministic and mode == "random":
        use_mode = "largest"

    all_idx = torch.arange(boxes_sorted.shape[0], device=boxes_sorted.device, dtype=torch.int64)

    if len(priority_classes) > 0:
        pri_set = set(int(x) for x in priority_classes)
        pri_mask = torch.tensor([int(c.item()) in pri_set for c in cls_sorted], device=boxes_sorted.device, dtype=torch.bool)
    else:
        pri_mask = torch.zeros_like(all_idx, dtype=torch.bool)

    def _take_by_mode(pool_idx: torch.Tensor, n_take: int, seed_offset: int) -> torch.Tensor:
        if pool_idx.numel() == 0 or n_take <= 0:
            return torch.zeros((0,), dtype=torch.int64, device=boxes_sorted.device)
        n_take = min(n_take, int(pool_idx.numel()))

        if use_mode == "largest":
            return pool_idx[:n_take]
        if use_mode == "cycle":
            start = int(step_seed + seed_offset) % int(pool_idx.numel())
            idx = [(start + i) % int(pool_idx.numel()) for i in range(n_take)]
            return pool_idx[idx]
        if use_mode == "all":
            return pool_idx[:n_take]

        # random mode, optionally with area stratification
        if not area_stratified:
            rnd = torch.randperm(pool_idx.numel(), device=boxes_sorted.device)[:n_take]
            return pool_idx[rnd]

        w_small, w_medium, w_large = area_mix_weights
        weights = torch.tensor([w_small, w_medium, w_large], device=boxes_sorted.device, dtype=torch.float32)

        small_mask = area_norm_sorted[pool_idx] <= area_small_thr
        medium_mask = (area_norm_sorted[pool_idx] > area_small_thr) & (area_norm_sorted[pool_idx] <= area_medium_thr)
        large_mask = area_norm_sorted[pool_idx] > area_medium_thr

        bins = [
            pool_idx[small_mask].tolist(),
            pool_idx[medium_mask].tolist(),
            pool_idx[large_mask].tolist(),
        ]

        selected = []
        for _ in range(n_take):
            avail = torch.tensor([len(bins[0]) > 0, len(bins[1]) > 0, len(bins[2]) > 0], device=boxes_sorted.device)
            if not bool(avail.any()):
                break
            p = weights.clone()
            p[~avail] = 0.0
            if float(p.sum().item()) <= 0.0:
                p = avail.to(dtype=torch.float32)
            p = p / p.sum()
            bin_id = int(torch.multinomial(p, num_samples=1).item())

            choose_j = random.randrange(len(bins[bin_id]))
            chosen = bins[bin_id].pop(choose_j)
            selected.append(chosen)

        if len(selected) == 0:
            return torch.zeros((0,), dtype=torch.int64, device=boxes_sorted.device)
        return torch.tensor(selected, device=boxes_sorted.device, dtype=torch.int64)

    if use_mode == "all":
        return boxes_sorted

    if pri_mask.any() and priority_prob > 0.0:
        pri_idx = all_idx[pri_mask]
        non_idx = all_idx[~pri_mask]
        if deterministic:
            n_pri = min(k, int(pri_idx.numel()))
        else:
            n_pri = min(int(round(k * priority_prob)), int(pri_idx.numel()))
        sel_pri = _take_by_mode(pri_idx, n_pri, seed_offset=0)

        remain = k - int(sel_pri.numel())
        if remain > 0:
            used_mask = torch.zeros_like(all_idx, dtype=torch.bool)
            if sel_pri.numel() > 0:
                used_mask[sel_pri] = True
            pool_rest = all_idx[~used_mask]
            if non_idx.numel() > 0:
                # Prefer non-priority for diversity when available.
                non_rest = non_idx[~torch.isin(non_idx, sel_pri)]
                sel_rest = _take_by_mode(non_rest, remain, seed_offset=17)
                remain2 = remain - int(sel_rest.numel())
                if remain2 > 0:
                    pool_rest2 = pool_rest[~torch.isin(pool_rest, sel_rest)]
                    sel_extra = _take_by_mode(pool_rest2, remain2, seed_offset=31)
                    sel_idx = torch.cat([sel_pri, sel_rest, sel_extra], dim=0)
                else:
                    sel_idx = torch.cat([sel_pri, sel_rest], dim=0)
            else:
                sel_rest = _take_by_mode(pool_rest, remain, seed_offset=17)
                sel_idx = torch.cat([sel_pri, sel_rest], dim=0)
        else:
            sel_idx = sel_pri
    else:
        sel_idx = _take_by_mode(all_idx, k, seed_offset=0)

    if sel_idx.numel() == 0:
        return boxes_sorted[:k]
    return boxes_sorted[sel_idx]


def _sample_patch_quad(
    target_xyxy: torch.Tensor,
    imgsz: int,
    patch_rel_size: float,
    rot_deg: float,
    trans_frac: float,
    perspective_jitter: float,
    scale_jitter: float,
    deterministic: bool,
) -> torch.Tensor:
    x1, y1, x2, y2 = target_xyxy.tolist()
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    base = patch_rel_size * min(bw, bh)
    if deterministic:
        scale = 1.0
        angle = 0.0
        dx = 0.0
        dy = 0.0
        jitter = 0.0
    else:
        scale = 1.0 + random.uniform(-scale_jitter, scale_jitter)
        angle = np.deg2rad(random.uniform(-rot_deg, rot_deg))
        dx = random.uniform(-trans_frac, trans_frac) * bw
        dy = random.uniform(-trans_frac, trans_frac) * bh
        jitter = perspective_jitter

    pw = max(base * scale, 2.0)
    ph = max(base * scale, 2.0)
    ccx = np.clip(cx + dx, x1 + pw * 0.5, x2 - pw * 0.5)
    ccy = np.clip(cy + dy, y1 + ph * 0.5, y2 - ph * 0.5)

    corners = np.array(
        [
            [-pw * 0.5, -ph * 0.5],
            [pw * 0.5, -ph * 0.5],
            [pw * 0.5, ph * 0.5],
            [-pw * 0.5, ph * 0.5],
        ],
        dtype=np.float32,
    )

    if not deterministic and jitter > 0:
        corners += np.random.uniform(-jitter, jitter, size=corners.shape).astype(np.float32) * np.array([pw, ph], dtype=np.float32)

    rot = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ],
        dtype=np.float32,
    )
    corners = corners @ rot.T
    corners[:, 0] += ccx
    corners[:, 1] += ccy
    corners[:, 0] = np.clip(corners[:, 0], 0.0, imgsz - 1.0)
    corners[:, 1] = np.clip(corners[:, 1], 0.0, imgsz - 1.0)

    return torch.from_numpy(corners)


def _homography_from_unit_square(dst_quad: torch.Tensor) -> torch.Tensor:
    src = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        dtype=dst_quad.dtype,
        device=dst_quad.device,
    )

    rows = []
    rhs = []
    for i in range(4):
        u = src[i, 0]
        v = src[i, 1]
        x = dst_quad[i, 0]
        y = dst_quad[i, 1]
        rows.append(torch.stack([u, v, torch.tensor(1.0, device=dst_quad.device), torch.tensor(0.0, device=dst_quad.device), torch.tensor(0.0, device=dst_quad.device), torch.tensor(0.0, device=dst_quad.device), -x * u, -x * v]))
        rows.append(torch.stack([torch.tensor(0.0, device=dst_quad.device), torch.tensor(0.0, device=dst_quad.device), torch.tensor(0.0, device=dst_quad.device), u, v, torch.tensor(1.0, device=dst_quad.device), -y * u, -y * v]))
        rhs.append(x)
        rhs.append(y)

    a = torch.stack(rows, dim=0)
    b = torch.stack(rhs, dim=0)
    h = torch.linalg.solve(a, b)
    h11, h12, h13, h21, h22, h23, h31, h32 = h
    h_mat = torch.stack(
        [
            torch.stack([h11, h12, h13]),
            torch.stack([h21, h22, h23]),
            torch.stack([h31, h32, torch.tensor(1.0, device=dst_quad.device)]),
        ],
        dim=0,
    )
    return h_mat


def _warp_patch_to_image(
    patch_img: torch.Tensor,
    patch_mask: torch.Tensor,
    dst_quad: torch.Tensor,
    out_h: int,
    out_w: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = patch_img.device
    dtype = patch_img.dtype

    h_mat = _homography_from_unit_square(dst_quad.to(device=device, dtype=dtype))
    h_inv = torch.linalg.inv(h_mat)

    ys = torch.linspace(0.0, float(out_h - 1), out_h, device=device, dtype=dtype)
    xs = torch.linspace(0.0, float(out_w - 1), out_w, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(xx)

    pix = torch.stack([xx, yy, ones], dim=-1)
    src = torch.matmul(pix, h_inv.t())
    denom = src[..., 2:3].clamp(min=1e-6)
    uv = src[..., :2] / denom

    grid = torch.empty((1, out_h, out_w, 2), device=device, dtype=dtype)
    grid[..., 0] = uv[..., 0] * 2.0 - 1.0
    grid[..., 1] = uv[..., 1] * 2.0 - 1.0

    patch_canvas = F.grid_sample(patch_img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    mask_canvas = F.grid_sample(patch_mask, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    mask_canvas = mask_canvas.clamp(0.0, 1.0)
    return patch_canvas, mask_canvas


def _apply_camera_eot(
    x: torch.Tensor,
    brightness: float,
    contrast: float,
    color_shift: float,
    noise_std: float,
    blur_prob: float,
    blur_sigma: float,
    use_ste_jpeg: bool,
) -> torch.Tensor:
    out = x
    if brightness > 0:
        out = out + torch.empty(1, device=x.device).uniform_(-brightness, brightness).view(1, 1, 1, 1)
    if contrast > 0:
        scale = torch.empty(1, device=x.device).uniform_(1.0 - contrast, 1.0 + contrast).view(1, 1, 1, 1)
        out = (out - 0.5) * scale + 0.5
    if color_shift > 0:
        gains = torch.empty((1, 3, 1, 1), device=x.device).uniform_(1.0 - color_shift, 1.0 + color_shift)
        out = out * gains
    if noise_std > 0:
        out = out + torch.randn_like(out) * noise_std

    if blur_prob > 0 and random.random() < blur_prob:
        sigma = max(blur_sigma, 1e-4)
        k = 5
        ax = torch.arange(k, device=x.device, dtype=x.dtype) - (k - 1) / 2.0
        gauss = torch.exp(-0.5 * (ax / sigma) ** 2)
        gauss = gauss / gauss.sum()
        kernel2d = torch.outer(gauss, gauss)
        weight = kernel2d.view(1, 1, k, k).repeat(3, 1, 1, 1)
        out = F.conv2d(out, weight, padding=k // 2, groups=3)

    out = out.clamp(0.0, 1.0)
    if use_ste_jpeg:
        q = torch.round(out * 255.0) / 255.0
        out = out + (q - out).detach()
        out = out.clamp(0.0, 1.0)
    return out


def _total_variation(x: torch.Tensor) -> torch.Tensor:
    tv_h = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return tv_h + tv_w


def _nps_simple(x: torch.Tensor) -> torch.Tensor:
    # A compact printable-color proxy: encourage 8-bit printable levels.
    x8 = torch.round(x * 255.0) / 255.0
    return torch.mean(torch.abs(x - x8))


def _apply_patch_on_target(
    x: torch.Tensor,
    yolo_batch: Dict[str, torch.Tensor],
    patch_img: torch.Tensor,
    args,
    deterministic: bool,
    step_seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    target_boxes = _select_target_bboxes(
        yolo_batch=yolo_batch,
        imgsz=args.imgsz,
        mode=args.patch_target_mode,
        max_targets=args.targets_per_image,
        step_seed=step_seed,
        deterministic=deterministic,
        priority_classes=args.target_priority_classes,
        priority_prob=args.target_priority_prob,
        area_stratified=args.area_stratified,
        area_small_thr=args.area_small_thr,
        area_medium_thr=args.area_medium_thr,
        area_mix_weights=args.area_mix_weights,
    )
    if target_boxes.shape[0] == 0:
        return x, torch.zeros_like(x[:, :1, :, :])

    n_pos = 1 if deterministic else max(1, int(args.positions_per_target))
    scale_choices = args.patch_rel_scales if len(args.patch_rel_scales) > 0 else [args.patch_rel_size]
    blended = x
    union_mask = torch.zeros_like(x[:, :1, :, :])
    patch_mask = torch.ones((1, 1, patch_img.shape[-2], patch_img.shape[-1]), device=x.device, dtype=x.dtype)

    for box_idx in range(target_boxes.shape[0]):
        target_box = target_boxes[box_idx]
        for _ in range(n_pos):
            if deterministic:
                rel_size = float(scale_choices[len(scale_choices) // 2])
            else:
                rel_size = float(random.choice(scale_choices))

            quad = _sample_patch_quad(
                target_xyxy=target_box,
                imgsz=args.imgsz,
                patch_rel_size=rel_size,
                rot_deg=0.0 if deterministic else args.eot_rot_deg,
                trans_frac=0.0 if deterministic else args.eot_translate_frac,
                perspective_jitter=0.0 if deterministic else args.eot_perspective,
                scale_jitter=0.0 if deterministic else args.eot_scale_jitter,
                deterministic=deterministic,
            ).to(device=x.device, dtype=x.dtype)

            patch_canvas, mask_canvas = _warp_patch_to_image(
                patch_img=patch_img,
                patch_mask=patch_mask,
                dst_quad=quad,
                out_h=x.shape[-2],
                out_w=x.shape[-1],
            )
            blended = blended * (1.0 - mask_canvas) + patch_canvas * mask_canvas
            union_mask = torch.maximum(union_mask, mask_canvas)

    return blended.clamp(0.0, 1.0), union_mask


def _draw_boxes(image_t: torch.Tensor, det: Dict[str, torch.Tensor], class_names: Dict[int, str], conf_thr: float) -> Image.Image:
    arr = (image_t.squeeze(0).detach().cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    xyxy = det["xyxy"].detach().cpu().numpy()
    conf = det["conf"].detach().cpu().numpy()
    cls = det["cls"].detach().cpu().numpy()

    for i in range(xyxy.shape[0]):
        if conf[i] < conf_thr:
            continue
        x1, y1, x2, y2 = xyxy[i].tolist()
        c = int(cls[i])
        name = class_names.get(c, str(c))
        text = f"{name}:{conf[i]:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        draw.text((x1 + 2, y1 + 2), text, fill=(255, 255, 0))

    return img


def _save_visual_triplet(
    out_path: str,
    x_clean: torch.Tensor,
    x_adv: torch.Tensor,
    det_clean: Dict[str, torch.Tensor],
    det_adv: Dict[str, torch.Tensor],
    class_names: Dict[int, str],
    conf_thr: float,
):
    clean_img = _draw_boxes(x_clean, det_clean, class_names, conf_thr)
    adv_img = _draw_boxes(x_adv, det_adv, class_names, conf_thr)

    delta = torch.abs(x_adv - x_clean).mean(dim=1, keepdim=True)
    delta = (delta / (delta.max() + 1e-8)).repeat(1, 3, 1, 1)
    delta_arr = (delta.squeeze(0).detach().cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    delta_img = Image.fromarray(delta_arr)

    w, h = clean_img.size
    canvas = Image.new("RGB", (w * 3, h), (20, 20, 20))
    canvas.paste(clean_img, (0, 0))
    canvas.paste(adv_img, (w, 0))
    canvas.paste(delta_img, (w * 2, 0))
    canvas.save(out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Physical-style target-attached patch attack (EOT, YOLOv8)")

    parser.add_argument("--use_cuda", type=bool, default=True)
    parser.add_argument("--det_model", type=str, default="yolov8n.pt")
    parser.add_argument("--images_dir", type=str, default="datasets/coco/val2017")
    parser.add_argument("--coco_ann", type=str, default="datasets/coco/annotations/instances_val2017.json")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max_images", type=int, default=80)

    parser.add_argument("--loss_profile", type=str, default="yolo_train", choices=["proxy", "yolo_train", "hybrid"])
    parser.add_argument("--loss_num", type=int, default=3)
    parser.add_argument("--objective_weights", type=str, default="")
    parser.add_argument("--objective_directions", type=str, default="")

    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--patch_steps", type=int, default=300)
    parser.add_argument("--patch_lr", type=float, default=0.08)
    parser.add_argument("--patch_rel_size", type=float, default=0.35)
    parser.add_argument("--patch_rel_scales", type=str, default="", help="Comma-separated patch relative scales, e.g. 0.25,0.35,0.45")
    parser.add_argument("--patch_target_mode", type=str, default="random", choices=["largest", "random", "cycle", "all"])
    parser.add_argument("--targets_per_image", type=int, default=2)
    parser.add_argument("--positions_per_target", type=int, default=2)
    parser.add_argument("--target_priority_classes", type=str, default="", help="Comma-separated preferred class indices, e.g. 0,2")
    parser.add_argument("--target_priority_class_names", type=str, default="", help="Comma-separated preferred class names, e.g. person,car")
    parser.add_argument("--target_priority_prob", type=float, default=0.7, help="Approx ratio of preferred-class targets in selection")
    parser.add_argument("--area_stratified", action="store_true", help="Enable small/medium/large stratified target sampling")
    parser.add_argument("--area_small_thr", type=float, default=0.01, help="Normalized area threshold for small objects")
    parser.add_argument("--area_medium_thr", type=float, default=0.05, help="Normalized area threshold for medium objects")
    parser.add_argument("--area_mix_weights", type=str, default="1,1,1", help="Sampling weights for small,medium,large bins")

    parser.add_argument("--eot_samples", type=int, default=4)
    parser.add_argument("--eot_rot_deg", type=float, default=25.0)
    parser.add_argument("--eot_translate_frac", type=float, default=0.2)
    parser.add_argument("--eot_scale_jitter", type=float, default=0.25)
    parser.add_argument("--eot_perspective", type=float, default=0.10)
    parser.add_argument("--eot_brightness", type=float, default=0.18)
    parser.add_argument("--eot_contrast", type=float, default=0.20)
    parser.add_argument("--eot_color_shift", type=float, default=0.15)
    parser.add_argument("--eot_noise_std", type=float, default=0.02)
    parser.add_argument("--eot_blur_prob", type=float, default=0.35)
    parser.add_argument("--eot_blur_sigma", type=float, default=1.0)
    parser.add_argument("--eot_ste_jpeg", action="store_true")

    parser.add_argument("--tv_weight", type=float, default=0.01)
    parser.add_argument("--nps_weight", type=float, default=0.01)

    parser.add_argument("--eval_conf", type=float, default=0.5)
    parser.add_argument("--eval_iou_nms", type=float, default=0.7)
    parser.add_argument("--eval_iou_match", type=float, default=0.5)
    parser.add_argument("--eval_max_det", type=int, default=300)

    parser.add_argument("--vis_images", type=int, default=2)
    parser.add_argument("--results_dir", type=str, default="results_det_patch")
    parser.add_argument("--seed", type=int, default=123)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    objective_weights = _parse_csv_float_list(args.objective_weights)
    objective_directions = _parse_csv_direction_list(args.objective_directions)
    patch_rel_scales = _parse_csv_float_list(args.patch_rel_scales)
    target_priority_classes = _parse_csv_int_list(args.target_priority_classes)
    target_priority_class_names = _parse_csv_str_list(args.target_priority_class_names)
    area_mix_weights = _parse_csv_float_list(args.area_mix_weights)
    if patch_rel_scales is None or len(patch_rel_scales) == 0:
        patch_rel_scales = [args.patch_rel_size]
    if area_mix_weights is None or len(area_mix_weights) == 0:
        area_mix_weights = [1.0, 1.0, 1.0]
    if len(area_mix_weights) != 3:
        raise ValueError("area_mix_weights must have exactly 3 values: small,medium,large")
    if any(scale <= 0.0 for scale in patch_rel_scales):
        raise ValueError("patch_rel_scales must be positive")
    if any(w < 0.0 for w in area_mix_weights):
        raise ValueError("area_mix_weights must be non-negative")
    if args.area_small_thr <= 0.0 or args.area_medium_thr <= 0.0 or args.area_small_thr >= args.area_medium_thr:
        raise ValueError("Require 0 < area_small_thr < area_medium_thr")
    if args.target_priority_prob < 0.0 or args.target_priority_prob > 1.0:
        raise ValueError("target_priority_prob must be in [0,1]")
    args.patch_rel_scales = sorted(patch_rel_scales)
    args.target_priority_classes = [] if target_priority_classes is None else sorted(set(target_priority_classes))
    args.target_priority_class_names = [] if target_priority_class_names is None else target_priority_class_names
    args.area_mix_weights = [float(x) for x in area_mix_weights]
    if args.targets_per_image < 1:
        raise ValueError("targets_per_image must be >= 1")
    if args.positions_per_target < 1:
        raise ValueError("positions_per_target must be >= 1")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("ultralytics is required. install with: uv add ultralytics") from exc

    device = torch.device("cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu")

    model = YOLO(args.det_model)
    model.model.to(device)
    model.model.eval()

    names_raw = getattr(model.model, "names", None)
    if isinstance(names_raw, dict):
        idx_to_name = {int(k): str(v) for k, v in names_raw.items()}
    elif isinstance(names_raw, list):
        idx_to_name = {i: str(v) for i, v in enumerate(names_raw)}
    else:
        idx_to_name = {}

    name_to_idx = {name.lower(): idx for idx, name in idx_to_name.items()}
    resolved_by_name = []
    for cls_name in args.target_priority_class_names:
        key = cls_name.lower()
        if key not in name_to_idx:
            available = ",".join(sorted(name_to_idx.keys())[:30])
            raise ValueError(
                f"Unknown class name in --target_priority_class_names: {cls_name}. "
                f"Examples of available names: {available}"
            )
        resolved_by_name.append(int(name_to_idx[key]))

    args.target_priority_classes = sorted(set(args.target_priority_classes + resolved_by_name))

    coco_meta_by_name = _load_coco_annotations(args.coco_ann)

    proxy_losses = [
        DetClassScoreLoss(reduction="none"),
        DetBoxAreaLoss(reduction="none"),
        DetScoreVarianceLoss(reduction="none"),
    ]
    yolo_train_losses = [
        YOLOv8TrainLossObjective(model.model, component="box", reduction="none"),
        YOLOv8TrainLossObjective(model.model, component="cls", reduction="none"),
        YOLOv8TrainLossObjective(model.model, component="dfl", reduction="none"),
    ]

    if args.loss_profile == "proxy":
        loss_candidates = proxy_losses
    elif args.loss_profile == "yolo_train":
        loss_candidates = yolo_train_losses
    else:
        loss_candidates = [proxy_losses[0], *yolo_train_losses, proxy_losses[2]]

    if args.loss_num > len(loss_candidates):
        raise ValueError(f"loss_num={args.loss_num} exceeds losses={len(loss_candidates)}")
    use_losses = loss_candidates[:args.loss_num]

    if objective_weights is not None and len(objective_weights) != len(use_losses):
        raise ValueError("objective_weights length mismatch")
    if objective_directions is not None and len(objective_directions) != len(use_losses):
        raise ValueError("objective_directions length mismatch")

    num_m = len(use_losses)
    z_ref = torch.zeros(num_m, device=device)
    p_ref = torch.ones(num_m, device=device) / num_m

    image_paths = _load_image_paths(args.images_dir)
    coco_names = _load_coco_filename_set(args.coco_ann)
    image_paths = [p for p in image_paths if os.path.basename(p) in coco_names]
    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]
    if len(image_paths) == 0:
        raise ValueError("No matched images found")

    patch_param = torch.zeros((1, 3, args.patch_size, args.patch_size), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([patch_param], lr=args.patch_lr)

    t0 = time.time()

    train_paths = [p for p in image_paths if len(coco_meta_by_name[os.path.basename(p)].get("anns", [])) > 0]
    if len(train_paths) == 0:
        raise ValueError("No train images with GT boxes for patch placement")

    print(f"[PatchTrain] train images with GT: {len(train_paths)}")
    progress = tqdm(range(args.patch_steps), desc="Training universal patch")
    for step in progress:
        img_path = train_paths[step % len(train_paths)]
        x = _read_image_as_tensor(img_path, args.imgsz, device)
        file_name = os.path.basename(img_path)
        yolo_batch = _build_yolo_batch_from_coco(coco_meta_by_name[file_name], device)

        patch_img = torch.sigmoid(patch_param)
        eot_obj = 0.0

        for eot_idx in range(args.eot_samples):
            x_p, _ = _apply_patch_on_target(
                x=x,
                yolo_batch=yolo_batch,
                patch_img=patch_img,
                args=args,
                deterministic=False,
                step_seed=step * args.eot_samples + eot_idx,
            )
            x_p = _apply_camera_eot(
                x=x_p,
                brightness=args.eot_brightness,
                contrast=args.eot_contrast,
                color_shift=args.eot_color_shift,
                noise_std=args.eot_noise_std,
                blur_prob=args.eot_blur_prob,
                blur_sigma=args.eot_blur_sigma,
                use_ste_jpeg=args.eot_ste_jpeg,
            )
            outputs = _run_raw_model(model, x_p)
            pred = _extract_main_tensor(outputs)
            obj = _scalarized_loss(
                pred_tensor=pred,
                outputs=outputs,
                batch=yolo_batch,
                loss_fns=use_losses,
                objective_weights=objective_weights,
                objective_directions=objective_directions,
                p_ref=p_ref,
                z_ref=z_ref,
            )
            eot_obj = eot_obj + obj

        eot_obj = eot_obj / float(args.eot_samples)
        tv = _total_variation(patch_img)
        nps = _nps_simple(patch_img)
        reg = args.tv_weight * tv + args.nps_weight * nps

        loss = -eot_obj + reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (step + 1) % 20 == 0:
            progress.set_postfix(obj=float(eot_obj.item()), tv=float(tv.item()), nps=float(nps.item()))

    patch_final = torch.sigmoid(patch_param).detach()

    class_names_raw = getattr(model.model, "names", None)
    if isinstance(class_names_raw, dict):
        class_names = {int(k): str(v) for k, v in class_names_raw.items()}
    elif isinstance(class_names_raw, list):
        class_names = {i: str(n) for i, n in enumerate(class_names_raw)}
    else:
        class_names = {}

    num_classes = len(class_names) if len(class_names) > 0 else 80

    gt_by_image = {}
    clean_dets_by_image = {}
    adv_dets_by_image = {}

    vis_records = []

    for img_idx, image_path in enumerate(tqdm(image_paths, desc="Evaluating patched attack")):
        x = _read_image_as_tensor(image_path, args.imgsz, device)
        file_name = os.path.basename(image_path)
        yolo_batch = _build_yolo_batch_from_coco(coco_meta_by_name[file_name], device)

        gt_xyxy, gt_cls = _yolo_batch_to_gt_xyxy(yolo_batch, args.imgsz)
        gt_by_image[img_idx] = {
            "xyxy": gt_xyxy.detach().cpu(),
            "cls": gt_cls.detach().cpu(),
        }

        x_adv, _ = _apply_patch_on_target(
            x=x,
            yolo_batch=yolo_batch,
            patch_img=patch_final,
            args=args,
            deterministic=True,
            step_seed=img_idx,
        )

        clean_det = _infer_detections(model, x, conf=args.eval_conf, iou=args.eval_iou_nms, max_det=args.eval_max_det)
        adv_det = _infer_detections(model, x_adv, conf=args.eval_conf, iou=args.eval_iou_nms, max_det=args.eval_max_det)

        clean_dets_by_image[img_idx] = {
            "xyxy": clean_det["xyxy"].detach().cpu(),
            "conf": clean_det["conf"].detach().cpu(),
            "cls": clean_det["cls"].detach().cpu(),
        }
        adv_dets_by_image[img_idx] = {
            "xyxy": adv_det["xyxy"].detach().cpu(),
            "conf": adv_det["conf"].detach().cpu(),
            "cls": adv_det["cls"].detach().cpu(),
        }

        if len(vis_records) < args.vis_images:
            vis_records.append((file_name, x.detach().cpu(), x_adv.detach().cpu(), clean_det, adv_det))

    map50_clean = _compute_map50(clean_dets_by_image, gt_by_image, num_classes=num_classes, iou_thr=args.eval_iou_match)
    map50_adv = _compute_map50(adv_dets_by_image, gt_by_image, num_classes=num_classes, iou_thr=args.eval_iou_match)
    map50_drop = (map50_clean - map50_adv) / max(map50_clean, 1e-8)

    out_dir = os.path.join(
        args.results_dir,
        "yolov8",
        f"patch{args.patch_size}",
        f"steps{args.patch_steps}",
        f"loss{args.loss_num}",
    )
    os.makedirs(out_dir, exist_ok=True)

    patch_png = os.path.join(out_dir, "patch_final.png")
    patch_np = (patch_final.squeeze(0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(patch_np).save(patch_png)

    for i, (fname, x_clean, x_adv, det_clean, det_adv) in enumerate(vis_records):
        vis_path = os.path.join(out_dir, f"vis_{i+1}_{os.path.splitext(fname)[0]}.png")
        _save_visual_triplet(
            out_path=vis_path,
            x_clean=x_clean.to(device),
            x_adv=x_adv.to(device),
            det_clean={k: v.to(device) for k, v in det_clean.items()},
            det_adv={k: v.to(device) for k, v in det_adv.items()},
            class_names=class_names,
            conf_thr=args.eval_conf,
        )

    out_file = os.path.join(out_dir, f"summary_{time.strftime('%Y%m%d-%H%M%S')}.txt")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"det_model\t{args.det_model}\n")
        f.write(f"images_dir\t{args.images_dir}\n")
        f.write(f"num_images\t{len(image_paths)}\n")
        f.write(f"patch_size\t{args.patch_size}\n")
        f.write(f"patch_steps\t{args.patch_steps}\n")
        f.write(f"patch_lr\t{args.patch_lr}\n")
        f.write(f"patch_rel_size\t{args.patch_rel_size}\n")
        f.write(f"patch_rel_scales\t{args.patch_rel_scales}\n")
        f.write(f"patch_target_mode\t{args.patch_target_mode}\n")
        f.write(f"targets_per_image\t{args.targets_per_image}\n")
        f.write(f"positions_per_target\t{args.positions_per_target}\n")
        f.write(f"target_priority_classes\t{args.target_priority_classes}\n")
        f.write(f"target_priority_class_names\t{args.target_priority_class_names}\n")
        f.write(f"target_priority_prob\t{args.target_priority_prob}\n")
        f.write(f"area_stratified\t{args.area_stratified}\n")
        f.write(f"area_small_thr\t{args.area_small_thr}\n")
        f.write(f"area_medium_thr\t{args.area_medium_thr}\n")
        f.write(f"area_mix_weights\t{args.area_mix_weights}\n")
        f.write(f"eot_samples\t{args.eot_samples}\n")
        f.write(f"eot_rot_deg\t{args.eot_rot_deg}\n")
        f.write(f"eot_translate_frac\t{args.eot_translate_frac}\n")
        f.write(f"eot_scale_jitter\t{args.eot_scale_jitter}\n")
        f.write(f"eot_perspective\t{args.eot_perspective}\n")
        f.write(f"eot_brightness\t{args.eot_brightness}\n")
        f.write(f"eot_contrast\t{args.eot_contrast}\n")
        f.write(f"eot_color_shift\t{args.eot_color_shift}\n")
        f.write(f"eot_noise_std\t{args.eot_noise_std}\n")
        f.write(f"eot_blur_prob\t{args.eot_blur_prob}\n")
        f.write(f"tv_weight\t{args.tv_weight}\n")
        f.write(f"nps_weight\t{args.nps_weight}\n")
        f.write(f"loss_profile\t{args.loss_profile}\n")
        f.write(f"loss_num\t{args.loss_num}\n")
        f.write(f"mAP_iou{args.eval_iou_match}_clean\t{map50_clean}\n")
        f.write(f"mAP_iou{args.eval_iou_match}_adv\t{map50_adv}\n")
        f.write(f"relative_mAP_drop\t{map50_drop}\n")
        f.write(f"run_time\t{time.time() - t0}\n")
        f.write(f"patch_png\t{patch_png}\n")

    print(f"[PatchAttack] Images: {len(image_paths)}")
    print(f"[PatchAttack] mAP@IoU{args.eval_iou_match:.2f} clean: {map50_clean:.6f}")
    print(f"[PatchAttack] mAP@IoU{args.eval_iou_match:.2f} adv:   {map50_adv:.6f}")
    print(f"[PatchAttack] Relative mAP drop: {map50_drop:.6%}")
    print(f"[PatchAttack] Patch image: {patch_png}")
    print(f"[PatchAttack] Summary: {out_file}")
