import argparse
import glob
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from core.attacks import DetMOSPGDAttack
from core.loss_funcs import DetClassScoreLoss, DetBoxAreaLoss, DetScoreVarianceLoss, YOLOv8TrainLossObjective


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


def _extract_main_tensor(outputs):
    return DetMOSPGDAttack._extract_main_tensor(outputs)


def _to_bnc(pred_tensor: torch.Tensor) -> torch.Tensor:
    if pred_tensor.ndim > 3:
        pred_tensor = pred_tensor.flatten(start_dim=2)
    if pred_tensor.ndim != 3:
        raise ValueError("Unexpected detection output shape")
    if pred_tensor.shape[-1] >= 6:
        return pred_tensor
    return pred_tensor.transpose(1, 2)


def _mean_cls_score(pred_tensor: torch.Tensor) -> float:
    pred = _to_bnc(pred_tensor)
    if pred.shape[-1] <= 4:
        return 0.0
    cls_score = torch.sigmoid(pred[..., 4:]).amax(dim=-1).mean()
    return cls_score.item()


def _run_raw_model(model, x):
    return model.model(x)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MVP: Multi-objective adversarial attack for YOLOv8 detection")

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--use_cuda", type=bool, default=True)

    parser.add_argument("--det_model", type=str, default="yolov8n.pt")
    parser.add_argument("--images_dir", type=str, default="datasets/coco/val2017")
    parser.add_argument("--coco_ann", type=str, default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max_images", type=int, default=200)
    parser.add_argument("--loss_profile", type=str, default="yolo_train", choices=["proxy", "yolo_train", "hybrid"])

    parser.add_argument("--atk_eps", type=float, default=8.0 / 255.0)
    parser.add_argument("--atk_steps", type=int, default=50)
    parser.add_argument("--atk_step_size", type=float, default=2.0 / 255.0)
    parser.add_argument("--atk_restarts", type=int, default=5)
    parser.add_argument("--atk_momentum", type=float, default=0.75)
    parser.add_argument("--objective_weights", type=str, default="", help="Comma-separated per-objective weights, e.g. 1.0,2.0,0.5")
    parser.add_argument("--objective_directions", type=str, default="", help="Comma-separated per-objective directions in {-1,1}")

    parser.add_argument("--loss_num", type=int, default=3)
    parser.add_argument("--K", type=int, default=1)

    parser.add_argument("--results_dir", type=str, default="results_det")
    parser.add_argument("--eval_conf", type=float, default=0.5)
    parser.add_argument("--eval_iou_nms", type=float, default=0.7)
    parser.add_argument("--eval_iou_match", type=float, default=0.5)
    parser.add_argument("--eval_max_det", type=int, default=300)

    args = parser.parse_args()

    if args.batch_size != 1:
        print("[Warning] MVP currently runs with batch_size=1. Forcing batch_size to 1.")
    args.batch_size = 1

    objective_weights = _parse_csv_float_list(args.objective_weights)
    objective_directions = _parse_csv_direction_list(args.objective_directions)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for run_attack_det.py. Please install: uv add ultralytics"
        ) from exc

    device = torch.device("cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu")

    model = YOLO(args.det_model)
    model.model.to(device)
    model.model.eval()

    coco_meta_by_name = {}
    if args.coco_ann and os.path.exists(args.coco_ann):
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
        raise ValueError(f"loss_num={args.loss_num} exceeds available losses={len(loss_candidates)} for profile={args.loss_profile}")
    use_losses = loss_candidates[:args.loss_num]

    if objective_weights is not None and len(objective_weights) != len(use_losses):
        raise ValueError(f"objective_weights length {len(objective_weights)} != selected losses {len(use_losses)}")
    if objective_directions is not None and len(objective_directions) != len(use_losses):
        raise ValueError(f"objective_directions length {len(objective_directions)} != selected losses {len(use_losses)}")

    num_m = len(use_losses)
    z_ref = torch.zeros(num_m, device=device)
    p_ref = torch.ones(num_m, device=device) / num_m

    attack = DetMOSPGDAttack(
        predict=lambda x: _run_raw_model(model, x),
        loss_fns=use_losses,
        eps=args.atk_eps,
        step_size=args.atk_step_size,
        n_steps=args.atk_steps,
        n_restarts=args.atk_restarts,
        momentum=args.atk_momentum,
        random_start=True,
        z_ref=z_ref,
        p_ref=p_ref,
        z_ref_adapt=False,
        objective_weights=objective_weights,
        objective_directions=objective_directions,
    )

    image_paths = _load_image_paths(args.images_dir)
    if args.coco_ann:
        if os.path.exists(args.coco_ann):
            coco_names = _load_coco_filename_set(args.coco_ann)
            image_paths = [p for p in image_paths if os.path.basename(p) in coco_names]
        else:
            print(f"[Warning] COCO annotation file not found: {args.coco_ann}. Skip annotation filtering.")

    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]

    if len(image_paths) == 0:
        raise ValueError("No images found. Please check --images_dir and --coco_ann")

    t0 = time.time()
    score_clean_sum = 0.0
    score_adv_sum = 0.0
    obj_clean_sum = 0.0
    obj_adv_sum = 0.0
    success_count = 0

    num_classes = len(getattr(model.model, "names", []))
    if num_classes == 0:
        num_classes = 80

    gt_by_image = {}
    clean_dets_by_image = {}
    adv_dets_by_image = {}

    for img_idx, image_path in enumerate(tqdm(image_paths, desc="Running det attack")):
        x = _read_image_as_tensor(image_path, args.imgsz, device)
        file_name = os.path.basename(image_path)
        yolo_batch = None
        if file_name in coco_meta_by_name:
            yolo_batch = _build_yolo_batch_from_coco(coco_meta_by_name[file_name], device)
        if args.loss_profile in {"yolo_train", "hybrid"} and yolo_batch is None:
            raise ValueError(f"Missing COCO annotation for image: {file_name}")

        if yolo_batch is not None:
            gt_xyxy, gt_cls = _yolo_batch_to_gt_xyxy(yolo_batch, args.imgsz)
            gt_by_image[img_idx] = {
                "xyxy": gt_xyxy.detach().cpu(),
                "cls": gt_cls.detach().cpu(),
            }

        with torch.no_grad():
            out_clean = _extract_main_tensor(_run_raw_model(model, x))
            score_clean = _mean_cls_score(out_clean)
            clean_det = _infer_detections(
                model,
                x,
                conf=args.eval_conf,
                iou=args.eval_iou_nms,
                max_det=args.eval_max_det,
            )
        objective_clean = attack.evaluate_objective(x, batch=yolo_batch)

        x_adv = attack.perturb(x, batch=yolo_batch)

        with torch.no_grad():
            out_adv = _extract_main_tensor(_run_raw_model(model, x_adv))
            score_adv = _mean_cls_score(out_adv)
            adv_det = _infer_detections(
                model,
                x_adv,
                conf=args.eval_conf,
                iou=args.eval_iou_nms,
                max_det=args.eval_max_det,
            )
        objective_adv = attack.evaluate_objective(x_adv, batch=yolo_batch)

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

        score_clean_sum += score_clean
        score_adv_sum += score_adv
        obj_clean_sum += objective_clean
        obj_adv_sum += objective_adv
        if objective_adv > objective_clean:
            success_count += 1

    n = len(image_paths)
    avg_clean = score_clean_sum / n
    avg_adv = score_adv_sum / n
    rel_drop = (avg_clean - avg_adv) / max(avg_clean, 1e-8)
    avg_obj_clean = obj_clean_sum / n
    avg_obj_adv = obj_adv_sum / n
    objective_gain = (avg_obj_adv - avg_obj_clean) / max(abs(avg_obj_clean), 1e-8)
    success_rate = success_count / n

    map50_clean = None
    map50_adv = None
    map50_drop = None
    if len(gt_by_image) > 0:
        map50_clean = _compute_map50(
            detections_by_image=clean_dets_by_image,
            gt_by_image=gt_by_image,
            num_classes=num_classes,
            iou_thr=args.eval_iou_match,
        )
        map50_adv = _compute_map50(
            detections_by_image=adv_dets_by_image,
            gt_by_image=gt_by_image,
            num_classes=num_classes,
            iou_thr=args.eval_iou_match,
        )
        map50_drop = (map50_clean - map50_adv) / max(map50_clean, 1e-8)

    total_time = time.time() - t0

    out_dir = os.path.join(
        args.results_dir,
        "yolov8",
        f"eps{args.atk_eps}",
        f"steps{args.atk_steps}",
        f"loss{args.loss_num}",
    )
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"summary_{time.strftime('%Y%m%d-%H%M%S')}.txt")

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"det_model\t{args.det_model}\n")
        f.write(f"images_dir\t{args.images_dir}\n")
        f.write(f"num_images\t{n}\n")
        f.write(f"atk_eps\t{args.atk_eps}\n")
        f.write(f"atk_steps\t{args.atk_steps}\n")
        f.write(f"atk_step_size\t{args.atk_step_size}\n")
        f.write(f"atk_restarts\t{args.atk_restarts}\n")
        f.write(f"atk_momentum\t{args.atk_momentum}\n")
        f.write(f"eval_conf\t{args.eval_conf}\n")
        f.write(f"eval_iou_nms\t{args.eval_iou_nms}\n")
        f.write(f"eval_iou_match\t{args.eval_iou_match}\n")
        f.write(f"eval_max_det\t{args.eval_max_det}\n")
        f.write(f"objective_weights\t{objective_weights}\n")
        f.write(f"objective_directions\t{objective_directions}\n")
        f.write(f"loss_profile\t{args.loss_profile}\n")
        f.write(f"loss_num\t{args.loss_num}\n")
        f.write(f"avg_clean_objective\t{avg_obj_clean}\n")
        f.write(f"avg_adv_objective\t{avg_obj_adv}\n")
        f.write(f"relative_objective_gain\t{objective_gain}\n")
        f.write(f"avg_clean_score\t{avg_clean}\n")
        f.write(f"avg_adv_score\t{avg_adv}\n")
        f.write(f"relative_score_drop\t{rel_drop}\n")
        f.write(f"image_level_success_rate\t{success_rate}\n")
        if map50_clean is not None:
            f.write(f"mAP_iou{args.eval_iou_match}_clean\t{map50_clean}\n")
            f.write(f"mAP_iou{args.eval_iou_match}_adv\t{map50_adv}\n")
            f.write(f"relative_mAP_drop\t{map50_drop}\n")
        else:
            f.write("mAP_metric\tNA (requires --coco_ann)\n")
        f.write(f"run_time\t{total_time}\n")

    print(f"[Detection MVP] Processed images: {n}")
    print(f"[Detection MVP] Avg clean objective: {avg_obj_clean:.6f}")
    print(f"[Detection MVP] Avg adv objective:   {avg_obj_adv:.6f}")
    print(f"[Detection MVP] Relative obj gain:   {objective_gain:.6%}")
    print(f"[Detection MVP] Avg clean score: {avg_clean:.6f}")
    print(f"[Detection MVP] Avg adv score:   {avg_adv:.6f}")
    print(f"[Detection MVP] Relative drop:   {rel_drop:.6%}")
    print(f"[Detection MVP] Success rate:    {success_rate:.6%} (objective increase)")
    if map50_clean is not None:
        print(f"[Detection MVP] mAP@IoU{args.eval_iou_match:.2f} clean: {map50_clean:.6f}")
        print(f"[Detection MVP] mAP@IoU{args.eval_iou_match:.2f} adv:   {map50_adv:.6f}")
        print(f"[Detection MVP] Relative mAP drop:            {map50_drop:.6%}")
    else:
        print("[Detection MVP] mAP metric skipped (missing COCO annotations).")
    print(f"[Detection MVP] Result saved to: {out_file}")