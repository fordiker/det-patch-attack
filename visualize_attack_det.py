import argparse
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from core.attacks import DetMOSPGDAttack
from core.loss_funcs import DetBoxAreaLoss, DetClassScoreLoss, DetScoreVarianceLoss, YOLOv8TrainLossObjective
from run_attack_det import (
    _build_yolo_batch_from_coco,
    _infer_detections,
    _load_coco_annotations,
    _load_coco_filename_set,
    _load_image_paths,
    _parse_csv_direction_list,
    _parse_csv_float_list,
    _read_image_as_tensor,
    _run_raw_model,
    _yolo_batch_to_gt_xyxy,
)


def _tensor_to_pil(x: torch.Tensor) -> Image.Image:
    array = x.detach().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    array = (array * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def _build_diff_image(x: torch.Tensor, x_adv: torch.Tensor, amplify: float) -> Image.Image:
    diff = (x_adv - x).detach().abs().squeeze(0).permute(1, 2, 0).cpu().numpy()
    diff = np.clip(diff * amplify, 0.0, 1.0)
    diff = (diff * 255.0).round().astype(np.uint8)
    return Image.fromarray(diff)


def _safe_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", 18)
    except OSError:
        return ImageFont.load_default()


def _class_name(names, cls_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(cls_id, cls_id))
    if isinstance(names, list) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return str(cls_id)


def _draw_boxes(
    image: Image.Image,
    detections: Dict[str, torch.Tensor],
    names,
    title: str,
    subtitle: str,
    color: Tuple[int, int, int],
    gt: Optional[Dict[str, torch.Tensor]] = None,
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = _safe_font()

    if gt is not None and gt["xyxy"].numel() > 0:
        for box in gt["xyxy"].tolist():
            x1, y1, x2, y2 = box
            draw.rectangle((x1, y1, x2, y2), outline=(80, 170, 255), width=2)

    boxes = detections["xyxy"].tolist()
    scores = detections["conf"].tolist()
    classes = detections["cls"].tolist()

    for box, score, cls_id in zip(boxes, scores, classes):
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = f"{_class_name(names, int(cls_id))} {score:.2f}"
        text_box = draw.textbbox((0, 0), label, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        text_y = max(0, y1 - text_h - 4)
        draw.rectangle((x1, text_y, x1 + text_w + 6, text_y + text_h + 4), fill=color)
        draw.text((x1 + 3, text_y + 2), label, fill=(255, 255, 255), font=font)

    draw.rectangle((0, 0, canvas.width, 44), fill=(0, 0, 0))
    draw.text((10, 6), title, fill=(255, 255, 255), font=font)
    draw.text((10, 24), subtitle, fill=(220, 220, 220), font=font)
    return canvas


def _draw_diff_panel(image: Image.Image, title: str, subtitle: str) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = _safe_font()
    draw.rectangle((0, 0, canvas.width, 44), fill=(0, 0, 0))
    draw.text((10, 6), title, fill=(255, 255, 255), font=font)
    draw.text((10, 24), subtitle, fill=(220, 220, 220), font=font)
    return canvas


def _make_panel(images: List[Image.Image], footer_lines: List[str]) -> Image.Image:
    font = _safe_font()
    width = sum(image.width for image in images)
    height = max(image.height for image in images)
    footer_height = 28 + 22 * len(footer_lines)
    canvas = Image.new("RGB", (width, height + footer_height), (18, 18, 18))

    x_offset = 0
    for image in images:
        canvas.paste(image, (x_offset, 0))
        x_offset += image.width

    draw = ImageDraw.Draw(canvas)
    y = height + 8
    for line in footer_lines:
        draw.text((10, y), line, fill=(240, 240, 240), font=font)
        y += 22
    return canvas


def _count_tp(
    detections: Dict[str, torch.Tensor],
    gt: Optional[Dict[str, torch.Tensor]],
    iou_thr: float,
) -> int:
    if gt is None or gt["xyxy"].numel() == 0 or detections["xyxy"].numel() == 0:
        return 0

    det_boxes = detections["xyxy"].to(dtype=torch.float32)
    det_cls = detections["cls"].to(dtype=torch.int64)
    det_conf = detections["conf"].to(dtype=torch.float32)
    gt_boxes = gt["xyxy"].to(dtype=torch.float32)
    gt_cls = gt["cls"].to(dtype=torch.int64)

    order = torch.argsort(det_conf, descending=True)
    matched = torch.zeros((gt_boxes.shape[0],), dtype=torch.bool)
    tp = 0

    for det_idx in order.tolist():
        same_cls = torch.where(gt_cls == det_cls[det_idx])[0]
        if same_cls.numel() == 0:
            continue
        box = det_boxes[det_idx]
        gt_subset = gt_boxes[same_cls]
        lt = torch.maximum(box[:2].unsqueeze(0), gt_subset[:, :2])
        rb = torch.minimum(box[2:].unsqueeze(0), gt_subset[:, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        box_area = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
        gt_area = (gt_subset[:, 2] - gt_subset[:, 0]).clamp(min=0) * (gt_subset[:, 3] - gt_subset[:, 1]).clamp(min=0)
        union = box_area + gt_area - inter
        ious = inter / union.clamp(min=1e-8)
        best_local = int(torch.argmax(ious).item())
        best_iou = float(ious[best_local].item())
        best_gt_idx = int(same_cls[best_local].item())
        if best_iou >= iou_thr and not matched[best_gt_idx]:
            matched[best_gt_idx] = True
            tp += 1
    return tp


def _build_attack(args, model, device: torch.device) -> DetMOSPGDAttack:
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
    objective_weights = _parse_csv_float_list(args.objective_weights)
    objective_directions = _parse_csv_direction_list(args.objective_directions)

    if objective_weights is not None and len(objective_weights) != len(use_losses):
        raise ValueError(f"objective_weights length {len(objective_weights)} != selected losses {len(use_losses)}")
    if objective_directions is not None and len(objective_directions) != len(use_losses):
        raise ValueError(f"objective_directions length {len(objective_directions)} != selected losses {len(use_losses)}")

    num_obj = len(use_losses)
    z_ref = torch.zeros(num_obj, device=device)
    p_ref = torch.ones(num_obj, device=device) / num_obj

    return DetMOSPGDAttack(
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


def _select_samples(candidates: List[Dict], count: int) -> List[Dict]:
    ranked = sorted(
        candidates,
        key=lambda item: (
            item["tp_drop"],
            item["det_drop"],
            item["objective_gain"],
            item["clean_det_count"],
        ),
        reverse=True,
    )
    return ranked[:count]


def main():
    parser = argparse.ArgumentParser(description="Visualize clean vs adversarial YOLO detection results")
    parser.add_argument("--det_model", type=str, default="yolov8n.pt")
    parser.add_argument("--images_dir", type=str, default="datasets/coco/val2017")
    parser.add_argument("--coco_ann", type=str, default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max_images", type=int, default=80)
    parser.add_argument("--sample_count", type=int, default=2)
    parser.add_argument("--loss_profile", type=str, default="yolo_train", choices=["proxy", "yolo_train", "hybrid"])
    parser.add_argument("--loss_num", type=int, default=3)
    parser.add_argument("--atk_eps", type=float, default=8.0 / 255.0)
    parser.add_argument("--atk_steps", type=int, default=10)
    parser.add_argument("--atk_step_size", type=float, default=2.0 / 255.0)
    parser.add_argument("--atk_restarts", type=int, default=1)
    parser.add_argument("--atk_momentum", type=float, default=0.75)
    parser.add_argument("--objective_weights", type=str, default="")
    parser.add_argument("--objective_directions", type=str, default="")
    parser.add_argument("--eval_conf", type=float, default=0.001)
    parser.add_argument("--eval_iou_nms", type=float, default=0.7)
    parser.add_argument("--eval_iou_match", type=float, default=0.5)
    parser.add_argument("--eval_max_det", type=int, default=300)
    parser.add_argument("--use_cuda", action="store_true")
    parser.add_argument("--diff_amplify", type=float, default=8.0)
    parser.add_argument("--output_dir", type=str, default="results_det_vis")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("ultralytics is required. Please install it before running visualization.") from exc

    device = torch.device("cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu")
    model = YOLO(args.det_model)
    model.model.to(device)
    model.model.eval()
    attack = _build_attack(args, model, device)

    coco_meta_by_name = {}
    if args.coco_ann and os.path.exists(args.coco_ann):
        coco_meta_by_name = _load_coco_annotations(args.coco_ann)

    image_paths = _load_image_paths(args.images_dir)
    if args.coco_ann and os.path.exists(args.coco_ann):
        coco_names = _load_coco_filename_set(args.coco_ann)
        image_paths = [path for path in image_paths if os.path.basename(path) in coco_names]
    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        raise ValueError("No images found for visualization.")

    candidates = []
    for image_path in tqdm(image_paths, desc="Selecting visualization samples"):
        x = _read_image_as_tensor(image_path, args.imgsz, device)
        file_name = os.path.basename(image_path)
        yolo_batch = None
        gt = None

        if file_name in coco_meta_by_name:
            yolo_batch = _build_yolo_batch_from_coco(coco_meta_by_name[file_name], device)
            gt_xyxy, gt_cls = _yolo_batch_to_gt_xyxy(yolo_batch, args.imgsz)
            gt = {"xyxy": gt_xyxy.detach().cpu(), "cls": gt_cls.detach().cpu()}

        objective_clean = attack.evaluate_objective(x, batch=yolo_batch)
        clean_det = _infer_detections(
            model,
            x,
            conf=args.eval_conf,
            iou=args.eval_iou_nms,
            max_det=args.eval_max_det,
        )
        x_adv = attack.perturb(x, batch=yolo_batch)
        objective_adv = attack.evaluate_objective(x_adv, batch=yolo_batch)
        adv_det = _infer_detections(
            model,
            x_adv,
            conf=args.eval_conf,
            iou=args.eval_iou_nms,
            max_det=args.eval_max_det,
        )

        clean_det_cpu = {key: value.detach().cpu() for key, value in clean_det.items()}
        adv_det_cpu = {key: value.detach().cpu() for key, value in adv_det.items()}
        tp_clean = _count_tp(clean_det_cpu, gt, args.eval_iou_match)
        tp_adv = _count_tp(adv_det_cpu, gt, args.eval_iou_match)

        candidates.append({
            "image_path": image_path,
            "file_name": file_name,
            "x": x.detach().cpu(),
            "x_adv": x_adv.detach().cpu(),
            "gt": gt,
            "clean_det": clean_det_cpu,
            "adv_det": adv_det_cpu,
            "clean_det_count": int(clean_det_cpu["conf"].numel()),
            "adv_det_count": int(adv_det_cpu["conf"].numel()),
            "tp_clean": tp_clean,
            "tp_adv": tp_adv,
            "tp_drop": tp_clean - tp_adv,
            "det_drop": int(clean_det_cpu["conf"].numel() - adv_det_cpu["conf"].numel()),
            "objective_clean": objective_clean,
            "objective_adv": objective_adv,
            "objective_gain": objective_adv - objective_clean,
            "linf": float((x_adv - x).detach().abs().max().item()),
        })

    selected = _select_samples(candidates, args.sample_count)
    if not selected:
        raise ValueError("No candidate samples were selected.")

    names = getattr(model.model, "names", getattr(model, "names", {}))
    save_dir = os.path.join(
        args.output_dir,
        "yolov8",
        f"eps{args.atk_eps}",
        f"steps{args.atk_steps}",
        f"loss{args.loss_num}",
    )
    os.makedirs(save_dir, exist_ok=True)

    summary_lines = []
    for rank, item in enumerate(selected, start=1):
        clean_image = _tensor_to_pil(item["x"])
        adv_image = _tensor_to_pil(item["x_adv"])
        diff_image = _build_diff_image(item["x"], item["x_adv"], amplify=args.diff_amplify)

        gt_count = 0 if item["gt"] is None else int(item["gt"]["cls"].numel())
        clean_panel = _draw_boxes(
            clean_image,
            item["clean_det"],
            names,
            title=f"Clean predictions #{rank}",
            subtitle=f"dets={item['clean_det_count']}  tp@0.5={item['tp_clean']}  obj={item['objective_clean']:.3f}",
            color=(34, 197, 94),
            gt=item["gt"],
        )
        adv_panel = _draw_boxes(
            adv_image,
            item["adv_det"],
            names,
            title=f"Adversarial predictions #{rank}",
            subtitle=f"dets={item['adv_det_count']}  tp@0.5={item['tp_adv']}  obj={item['objective_adv']:.3f}",
            color=(239, 68, 68),
            gt=item["gt"],
        )
        diff_panel = _draw_diff_panel(
            diff_image,
            title=f"Perturbation x{args.diff_amplify:.0f}",
            subtitle=f"Linf={item['linf']:.6f}  gt={gt_count}  tp_drop={item['tp_drop']}",
        )

        footer = [
            f"image={item['file_name']}  clean_det={item['clean_det_count']}  adv_det={item['adv_det_count']}  det_drop={item['det_drop']}",
            f"objective_clean={item['objective_clean']:.6f}  objective_adv={item['objective_adv']:.6f}  objective_gain={item['objective_gain']:.6f}",
            "blue boxes are GT, green/red boxes are model predictions",
        ]
        panel = _make_panel([clean_panel, adv_panel, diff_panel], footer)
        save_path = os.path.join(save_dir, f"sample_{rank}_{os.path.splitext(item['file_name'])[0]}.png")
        panel.save(save_path)

        summary_lines.append(
            f"sample_{rank}: {item['file_name']} | clean_det={item['clean_det_count']} adv_det={item['adv_det_count']} | "
            f"tp@0.5 {item['tp_clean']}->{item['tp_adv']} | obj {item['objective_clean']:.4f}->{item['objective_adv']:.4f} | save={save_path}"
        )

    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    main()