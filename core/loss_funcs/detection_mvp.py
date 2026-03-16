import torch
import torch.nn as nn


def _to_bnc(pred_tensor: torch.Tensor) -> torch.Tensor:
    if pred_tensor.ndim < 3:
        raise ValueError("Prediction tensor must have at least 3 dimensions")
    if pred_tensor.ndim > 3:
        pred_tensor = pred_tensor.flatten(start_dim=2)

    # Expected layouts: [B, C, N] or [B, N, C]
    # Choose the layout with channel dimension likely >= 6 (xywh + classes)
    b, d1, d2 = pred_tensor.shape
    if d1 >= 6 and d2 < 6:
        return pred_tensor.transpose(1, 2)
    if d2 >= 6:
        return pred_tensor

    # Fallback for unknown layout
    return pred_tensor.transpose(1, 2)


class YOLOv8TrainLossObjective(nn.Module):
    def __init__(self, model, component: str = "total", reduction: str = "none"):
        super().__init__()
        from types import SimpleNamespace
        from ultralytics.utils.loss import v8DetectionLoss

        self.reduction = reduction
        self.component = component
        if isinstance(model.args, dict):
            hyp = {
                "box": 7.5,
                "cls": 0.5,
                "dfl": 1.5,
                **model.args,
            }
            model.args = SimpleNamespace(**hyp)
        self.loss_impl = v8DetectionLoss(model)

    def forward(self, pred_tensor: torch.Tensor = None, outputs=None, batch=None) -> torch.Tensor:
        if outputs is None:
            raise ValueError("YOLOv8TrainLossObjective requires raw model outputs")
        if batch is None:
            raise ValueError("YOLOv8TrainLossObjective requires GT batch labels")

        parsed = self.loss_impl.parse_output(outputs)
        if self.component == "total":
            total_loss, _ = self.loss_impl(outputs, batch)
            loss = total_loss.unsqueeze(0)
        else:
            _, comp_loss, _ = self.loss_impl.get_assigned_targets_and_loss(parsed, batch)
            comp_idx = {"box": 0, "cls": 1, "dfl": 2}[self.component]
            loss = comp_loss[comp_idx].unsqueeze(0)

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss


class DetClassScoreLoss(nn.Module):
    def __init__(self, reduction: str = "none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred_tensor: torch.Tensor = None, outputs=None, batch=None) -> torch.Tensor:
        pred = _to_bnc(pred_tensor)
        if pred.shape[-1] <= 4:
            raise ValueError("Prediction tensor channel size too small for detection class scores")
        class_logits = pred[..., 4:]
        class_scores = torch.sigmoid(class_logits).amax(dim=-1)
        loss = class_scores.mean(dim=-1)
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss


class DetBoxAreaLoss(nn.Module):
    def __init__(self, reduction: str = "none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred_tensor: torch.Tensor = None, outputs=None, batch=None) -> torch.Tensor:
        pred = _to_bnc(pred_tensor)
        if pred.shape[-1] < 4:
            raise ValueError("Prediction tensor channel size too small for bbox regression values")
        wh = torch.sigmoid(pred[..., 2:4])
        area = wh[..., 0] * wh[..., 1]
        loss = area.mean(dim=-1)
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss


class DetScoreVarianceLoss(nn.Module):
    def __init__(self, reduction: str = "none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred_tensor: torch.Tensor = None, outputs=None, batch=None) -> torch.Tensor:
        pred = _to_bnc(pred_tensor)
        if pred.shape[-1] <= 4:
            raise ValueError("Prediction tensor channel size too small for detection class scores")
        class_logits = pred[..., 4:]
        class_scores = torch.sigmoid(class_logits).amax(dim=-1)
        loss = class_scores.var(dim=-1, unbiased=False)
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss