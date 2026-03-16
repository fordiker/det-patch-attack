import torch


class DetMOSPGDAttack:
    def __init__(
            self,
            predict,
            loss_fns,
            eps=8.0 / 255.0,
            step_size=2.0 / 255.0,
            n_steps=20,
                n_restarts=1,
                momentum=0.0,
            clip_min=0.0,
            clip_max=1.0,
            random_start=True,
            z_ref=None,
            p_ref=None,
            z_ref_adapt=False,
                objective_weights=None,
                objective_directions=None,
    ):
        self.predict = predict
        self.loss_fns = loss_fns
        self.eps = eps
        self.step_size = step_size
        self.n_steps = n_steps
        self.n_restarts = n_restarts
        self.momentum = momentum
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.random_start = random_start
        self.z_ref = z_ref
        self.p_ref = p_ref
        self.z_ref_adapt = z_ref_adapt
        self.objective_weights = objective_weights
        self.objective_directions = objective_directions

    @staticmethod
    def _extract_main_tensor(outputs):
        if isinstance(outputs, torch.Tensor):
            return outputs
        if isinstance(outputs, (list, tuple)):
            best_tensor = None
            best_numel = -1
            for item in outputs:
                try:
                    tensor = DetMOSPGDAttack._extract_main_tensor(item)
                except ValueError:
                    continue
                if tensor.numel() > best_numel:
                    best_numel = tensor.numel()
                    best_tensor = tensor
            if best_tensor is None:
                raise ValueError("Cannot extract tensor predictions from model outputs")
            return best_tensor
        if isinstance(outputs, dict):
            best_tensor = None
            best_numel = -1
            for _, value in outputs.items():
                try:
                    tensor = DetMOSPGDAttack._extract_main_tensor(value)
                except ValueError:
                    continue
                if tensor.numel() > best_numel:
                    best_numel = tensor.numel()
                    best_tensor = tensor
            if best_tensor is None:
                raise ValueError("Cannot extract tensor predictions from model outputs")
            return best_tensor
        raise ValueError("Unsupported prediction output type")

    def _scalarized_loss(self, pred_tensor, outputs=None, batch=None):
        per_loss = []
        for loss_fn in self.loss_fns:
            try:
                loss_val = loss_fn(pred_tensor=pred_tensor, outputs=outputs, batch=batch)
            except TypeError:
                loss_val = loss_fn(pred_tensor)
            if loss_val.ndim == 0:
                loss_val = loss_val.unsqueeze(0)
            per_loss.append(loss_val)
        loss_matrix = torch.stack(per_loss, dim=0)
        num_obj = loss_matrix.shape[0]

        if self.objective_weights is None:
            objective_weights = torch.ones(num_obj, device=loss_matrix.device)
        else:
            objective_weights = torch.as_tensor(self.objective_weights, dtype=loss_matrix.dtype, device=loss_matrix.device)
            if objective_weights.numel() != num_obj:
                raise ValueError(f"objective_weights length {objective_weights.numel()} != number of objectives {num_obj}")

        if self.objective_directions is None:
            objective_directions = torch.ones(num_obj, device=loss_matrix.device)
        else:
            objective_directions = torch.as_tensor(self.objective_directions, dtype=loss_matrix.dtype, device=loss_matrix.device)
            if objective_directions.numel() != num_obj:
                raise ValueError(f"objective_directions length {objective_directions.numel()} != number of objectives {num_obj}")

        transformed_loss = objective_weights.unsqueeze(-1) * objective_directions.unsqueeze(-1) * loss_matrix

        if self.p_ref is None:
            pref = torch.ones(transformed_loss.shape[0], device=loss_matrix.device) / transformed_loss.shape[0]
        else:
            pref = self.p_ref.to(loss_matrix.device)

        if self.z_ref is None or self.z_ref_adapt:
            z_ref = transformed_loss.min(dim=1).values.detach()
        else:
            z_ref = self.z_ref.to(loss_matrix.device)

        scalarized = (pref.unsqueeze(-1) * (transformed_loss - z_ref.unsqueeze(-1))).amax(dim=0)
        return scalarized.mean(), loss_matrix

    def evaluate_objective(self, x, batch=None):
        with torch.no_grad():
            outputs = self.predict(x)
            pred_tensor = self._extract_main_tensor(outputs)
            obj, _ = self._scalarized_loss(pred_tensor, outputs=outputs, batch=batch)
        return obj.item()

    def perturb(self, x, batch=None):
        x_nat = x.detach()

        best_x_adv = x_nat.clone()
        best_obj = None

        for _ in range(self.n_restarts):
            if self.random_start:
                delta = torch.empty_like(x_nat).uniform_(-self.eps, self.eps)
            else:
                delta = torch.zeros_like(x_nat)
            x_adv = torch.clamp(x_nat + delta, self.clip_min, self.clip_max).detach()
            velocity = torch.zeros_like(x_adv)

            for _ in range(self.n_steps):
                x_adv.requires_grad_(True)
                outputs = self.predict(x_adv)
                pred_tensor = self._extract_main_tensor(outputs)
                objective, _ = self._scalarized_loss(pred_tensor, outputs=outputs, batch=batch)
                grad = torch.autograd.grad(objective, [x_adv], retain_graph=False, create_graph=False)[0]

                grad_sign = torch.sign(grad.detach())
                if self.momentum > 0:
                    velocity = self.momentum * velocity + grad_sign
                    step_direction = torch.sign(velocity)
                else:
                    step_direction = grad_sign

                x_adv = x_adv.detach() + self.step_size * step_direction
                x_adv = torch.max(torch.min(x_adv, x_nat + self.eps), x_nat - self.eps)
                x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max).detach()

            obj_val = self.evaluate_objective(x_adv, batch=batch)
            if best_obj is None or obj_val > best_obj:
                best_obj = obj_val
                best_x_adv = x_adv.clone()

        return best_x_adv