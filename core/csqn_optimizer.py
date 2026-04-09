"""
CSQN Optimizer: Conjugate Sleep Quasi-Newton.

Оптимизатор для фазы сна с:
- L-BFGS направлением
- Fisher Information masking
- EWC regularization
- Natural Gradient warm start

Second-Order Optimization Foundation:
--------------------------------------
Методы второго порядка используют информацию о кривизне функции потерь через
Гессиан (матрицу вторых производных) или его аппроксимацию.

Ключевые концепты:
- Hessian: H = ∇²L(θ) — матрица вторых производных
- Hessian approximation: B_k ≈ H через secant equation B_k s_k = y_k
- L-BFGS: Limited-memory BFGS с хранением только последних m пар (s_k, y_k)
- Secant equation: B_{k+1} s_k = y_k где s_k = θ_{k+1} - θ_k, y_k = g_{k+1} - g_k

L-BFGS Hessian Approximation:
-----------------------------
Вместо явного вычисления Гессиана, L-BFGS хранит:
- s_history: {s_k = θ_{k+1} - θ_k} — разности параметров
- y_history: {y_k = g_{k+1} - g_k} — разности градиентов

Через эти пары неявно задаётся аппроксимация Гессиана:
    B_{k+1} = (I - ρ_k s_k y_k^T) B_k (I - ρ_k y_k s_k^T) + ρ_k y_k y_k^T
    
где ρ_k = 1 / (y_k^T s_k) — масштабный коэффициент.

Inverse Hessian для направления:
    H_k ∇L(θ_k) = -direction
    
Вычисляется через two-loop recursion без явного формирования матрицы.

Quasi-Newton Properties:
-----------------------
- Superlinear convergence: Быстрее градиентного спуска, медлее Ньютона
- Memory efficient: O(mn) вместо O(n²) для полного Гессиана
- Positive definite: Гарантирует направление спуска
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional, Any
import numpy as np


class CSQNOptimizer:
    """
    Conjugate Sleep Quasi-Newton Optimizer.
    
    Особенности:
    - L-BFGS направление для быстрой сходимости
    - Fisher Information masking для selektive update
    - EWC (Elastic Weight Consolidation) penalty
    - Natural Gradient warm start
    """
    
    def __init__(
        self,
        lora_params: List[nn.Parameter],
        base_model_params: List[nn.Parameter],
        lr: float = 1e-3,
        history_size: int = 10,
        fisher_sample_ratio: float = 0.3,
        ewc_lambda: float = 100.0,
        device: Optional[torch.device] = None,
        history_device: Optional[str] = None,  # Устройство для L-BFGS истории
        verbose: bool = False,
    ) -> None:
        """
        Инициализация CSQN оптимизатора.

        Args:
            lora_params: Параметры LoRA адаптеров.
            base_model_params: Параметры базовой модели.
            lr: Learning rate.
            history_size: Размер истории для L-BFGS.
            fisher_sample_ratio: Доля градиентов для Fisher masking.
            ewc_lambda: Коэффициент EWC regularization.
            device: Устройство.
            history_device: Устройство для L-BFGS истории (по умолчанию "cpu").
            verbose: Включить отладочную печать.
        """
        self.lora_params = list(lora_params)
        self.base_params = list(base_model_params)
        self.lr = lr
        self.history_size = history_size
        self.fisher_sample_ratio = fisher_sample_ratio
        self.ewc_lambda = ewc_lambda
        self.device = device or torch.device("cpu")
        self.verbose = verbose

        # История для L-BFGS (храним на CPU для экономии GPU памяти)
        # При необходимости можно изменить на "cuda:1" для разгрузки GPU 0
        self.s_history: List[torch.Tensor] = []  # Разности параметров
        self.y_history: List[torch.Tensor] = []  # Разности градиентов
        self.rho_history: List[torch.Tensor] = []  # 1 / (s · y)
        self.history_device = history_device or "cpu"  # Устройство для истории L-BFGS

        # Fisher Information accumulator
        self.fisher_accumulator: Dict[int, torch.Tensor] = {}
        for p in self.base_params:
            self.fisher_accumulator[id(p)] = torch.zeros_like(p.data)

        # Base checkpoint для EWC (инициализируется в set_model)
        self.base_checkpoint: Dict[int, torch.Tensor] = {}

        # Ссылка на модель (устанавливается внешне)
        self.model: Optional[nn.Module] = None
        
        # Активные параметры (с градиентами) для multi-GPU
        self._active_params: List[nn.Parameter] = []

    def set_model(self, model: nn.Module) -> None:
        """Установка модели для доступа к параметрам."""
        self.model = model
        # Инициализируем base checkpoint после установки модели
        self._update_base_checkpoint()
    
    def _update_base_checkpoint(self) -> None:
        """Обновление базового чекпоинта для EWC."""
        for p in self.base_params:
            self.base_checkpoint[id(p)] = p.detach().clone().to(p.device)

    def compute_ewc_penalty(self) -> torch.Tensor:
        """
        Вычисление EWC penalty.

        Returns:
            torch.Tensor: EWC loss.
        """
        # Используем устройство первого параметра или default device
        device = self.base_params[0].device if self.base_params else self.device
        penalty = torch.tensor(0.0, device=device)

        for p in self.base_params:
            if id(p) in self.base_checkpoint:
                diff = p - self.base_checkpoint[id(p)]
                fisher = self.fisher_accumulator[id(p)]
                # Переносим все тензоры на устройство penalty
                penalty += (fisher.to(device) * diff.pow(2).to(device)).sum()

        return self.ewc_lambda * penalty
    
    def step_with_natural_gradient(
        self,
        natural_gradient: Dict[str, torch.Tensor],
    ) -> None:
        """
        Warm start с Natural Gradient.
        
        Args:
            natural_gradient: Natural Gradient из FatigueMonitor.
        """
        if self.model is None:
            raise RuntimeError("Модель не установлена. Вызовите set_model().")
        
        param_dict = {
            n: p for n, p in self.model.named_parameters() if p.requires_grad
        }
        
        new_s = []
        
        for name, param in param_dict.items():
            if name in natural_gradient:
                ng = natural_gradient[name].to(self.device)
                update = -self.lr * ng
                
                new_s.append(update.view(-1))
                param.data.add_(update)
        
        if new_s:
            s_vec = torch.cat(new_s)
            if len(self.s_history) >= self.history_size:
                self.s_history.pop(0)
            self.s_history.append(s_vec)
    
    def step(self, closure) -> float:
        """
        Один шаг оптимизации.

        Args:
            closure: Функция, возвращающая loss.

        Returns:
            float: Total loss.
        """
        # Вычисление loss с EWC
        loss = closure()
        ewc_loss = self.compute_ewc_penalty()
        
        # Переносим ewc_loss на устройство loss (multi-GPU fix)
        if ewc_loss.device != loss.device:
            ewc_loss = ewc_loss.to(loss.device)
        
        total_loss = loss + ewc_loss

        # Проверяем, что total_loss требует градиентов
        if not total_loss.requires_grad:
            return total_loss.item() if hasattr(total_loss, 'item') else 0.0

        # Backward
        total_loss.backward()

        # Debug: проверяем градиенты
        if self.verbose:
            n_grads = sum(1 for p in self.lora_params if p.grad is not None)
            print(f"  [CSQN] Градиентов вычислено: {n_grads}/{len(self.lora_params)}")

        # Собираем активные параметры (с градиентами) для Fisher masking и flatten
        self._active_params = [p for p in self.lora_params if p.grad is not None]

        # Fisher masking
        if self.fisher_sample_ratio < 1.0:
            self._fisher_mask_gradients()

        # Получение плоского градиента
        grad = self._flatten_gradients()

        # Если градиентов нет, пропускаем шаг
        if grad.numel() == 0:
            if self.verbose:
                print("  [CSQN] Нет градиентов, пропускаем шаг")
            return total_loss.item() if hasattr(total_loss, 'item') else 0.0

        # L-BFGS направление
        if len(self.s_history) == 0:
            direction = -grad
        else:
            direction = self._lbfgs_direction(grad)

        # Применение направления
        step_size = self.lr
        self._apply_direction(direction, step_size)

        # Очистка кэша CUDA для экономии памяти
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return total_loss.item()
    
    def _fisher_mask_gradients(self) -> None:
        """Masking градиентов на основе Fisher Information."""
        for p in self._active_params:
            if p.grad is not None and id(p) in self.fisher_accumulator:
                fisher = self.fisher_accumulator[id(p)].to(p.device)

                # Порог для masking
                threshold = torch.quantile(
                    fisher.view(-1),
                    1.0 - self.fisher_sample_ratio,
                )

                # Mask
                mask = (fisher > threshold).float()
                p.grad *= mask
    
    def _flatten_gradients(self) -> torch.Tensor:
        """Плоское представление градиентов."""
        grads = []
        for p in self._active_params:
            if p.grad is not None:
                grads.append(p.grad.view(-1))
        # Если градиенты на разных устройствах, используем устройство первого
        if grads:
            target_device = grads[0].device
            grads = [g.to(target_device) for g in grads]
        return torch.cat(grads) if grads else torch.tensor([], device=target_device if grads else self.device)

    def _apply_direction(
        self,
        direction: torch.Tensor,
        step_size: float,
    ) -> None:
        """Применение направления обновления."""
        offset = 0
        new_s = []

        # Применяем направление только к параметрам с градиентами
        for p in self._active_params:
            numel = p.numel()
            if numel > 0:
                update = step_size * direction[offset:offset + numel].view_as(p).to(p.device)
                new_s.append(update.view(-1).to(p.device))
                p.data.add_(update)
                offset += numel

        if offset > 0 and new_s:
            # Сохраняем историю на history_device для экономии GPU памяти
            self.s_history.append(torch.cat([s.to(self.history_device) for s in new_s]))
    
    def _lbfgs_direction(self, grad: torch.Tensor) -> torch.Tensor:
        """
        Вычисление L-BFGS направления через two-loop recursion.

        Second-Order Method:
        -------------------
        Реализует вычисление H_k * grad где H_k — аппроксимация обратного Гессиана.

        Two-loop recursion алгоритм:
        1. Первый проход (backward): Перенос градиента через историю обновлений
        2. Scaling: Применение начального Гессиана (gamma * I)
        3. Второй проход (forward): Применение обновлений в прямом порядке

        Implicit Hessian-Vector Product:
        -------------------------------
        Вместо явного формирования H_k вычисляется только произведение H_k * grad.

        Hessian approximation через secant equation:
            B_k s_k = y_k  →  H_k y_k = s_k

        где:
            s_k = θ_{k+1} - θ_k  (разность параметров)
            y_k = g_{k+1} - g_k  (разность градиентов)

        Complexity: O(mn) где m = history_size, n = число параметров

        Args:
            grad: Текущий градиент.

        Returns:
            torch.Tensor: L-BFGS направление (H_k * grad).
        """
        # Если история на том же устройстве что и градиент — работаем напрямую
        # Если на другом — копируем временно
        same_device = self.history_device == str(grad.device)
        
        q = grad.clone()
        alphas = []

        # Первый проход (backward)
        for i in range(len(self.s_history) - 1, -1, -1):
            if same_device:
                s = self.s_history[i]
                y = self.y_history[i] if i < len(self.y_history) else s
            else:
                s = self.s_history[i].to(grad.device)
                y = self.y_history[i].to(grad.device) if i < len(self.y_history) else s
            
            rho = self.rho_history[i] if i < len(self.rho_history) else 1.0 / (s.dot(y) + 1e-10)
            alpha = rho * s.dot(q)
            alphas.append(alpha)
            q.add_(-alpha * y)
            
            if not same_device:
                del s, y

        # Scaling
        if self.y_history:
            if same_device:
                s_last = self.s_history[-1]
                y_last = self.y_history[-1]
            else:
                s_last = self.s_history[-1].to(grad.device)
                y_last = self.y_history[-1].to(grad.device)
            
            gamma = s_last.dot(y_last) / (y_last.dot(y_last) + 1e-10)
            r = gamma * q
            
            if not same_device:
                del s_last, y_last
        else:
            r = q

        # Второй проход (forward)
        for i, alpha in enumerate(reversed(alphas)):
            if i < len(self.s_history) and i < len(self.y_history):
                if same_device:
                    s = self.s_history[i]
                    y = self.y_history[i]
                else:
                    s = self.s_history[i].to(grad.device)
                    y = self.y_history[i].to(grad.device)
                
                rho = self.rho_history[i] if i < len(self.rho_history) else 1.0 / (s.dot(y) + 1e-10)
                beta = rho * y.dot(r)
                r.add_((alpha - beta) * s)
                
                if not same_device:
                    del s, y

        return -r
    
    def update_history(
        self,
        old_params: Dict[str, torch.Tensor],
        new_params: Dict[str, torch.Tensor],
        old_grads: Dict[str, torch.Tensor],
        new_grads: Dict[str, torch.Tensor],
    ) -> None:
        """
        Обновление истории L-BFGS.

        Args:
            old_params: Старые параметры.
            new_params: Новые параметры.
            old_grads: Старые градиенты.
            new_grads: Новые градиенты.
        """
        # s = θ_new - θ_old
        s_list = []
        for k in new_params.keys():
            if k in old_params:
                s = (new_params[k] - old_params[k]).view(-1)
                s_list.append(s)

        if not s_list:
            return

        s = torch.cat(s_list).to(self.history_device)

        # y = g_new - g_old
        y_list = []
        for k in new_grads.keys():
            if k in old_grads:
                y = (new_grads[k] - old_grads[k]).view(-1)
                y_list.append(y)

        if not y_list:
            return

        y = torch.cat(y_list).to(self.history_device)

        # rho = 1 / (s · y)
        sy_dot = s.dot(y) + 1e-10
        rho = 1.0 / sy_dot

        # Добавление в историю
        if len(self.s_history) >= self.history_size:
            self.s_history.pop(0)
            self.y_history.pop(0)
            self.rho_history.pop(0)

        self.s_history.append(s)
        self.y_history.append(y)
        self.rho_history.append(rho)
    
    def zero_grad(self) -> None:
        """Обнуление градиентов."""
        for p in self.lora_params:
            if p.grad is not None:
                p.grad.zero_()
    
    def state_dict(self) -> Dict[str, Any]:
        """State dict для сохранения."""
        return {
            "s_history": [s.cpu().clone() for s in self.s_history],
            "y_history": [y.cpu().clone() for y in self.y_history],
            "rho_history": [r.cpu().clone() for r in self.rho_history],
            "fisher_accumulator": {
                k: v.cpu().clone() for k, v in self.fisher_accumulator.items()
            },
            "base_checkpoint": {
                k: v.cpu().clone() for k, v in self.base_checkpoint.items()
            },
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Загрузка state dict."""
        self.s_history = [s.to(self.device) for s in state_dict["s_history"]]
        self.y_history = [y.to(self.device) for y in state_dict["y_history"]]
        self.rho_history = [r.to(self.device) for r in state_dict["rho_history"]]
        
        self.fisher_accumulator = {
            k: v.to(self.device)
            for k, v in state_dict["fisher_accumulator"].items()
        }
        
        self.base_checkpoint = {
            k: v.to(self.device)
            for k, v in state_dict["base_checkpoint"].items()
        }
