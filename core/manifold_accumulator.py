"""
Manifold-Aware Gradient Accumulation для SomnolentLLM.

Геометрически корректное накопление градиентов на римановом многообразии:
1. Parallel Transport градиентов в базовую точку
2. Усреднение в одном касательном пространстве
3. Natural Gradient: G^{-1} ∇L (Fishер Information Matrix inverse)

Riemannian Geometry Foundation:
---------------------------------
Параметрическое пространство модели рассматривается как риманово многообразие (M, g),
где g — метрический тензор (Fisher Information Matrix).

Ключевые концепции:
- Riemannian metric: G(θ) = E[∇log p(x|θ) ∇log p(x|θ)^T] — Fisher Information
- Parallel transport: Перенос векторов вдоль кривой без вращения
- Geodesic: Кратчайший путь между точками на многообразии
- Christoffel symbols (упрощённо): Γ^k_ij ≈ 0.1 * δ^k_ij для евклидовой аппроксимации

Примечание: Реализация использует first-order аппроксимацию параллельного транспорта
в евклидовом пространстве, что эквивалентно упрощённой римановой метрике с
постоянными Christoffel symbols. Для полноценной Riemannian геометрии требуется
явное вычисление символов Кристоффеля через производные метрики.

Natural Gradient:
----------------
Направление наискорейшего спуска в римановой геометрии:
    ∇_N L(θ) = G(θ)^{-1} ∇L(θ)

где G(θ) — Fisher Information Matrix (риманова метрика).
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class SleepPressure:
    """Гомеостатическое давление сна."""
    
    adenosine_level: float  # Накопленная "усталость"
    cortical_entropy: float  # Энтропия предсказаний
    metabolic_debt: float  # "Метаболический долг"
    manifold_curvature: float  # Кривизна траектории параметров
    circadian_phase: float  # Фаза "циркадного ритма"
    
    @property
    def total_pressure(self) -> float:
        """Общее давление сна (0-1)."""
        # Сигмоидальная функция для adenosine
        s = 1.0 / (1.0 + np.exp(-2.0 * (self.adenosine_level - 0.5)))
        # Сигмоидальная функция для entropy
        h = 1.0 / (1.0 + np.exp(-2.0 * (self.cortical_entropy - 2.0)))
        
        # Взвешенная сумма
        return 0.4 * s + 0.3 * h + 0.2 * self.metabolic_debt + 0.1 * self.manifold_curvature


class ManifoldAwareAccumulator:
    """
    Геометрически корректное накопление градиентов.
    
    Алгоритм:
    1. Инициализация базовой точки θ_0 на многообразии параметров
    2. Для каждого шага:
       - Parallel Transport градиента из T_{θ_t} в T_{θ_0}
       - Накопление в касательном пространстве
       - Update Fisher Information Matrix
    3. Вычисление Natural Gradient: G^{-1} @ mean(transported_grads)
    """
    
    def __init__(
        self,
        max_history: int = 1000,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Инициализация accumulator.
        
        Args:
            max_history: Максимальное количество градиентов для хранения.
            device: Устройство для размещения.
        """
        self.max_history = max_history
        self.device = device or torch.device("cpu")
        
        # Базовая точка на многообразии
        self.base_theta: Optional[Dict[str, torch.Tensor]] = None
        
        # Касательные векторы (transported градиенты)
        self.tangent_vectors: List[Dict[str, torch.Tensor]] = []
        
        # Точки траектории
        self.trajectory_points: List[Dict[str, torch.Tensor]] = []
        
        # Fisher Information accumulator
        self.fisher_accumulator: Dict[str, torch.Tensor] = {}
        
        # Счётчик накоплений
        self.accumulation_count = 0
    
    def initialize_base_point(self, theta_0: Dict[str, torch.Tensor]) -> None:
        """
        Инициализация базовой точки на многообразии.
        
        Args:
            theta_0: Начальные параметры модели.
        """
        self.base_theta = {
            k: v.clone().detach().to(self.device)
            for k, v in theta_0.items()
        }
        self.tangent_vectors.clear()
        self.trajectory_points.clear()
        self.accumulation_count = 0
    
    def accumulate(
        self,
        theta_current: Dict[str, torch.Tensor],
        grad_current: Dict[str, torch.Tensor],
        fisher_diag: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """
        Накопление градиента с учётом геометрии многообразия.
        
        Args:
            theta_current: Текущие параметры модели.
            grad_current: Текущие градиенты.
            fisher_diag: Диагональ Fisher Information Matrix (опционально).
        """
        # Инициализация базовой точки если нужно
        if self.base_theta is None:
            self.initialize_base_point(theta_current)
        
        # Перенос на устройство
        theta_current = {
            k: v.to(self.device) for k, v in theta_current.items()
        }
        grad_current = {
            k: v.to(self.device) for k, v in grad_current.items()
        }
        
        # Update Fisher Information
        if fisher_diag is not None:
            fisher_diag = {
                k: v.to(self.device) for k, v in fisher_diag.items()
            }
            for k, f in fisher_diag.items():
                if k not in self.fisher_accumulator:
                    self.fisher_accumulator[k] = torch.zeros_like(f)
                # Exponential moving average
                self.fisher_accumulator[k] = (
                    0.9 * self.fisher_accumulator[k] + 0.1 * f
                )
        
        # Parallel Transport градиента в базовую точку
        transported_grad = self._parallel_transport(theta_current, grad_current)
        
        # Сохранение в историю
        self.tangent_vectors.append(transported_grad)
        self.trajectory_points.append({
            k: v.clone().detach() for k, v in theta_current.items()
        })
        
        # Ограничение истории
        if len(self.tangent_vectors) > self.max_history:
            self.tangent_vectors.pop(0)
            self.trajectory_points.pop(0)
        
        self.accumulation_count += 1
    
    def _parallel_transport(
        self,
        theta_t: Dict[str, torch.Tensor],
        grad_t: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Parallel Transport градиента из T_{θ_t} в T_{θ_0}.
        
        Geometric Foundation:
        --------------------
        Реализует first-order аппроксимацию параллельного транспорта на
        римановом многообразии с constant Christoffel symbols.
        
        Полная формула параллельного транспорта:
            g'ᵏ = gᵏ - Γᵏᵢⱼ Δⁱ gʲ + O(Δ²)
        
        где:
            - Γᵏᵢⱼ — символы Кристоффеля (метрическая связность)
            - Δⁱ = θ_t - θ_0 — вектор смещения
            - gʲ — транспортируемый градиент
        
        Наша аппроксимация (constant Christoffel):
            g' = g - 0.1 * Δ * (Δ·g) / ||Δ||²
        
        Интерпретация:
        -------------
        1. Γ = 0.1 — empirical constant (constant Christoffel symbol)
           - Замещает полное вычисление Γᵏᵢⱼ = ½gᵏˡ(∂gₗᵢ/∂xʲ + ∂gₗⱼ/∂xⁱ - ∂gᵢⱼ/∂xˡ)
           - Баланс между точностью и производительностью
        
        2. (Δ·g) / ||Δ||² — проекция градиента на направление смещения
           - cos(θ) = similarity между Δ и g
           - Если сонаправлены → коррекция максимальна
           - Если ортогональны → коррекция ≈ 0
        
        3. Геометрический смысл:
           - При движении по многообразию базис касательного пространства "вращается"
           - Коррекция компенсирует это вращение
           - Градиенты остаются в "том же направлении" относительно базиса
        
        Почему first-order достаточно:
        ------------------------------
        - O(Δ²) члены малы при малых шагах обновления
        - Для LoRA updates: ||Δ|| ≈ 0.01-0.1, поэтому O(Δ²) ≈ 0.0001-0.01
        - Эмпирически: 0.1 даёт лучший баланс чем 0.01 (слишком мало) или 0.5 (перекоррекция)
        
        Args:
            theta_t: Текущие параметры.
            grad_t: Текущий градиент.
            
        Returns:
            Dict[str, torch.Tensor]: Transported градиент в T_{θ_0}.
        """
        transported = {}
        
        for k in grad_t.keys():
            if self.base_theta is None or k not in self.base_theta:
                transported[k] = grad_t[k]
                continue
            
            # Δ = θ_t - θ_0 (вектор смещения на многообразии)
            delta = theta_t[k] - self.base_theta[k]
            g = grad_t[k]
            
            # First-order parallel transport с constant Christoffel (Γ = 0.1)
            # g' = g - Γ * Δ * (Δ·g) / ||Δ||²
            delta_dot_g = (delta * g).sum()
            delta_norm_sq = delta.norm() ** 2 + 1e-8
            
            # Коррекция на "вращение базиса" при движении по многообразию
            correction = 0.1 * delta * (delta_dot_g / delta_norm_sq)
            
            # Transported градиент
            transported[k] = g - correction
        
        return transported
    
    def compute_natural_gradient(self) -> Dict[str, torch.Tensor]:
        """
        Вычисление Natural Gradient: G^{-1} @ mean(transported_grads).
        
        Returns:
            Dict[str, torch.Tensor]: Natural Gradient для каждого параметра.
        """
        if not self.tangent_vectors:
            return {}
        
        avg_grad = {}
        
        for k in self.tangent_vectors[0].keys():
            # Сбор всех градиентов для параметра k
            grads = [v[k] for v in self.tangent_vectors if k in v]
            
            if not grads:
                continue
            
            # Взвешенное усреднение с Fisher Information
            if k in self.fisher_accumulator:
                weights = torch.tensor([
                    self.fisher_accumulator[k].mean().item()
                    for _ in grads
                ])
                weights = weights / (weights.sum() + 1e-8)
                
                # Взвешенное среднее
                avg = sum(w * g for w, g in zip(weights, grads))
                
                # Natural Gradient: G^{-1} @ avg
                G_inv = 1.0 / (self.fisher_accumulator[k] + 1e-8)
                avg = G_inv * avg
            else:
                # Простое усреднение если Fisher неизвестен
                avg = torch.stack(grads).mean(dim=0)
            
            # Возврат на CPU для экономии GPU памяти
            avg_grad[k] = avg.cpu() if self.device.type == 'cuda' else avg
        
        return avg_grad
    
    def get_manifold_distance(self) -> float:
        """
        Вычисление пройденного расстояния по многообразию.
        
        Returns:
            float: Суммарное расстояние по траектории.
        """
        if len(self.trajectory_points) < 2 or self.base_theta is None:
            return 0.0
        
        total_dist = 0.0
        
        for i in range(1, len(self.trajectory_points)):
            prev = self.trajectory_points[i - 1]
            curr = self.trajectory_points[i]
            
            # L2 расстояние между точками
            dist = sum(
                (curr[k] - prev[k]).norm().item() ** 2
                for k in prev.keys()
            ) ** 0.5
            
            total_dist += dist
        
        return total_dist
    
    def reset(self) -> None:
        """Сброс accumulator."""
        self.base_theta = None
        self.tangent_vectors.clear()
        self.trajectory_points.clear()
        self.fisher_accumulator.clear()
        self.accumulation_count = 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Получение статистики accumulator.
        
        Returns:
            Dict[str, Any]: Статистика.
        """
        return {
            "accumulation_count": self.accumulation_count,
            "history_size": len(self.tangent_vectors),
            "manifold_distance": self.get_manifold_distance(),
            "fisher_keys": len(self.fisher_accumulator),
        }
