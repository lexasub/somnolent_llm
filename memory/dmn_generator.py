"""
Default Mode Network (DMN) - Генератор снов для SomnolentLLM.

Реализует генерацию "снов" (dreams) во время REM фазы для:
- Hallucination на основе эпизодических воспоминаний
- Lucid verification через critic model
- Interleave реальных и сгенерированных батчей
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class EpisodicEngram:
    """
    Структура эпизодического воспоминания.
    
    Attributes:
        tokens: Токены воспоминания.
        activations: Активации (keys, values, precision).
        fisher_importance: Важность по Fisher Information.
        surprise: Уровень "удивления" при сохранении.
        timestamp: Временная метка.
    """
    
    tokens: torch.Tensor
    activations: Dict[str, torch.Tensor]
    fisher_importance: torch.Tensor
    surprise: float
    timestamp: int


class DMNDreamGenerator(nn.Module):
    """
    Генератор снов для REM фазы сна.
    
    Архитектура:
    - Transformer Encoder для генерации скрытых представлений
    - Embedding слой для токенов
    - Output проекция для генерации новых токенов
    - Temperature sampling для вариативности
    
    Использование:
        dmn = DMNDreamGenerator(vocab_size=32000)
        dream = dmn.hallucinate(source_engram, variation_strength=0.3)
        is_lucid = dmn.verify_lucid(dream, critic_model)
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 512,
        device: Optional[torch.device] = None,
        temperature: float = 1.5,
    ) -> None:
        """
        Инициализация DMN.
        
        Args:
            vocab_size: Размер словаря.
            d_model: Размер скрытого представления.
            n_layers: Количество слоёв Transformer.
            n_heads: Количество голов внимания.
            max_len: Максимальная длина последовательности.
            device: Устройство.
            temperature: Температура генерации.
        """
        super().__init__()
        
        self.d_model = d_model
        self.device = device or torch.device("cpu")
        self.temperature = temperature
        self.vocab_size = vocab_size
        
        # Embedding слой
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Позиционное кодирование
        self.pos_encoding = nn.Parameter(
            torch.randn(1, max_len, d_model) * 0.02
        )
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            batch_first=True,
            device=self.device,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        
        # Выходная проекция
        self.output_proj = nn.Linear(d_model, vocab_size)
        
        # Инициализация
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Инициализация весов."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход DMN.
        
        Args:
            tokens: Входные токены.
            
        Returns:
            torch.Tensor: Логиты выходных токенов.
        """
        # Embedding + позиционное кодирование
        x = self.embedding(tokens) + self.pos_encoding[:, :tokens.size(1), :]
        
        # Transformer encoder
        x = self.transformer(x)
        
        # Выходная проекция
        return self.output_proj(x)
    
    @torch.no_grad()
    def hallucinate(
        self,
        source_engram: EpisodicEngram,
        variation_strength: float = 0.3,
    ) -> EpisodicEngram:
        """
        Генерация "сна" на основе эпизодического воспоминания.
        
        Алгоритм:
        1. Кодирование исходных токенов
        2. Добавление шума с заданной силой вариации
        3. Генерация новых токенов через output projection
        4. Создание dream engram с уменьшенной fisher_importance
        
        Args:
            source_engram: Исходное воспоминание.
            variation_strength: Сила вариации (0.0-1.0).
            
        Returns:
            EpisodicEngram: Сгенерированный "сон".
        """
        self.eval()
        
        # Токены на устройстве
        tokens = source_engram.tokens.to(self.device)
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)  # (1, seq_len)
        
        # Кодирование
        hidden = self.embedding(tokens) + self.pos_encoding[:, :tokens.size(1), :]
        hidden = self.transformer(hidden)
        
        # Добавление шума (hallucination)
        noise = torch.randn_like(hidden) * variation_strength * self.temperature
        dream_hidden = hidden + noise
        
        # Генерация токенов
        logits = self.output_proj(dream_hidden)
        dream_tokens = torch.argmax(logits, dim=-1).squeeze(0)
        
        # Создание dream engram
        dream_engram = EpisodicEngram(
            tokens=dream_tokens.cpu() if self.device.type == 'cuda' else dream_tokens,
            activations=source_engram.activations.copy(),
            fisher_importance=source_engram.fisher_importance * 0.5,
            surprise=source_engram.surprise * 1.2,
            timestamp=source_engram.timestamp,
        )
        
        return dream_engram
    
    @torch.no_grad()
    def generate_variants(
        self,
        source_engram: EpisodicEngram,
        num_variants: int = 5,
        variation_range: tuple = (0.1, 0.5),
    ) -> List[EpisodicEngram]:
        """
        Генерация нескольких вариантов "сна".
        
        Args:
            source_engram: Исходное воспоминание.
            num_variants: Количество вариантов.
            variation_range: Диапазон силы вариации.
            
        Returns:
            List[EpisodicEngram]: Список сгенерированных "снов".
        """
        variants = []
        
        for i in range(num_variants):
            # Вариация силы шума
            variation = variation_range[0] + (
                (variation_range[1] - variation_range[0]) * i / (num_variants - 1)
            )
            
            dream = self.hallucinate(source_engram, variation_strength=variation)
            variants.append(dream)
        
        return variants
    
    @torch.no_grad()
    def verify_lucid(
        self,
        dream: EpisodicEngram,
        critic_model: Optional[nn.Module] = None,
        perplexity_threshold: float = 100.0,
    ) -> bool:
        """
        Проверка "осознанности" сна через perplexity.
        
        Args:
            dream: Сгенерированный "сон".
            critic_model: Критик модель (или self).
            perplexity_threshold: Порог perplexity.
            
        Returns:
            bool: True если сон "осознанный" (perplexity < threshold).
        """
        tokens = dream.tokens.unsqueeze(0).to(self.device)
        
        # Использование critic модели или self
        model = critic_model if critic_model is not None else self
        
        logits = model(tokens)
        probs = F.softmax(logits, dim=-1)
        
        # Вычисление perplexity
        log_probs = torch.log(probs + 1e-8)
        perplexity = torch.exp(-log_probs.mean()).item()
        
        return perplexity < perplexity_threshold
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Получение статистики DMN.
        
        Returns:
            Dict[str, Any]: Статистика модели.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": len(self.transformer.layers),
            "n_heads": self.transformer.layers[0].self_attn.num_heads,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "temperature": self.temperature,
        }


class DreamReplayBuffer:
    """
    Буфер для хранения и реплея "снов".
    
    Особенности:
    - Interleave реальных и сгенерированных воспоминаний
    - Приоритизация по fisher_importance
    - Lucid verification для фильтрации
    """
    
    def __init__(
        self,
        dmn: DMNDreamGenerator,
        dream_ratio: float = 0.3,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Инициализация буфера.
        
        Args:
            dmn: DMN генератор.
            dream_ratio: Доля "снов" в батче.
            device: Устройство.
        """
        self.dmn = dmn
        self.dream_ratio = dream_ratio
        self.device = device or torch.device("cpu")
        
        self.dreams: List[EpisodicEngram] = []
        self.total_generated = 0
    
    def generate_dreams(
        self,
        real_batch: List[EpisodicEngram],
        num_dreams: Optional[int] = None,
    ) -> List[EpisodicEngram]:
        """
        Генерация "снов" для реальных воспоминаний.
        
        Args:
            real_batch: Реальные воспоминания.
            num_dreams: Количество "снов" (или None для auto).
            
        Returns:
            List[EpisodicEngram]: Сгенерированные "сны".
        """
        if num_dreams is None:
            num_dreams = int(len(real_batch) * self.dream_ratio)
        
        dreams = []
        for _ in range(num_dreams):
            # Выбор случайного воспоминания
            source = real_batch[torch.randint(0, len(real_batch), (1,)).item()]
            
            # Генерация сна
            dream = self.dmn.hallucinate(source, variation_strength=0.3)
            dreams.append(dream)
        
        self.total_generated += len(dreams)
        self.dreams.extend(dreams)
        
        return dreams
    
    def interleave_batches(
        self,
        real: List[EpisodicEngram],
        dreams: List[EpisodicEngram],
        ratio: Optional[float] = None,
    ) -> List[EpisodicEngram]:
        """
        Перемешивание реальных и сгенерированных воспоминаний.
        
        Args:
            real: Реальные воспоминания.
            dreams: Сгенерированные "сны".
            ratio: Доля "снов" (или None для self.dream_ratio).
            
        Returns:
            List[EpisodicEngram]: Перемешанный батч.
        """
        if ratio is None:
            ratio = self.dream_ratio
        
        num_dreams = int(len(real) * ratio)
        selected_dreams = dreams[:num_dreams]
        
        # Interleave
        combined = real + selected_dreams
        
        # Shuffle
        import random
        random.shuffle(combined)
        
        return combined
    
    def filter_lucid(
        self,
        dreams: List[EpisodicEngram],
        threshold: float = 100.0,
    ) -> List[EpisodicEngram]:
        """
        Фильтрация "осознанных" снов.
        
        Args:
            dreams: Список "снов".
            threshold: Порог perplexity.
            
        Returns:
            List[EpisodicEngram]: "Осознанные" сны.
        """
        lucid_dreams = []
        
        for dream in dreams:
            if self.dmn.verify_lucid(dream, perplexity_threshold=threshold):
                lucid_dreams.append(dream)
        
        return lucid_dreams
    
    def get_statistics(self) -> Dict[str, Any]:
        """Статистика буфера."""
        return {
            "total_dreams_stored": len(self.dreams),
            "total_generated": self.total_generated,
            "dream_ratio": self.dream_ratio,
        }
