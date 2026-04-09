#!/usr/bin/env python3
"""
Клиент для "кормления" эмбриона данными.

Примеры использования:
    # Кормление через HTTP
    python3 client/feed_embryo.py --url http://localhost:8000 --text "Hello world"
    
    # Кормление потоком новостей
    python3 client/feed_embryo.py --url http://localhost:8000 --stream news
    
    # Проверка статуса
    python3 client/feed_embryo.py --url http://localhost:8000 --status
    
    # Запуск родов
    python3 client/feed_embryo.py --url http://localhost:8000 --birth
"""

import sys
from pathlib import Path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import time
import random
import json
from typing import Optional, List, Dict, Any

try:
    import requests
except ImportError:
    print("❌ Требуется requests: pip install requests")
    sys.exit(1)

try:
    import websockets
    import asyncio
except ImportError:
    websockets = None
    print("⚠️  websockets не установлен: pip install websockets (для WebSocket)")


# === SAMPLE DATA SOURCES ===
SAMPLE_NEWS = [
    "Учёные обнаружили новый вид глубоководных рыб в Тихом океане.",
    "Искусственный интеллект помогает врачам диагностировать рак на ранних стадиях.",
    "Космический телескоп Джеймс Уэбб сделал новые снимки далёких галактик.",
    "Исследователи разработали новый материал для аккумуляторов с ёмкостью в 3 раза выше.",
    "В Антарктиде зафиксирована рекордно высокая температура для этого региона.",
    "Новая вакцина показывает эффективность 95% против различных штаммов гриппа.",
    "Квантовый компьютер решил задачу, на которую у классических ушли бы тысячелетия.",
    "Археологи нашли древний город возрастом 5000 лет в Месопотамии.",
    "Учёные создали искусственный фотосинтез с эффективностью выше природного.",
    "Глобальное потепление ускоряет таяние ледников Гренландии.",
]

SAMPLE_CODE = [
    "def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
    "class BinarySearchTree: def __init__(self): self.root = None",
    "SELECT * FROM users WHERE age > 18 ORDER BY name LIMIT 10",
    "docker run -it --rm -v $(pwd):/app python:3.9 python main.py",
    "git rebase -i HEAD~10 # Интерактивный rebase последних 10 коммитов",
    "kubectl get pods -n kube-system -o wide",
    "SELECT COUNT(*) FROM orders WHERE status = 'completed' GROUP BY user_id",
    "async def fetch_data(url): async with aiohttp.ClientSession() as session: async with session.get(url) as response: return await response.json()",
]

SAMPLE_MATH = [
    "Теорема Эйлера: e^(iπ) + 1 = 0",
    "Золотое сечение φ = (1 + √5) / 2 ≈ 1.618",
    "Число π ≈ 3.14159265358979323846",
    "Формула площади круга: S = πr²",
    "Уравнение Максвелла: ∇·E = ρ/ε₀",
    "Второй закон Ньютона: F = ma",
    "Энергия покоя: E = mc²",
    "Постоянная Планка: h ≈ 6.626×10⁻³⁴ Дж·с",
]


def get_status(url: str) -> Dict[str, Any]:
    """Получение статуса эмбриона."""
    response = requests.get(f"{url}/embryo/status", timeout=10)
    response.raise_for_status()
    return response.json()


def feed_data(
    url: str,
    text: str,
    source: str = "ambient",
    complexity: float = 0.5,
    emotional_tone: Optional[str] = None,
) -> Dict[str, Any]:
    """Отправка данных эмбриону."""
    payload = {
        "text": text,
        "source": source,
        "complexity": complexity,
    }
    if emotional_tone:
        payload["emotional_tone"] = emotional_tone
    
    response = requests.post(f"{url}/embryo/feed", json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


def trigger_birth(url: str) -> Dict[str, Any]:
    """Запуск родов."""
    response = requests.post(f"{url}/embryo/birth", timeout=10)
    return response.json()


def print_status(status: Dict[str, Any]) -> None:
    """Вывод статуса в консоль."""
    print("\n" + "=" * 60)
    print("🤰 Embryo Status")
    print("=" * 60)
    print(f"  Phase: {status.get('phase', 'N/A')}")
    print(f"  Saturation: {status.get('saturation_level', 0):.2%}")
    print(f"  Gestation: {status.get('gestation_hours', 0):.2f} hours")
    print(f"  Total Samples: {status.get('total_samples', 0)}")
    print(f"  Total Surprise: {status.get('total_surprise', 0):.4f}")
    print(f"  Current Surprise: {status.get('current_surprise', 0):.4f}")
    print(f"  Emotional Tone: {status.get('emotional_tone', 'neutral')}")
    print(f"  Entropy Status: {status.get('entropy_status', 'N/A')}")
    print(f"  Ready for Birth: {status.get('ready_for_birth', False)}")
    print(f"  Memories Stored: {status.get('memories_stored', 0)}/{status.get('buffer_capacity', 10000)}")
    print("=" * 60)


def stream_feed_websocket(url: str, texts: List[str], delay: float = 0.1) -> None:
    """
    Потоковая отправка данных через WebSocket.
    
    Args:
        url: URL сервера.
        texts: Список текстов для отправки.
        delay: Задержка между отправками.
    """
    if websockets is None:
        print("❌ websockets не установлен. Используйте HTTP режим.")
        return
    
    # Преобразование URL в WebSocket
    ws_url = url.replace("http://", "ws://").replace("https://", "wss://")
    ws_url = f"{ws_url}/embryo/stream"
    
    async def _send():
        async with websockets.connect(ws_url) as websocket:
            for i, text in enumerate(texts):
                await websocket.send(text)
                response = await websocket.recv()
                data = json.loads(response)
                
                status_icon = "✅" if data.get("status") == "digested" else "⚠️"
                print(f"  {status_icon} [{i+1}/{len(texts)}] Saturation: {data.get('saturation', 0):.2%}")
                
                if data.get("drop"):
                    print("  ⚠️  Buffer full, waiting...")
                    await asyncio.sleep(1)
                
                await asyncio.sleep(delay)
    
    asyncio.run(_send())


def main():
    parser = argparse.ArgumentParser(description="Feed embryo data")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="Server URL")
    parser.add_argument("--text", type=str, default=None, help="Single text to feed")
    parser.add_argument("--source", type=str, default="ambient", help="Data source")
    parser.add_argument("--complexity", type=float, default=0.5, help="Data complexity (0-1)")
    parser.add_argument("--emotional-tone", type=str, default=None, help="Emotional tone")
    parser.add_argument("--status", action="store_true", help="Get embryo status")
    parser.add_argument("--birth", action="store_true", help="Trigger birth")
    parser.add_argument("--stream", type=str, default=None, help="Stream data source (news, code, math)")
    parser.add_argument("--count", type=int, default=10, help="Number of samples to stream")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between stream samples")
    parser.add_argument("--wait-birth", action="store_true", help="Wait for birth after feeding")
    args = parser.parse_args()
    
    # Статус
    if args.status:
        try:
            status = get_status(args.url)
            print_status(status)
        except Exception as e:
            print(f"❌ Ошибка: {e}")
        return
    
    # Рождение
    if args.birth:
        try:
            result = trigger_birth(args.url)
            print(f"\n🚀 Birth result: {result}")
        except Exception as e:
            print(f"❌ Ошибка: {e}")
        return
    
    # Потоковая отправка
    if args.stream:
        # Выбор источника данных
        if args.stream == "news":
            data_source = SAMPLE_NEWS
        elif args.stream == "code":
            data_source = SAMPLE_CODE
        elif args.stream == "math":
            data_source = SAMPLE_MATH
        else:
            print(f"❌ Неизвестный источник: {args.stream}")
            return
        
        # Ограничение по count
        texts = data_source[:args.count] if args.count < len(data_source) else data_source
        
        print(f"\n📡 Streaming {len(texts)} samples from {args.stream}...")
        stream_feed_websocket(args.url, texts, delay=args.delay)
        
        # Проверка статуса после стрима
        status = get_status(args.url)
        print_status(status)
        
        # Ожидание родов
        if args.wait_birth:
            print("\n⏳ Waiting for birth...")
            while not status.get("ready_for_birth"):
                time.sleep(5)
                status = get_status(args.url)
                print(f"  Saturation: {status.get('saturation_level', 0):.2%}")
            
            # Запуск родов
            result = trigger_birth(args.url)
            print(f"\n👶 Birth result: {result}")
        
        return
    
    # Одиночная отправка
    if args.text:
        try:
            result = feed_data(
                args.url,
                args.text,
                source=args.source,
                complexity=args.complexity,
                emotional_tone=args.emotional_tone,
            )
            print(f"\n✅ Feed result: {result}")
        except Exception as e:
            print(f"❌ Ошибка: {e}")
        return
    
    # Если ничего не указано — показать статус
    try:
        status = get_status(args.url)
        print_status(status)
    except Exception as e:
        print(f"❌ Ошибка подключения: {e}")
        print("\nИспользуйте --help для справки")


if __name__ == "__main__":
    main()
