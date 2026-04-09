# SomnolentLLM HTTP Server

HTTP API for SomnolentLLM with incremental learning and automatic memory consolidation.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch Server

```bash
cd /home/su/src/local/somnolent_llm
python server.py --config server_config.yaml --port 8000
```

### 3. Check Status

```bash
curl http://localhost:8000/status
```

---

## 📡 API Endpoints

### GET `/`
Server information.

```bash
curl http://localhost:8000/
```

### POST `/generate`
Text generation with **automatic activation saving**.

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain what LoRA is",
    "max_new_tokens": 256,
    "temperature": 0.7
  }'
```

**How it works:**
1. Model generates response
2. Activations are saved to Episodic Buffer (if surprise > 0.3)
3. Fatigue grows proportionally to surprise

### GET `/dataset/list`
List of saved activations.

```bash
curl http://localhost:8000/dataset/list
```

**Note:** `/dataset/add` removed — the model remembers **automatically** via encode_and_store()

### POST `/sleep`
Forced memory consolidation.

```bash
curl -X POST http://localhost:8000/sleep \
  -H "Content-Type: application/json" \
  -d '{"cycles": 2, "nrem_steps": 30, "rem_steps": 10}'
```

### GET `/status`
Model status (fatigue, memory, data count).

```bash
curl http://localhost:8000/status | jq
```

### POST `/gc`
Force GPU memory cleanup.

```bash
curl -X POST http://localhost:8000/gc
```

---

## 🧠 How It Works

### Architecture
```
┌─────────────────────────────────────────────────────────┐
│                    HTTP Server (FastAPI)                │
├─────────────────────────────────────────────────────────┤
│  /generate  │  /dataset/add  │  /sleep  │  /status     │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│                    SomnolentLLM                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐  │
│  │ Adapter  │  │  Sleep   │  │  Episodic Buffer     │  │
│  │  (LoRA)  │  │  Engine  │  │  (surprise > 0.3)    │  │
│  └──────────┘  └──────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### Automatic Memory Formation

When generating text, the model automatically:
1. Computes "surprise" from output logits
2. If surprise > threshold → stores activations to Episodic Buffer
3. Fatigue monitor tracks accumulated gradients
4. Sleep consolidates memories when triggered

---

## 📊 Server Modes

The server supports two modes (mutually exclusive):

| Mode | Port | Purpose |
|------|------|---------|
| `embryonic` | 8080 | Feeding the embryo (prenatal) |
| `inference` | 8000 | Generation + sleep (postnatal) |

### Embryonic Mode

```bash
python3 server.py --mode embryonic --port 8080
```

See [EMBRYONIC_MODE.md](./EMBRYONIC_MODE.md) for details.

### Inference Mode

```bash
python3 server.py --mode inference --port 8000
```

---

## 🔧 Configuration

### server_config.yaml

```yaml
# === SERVER SETTINGS ===
host: "0.0.0.0"
port: 8000

# === MODEL ===
model:
  path: "/path/to/Qwen3.5-2B"
  adapter_path: "./output/born_adapter.pt"  # Optional
  dtype: "bf16"

# === FATIGUE ===
fatigue:
  enabled: true
  check_interval_sec: 60
  fatigue_threshold: 0.7
  auto_sleep: true

# === SLEEP ===
sleep:
  enabled: true
  sleep_cycles: 2
  nrem_steps: 30
  rem_steps: 10
```

---

## 📚 Documentation

- [EMBRYONIC_MODE.md](./EMBRYONIC_MODE.md) — Embryo feeding mode
- [README.md](../README.md) — General information
