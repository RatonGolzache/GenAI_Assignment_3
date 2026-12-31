"""Model 3 from the drawing: local inference engine (Ollama) with safe fallback.

The drawing specifies a local LLM in Ollama (Qwen 3.5 3B / Gemma 4 4B, Q4,
~6-8 GB VRAM). ShallowMail talks to a local Ollama daemon only when explicitly
enabled (SHALLOWMAIL_LLM=ollama[:model] or --engine ollama). The default
runtime is a deterministic, fully offline local engine so that tests and
machines without a GPU / Ollama installation work identically.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

PREFERRED_MODELS = [
    "qwen3.5:3b", "qwen3.5:3b-q4_K_M", "gemma4:4b", "gemma4:4b-q4_K_M",
    "qwen3:4b", "gemma3:4b", "llama3.2:3b",
]


class OllamaEngine:
    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None):
        host = base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        if not host.startswith(("http://", "https://")):
            host = "http://" + host
        self.base_url = host.rstrip("/")
        self.model = model or os.environ.get("SHALLOWMAIL_MODEL", "").strip()
        self.name = f"ollama:{self.model or 'auto'}"

    def list_models(self, timeout: float = 1.5) -> List[str]:
        try:
            import urllib.request

            req = urllib.request.Request(self.base_url + "/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            out = []
            for m in data.get("models", []):
                name = m.get("name") or m.get("model")
                if name:
                    out.append(str(name))
            return out
        except Exception:
            return []

    def resolve_model(self) -> Optional[str]:
        models = self.list_models()
        if self.model:
            if not models:
                return self.model
            if self.model in models:
                return self.model
            # allow prefix match (e.g. qwen3.5:3b vs qwen3.5:3b-q4_K_M)
            for m in models:
                if m.startswith(self.model) or self.model.startswith(m):
                    return m
            return self.model
        if not models:
            return None
        for pref in PREFERRED_MODELS:
            for m in models:
                if m == pref or m.startswith(pref):
                    self.model = m
                    self.name = f"ollama:{m}"
                    return m
        # any local instruct/chat model as last resort
        for m in models:
            if "embed" not in m.lower() and "rerank" not in m.lower():
                self.model = m
                self.name = f"ollama:{m}"
                return m
        return None

    def chat(self, messages: List[Dict[str, str]], stream: bool = True, timeout: float = 120.0) -> str:
        import urllib.request

        model = self.resolve_model()
        if not model:
            raise RuntimeError("No local Ollama model available")
        payload = {
            "model": model,
            "messages": messages,
            "stream": bool(stream),
            "options": {"temperature": 0.2},
        }
        req = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        parts: List[str] = []
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if stream:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    piece = (obj.get("message") or {}).get("content", "")
                    if piece:
                        parts.append(piece)
                    if obj.get("done"):
                        break
            else:
                obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                parts.append((obj.get("message") or {}).get("content", ""))
        return "".join(parts).strip()


def select_engine(requested: Optional[str] = None, model: Optional[str] = None):
    """Return ('local', None) or ('ollama', OllamaEngine) depending on env/flags.

    Default is always the deterministic local engine. Ollama is opt-in:
      --engine ollama
      SHALLOWMAIL_ENGINE=ollama
      SHALLOWMAIL_LLM=ollama[:model]
    """
    req = (requested or os.environ.get("SHALLOWMAIL_ENGINE", "") or "").strip().lower()
    llm_env = os.environ.get("SHALLOWMAIL_LLM", "").strip().lower()
    use_ollama = req == "ollama" or llm_env.startswith("ollama")
    if not use_ollama:
        return "local", None
    env_model = None
    if llm_env.startswith("ollama:"):
        env_model = llm_env.split(":", 1)[1].strip() or None
    elif llm_env.startswith("ollama/") or llm_env.startswith("ollama="):
        env_model = llm_env.split(":", 1)[-1].split("/", 1)[-1].split("=", 1)[-1].strip() or None
    eng = OllamaEngine(model=model or env_model)
    return "ollama", eng
