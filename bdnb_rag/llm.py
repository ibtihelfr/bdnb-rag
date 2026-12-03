"""Minimal client for a local LLM served by Ollama (http://localhost:11434).

Uses Ollama's native /api/chat endpoint with plain HTTP (httpx): no extra SDK needed.
Features that matter for this project:
  - format=<JSON schema>: "structured outputs". Generation is constrained so the answer is
    ALWAYS valid JSON matching the schema, which makes even a small model reliable.
  - num_predict: a cap on the number of generated tokens, so a model that rambles can't
    block the app for minutes (generation runs at only ~6 tokens/s on this CPU).
  - stream=True (chat_stream): Ollama sends the answer piece by piece while it writes it,
    so the user starts reading after ~1 s instead of waiting 30 s for the whole text.
  - keep_alive: how long the model stays loaded in RAM after a request (default 5 min in
    Ollama; reloading it costs several seconds).
Use an "instruct" (non-thinking) model: see LLM_MODEL in config.py.
"""

import json

import httpx

from bdnb_rag import config


class LLMError(RuntimeError):
    pass


class OllamaLLM:

    def __init__(self, model=config.LLM_MODEL, url=config.OLLAMA_URL,
                 num_ctx=config.LLM_NUM_CTX, timeout=config.LLM_TIMEOUT_S):
        self.model = model
        self.url = url.rstrip("/")
        self.num_ctx = num_ctx
        self.http = httpx.Client(timeout=timeout)
        self.last_stats = {}

    # ------------------------------------------------------------------ helpers

    def _payload(self, messages, schema, temperature, max_tokens, stream):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": config.LLM_KEEP_ALIVE,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx,
                        "num_predict": max_tokens},
        }
        if schema is not None:
            payload["format"] = schema
        return payload

    def _check_status(self, response):
        if response.status_code == 404:
            raise LLMError(f"Modèle '{self.model}' absent. Télécharge-le avec : ollama pull {self.model}")
        if response.status_code != 200:
            raise LLMError(f"Erreur Ollama {response.status_code} : {response.text[:300]}")

    def _connection_error(self, error):
        if isinstance(error, httpx.ConnectError):
            return LLMError(f"Ollama ne répond pas sur {self.url}. Lance l'application Ollama "
                            f"(ou `ollama serve`) puis réessaie.")
        return LLMError(f"Ollama n'a pas répondu à temps ({type(error).__name__}).")

    @staticmethod
    def _stats(data):
        return {
            "prompt_tokens": data.get("prompt_eval_count"),
            "output_tokens": data.get("eval_count"),
            "seconds": round(data.get("total_duration", 0) / 1e9, 1),
        }

    # ------------------------------------------------------------------ API

    def chat(self, messages, schema=None, temperature=0.2, max_tokens=config.LLM_MAX_ANSWER_TOKENS):
        """Send a conversation, return the assistant's text (or parsed JSON if schema given)."""
        payload = self._payload(messages, schema, temperature, max_tokens, stream=False)
        try:
            response = self.http.post(f"{self.url}/api/chat", json=payload)
        except (httpx.ConnectError, httpx.TimeoutException) as error:
            raise self._connection_error(error) from error
        self._check_status(response)

        data = response.json()
        content = data["message"]["content"]
        self.last_stats = self._stats(data)
        if schema is not None:
            try:
                return json.loads(content)
            except json.JSONDecodeError as error:
                raise LLMError(f"JSON invalide renvoyé par le modèle : {content[:300]}") from error
        return content.strip()

    def chat_stream(self, messages, temperature=0.2, max_tokens=config.LLM_MAX_ANSWER_TOKENS):
        """Same as chat() (text only), but yields the answer piece by piece as it is written.

        Ollama answers with one JSON object per line ("NDJSON"):
            {"message": {"content": "Il"}, "done": false}
            {"message": {"content": " y a"}, "done": false}
            ...
            {"message": {"content": ""}, "done": true, "eval_count": 42, ...}
        """
        payload = self._payload(messages, None, temperature, max_tokens, stream=True)
        try:
            with self.http.stream("POST", f"{self.url}/api/chat", json=payload) as response:
                if response.status_code != 200:
                    response.read()
                    self._check_status(response)
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise LLMError(f"Erreur Ollama : {data['error']}")
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        self.last_stats = self._stats(data)
        except (httpx.ConnectError, httpx.TimeoutException) as error:
            raise self._connection_error(error) from error
