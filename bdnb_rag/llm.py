"""LLM clients. OllamaLLM: local model served by Ollama (http://localhost:11434), the default.
OpenAICompatLLM (end of file): cloud API such as Gemini, for the online demo. make_llm() picks one.

OllamaLLM uses Ollama's native /api/chat endpoint with plain HTTP (httpx): no extra SDK needed.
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
import time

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

    def health(self):
        """{"ok": bool, "modele": ..., "erreur": ...} for GET /health."""
        name = f"Ollama · {self.model}"
        try:
            tags = self.http.get(f"{self.url}/api/tags", timeout=3).json()
        except Exception:
            return {"ok": False, "modele": name,
                    "erreur": "Ollama ne répond pas : lance l'application Ollama."}
        if self.model not in [m["name"] for m in tags.get("models", [])]:
            return {"ok": False, "modele": name, "erreur": f"Modèle absent : ollama pull {self.model}"}
        return {"ok": True, "modele": name}


def _strict_schema(schema):
    """Pydantic schema -> schema accepted by OpenAI-style "strict" structured outputs.

    Strict mode demands that EVERY field is listed in "required" and that no other field is
    allowed. Our fields all have a valid empty value (""), so the model simply fills "" when a
    field is useless. "title"/"default" are only documentation: removed to keep it minimal.
    """
    properties = {
        name: {k: v for k, v in prop.items() if k not in ("title", "default")}
        for name, prop in schema["properties"].items()
    }
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


class OpenAICompatLLM:
    """Same interface as OllamaLLM (chat, chat_stream, health, last_stats), for a cloud API
    that speaks the OpenAI "chat completions" format. Default: Google Gemini (see config.py).

    Differences with Ollama that matter here:
      - JSON schema: sent as response_format={"type": "json_schema", ...} (no streaming allowed).
        If the API refuses that format, we ask again with the form written in the prompt.
      - Streaming: "Server-Sent Events" lines `data: {...}` instead of NDJSON, ending with `data: [DONE]`.
      - Recent models THINK before answering (hidden reasoning): we ask for as little as
        possible, and the token cap must leave room for it (it counts as output tokens).
    """

    REASONING_BUDGET = 1024   # extra output tokens allowed for the hidden reasoning

    def __init__(self, model=config.OPENAI_MODEL, url=config.OPENAI_BASE_URL,
                 api_key=config.LLM_API_KEY, timeout=60):
        if not api_key:
            raise LLMError("Clé API absente : mets LLM_API_KEY=... dans le fichier .env "
                           "(ou LLM_PROVIDER=ollama pour le modèle local).")
        self.model = model
        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})
        self.last_stats = {}

    def _payload(self, messages, temperature, max_tokens, stream):
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens + self.REASONING_BUDGET, "stream": stream}
        if "gemini" in self.model:
            payload["reasoning_effort"] = "minimal"     # Flash-Lite: least thinking possible
        elif "gpt-oss" in self.model:                   # Groq
            payload["reasoning_effort"] = "low"
            payload["include_reasoning"] = False
        return payload

    def _check_status(self, response):
        if response.status_code == 401:
            raise LLMError("Clé API refusée (401) : vérifie LLM_API_KEY.")
        if response.status_code == 429:
            raise LLMError("Trop de questions en peu de temps (limite de l'API gratuite) : "
                           "réessaie dans une minute.")
        if response.status_code != 200:
            raise LLMError(f"Erreur API LLM {response.status_code} : {response.text[:300]}")

    def _stats(self, usage, started):
        usage = usage or {}
        return {"prompt_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "seconds": round(time.perf_counter() - started, 1)}

    def _post(self, payload):
        try:
            return self.http.post(f"{self.url}/chat/completions", json=payload)
        except httpx.TransportError as error:
            raise LLMError(f"L'API LLM ne répond pas ({type(error).__name__}).") from error

    def chat(self, messages, schema=None, temperature=0.2, max_tokens=config.LLM_MAX_ANSWER_TOKENS):
        payload = self._payload(messages, temperature, max_tokens, stream=False)
        started = time.perf_counter()
        if schema is None:
            response = self._post(payload)
        else:
            strict = _strict_schema(schema)
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "formulaire", "strict": True, "schema": strict}}
            response = self._post(payload)
            if response.status_code == 400:
                # Plan B: this API doesn't take the schema -> plain JSON mode, form in the prompt
                hint = ("Réponds uniquement avec un objet JSON qui respecte ce schéma :\n"
                        + json.dumps(strict, ensure_ascii=False))
                payload["messages"] = [{"role": "system", "content": hint}] + messages
                payload["response_format"] = {"type": "json_object"}
                response = self._post(payload)
        self._check_status(response)

        data = response.json()
        content = data["choices"][0]["message"].get("content") or ""
        self.last_stats = self._stats(data.get("usage"), started)
        if schema is None:
            return content.strip()
        content = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            return json.loads(content)
        except json.JSONDecodeError as error:
            raise LLMError(f"JSON invalide renvoyé par le modèle : {content[:300]}") from error

    def chat_stream(self, messages, temperature=0.2, max_tokens=config.LLM_MAX_ANSWER_TOKENS):
        """Server-Sent Events: one `data: {json}` line per piece of text, then `data: [DONE]`."""
        payload = self._payload(messages, temperature, max_tokens, stream=True)
        started, usage = time.perf_counter(), None
        try:
            with self.http.stream("POST", f"{self.url}/chat/completions", json=payload) as response:
                if response.status_code != 200:
                    response.read()
                    self._check_status(response)
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    line = line[len("data:"):].strip()
                    if line == "[DONE]":
                        break
                    data = json.loads(line)
                    # Groq puts the token counts of a stream in "x_groq", the others in "usage"
                    usage = data.get("usage") or data.get("x_groq", {}).get("usage") or usage
                    for choice in data.get("choices", []):
                        piece = choice.get("delta", {}).get("content")
                        if piece:
                            yield piece
        except httpx.TransportError as error:
            raise LLMError(f"L'API LLM ne répond pas ({type(error).__name__}).") from error
        self.last_stats = self._stats(usage, started)

    def health(self):
        name = f"{self.url.split('//')[-1].split('/')[0]} · {self.model}"
        try:
            response = self.http.get(f"{self.url}/models", timeout=5)
        except httpx.TransportError:
            return {"ok": False, "modele": name, "erreur": "L'API LLM ne répond pas."}
        if response.status_code != 200:
            return {"ok": False, "modele": name, "erreur": f"Erreur {response.status_code} (clé API ?)"}
        return {"ok": True, "modele": name}


def make_llm():
    """The LLM chosen by LLM_PROVIDER in .env: "ollama" (local, default) or "openai" (cloud API)."""
    if config.LLM_PROVIDER == "ollama":
        return OllamaLLM()
    if config.LLM_PROVIDER == "openai":
        return OpenAICompatLLM()
    raise LLMError(f"LLM_PROVIDER inconnu : {config.LLM_PROVIDER!r} (choix : ollama, openai)")
