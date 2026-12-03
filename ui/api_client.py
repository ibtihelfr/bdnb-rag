"""Small HTTP client for the API of step 10.

The interface never opens DuckDB, Qdrant or Ollama itself: everything goes through the API.
So the UI stays simple, and any other client (a script, a mobile app...) gets the same answers.
"""

import json

import httpx

from bdnb_rag import config

API_DOWN = ("L'API ne répond pas. Lance-la dans un autre terminal : "
            "powershell -ExecutionPolicy Bypass -File scripts\\start_api.ps1")


class APIError(RuntimeError):
    pass


def _error_message(response):
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):          # 422: list of validation errors from Pydantic
        detail = " ; ".join(f"{'.'.join(map(str, e['loc'][1:]))} : {e['msg']}" for e in detail)
    return f"Erreur {response.status_code} : {detail}"


class APIClient:

    def __init__(self, url=config.API_URL):
        # 10 s to connect, up to 5 min to read (an LLM answer on a CPU is slow)
        self.http = httpx.Client(base_url=url, timeout=httpx.Timeout(10, read=300))

    def _request(self, method, path, **kwargs):
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.TransportError as error:
            raise APIError(API_DOWN) from error
        if response.status_code >= 400:
            raise APIError(_error_message(response))
        return response.json()

    def health(self):
        try:
            return self.http.get("/health").json()     # 503 still carries the details
        except httpx.TransportError as error:
            raise APIError(API_DOWN) from error

    def meta(self):
        return self._request("GET", "/meta")

    def search(self, body):
        return self._request("POST", "/search", json=body)

    def building(self, batiment_id):
        return self._request("GET", f"/buildings/{batiment_id}")

    def stats(self, body):
        return self._request("POST", "/stats", json=body)

    def ask_stream(self, question):
        """Yields the events of POST /ask/stream (plan, context, token..., done | error)."""
        try:
            with self.http.stream("POST", "/ask/stream", json={"question": question}) as response:
                if response.status_code >= 400:
                    response.read()
                    raise APIError(_error_message(response))
                for line in response.iter_lines():
                    if line:
                        yield json.loads(line)
        except httpx.TransportError as error:
            raise APIError(API_DOWN) from error
