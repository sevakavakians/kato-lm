"""A KATO node as kato_lm2 uses it: learn a sequence of symbols, ask about one, read a pattern back.

``RestNode`` talks to a live KATO over its REST API with the standard library
only. One node object holds one session on one ``node_id``. Each symbol is its
own event, so order is kept.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request


class KatoError(RuntimeError):
    def __init__(self, status: int, detail: str, call: str):
        super().__init__(f"{call}: HTTP {status}: {detail[:500]}")
        self.status, self.detail, self.call = status, detail, call


class RestNode:
    def __init__(self, base_url: str, node_id: str, session: dict | None = None, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.node_id = node_id
        self.session_config = dict(session or {})
        self.timeout = timeout
        # A KATO on this machine is reached directly, whatever proxy the environment names.
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        handlers = [urllib.request.ProxyHandler({})] if host in ("127.0.0.1", "localhost", "::1") else []
        self._opener = urllib.request.build_opener(*handlers)
        self._session = None
        self._stm_clean = True
        self._open_session()

    # ------------------------------------------------------------------ transport

    def _http(self, method: str, path: str, payload=None, params=None):
        url = self.base_url + path + ("?" + urllib.parse.urlencode(params) if params else "")
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, method=method, headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise KatoError(error.code, error.read().decode("utf-8", "replace"), f"{method} {path}") from None

    def _open_session(self) -> None:
        created = self._http("POST", "/sessions", {"node_id": self.node_id, "config": self.session_config})
        self._session = created["session_id"]
        self._stm_clean = True

    def _call(self, method: str, tail: str, payload=None):
        """A call on the session. A session that has expired is opened again, once."""
        try:
            return self._http(method, f"/sessions/{self._session}{tail}", payload)
        except KatoError as error:
            if error.status != 404:
                raise
            self._open_session()
            return self._http(method, f"/sessions/{self._session}{tail}", payload)

    # ------------------------------------------------------------------ the node

    def info(self) -> dict:
        return self._http("GET", "/")

    def configure(self, **config) -> None:
        self.session_config.update(config)
        self._call("POST", "/config", {"config": config})

    def config(self) -> dict:
        return self._call("GET", "/config")["config"]

    def _clear_stm(self) -> None:
        if not self._stm_clean:
            self._call("POST", "/clear-stm")
            self._stm_clean = True

    def learn(self, symbols: list[str], metadata: dict | None = None) -> str | None:
        """Learn `symbols` as one pattern, one symbol per event. Returns its name, or None for fewer than two symbols."""
        self._clear_stm()
        observations = [{"strings": [s]} for s in symbols]
        if metadata and observations:
            observations[0]["metadata"] = metadata
        result = self._call("POST", "/observe-sequence", {"observations": observations, "learn_at_end": True})
        return result.get("final_learned_pattern") or None

    def predict(self, symbols: list[str]) -> dict:
        """Observe `symbols` as one sequence and return KATO's whole predictions response."""
        self._clear_stm()
        self._call("POST", "/observe-sequence", {"observations": [{"strings": [s]} for s in symbols]})
        self._stm_clean = False
        return self._call("GET", "/predictions")

    def pattern(self, name: str) -> dict:
        name = name if name.startswith("PTRN|") else "PTRN|" + name
        found = self._http("GET", "/pattern/" + urllib.parse.quote(name, safe=""), params={"node_id": self.node_id})["pattern"]
        if found.get("status") != "okay":
            raise KatoError(404, str(found.get("message", found)), f"GET /pattern/{name}")
        return found["pattern"]

    def count(self) -> int:
        return self._http("GET", "/patterns/count", params={"node_id": self.node_id})["pattern_count"]

    def clear_all(self) -> None:
        """Forget everything this node has learned."""
        self._call("POST", "/clear-all")
        self._stm_clean = True

    def close(self) -> None:
        if self._session:
            try:
                self._http("DELETE", f"/sessions/{self._session}")
            except KatoError:
                pass
            self._session = None
