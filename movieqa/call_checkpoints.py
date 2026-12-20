"""Reuse successful, exact-request stages when an interrupted evaluation resumes.

Checkpoint files stay beside server-side run records. They contain actual model
responses, never synthetic replacements; the shared billing ledger still records
every real request, including interrupted requests.
"""
from pathlib import Path
from .data import digest, read_json, write_json


class CheckpointClient:
    def __init__(self, client, directory, protocol_fingerprint):
        self.client = client
        self.directory = Path(directory)
        self.protocol_fingerprint = protocol_fingerprint
        self.position = 0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _slot(self, kind, request):
        path = self.directory / (f"{self.position:02d}_{kind}.json")
        self.position += 1
        key = digest({"protocol": self.protocol_fingerprint, "kind": kind, "request": request})
        if path.exists():
            stored = read_json(path)
            if stored.get("request_sha256") != key or stored.get("record", {}).get("status") != "complete":
                raise RuntimeError("cross_domain_checkpoint_request_mismatch")
            return path, key, stored
        return path, key, None

    def call(self, provider, messages, role="answerer", max_tokens=None):
        path, key, stored = self._slot("api", {"provider": provider, "messages": messages,
                                               "role": role, "max_tokens": max_tokens})
        if stored is not None:
            return stored["record"]
        record = self.client.call(provider, messages, role, max_tokens)
        if record.get("status") == "complete":
            write_json(path, {"request_sha256": key, "record": record})
        return record

    @staticmethod
    def restore_native(data):
        from llama_index.core.base.llms.types import ChatResponse
        return ChatResponse.model_validate(data)

    def record_native(self, prompt, invoke, role, max_tokens=1024, response_format=None):
        path, key, stored = self._slot("native", {"prompt": prompt, "role": role,
                       "max_tokens": max_tokens, "response_format": response_format})
        if stored is not None:
            return stored["record"], self.restore_native(stored["native_response"])
        record, response = self.client.record_native(prompt, invoke, role, max_tokens, response_format)
        if record.get("status") == "complete" and response is not None:
            write_json(path, {"request_sha256": key, "record": record,
                              "native_response": response.model_dump(mode="json")})
        return record, response
