"""OpenAI-compatible calls with an explicit authorization gate and persistent budget."""
import datetime as dt
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
import uuid
import subprocess
from contextlib import contextmanager
from pathlib import Path

from .data import digest


class ModelError(RuntimeError):
    pass


def json_value(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    raise TypeError('Unsupported response object: ' + type(value).__name__)


def parse_object(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(text[index:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
    raise ModelError("invalid_json_output")


class ProviderClient:
    def __init__(self, config):
        self.config = config
        state = Path(config["state_dir"])
        state.mkdir(parents=True, exist_ok=True)
        self.db = state / "usage.sqlite3"
        self.log_dir = state / "calls"
        self.log_dir.mkdir(exist_ok=True)
        with self.connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, provider TEXT, role TEXT, status TEXT, created TEXT, elapsed REAL, input_tokens INTEGER, output_tokens INTEGER, reasoning_tokens INTEGER, estimated_cost REAL, request_hash TEXT)")
            columns = {r[1] for r in db.execute("PRAGMA table_info(calls)")}
            for name, kind in (("reserved_cost", "REAL"), ("currency", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE calls ADD COLUMN {name} {kind}")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.db, timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                yield db
        finally:
            db.close()

    def reserve(self, provider, role, request):
        auth = self.config.get("authorization", {})
        if (Path(self.config["state_dir"]) / "STOP").exists() or (self.config.get('stop_file') and Path(self.config['stop_file']).exists()):
            raise ModelError("stopped_by_user")
        if not auth.get("enabled") or provider not in auth.get("allowed_providers", []):
            raise ModelError("run_not_authorized")
        expires = auth.get("expires_utc")
        if expires and dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(expires.replace("Z", "+00:00")):
            raise ModelError("authorization_expired")
        rid = uuid.uuid4().hex
        settings = self.config["providers"][provider]
        currency = settings.get("currency")
        reserved_cost = None
        if settings.get("input_per_million") is not None and settings.get("output_per_million") is not None:
            # UTF-8 byte count plus message framing is a conservative token upper bound.
            input_bound = len(json.dumps(request["messages"], ensure_ascii=False).encode()) + 512
            output_bound = request.get("max_completion_tokens", request.get("max_tokens", 4096))
            reserved_cost = (input_bound * settings["input_per_million"] + output_bound * settings["output_per_million"]) / 1_000_000
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            n = db.execute("SELECT count(*) FROM calls").fetchone()[0]
            if n >= int(auth.get("max_calls", 0)):
                raise ModelError("authorized_call_budget_exhausted")
            cap = auth.get("provider_max_calls", {}).get(provider)
            used = db.execute("SELECT count(*) FROM calls WHERE provider=?", (provider,)).fetchone()[0]
            if cap is not None and used >= cap:
                raise ModelError("provider_call_budget_exhausted")
            role_cap = auth.get("role_max_calls", {}).get(role)
            if role_cap is not None:
                role_used = db.execute("SELECT count(*) FROM calls WHERE role=?", (role,)).fetchone()[0]
                if role_used >= role_cap:
                    raise ModelError("role_call_budget_exhausted")
            money_cap = auth.get("max_estimated_cost_by_currency", {}).get(currency)
            if money_cap is not None:
                if reserved_cost is None:
                    raise ModelError("cannot_enforce_cost_cap_without_rates")
                committed = db.execute("SELECT coalesce(sum(coalesce(estimated_cost,reserved_cost,0)),0) FROM calls WHERE currency=?", (currency,)).fetchone()[0]
                carried = auth.get('starting_cost_by_currency', {}).get(currency, 0)
                if carried + committed + reserved_cost > money_cap:
                    raise ModelError("authorized_cost_budget_exhausted")
            db.execute("INSERT INTO calls(id,provider,role,status,created,request_hash,reserved_cost,currency) VALUES(?,?,?,?,?,?,?,?)", (rid, provider, role, "pending", dt.datetime.now(dt.timezone.utc).isoformat(), digest(request), reserved_cost, currency))
        return rid

    def call(self, provider, messages, role="answerer", max_tokens=None):
        settings = self.config["providers"].get(provider)
        if not settings or not settings.get("enabled") or not settings.get("model"):
            raise ModelError("provider_unavailable")
        key = os.environ.get(settings.get("api_key_env", ""), "")
        if not key and not settings["base_url"].startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ModelError("missing_api_key")
        limit = settings.get("max_tokens", 1024)
        thinking = settings.get("extra_body", {}).get("enable_thinking") or settings.get("extra_body", {}).get("reasoning_effort")
        if max_tokens and not thinking:
            limit = max_tokens
        payload = {"model": settings["model"], "messages": messages, settings.get("token_limit_parameter", "max_tokens"): limit, "stream": False}
        payload.update(settings.get("extra_body", {}))
        if not payload.get("reasoning_effort"):
            payload["temperature"] = settings.get("temperature", 0)
        rid = self.reserve(provider, role, payload)
        started = time.perf_counter()
        record = {"id": rid, "provider": provider, "role": role, "request": payload, "status": "error"}
        try:
            req = urllib.request.Request(settings["base_url"].rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + (key or "local")})
            if settings.get("force_ipv4"):
                # Header goes to curl's stdin config, not process arguments or logs.
                curl_config = 'header = "Content-Type: application/json"\nheader = "Authorization: Bearer ' + (key or 'local') + '"\n'
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.json', dir=self.config['state_dir'], delete=False) as handle:
                    handle.write(json.dumps(payload))
                    request_path = handle.name
                try:
                    response = subprocess.run(['curl', '-4', '-sS', '--connect-timeout', '15', '--max-time', '240', '--config', '-', '--data-binary', '@' + request_path, '-w', '\n%{http_code}', settings['base_url'].rstrip('/') + '/chat/completions'], input=curl_config, text=True, capture_output=True, timeout=245)
                    if response.returncode:
                        raise ModelError('provider_transport_error_' + str(response.returncode))
                    body, _, code = response.stdout.rpartition('\n')
                    if code != '200':
                        raise ModelError('provider_http_' + code)
                    raw = json.loads(body)
                finally:
                    Path(request_path).unlink(missing_ok=True)
            else:
                with urllib.request.urlopen(req, timeout=240) as response:
                    raw = json.load(response)
            record["response"] = raw
            usage = raw.get("usage", {})
            record.update({"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"), "reasoning_tokens": usage.get("completion_tokens_details", {}).get("reasoning_tokens")})
            choice = raw["choices"][0]
            record["finish_reason"] = choice.get("finish_reason")
            record["text"] = choice["message"].get("content") or ""
            if choice.get("finish_reason") == "length":
                raise ModelError("output_truncated")
            record["object"] = parse_object(record["text"])
            record["status"] = "complete"
        except urllib.error.HTTPError as exc:
            record["error"] = "provider_http_" + str(exc.code)
        except Exception as exc:
            record["error"] = str(exc) if isinstance(exc, ModelError) else type(exc).__name__
        record["elapsed_s"] = time.perf_counter() - started
        p_in, p_out = settings.get("input_per_million"), settings.get("output_per_million")
        record["estimated_cost"] = None
        if p_in is not None and p_out is not None and record.get("input_tokens") is not None and record.get("output_tokens") is not None:
            record["estimated_cost"] = (p_in * record["input_tokens"] + p_out * record["output_tokens"]) / 1_000_000
        record["currency"] = settings.get("currency")
        self.save_record(record)
        return record

    def save_record(self, record):
        rid = record['id']
        (self.log_dir / (rid + ".json")).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.connection() as db:
            db.execute("UPDATE calls SET status=?,elapsed=?,input_tokens=?,output_tokens=?,reasoning_tokens=?,estimated_cost=? WHERE id=?", (record["status"], record["elapsed_s"], record.get("input_tokens"), record.get("output_tokens"), record.get("reasoning_tokens"), record.get("estimated_cost"), rid))
    def record_native(self, prompt, invoke, role, max_tokens=1024, response_format=None):
        """Meter the real upstream Ollama call; preserve its unmodified response."""
        settings = self.config['providers']['local']
        request = {'model':settings['model'], 'messages':prompt if isinstance(prompt,list) else [{'role':'user','content':prompt}],
                   'max_tokens':max_tokens, 'native_ollama':True,
                   'context_window':self.config.get('llama_context_window',8192),
                   'temperature':settings.get('temperature',0.75)}
        request['seed']=self.config.get('generation_seed',20261210)
        request['format']=response_format
        request['service_url']=self.config.get('ollama_url')
        rid = self.reserve('local', role, request)
        started = time.perf_counter()
        record = {'id':rid,'provider':'local','role':role,'request':request,'status':'error'}
        response = None
        try:
            response = invoke()
            raw = response.raw
            if hasattr(raw,'model_dump'): raw = raw.model_dump()
            raw = json.loads(json.dumps(raw or {}, default=json_value))
            text=response.message.content if hasattr(response,'message') else response.text
            record.update(response=raw,text=text,input_tokens=raw.get('prompt_eval_count'),
                          output_tokens=raw.get('eval_count'),reasoning_tokens=0,
                          finish_reason=raw.get('done_reason'),status='complete')
            if raw.get('done_reason')=='length':
                record.update(status='error',error='output_truncated')
        except Exception as exc:
            record['error'] = ('provider_http_'+str(exc.status_code)) if getattr(exc,'status_code',None) else str(exc) if isinstance(exc,ModelError) else type(exc).__name__
        record.update(elapsed_s=time.perf_counter()-started,estimated_cost=0.0,currency='CNY')
        self.save_record(record)
        return record,response


def public_call(record):
    return {k: record.get(k) for k in ("id", "provider", "role", "status", "elapsed_s", "input_tokens", "output_tokens", "reasoning_tokens", "estimated_cost", "currency", "error", "finish_reason")}
