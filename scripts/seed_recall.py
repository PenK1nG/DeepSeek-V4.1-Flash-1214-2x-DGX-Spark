#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Seed cross-session n-gram + 4-level qhash recall snapshots (Track U2).

Ingests hot repository files/directories, canonical JSON tool schemas, and
``{"prompt": "...", "output": "..."}`` JSONL pairs, tokenizes them with the
exact target tokenizer (via a running server's ``POST /tokenize`` or a local
``--tokenizer-dir``), and publishes an atomic snapshot under
``<persist_dir>/replicas/seed-<namespace>/``:

  - ``--persist-dir /path/to/recall``: local atomic ``tmp + fsync + os.replace``
  - ``--url http://api-host:8001``: HTTP ``POST /v1/recall/seed`` (also ``--list`` / ``--delete``)
  - ``--ssh-target user@head-host:/path/to/recall``: SCP to remote temp dir + atomic ``mv``

Pure Python stdlib (``transformers`` is imported lazily only when
``--tokenizer-dir`` is supplied; never imports ``torch`` or ``vllm``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
import http.server
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import socketserver
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = REPO_ROOT / "patches"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

from spark_ds41_trellismx.cross_session_copy_hook import (  # noqa: E402
    SEED_DIR_PREFIX,
    delete_recall_seed_snapshot,
    list_recall_seed_namespaces,
    sanitize_seed_namespace,
    write_recall_seed_snapshot,
)

DEFAULT_ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".go",
        ".rs",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".cu",
        ".cuh",
        ".java",
        ".kt",
        ".scala",
        ".rb",
        ".php",
        ".cs",
        ".swift",
        ".sh",
        ".bash",
        ".zsh",
        ".md",
        ".mdx",
        ".rst",
        ".txt",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".sql",
        ".proto",
        ".graphql",
        ".gql",
        ".jinja",
        ".jinja2",
        ".j2",
        ".html",
        ".css",
        ".scss",
        ".xml",
        ".cmake",
        ".mk",
        ".tex",
        ".r",
        ".lua",
        ".zig",
        ".dockerfile",
    }
)

DEFAULT_ALLOWED_FILENAMES: frozenset[str] = frozenset(
    {
        "Makefile",
        "Dockerfile",
        "CMakeLists.txt",
        "Justfile",
        "README",
        "LICENSE",
    }
)

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
        "target",
        ".next",
        ".cache",
        ".idea",
        ".vscode",
    }
)

DEFAULT_MAX_FILE_BYTES = 1024 * 1024
DEFAULT_MAX_TOKENS_PER_FILE = 8192
DEFAULT_MAX_TOTAL_TOKENS = 262_144


@dataclass
class _GitIgnoreRule:
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


def _load_gitignore(root: Path) -> list[_GitIgnoreRule]:
    gi = root / ".gitignore"
    if not gi.is_file():
        return []
    rules: list[_GitIgnoreRule] = []
    try:
        lines = gi.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")
        if not line:
            continue
        rules.append(
            _GitIgnoreRule(
                pattern=line, negated=negated, dir_only=dir_only, anchored=anchored
            )
        )
    return rules


def _matches_gitignore(rel_posix: str, is_dir: bool, rules: Sequence[_GitIgnoreRule]) -> bool:
    if not rules:
        return False
    name = rel_posix.rsplit("/", 1)[-1]
    parts = rel_posix.split("/")
    ignored = False
    for rule in rules:
        if rule.dir_only and not is_dir:
            # Also match descendants of an ignored directory rule
            if any(fnmatch.fnmatch(part, rule.pattern) for part in parts[:-1]):
                ignored = not rule.negated
            continue
        matched = False
        if rule.anchored or "/" in rule.pattern:
            matched = fnmatch.fnmatch(rel_posix, rule.pattern)
        else:
            matched = fnmatch.fnmatch(name, rule.pattern) or fnmatch.fnmatch(
                rel_posix, rule.pattern
            )
        if matched:
            ignored = not rule.negated
    return ignored


def is_binary_file(path: Path, *, sample_bytes: int = 8192) -> bool:
    """Return True if ``path`` contains NUL bytes or invalid UTF-8 in its prefix."""
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(sample_bytes)
    except OSError:
        return True
    if not chunk:
        return False
    if b"\x00" in chunk:
        return True
    try:
        chunk.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        # Allow partial multi-byte UTF-8 sequence right at sample boundary
        if len(chunk) == sample_bytes:
            for trim in range(1, min(4, len(chunk))):
                try:
                    chunk[:-trim].decode("utf-8", errors="strict")
                    return False
                except UnicodeDecodeError:
                    continue
        return True
    return False


def _is_allowed_file(path: Path, *, explicit: bool) -> bool:
    if explicit:
        return True
    if path.name in DEFAULT_ALLOWED_FILENAMES:
        return True
    return path.suffix.lower() in DEFAULT_ALLOWED_EXTENSIONS


def collect_source_files(
    raw_paths: Sequence[str],
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> tuple[list[Path], dict[str, int]]:
    """Expand files/dirs with extension, ``.gitignore``, binary, and size guards."""
    expanded: list[Path] = []
    for item in raw_paths:
        for part in str(item).split(","):
            p = part.strip()
            if p:
                expanded.append(Path(p).expanduser())

    collected: list[Path] = []
    seen: set[Path] = set()
    skipped = {"missing": 0, "ignored": 0, "extension": 0, "size": 0, "binary": 0}

    for entry in expanded:
        if not entry.exists():
            skipped["missing"] += 1
            continue
        if entry.is_file():
            resolved = entry.resolve()
            if resolved in seen:
                continue
            try:
                sz = resolved.stat().st_size
            except OSError:
                skipped["missing"] += 1
                continue
            if sz <= 0 or sz > max_file_bytes:
                skipped["size"] += 1
                continue
            if is_binary_file(resolved):
                skipped["binary"] += 1
                continue
            seen.add(resolved)
            collected.append(resolved)
            continue

        if entry.is_dir():
            root = entry.resolve()
            rules = _load_gitignore(root)
            for dirpath, dirnames, filenames in os.walk(root):
                cur = Path(dirpath)
                kept_dirs: list[str] = []
                for dname in sorted(dirnames):
                    if dname in DEFAULT_SKIP_DIRS or dname.endswith(".egg-info"):
                        skipped["ignored"] += 1
                        continue
                    rel_d = (cur / dname).relative_to(root).as_posix()
                    if _matches_gitignore(rel_d, True, rules):
                        skipped["ignored"] += 1
                        continue
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    fpath = cur / fname
                    rel_f = fpath.relative_to(root).as_posix()
                    if _matches_gitignore(rel_f, False, rules):
                        skipped["ignored"] += 1
                        continue
                    if not _is_allowed_file(fpath, explicit=False):
                        skipped["extension"] += 1
                        continue
                    try:
                        resolved = fpath.resolve()
                        sz = resolved.stat().st_size
                    except OSError:
                        skipped["missing"] += 1
                        continue
                    if resolved in seen:
                        continue
                    if sz <= 0 or sz > max_file_bytes:
                        skipped["size"] += 1
                        continue
                    if is_binary_file(resolved):
                        skipped["binary"] += 1
                        continue
                    seen.add(resolved)
                    collected.append(resolved)

    return collected, skipped


def load_tools_json(path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if isinstance(raw.get("tools"), list):
            raw = raw["tools"]
        else:
            raw = [raw]
    if not isinstance(raw, list) or not all(isinstance(x, dict) for x in raw):
        raise ValueError(f"{path}: expected a JSON array of tool objects (or {{\"tools\": [...]}})")
    return list(raw)


def load_pairs_jsonl(path: str | Path) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for lineno, line in enumerate(
        Path(path).expanduser().read_text(encoding="utf-8").splitlines(), start=1
    ):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object")
        has_text = isinstance(obj.get("prompt"), str) and isinstance(obj.get("output"), str)
        has_ids = isinstance(obj.get("prompt_ids"), list) and isinstance(obj.get("output_ids"), list)
        if not (has_text or has_ids):
            raise ValueError(
                f"{path}:{lineno}: expected ('prompt','output') strings or ('prompt_ids','output_ids') lists"
            )
        pairs.append(obj)
    return pairs


def _auth_headers(api_key: str) -> dict[str, str]:
    hdrs: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
        hdrs["X-Spark-Status-Key"] = api_key
    return hdrs


MAX_HTTP_RESPONSE_BYTES = 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect blocked (HTTP {code})",
            headers,
            fp,
        )


def _http_json(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    timeout_s: float = 60.0,
    max_response_bytes: int = MAX_HTTP_RESPONSE_BYTES,
) -> tuple[int, dict[str, Any]]:
    hdrs = _auth_headers(api_key)
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=max(1.0, float(timeout_s))) as resp:
            code = int(getattr(resp, "status", 200))
            raw_bytes = resp.read(max_response_bytes + 1)
            if len(raw_bytes) > max_response_bytes:
                return 502, {
                    "error": f"HTTP response exceeded {max_response_bytes} byte limit"
                }
            raw = raw_bytes.decode("utf-8", errors="replace")
            return code, json.loads(raw) if raw.strip() else {"status": "ok"}
    except urllib.error.HTTPError as exc:
        code = int(getattr(exc, "code", 500) or 500)
        if 300 <= code < 400:
            try:
                exc.close()
            except Exception:
                pass
            return 502, {"error": f"HTTP redirect blocked (HTTP {code})"}
        try:
            raw = exc.read(max_response_bytes).decode("utf-8", errors="replace")
            exc.close()
        except Exception:
            raw = str(exc)
        try:
            body = json.loads(raw) if raw.strip() else {"error": str(exc)}
        except ValueError:
            body = {"error": raw[:512] or str(exc)}
        return code, body if isinstance(body, dict) else {"error": str(body)}


def make_remote_tokenizer(
    base_url: str,
    *,
    model: str = "",
    api_key: str = "",
    timeout_s: float = 60.0,
) -> Callable[[str], list[int]]:
    endpoint = f"{base_url.rstrip('/')}/tokenize"

    def _encode(text: str) -> list[int]:
        body: dict[str, Any] = {"prompt": text, "add_special_tokens": False}
        if model:
            body["model"] = model
        code, resp = _http_json(
            "POST",
            endpoint,
            payload=body,
            api_key=api_key,
            timeout_s=timeout_s,
            max_response_bytes=8 * 1024 * 1024,
        )
        if code != 200:
            raise RuntimeError(f"POST {endpoint} returned HTTP {code}: {resp}")
        tokens = resp.get("tokens")
        if not isinstance(tokens, list):
            raise RuntimeError(f"POST {endpoint} missing 'tokens' list: {resp}")
        return [int(t) for t in tokens if int(t) >= 0]

    return _encode


def make_local_tokenizer(tokenizer_dir: str | Path) -> Callable[[str], list[int]]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "--tokenizer-dir requires 'transformers' installed; otherwise use --url http://api-host:8001"
        ) from exc
    tok = AutoTokenizer.from_pretrained(
        str(Path(tokenizer_dir).expanduser()), trust_remote_code=True
    )

    def _encode(text: str) -> list[int]:
        try:
            ids = tok.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tok.encode(text)
        return [int(t) for t in ids if int(t) >= 0]

    return _encode


def _has_control_or_nul(s: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in s)


def parse_ssh_target(target: str) -> tuple[str, str]:
    """Parse ``[user@]host:/remote/path`` into ``(host_spec, remote_path)``."""
    raw = str(target or "").strip()
    if not raw or _has_control_or_nul(raw) or ":" not in raw:
        raise ValueError(
            f"Invalid --ssh-target {target!r}; expected [user@]host:/absolute/path"
        )
    raw_host, raw_remote_path = raw.split(":", 1)
    if _has_control_or_nul(raw_host) or _has_control_or_nul(raw_remote_path):
        raise ValueError(f"Invalid control character in --ssh-target: {target!r}")
    host = raw_host.strip()
    remote_path = raw_remote_path.strip()
    if (
        not host
        or host.startswith("-")
        or any(ch.isspace() for ch in host)
        or _has_control_or_nul(host)
    ):
        raise ValueError(f"Invalid SSH host in --ssh-target: {target!r}")
    if (
        not remote_path
        or not remote_path.startswith("/")
        or _has_control_or_nul(remote_path)
    ):
        raise ValueError(
            f"Remote path in --ssh-target must be an absolute path: {target!r}"
        )
    return host, remote_path.rstrip("/") or "/"


def _build_seed_tar_bytes(staged_seed_dir: Path) -> bytes:
    """Pack only regular JSON files in ``staged_seed_dir`` into an uncompressed tar buffer."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for child in sorted(staged_seed_dir.iterdir()):
            if child.is_file() and not child.name.startswith("."):
                tf.add(child, arcname=child.name, recursive=False)
    return buf.getvalue()


def publish_ssh_snapshot(
    ssh_target: str,
    namespace: str,
    staged_seed_dir: Path,
) -> dict[str, Any]:
    """Stream staged ``seed-<ns>`` tar over SSH into a temp dir and swap atomically with rollback."""
    ns = sanitize_seed_namespace(namespace)
    host, remote_root = parse_ssh_target(ssh_target)
    dir_name = f"{SEED_DIR_PREFIX}{ns}"
    stamp = f"{os.getpid()}.{time.time_ns()}"
    remote_replicas = f"{remote_root}/replicas"
    remote_tmp = f"{remote_replicas}/.{dir_name}.{stamp}.tmp"
    remote_dst = f"{remote_replicas}/{dir_name}"
    remote_old = f"{remote_replicas}/.{dir_name}.{stamp}.old"

    q_rep = shlex.quote(remote_replicas)
    q_tmp = shlex.quote(remote_tmp)
    q_dst = shlex.quote(remote_dst)
    q_old = shlex.quote(remote_old)

    tar_bytes = _build_seed_tar_bytes(staged_seed_dir)
    remote_cmd = (
        f"set -e\n"
        f"mkdir -p {q_rep}\n"
        f"rm -rf {q_tmp}\n"
        f"mkdir -p {q_tmp}\n"
        f"if ! tar -xf - -C {q_tmp}; then\n"
        f"  rm -rf {q_tmp}\n"
        f"  exit 1\n"
        f"fi\n"
        f"if [ -e {q_dst} ]; then\n"
        f"  mv {q_dst} {q_old}\n"
        f"fi\n"
        f"if ! mv {q_tmp} {q_dst}; then\n"
        f"  if [ -e {q_old} ]; then mv {q_old} {q_dst} || true; fi\n"
        f"  rm -rf {q_tmp}\n"
        f"  exit 1\n"
        f"fi\n"
        f"rm -rf {q_old}\n"
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "--", host, remote_cmd],
        input=tar_bytes,
        check=True,
    )
    return {"storage": "ssh", "host": host, "remote_path": remote_dst, "namespace": ns}


def delete_ssh_snapshot(ssh_target: str, namespace: str) -> bool:
    ns = sanitize_seed_namespace(namespace)
    host, remote_root = parse_ssh_target(ssh_target)
    remote_dst = f"{remote_root}/replicas/{SEED_DIR_PREFIX}{ns}"
    cmd = (
        f"if [ -d {shlex.quote(remote_dst)} ]; then "
        f"rm -rf {shlex.quote(remote_dst)} && echo DELETED; "
        f"else echo MISSING; fi"
    )
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "--", host, cmd], text=True
    ).strip()
    return out == "DELETED"


def _build_list_ssh_snippet(remote_replicas: str) -> str:
    return "\n".join(
        [
            "import json, pathlib",
            f"r = pathlib.Path({remote_replicas!r})",
            "out = []",
            "for d in (sorted(r.iterdir()) if r.is_dir() else []):",
            "    if not d.is_dir() or not d.name.startswith('seed-'):",
            "        continue",
            "    nf, qf = d / 'ngrams_v1.json', d / 'qhash_lru_v1.json'",
            "    ng = qh = 0",
            "    if nf.is_file():",
            "        try:",
            "            raw = json.loads(nf.read_text(encoding='utf-8'))",
            "            if isinstance(raw, dict) and isinstance(raw.get('entries'), list):",
            "                ng = len(raw['entries'])",
            "        except (OSError, ValueError):",
            "            ng = 0",
            "    if qf.is_file():",
            "        try:",
            "            raw = json.loads(qf.read_text(encoding='utf-8'))",
            "            if isinstance(raw, dict) and isinstance(raw.get('entries'), list):",
            "                qh = len(raw['entries'])",
            "        except (OSError, ValueError):",
            "            qh = 0",
            "    out.append({'namespace': d.name[5:], 'dir_name': d.name, 'ngram_entries': ng, 'qhash_entries': qh})",
            "print(json.dumps(out))",
        ]
    )


def list_ssh_snapshots(ssh_target: str) -> list[dict[str, Any]]:
    host, remote_root = parse_ssh_target(ssh_target)
    py_snippet = _build_list_ssh_snippet(f"{remote_root}/replicas")
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "--", host, f"python3 -c {shlex.quote(py_snippet)}"],
        text=True,
    ).strip()
    return json.loads(out) if out else []


def _emit(obj: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2))
        return
    if "namespaces" in obj and obj.get("action") == "list":
        nss = obj["namespaces"]
        print(f"seed_recall: {len(nss)} namespace(s)")
        for item in nss:
            print(
                f"  - {item.get('namespace')}: "
                f"ngrams={item.get('ngram_entries', 0)} "
                f"qhash={item.get('qhash_entries', 0)}"
            )
        return
    print(json.dumps(obj, indent=2))


def run_offline_self_test() -> int:
    """Comprehensive zero-GPU offline self-test with mock HTTP /tokenize & /v1/recall/*."""
    from spark_ds41_trellismx.cross_session_copy_hook import (
        CrossSessionCopyBank,
        CrossSessionCopyConfig,
    )

    with tempfile.TemporaryDirectory(prefix="seed_recall_test_") as td:
        root = Path(td)
        repo = root / "sample_repo"
        repo.mkdir()
        (repo / ".gitignore").write_text("ignored.py\nsecret_dir/\n", encoding="utf-8")
        (repo / "ignored.py").write_text("print('must not be indexed')\n", encoding="utf-8")
        (repo / "secret_dir").mkdir()
        (repo / "secret_dir" / "keys.py").write_text("SECRET = 'nope'\n", encoding="utf-8")
        (repo / "binary.py").write_bytes(b"def f():\x00\x01\x02return 1\n")
        (repo / "app.py").write_text(
            "def compute_total_price(items, tax_rate=0.08):\n"
            "    subtotal = sum(item.price * item.qty for item in items)\n"
            "    return round(subtotal * (1.0 + tax_rate), 2)\n",
            encoding="utf-8",
        )
        (repo / "notes.bin").write_text("not an allowed extension\n", encoding="utf-8")

        files, skipped = collect_source_files([str(repo)])
        names = [f.name for f in files]
        assert names == ["app.py"], (names, skipped)
        assert skipped["ignored"] >= 2, skipped
        assert skipped["binary"] == 1, skipped
        # Both .gitignore (no suffix) and notes.bin are skipped by extension filter
        assert skipped["extension"] == 2, skipped

        # Verify traversal rejection
        for bad_ns in ("", ".", "..", "../evil", "a/b", "a\\b", "foo..bar"):
            try:
                sanitize_seed_namespace(bad_ns)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for namespace {bad_ns!r}")

        tools_file = root / "tools.json"
        tools_file.write_text(
            json.dumps(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_repo",
                            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                        },
                    }
                ]
            ),
            encoding="utf-8",
        )
        pairs_file = root / "pairs.jsonl"
        pairs_file.write_text(
            json.dumps(
                {
                    "prompt": "Return canonical JSON schema for search_repo",
                    "output": '{"type":"function","name":"search_repo","status":"ok","version":1}',
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # Mock HTTP server backing /tokenize + /v1/recall/*
        remote_dir = root / "remote_recall"
        api_key = "test-recall-secret"
        vocab: dict[str, int] = {}

        def _tok_text(text: str) -> list[int]:
            ids: list[int] = []
            for word in text.split():
                if word not in vocab:
                    vocab[word] = 100 + len(vocab)
                ids.append(vocab[word])
            # Pad deterministically with character codes if very short
            for ch in text[:64]:
                ids.append(10 + (ord(ch) % 80))
            return ids

        class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        class _Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/recall/stats":
                    self._send(200, {"namespaces": list_recall_seed_namespaces(remote_dir)})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/tokenize":
                    self._send(200, {"tokens": _tok_text(body["prompt"])})
                    return
                if self.path == "/v1/recall/seed":
                    if self.headers.get("X-Spark-Status-Key") != api_key:
                        self._send(401, {"error": "unauthorized"})
                        return
                    pairs = [(p["prompt_ids"], p["output_ids"]) for p in body.get("pairs", [])]
                    meta = write_recall_seed_snapshot(
                        remote_dir,
                        body["namespace"],
                        token_sequences=body.get("token_ids", []),
                        qhash_pairs=pairs,
                    )
                    self._send(200, {"status": "seeded", **meta})
                    return
                self._send(404, {"error": "not found"})

            def do_DELETE(self) -> None:  # noqa: N802
                if self.path.startswith("/v1/recall/seed/"):
                    if self.headers.get("X-Spark-Status-Key") != api_key:
                        self._send(401, {"error": "unauthorized"})
                        return
                    ns = self.path.rsplit("/", 1)[-1]
                    ok = delete_recall_seed_snapshot(remote_dir, ns)
                    self._send(200 if ok else 404, {"deleted": ok, "namespace": ns})
                    return
                self._send(404, {"error": "not found"})

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = _Server(("127.0.0.1", 0), _Handler)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1. Dry-run
            assert main(
                [
                    "--namespace",
                    "demo",
                    "--paths",
                    str(repo),
                    "--tools-json",
                    str(tools_file),
                    "--pairs-jsonl",
                    str(pairs_file),
                    "--dry-run",
                    "--json",
                ]
            ) == 0

            # 2. Local --persist-dir publish + bank load + delete
            local_dir = root / "local_recall"
            assert main(
                [
                    "--namespace",
                    "demo",
                    "--paths",
                    str(repo),
                    "--tools-json",
                    str(tools_file),
                    "--pairs-jsonl",
                    str(pairs_file),
                    "--url",
                    url,
                    "--api-key",
                    api_key,
                    "--persist-dir",
                    str(local_dir),
                    "--json",
                ]
            ) == 0
            listed = list_recall_seed_namespaces(local_dir)
            assert len(listed) == 1 and listed[0]["namespace"] == "demo", listed
            assert listed[0]["ngram_entries"] > 0 and listed[0]["qhash_entries"] > 0, listed

            bank = CrossSessionCopyBank(
                CrossSessionCopyConfig(enabled=True, persist_dir=str(local_dir))
            )
            assert bank.stats.resident_entries > 0, bank.stats
            assert bank.stats.qhash_resident_entries > 0, bank.stats

            assert main(["--list", "--persist-dir", str(local_dir), "--json"]) == 0
            assert main(["--delete", "--namespace", "demo", "--persist-dir", str(local_dir)]) == 0
            assert list_recall_seed_namespaces(local_dir) == []
            bank.sync_from_peers(force=True)
            assert bank.stats.resident_entries == 0, bank.stats
            assert bank.stats.qhash_resident_entries == 0, bank.stats

            # 3. Remote --url publish + list + delete
            assert main(
                [
                    "--namespace",
                    "remote-ns",
                    "--paths",
                    str(repo),
                    "--pairs-jsonl",
                    str(pairs_file),
                    "--url",
                    url,
                    "--api-key",
                    api_key,
                    "--json",
                ]
            ) == 0
            assert len(list_recall_seed_namespaces(remote_dir)) == 1
            assert main(["--list", "--url", url, "--api-key", api_key, "--json"]) == 0
            assert main(
                ["--delete", "--namespace", "remote-ns", "--url", url, "--api-key", api_key]
            ) == 0
            assert list_recall_seed_namespaces(remote_dir) == []
        finally:
            srv.shutdown()
            srv.server_close()

    print("seed_recall.py --offline-self-test PASS")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Seed hot repo files, tool schemas, and qhash pairs into cross-session recall."
    )
    p.add_argument("--namespace", default="", help="Seed namespace (stored as replicas/seed-<ns>/).")
    p.add_argument(
        "--paths",
        action="append",
        default=[],
        help="File or directory path(s) to ingest (repeatable or comma-separated).",
    )
    p.add_argument("--tools-json", default="", help="JSON file of tool schema dicts (canonicalized).")
    p.add_argument(
        "--pairs-jsonl",
        default="",
        help="JSONL file of {prompt, output} or {prompt_ids, output_ids} pairs for qhash recall.",
    )
    p.add_argument(
        "--url",
        default="",
        help="API server base URL (e.g. http://api-host:8001) for /tokenize and /v1/recall/*.",
    )
    p.add_argument("--model", default="", help="Optional model name passed to POST /tokenize.")
    p.add_argument(
        "--tokenizer-dir",
        default="",
        help="Optional local HuggingFace tokenizer directory (alternative to --url /tokenize).",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("SPARK_STATUS_API_KEY", ""),
        help="Optional API key for /tokenize and /v1/recall/* (default: SPARK_STATUS_API_KEY).",
    )
    p.add_argument(
        "--persist-dir",
        default="",
        help="Local recall directory for atomic write (writes replicas/seed-<ns>/).",
    )
    p.add_argument(
        "--ssh-target",
        default="",
        help="Remote SSH recall target [user@]host:/absolute/path/to/recall (SCP + atomic mv).",
    )
    p.add_argument(
        "--max-tokens-per-file",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_FILE,
        help=f"Cap tokens indexed per file (default {DEFAULT_MAX_TOKENS_PER_FILE}).",
    )
    p.add_argument(
        "--max-total-tokens",
        type=int,
        default=DEFAULT_MAX_TOTAL_TOKENS,
        help=f"Cap total tokens indexed across all inputs (default {DEFAULT_MAX_TOTAL_TOKENS}).",
    )
    p.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Skip files larger than this byte size (default {DEFAULT_MAX_FILE_BYTES}).",
    )
    p.add_argument("--stride", type=int, default=1, help="N-gram sliding window stride (default 1).")
    p.add_argument("--ngram-size", type=int, default=8, help="N-gram key length (default 8).")
    p.add_argument("--min-continuation", type=int, default=6, help="Min continuation length (default 6).")
    p.add_argument("--max-drafts", type=int, default=31, help="Max stored continuation length (default 31).")
    p.add_argument("--max-ngram-entries", type=int, default=65_536, help="Max n-gram entries (default 65536).")
    p.add_argument("--max-qhash-entries", type=int, default=4096, help="Max qhash entries (default 4096).")
    p.add_argument("--timeout", type=float, default=60.0, help="HTTP request timeout in seconds.")
    p.add_argument("--list", action="store_true", help="List seeded namespaces.")
    p.add_argument("--delete", action="store_true", help="Delete the given --namespace.")
    p.add_argument("--dry-run", action="store_true", help="Plan ingestion without writing/publishing.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    p.add_argument("--offline-self-test", action="store_true", help="Run zero-GPU offline self-test.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()

    persist_dir = args.persist_dir.strip()
    ssh_target = args.ssh_target.strip()
    url = args.url.strip().rstrip("/")
    api_key = args.api_key.strip()

    if args.list:
        if persist_dir:
            nss = list_recall_seed_namespaces(persist_dir)
        elif ssh_target:
            nss = list_ssh_snapshots(ssh_target)
        elif url:
            code, resp = _http_json(
                "GET", f"{url}/v1/recall/stats", api_key=api_key, timeout_s=args.timeout
            )
            if code != 200:
                print(f"error: GET {url}/v1/recall/stats -> HTTP {code}: {resp}", file=sys.stderr)
                return 1
            nss = resp.get("namespaces") or []
        else:
            print("error: --list requires --persist-dir, --ssh-target, or --url", file=sys.stderr)
            return 2
        _emit({"action": "list", "namespaces": nss}, as_json=args.json)
        return 0

    if not args.namespace.strip():
        print("error: --namespace is required", file=sys.stderr)
        return 2
    try:
        ns = sanitize_seed_namespace(args.namespace)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.delete:
        if args.dry_run:
            _emit({"action": "delete", "dry_run": True, "namespace": ns}, as_json=args.json)
            return 0
        if persist_dir:
            deleted = delete_recall_seed_snapshot(persist_dir, ns)
        elif ssh_target:
            deleted = delete_ssh_snapshot(ssh_target, ns)
        elif url:
            enc_ns = urllib.parse.quote(ns, safe="")
            code, resp = _http_json(
                "DELETE",
                f"{url}/v1/recall/seed/{enc_ns}",
                api_key=api_key,
                timeout_s=args.timeout,
            )
            if code not in (200, 404):
                print(f"error: DELETE returned HTTP {code}: {resp}", file=sys.stderr)
                return 1
            deleted = code == 200
        else:
            print("error: --delete requires --persist-dir, --ssh-target, or --url", file=sys.stderr)
            return 2
        _emit({"action": "delete", "namespace": ns, "deleted": deleted}, as_json=args.json)
        return 0 if deleted else 1

    # Ingest mode
    files, skipped = collect_source_files(args.paths, max_file_bytes=max(1, int(args.max_file_bytes)))
    tools = load_tools_json(args.tools_json) if args.tools_json.strip() else []
    raw_pairs = load_pairs_jsonl(args.pairs_jsonl) if args.pairs_jsonl.strip() else []

    if not files and not tools and not raw_pairs:
        print(
            "error: no inputs collected (provide --paths, --tools-json, and/or --pairs-jsonl)",
            file=sys.stderr,
        )
        return 2

    if args.dry_run:
        _emit(
            {
                "action": "seed",
                "dry_run": True,
                "namespace": ns,
                "files": len(files),
                "skipped": skipped,
                "tools": len(tools),
                "pairs": len(raw_pairs),
                "target": (
                    f"persist-dir:{persist_dir}"
                    if persist_dir
                    else (f"ssh:{ssh_target}" if ssh_target else (f"url:{url}" if url else "none"))
                ),
            },
            as_json=args.json,
        )
        return 0

    if not (persist_dir or ssh_target or url):
        print(
            "error: specify a publish target: --persist-dir, --ssh-target, or --url",
            file=sys.stderr,
        )
        return 2

    needs_tokenizer = bool(files) or bool(tools) or any(
        "prompt" in p and "prompt_ids" not in p for p in raw_pairs
    )
    encode_fn: Callable[[str], list[int]] | None = None
    if needs_tokenizer:
        if args.tokenizer_dir.strip():
            encode_fn = make_local_tokenizer(args.tokenizer_dir)
        elif url:
            encode_fn = make_remote_tokenizer(
                url, model=args.model.strip(), api_key=api_key, timeout_s=args.timeout
            )
        else:
            print(
                "error: tokenizing --paths/--tools-json/text --pairs-jsonl requires --url (for /tokenize) or --tokenizer-dir",
                file=sys.stderr,
            )
            return 2

    max_per_file = max(1, int(args.max_tokens_per_file))
    max_total = max(1, int(args.max_total_tokens))
    total_tokens = 0
    token_sequences: list[list[int]] = []

    for fpath in files:
        if total_tokens >= max_total:
            break
        text = fpath.read_text(encoding="utf-8", errors="replace")
        assert encode_fn is not None
        ids = encode_fn(text)[:max_per_file]
        remaining = max_total - total_tokens
        if len(ids) > remaining:
            ids = ids[:remaining]
        if ids:
            token_sequences.append(ids)
            total_tokens += len(ids)

    for tool in tools:
        if total_tokens >= max_total:
            break
        canonical = json.dumps(tool, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert encode_fn is not None
        ids = encode_fn(canonical)[:max_per_file]
        remaining = max_total - total_tokens
        if len(ids) > remaining:
            ids = ids[:remaining]
        if ids:
            token_sequences.append(ids)
            total_tokens += len(ids)

    qhash_pairs: list[tuple[list[int], list[int]]] = []
    for pair in raw_pairs:
        if "prompt_ids" in pair and "output_ids" in pair:
            pids = [int(t) for t in pair["prompt_ids"] if int(t) >= 0]
            oids = [int(t) for t in pair["output_ids"] if int(t) >= 0]
        else:
            assert encode_fn is not None
            pids = encode_fn(pair["prompt"])
            oids = encode_fn(pair["output"])
        if pids and oids:
            qhash_pairs.append((pids, oids))

    result: dict[str, Any] = {
        "action": "seed",
        "namespace": ns,
        "files_ingested": len(files),
        "skipped": skipped,
        "tools_ingested": len(tools),
        "pairs_ingested": len(qhash_pairs),
        "total_tokens": total_tokens,
    }

    if persist_dir:
        meta = write_recall_seed_snapshot(
            persist_dir,
            ns,
            token_sequences=token_sequences,
            qhash_pairs=qhash_pairs,
            ngram_size=args.ngram_size,
            max_drafts=args.max_drafts,
            min_continuation=args.min_continuation,
            max_ngram_entries=args.max_ngram_entries,
            max_qhash_entries=args.max_qhash_entries,
            stride=args.stride,
        )
        result.update({"storage": "local", **meta})
    elif ssh_target:
        with tempfile.TemporaryDirectory(prefix="seed_recall_stage_") as stage_td:
            meta = write_recall_seed_snapshot(
                stage_td,
                ns,
                token_sequences=token_sequences,
                qhash_pairs=qhash_pairs,
                ngram_size=args.ngram_size,
                max_drafts=args.max_drafts,
                min_continuation=args.min_continuation,
                max_ngram_entries=args.max_ngram_entries,
                max_qhash_entries=args.max_qhash_entries,
                stride=args.stride,
            )
            ssh_meta = publish_ssh_snapshot(ssh_target, ns, Path(meta["path"]))
            result.update({**meta, **ssh_meta})
    else:
        payload = {
            "namespace": ns,
            "token_ids": token_sequences,
            "pairs": [{"prompt_ids": p, "output_ids": o} for p, o in qhash_pairs],
            "ngram_size": args.ngram_size,
            "max_drafts": args.max_drafts,
            "min_continuation": args.min_continuation,
            "max_ngram_entries": args.max_ngram_entries,
            "max_qhash_entries": args.max_qhash_entries,
            "stride": args.stride,
        }
        code, resp = _http_json(
            "POST",
            f"{url}/v1/recall/seed",
            payload=payload,
            api_key=api_key,
            timeout_s=args.timeout,
        )
        if code != 200:
            print(f"error: POST {url}/v1/recall/seed -> HTTP {code}: {resp}", file=sys.stderr)
            return 1
        result.update({"storage": "http", "response": resp})

    _emit(result, as_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
