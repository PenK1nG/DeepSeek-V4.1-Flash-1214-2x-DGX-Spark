#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hysteresis-gated queue-relief autoshed daemon for DeepSeek-V4.1-Flash-1214.

Polls vLLM's Prometheus ``GET /metrics`` endpoint (``num_requests_running``,
``num_requests_waiting``) and atomically writes synchronized JSON control files
for the single-CTA ``sm_121a`` batch hot-expert budget kernel
(``SPARK_EXPERT_BUDGET_CTRL``) across all TP ranks (local paths and/or SSH
``[user@]host:/path`` targets via ``tmp + mv``).

State machine (100% lossless ``armed=0`` during idle / low-load operation):
  - Tier 0 (disarmed): ``armed=0, p=1.00`` (1.01 us/call bit-identical pass-through)
  - Tier 1 (``--tier1-p 0.95``): enters when ``running >= --arm-running`` (6) and
    ``waiting >= --arm-waiting`` (1) continuously for ``--arm-hold-s`` (3.0s)
  - Tier 2 (``--tier2-p 0.90``): escalates when ``running >= --tier2-running`` (8)
    and ``waiting >= --tier2-waiting`` (3) continuously for ``--arm-hold-s`` (3.0s)
  - Disarm (-> Tier 0): when ``running <= --disarm-running`` (4) and
    ``waiting == 0`` continuously for ``--disarm-hold-s`` (10.0s)

Pure Python stdlib, zero GPU dependencies, includes full mock-metrics
``--offline-self-test``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SCHEMA_VERSION = 1

_METRIC_RUNNING_RE = re.compile(
    r"^(?:vllm:)?num_requests_running(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M
)
_METRIC_WAITING_RE = re.compile(
    r"^(?:vllm:)?num_requests_waiting(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M
)


@dataclass(frozen=True)
class AutoshedPolicy:
    arm_running: int = 6
    arm_waiting: int = 1
    tier1_p: float = 0.95
    tier2_running: int = 8
    tier2_waiting: int = 3
    tier2_p: float = 0.90
    arm_hold_s: float = 3.0
    disarm_running: int = 4
    disarm_hold_s: float = 10.0
    kcap: int = 0

    def validate(self) -> None:
        if self.arm_running < 1 or self.tier2_running < self.arm_running:
            raise ValueError(
                f"Require 1 <= arm_running <= tier2_running (got {self.arm_running}, {self.tier2_running})"
            )
        if self.arm_waiting < 0 or self.tier2_waiting < self.arm_waiting:
            raise ValueError(
                f"Require 0 <= arm_waiting <= tier2_waiting (got {self.arm_waiting}, {self.tier2_waiting})"
            )
        if self.disarm_running < 0:
            raise ValueError(f"disarm_running must be >= 0 (got {self.disarm_running})")
        if not (0.50 <= self.tier2_p <= self.tier1_p <= 1.00):
            raise ValueError(
                f"Require 0.50 <= tier2_p <= tier1_p <= 1.00 (got {self.tier2_p}, {self.tier1_p})"
            )
        if self.arm_hold_s < 0.0 or self.disarm_hold_s < 0.0:
            raise ValueError("Hold durations must be >= 0.0")
        if not (0 <= self.kcap <= 384):
            raise ValueError(f"kcap must be in [0, 384] (got {self.kcap})")


@dataclass
class CtrlTarget:
    raw: str
    ssh_host: str | None  # None for local file
    remote_path: str


def parse_ctrl_target(raw: str) -> CtrlTarget:
    """Parse local path or ``[user@]host:/path/to/ctrl.json`` SSH target."""
    s = raw.strip()
    if not s:
        raise ValueError("Empty ctrl target")
    if s.startswith("/") or s.startswith("./") or s.startswith("../") or s.startswith("~"):
        return CtrlTarget(raw=s, ssh_host=None, remote_path=str(Path(s).expanduser()))
    if "://" in s:
        raise ValueError(f"Unsupported URL scheme in ctrl target (expected local or host:/path): {s!r}")
    if ":" in s:
        host_part, path_part = s.split(":", 1)
        host_part = host_part.strip()
        path_part = path_part.strip()
        if host_part and path_part:
            # Guard against accidental whitespace/flags in host spec
            if any(ch.isspace() for ch in host_part) or host_part.startswith("-"):
                raise ValueError(f"Unsafe SSH host in ctrl target: {host_part!r}")
            return CtrlTarget(raw=s, ssh_host=host_part, remote_path=path_part)
    return CtrlTarget(raw=s, ssh_host=None, remote_path=s)


def parse_ctrl_paths(raw_list: list[str]) -> list[CtrlTarget]:
    targets: list[CtrlTarget] = []
    seen: set[tuple[str | None, str]] = set()
    for item in raw_list:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            t = parse_ctrl_target(part)
            key = (t.ssh_host, t.remote_path)
            if key not in seen:
                seen.add(key)
                targets.append(t)
    return targets


def parse_queue_metrics(text: str) -> tuple[int, int]:
    """Extract integer ``(running, waiting)`` request counts from Prometheus text."""
    run_vals = [float(m.group(1)) for m in _METRIC_RUNNING_RE.finditer(text)]
    wait_vals = [float(m.group(1)) for m in _METRIC_WAITING_RE.finditer(text)]
    running = int(round(sum(run_vals))) if run_vals else 0
    waiting = int(round(sum(wait_vals))) if wait_vals else 0
    return max(0, running), max(0, waiting)


def fetch_queue_metrics(
    metrics_url: str, *, api_key: str = "", timeout_s: float = 3.0
) -> tuple[int, int]:
    req = urllib.request.Request(metrics_url, method="GET")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return parse_queue_metrics(body)


def read_current_call_count(stats_file: Path | None) -> int | None:
    """Read monotonic kernel call_count from an optional stats JSON file."""
    if stats_file is None or not stats_file.is_file():
        return None
    try:
        data = json.loads(stats_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("call_count"), (int, float)):
        return int(data["call_count"])
    total = data.get("total")
    if isinstance(total, dict) and isinstance(total.get("calls"), (int, float)):
        return int(total["calls"])
    return None


class AutoshedStateMachine:
    """Pure hysteresis controller mapping ``(running, waiting, now_s)`` -> tier transitions."""

    def __init__(self, policy: AutoshedPolicy, *, initial_seq: int = 0) -> None:
        self.policy = policy
        self.tier: int = 0  # 0=disarmed (lossless), 1=tier1_p, 2=tier2_p
        self.seq: int = int(initial_seq)
        self._t1_since: float | None = None
        self._t2_since: float | None = None
        self._disarm_since: float | None = None
        self.last_transition_reason: str = "init"

    @property
    def armed(self) -> int:
        return 1 if self.tier > 0 else 0

    @property
    def current_p(self) -> float:
        if self.tier == 2:
            return self.policy.tier2_p
        if self.tier == 1:
            return self.policy.tier1_p
        return 1.0

    def step(self, running: int, waiting: int, now_s: float) -> tuple[bool, str]:
        """Advance state machine by one sample. Returns ``(changed, reason)``."""
        pol = self.policy
        cond_t2 = running >= pol.tier2_running and waiting >= pol.tier2_waiting
        cond_t1 = cond_t2 or (running >= pol.arm_running and waiting >= pol.arm_waiting)
        cond_disarm = running <= pol.disarm_running and waiting == 0

        if cond_t2:
            if self._t2_since is None:
                self._t2_since = now_s
        else:
            self._t2_since = None

        if cond_t1:
            if self._t1_since is None:
                self._t1_since = now_s
        else:
            self._t1_since = None

        if cond_disarm:
            if self._disarm_since is None:
                self._disarm_since = now_s
        else:
            self._disarm_since = None

        t2_held = (now_s - self._t2_since) >= pol.arm_hold_s if self._t2_since is not None else False
        t1_held = (now_s - self._t1_since) >= pol.arm_hold_s if self._t1_since is not None else False
        disarm_held = (
            (now_s - self._disarm_since) >= pol.disarm_hold_s
            if self._disarm_since is not None
            else False
        )

        old_tier = self.tier
        reason = "hold"
        if self.tier == 0:
            if t2_held:
                self.tier = 2
                reason = (
                    f"arm_tier2 (running={running}>={pol.tier2_running}, "
                    f"waiting={waiting}>={pol.tier2_waiting}, held>={pol.arm_hold_s:.1f}s)"
                )
            elif t1_held:
                self.tier = 1
                reason = (
                    f"arm_tier1 (running={running}>={pol.arm_running}, "
                    f"waiting={waiting}>={pol.arm_waiting}, held>={pol.arm_hold_s:.1f}s)"
                )
        elif self.tier == 1:
            if t2_held:
                self.tier = 2
                reason = (
                    f"escalate_tier2 (running={running}>={pol.tier2_running}, "
                    f"waiting={waiting}>={pol.tier2_waiting}, held>={pol.arm_hold_s:.1f}s)"
                )
            elif disarm_held:
                self.tier = 0
                reason = (
                    f"disarm_lossless (running={running}<={pol.disarm_running}, "
                    f"waiting=0, held>={pol.disarm_hold_s:.1f}s)"
                )
        elif self.tier == 2:
            if disarm_held:
                self.tier = 0
                reason = (
                    f"disarm_lossless (running={running}<={pol.disarm_running}, "
                    f"waiting=0, held>={pol.disarm_hold_s:.1f}s)"
                )

        if self.tier != old_tier:
            self.seq += 1
            self.last_transition_reason = reason
            return True, reason
        return False, reason

    def build_payload(self, *, at_calls: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seq": self.seq,
            "armed": self.armed,
            "p": round(self.current_p, 4),
            "kcap": self.policy.kcap,
        }
        if at_calls > 0:
            payload["at_calls"] = int(at_calls)
        return payload


def _quote_remote_path(path_str: str) -> str:
    """Safely quote a POSIX remote path while allowing leading ``~/`` expansion."""
    if path_str == "~":
        return '"$HOME"'
    if path_str.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path_str[2:])
    return shlex.quote(path_str)


def write_ctrl_target_atomic(
    target: CtrlTarget, payload_bytes: bytes, *, ssh_timeout_s: float = 5.0
) -> None:
    """Atomically write ``payload_bytes`` to a local or SSH target via ``tmp + mv``."""
    nonce = f"{os.getpid()}.{secrets.token_hex(4)}"
    if target.ssh_host is None:
        dest = Path(target.remote_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.tmp.{nonce}"
        try:
            with tmp.open("wb") as fh:
                fh.write(payload_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise
        return

    # Remote SSH atomic write: strictly quote every remote path component and clean up tmp on error
    remote_dir = str(Path(target.remote_path).parent)
    remote_name = Path(target.remote_path).name
    remote_tmp = f"{remote_dir}/.{remote_name}.tmp.{nonce}"
    q_dir = _quote_remote_path(remote_dir)
    q_tmp = _quote_remote_path(remote_tmp)
    q_dst = _quote_remote_path(target.remote_path)
    remote_cmd = (
        f"set -euo pipefail; mkdir -p {q_dir} && "
        f"(cat > {q_tmp} && mv -f {q_tmp} {q_dst}) || {{ rm -f {q_tmp}; exit 1; }}"
    )
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(1, int(round(ssh_timeout_s)))}",
            "-o",
            "StrictHostKeyChecking=accept-new",
            target.ssh_host,
            remote_cmd,
        ],
        input=payload_bytes,
        capture_output=True,
        timeout=ssh_timeout_s + 5.0,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"SSH atomic write to {target.raw} failed (rc={proc.returncode}): {err}"
        )


def dispatch_ctrl_payload(
    targets: list[CtrlTarget],
    payload: dict[str, Any],
    *,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Broadcast ``payload`` atomically to all targets in parallel."""
    payload_bytes = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    if dry_run or not targets:
        return [
            {"target": t.raw, "ok": True, "dry_run": True}
            for t in targets
        ]

    def _one(t: CtrlTarget) -> dict[str, Any]:
        try:
            write_ctrl_target_atomic(t, payload_bytes)
            return {"target": t.raw, "ok": True}
        except Exception as exc:
            return {"target": t.raw, "ok": False, "error": str(exc)}

    if len(targets) == 1:
        return [_one(targets[0])]
    with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
        return list(pool.map(_one, targets))


def sync_targets_step(
    all_targets: list[CtrlTarget],
    *,
    changed: bool,
    payload: dict[str, Any],
    pending_retry: list[CtrlTarget],
    last_payload: dict[str, Any] | None,
    dry_run: bool = False,
    dispatch_fn: Any = dispatch_ctrl_payload,
) -> tuple[list[dict[str, Any]], list[CtrlTarget], dict[str, Any] | None, bool]:
    """Dispatch transitions to all targets and retry only failed targets on subsequent ticks.

    Prevents TP=2 split-brain when one rank suffers a transient SSH/write failure.
    Returns ``(write_results, new_pending_retry, new_last_payload, did_dispatch)``.
    """
    if changed:
        send_targets = list(all_targets)
        send_payload = dict(payload)
    elif pending_retry and last_payload is not None:
        send_targets = list(pending_retry)
        send_payload = dict(last_payload)
    else:
        return [], list(pending_retry), last_payload, False

    results = dispatch_fn(send_targets, send_payload, dry_run=dry_run)
    if dry_run:
        return results, [], send_payload, True

    failed_raws = {r["target"] for r in results if not r.get("ok")}
    still_pending = [t for t in send_targets if t.raw in failed_raws]
    return results, still_pending, send_payload, True


def _load_initial_seq(state_file: Path | None) -> int:
    if state_file is None or not state_file.is_file():
        return 0
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return max(0, int(data.get("seq", 0)))
    except Exception:
        return 0


def _save_state_file(state_file: Path | None, record: dict[str, Any]) -> None:
    if state_file is None:
        return
    write_ctrl_target_atomic(
        CtrlTarget(raw=str(state_file), ssh_host=None, remote_path=str(state_file)),
        (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


class _MockMetricsServer(ThreadingHTTPServer):
    request_queue_size = 32
    allow_reuse_address = True


def run_offline_self_test() -> int:
    """Comprehensive zero-GPU self-test covering hysteresis, escalation, spike rejection & atomic writes."""
    pol = AutoshedPolicy(
        arm_running=6,
        arm_waiting=1,
        tier1_p=0.95,
        tier2_running=8,
        tier2_waiting=3,
        tier2_p=0.90,
        arm_hold_s=3.0,
        disarm_running=4,
        disarm_hold_s=10.0,
    )
    pol.validate()
    sm = AutoshedStateMachine(pol, initial_seq=0)

    # 1. Spike rejection: running=6, waiting=2 for only 2.0s (< 3.0s) -> stays disarmed
    assert sm.step(6, 2, 0.0)[0] is False and sm.tier == 0
    assert sm.step(6, 2, 2.0)[0] is False and sm.tier == 0
    assert sm.step(2, 0, 2.5)[0] is False and sm.tier == 0  # spike clears -> resets timer!

    # 2. Tier-1 arm hysteresis: running=6, waiting=1 from t=10.0..13.0 -> arms tier 1 (p=0.95)
    assert sm.step(6, 1, 10.0)[0] is False
    assert sm.step(6, 1, 12.9)[0] is False
    changed, _ = sm.step(6, 1, 13.0)
    assert changed and sm.tier == 1 and sm.armed == 1 and sm.current_p == 0.95 and sm.seq == 1

    # 3. Tier-2 escalation: running=8, waiting=3 from t=20.0..23.0 -> escalates to tier 2 (p=0.90)
    assert sm.step(8, 3, 20.0)[0] is False
    changed2, _ = sm.step(8, 3, 23.0)
    assert changed2 and sm.tier == 2 and sm.armed == 1 and sm.current_p == 0.90 and sm.seq == 2

    # 4. Mid-band hold: running=5, waiting=0 does NOT disarm
    assert sm.step(5, 0, 30.0)[0] is False and sm.tier == 2
    assert sm.step(5, 0, 45.0)[0] is False and sm.tier == 2

    # 5. Disarm hysteresis: running=4, waiting=0 for 10.0s -> disarms to tier 0 (armed=0, p=1.00)
    assert sm.step(4, 0, 50.0)[0] is False
    assert sm.step(4, 0, 59.9)[0] is False and sm.tier == 2
    changed3, _ = sm.step(4, 0, 60.0)
    assert changed3 and sm.tier == 0 and sm.armed == 0 and sm.current_p == 1.0 and sm.seq == 3

    # 6. Parallel atomic writes to 2 local ctrl files + stats-file at_calls + SSH target parsing
    t_ssh = parse_ctrl_target("spark-user@pair-b:/var/cache/eb/ctrl.json")
    assert t_ssh.ssh_host == "spark-user@pair-b" and t_ssh.remote_path == "/var/cache/eb/ctrl.json"
    with tempfile.TemporaryDirectory(prefix="autoshed_test_") as td:
        root = Path(td)
        c0 = root / "n0" / "ctrl.json"
        c1 = root / "n1" / "ctrl.json"
        stats_f = root / "stats.json"
        stats_f.write_text(json.dumps({"total": {"calls": 1200}}), encoding="utf-8")
        assert read_current_call_count(stats_f) == 1200

        payload = {"seq": 7, "armed": 1, "p": 0.95, "kcap": 0, "at_calls": 1280}
        res = dispatch_ctrl_payload(parse_ctrl_paths([f"{c0},{c1}"]), payload)
        assert len(res) == 2 and all(r["ok"] for r in res), res
        assert json.loads(c0.read_text(encoding="utf-8")) == payload
        assert json.loads(c1.read_text(encoding="utf-8")) == payload

        # 6b. Partial-failure retry prevents TP=2 split-brain
        t_pair = parse_ctrl_paths([f"{c0},{c1}"])
        fail_once = {"done": False}

        def _flaky_dispatch(tlist: list[CtrlTarget], pl: dict[str, Any], dry_run: bool = False) -> list[dict[str, Any]]:
            out = []
            for t in tlist:
                if t.raw == str(c1) and not fail_once["done"]:
                    fail_once["done"] = True
                    out.append({"target": t.raw, "ok": False, "error": "transient ssh reset"})
                else:
                    out.append({"target": t.raw, "ok": True})
            return out

        p_new = {"seq": 8, "armed": 1, "p": 0.90, "kcap": 0}
        res1, pend1, last1, did1 = sync_targets_step(
            t_pair, changed=True, payload=p_new, pending_retry=[], last_payload=None, dispatch_fn=_flaky_dispatch
        )
        assert did1 and len(res1) == 2 and [t.raw for t in pend1] == [str(c1)], (res1, pend1)
        # Next tick (changed=False) retries ONLY failed c1 and converges!
        res2, pend2, last2, did2 = sync_targets_step(
            t_pair, changed=False, payload=p_new, pending_retry=pend1, last_payload=last1, dispatch_fn=_flaky_dispatch
        )
        assert did2 and len(res2) == 1 and res2[0]["ok"] and pend2 == [], (res2, pend2)
        assert last2 == p_new

        # 7. Mock HTTP /metrics server + --once --dry-run CLI
        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                body = (
                    'vllm:num_requests_running{engine="0"} 7.0\n'
                    'vllm:num_requests_waiting{engine="0"} 2.0\n'
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = _MockMetricsServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            state_f = root / "state.json"
            rc = main(
                [
                    "--metrics-url",
                    f"http://127.0.0.1:{port}/metrics",
                    "--ctrl-paths",
                    f"{c0},{c1}",
                    "--state-file",
                    str(state_f),
                    "--once",
                    "--dry-run",
                    "--json",
                ]
            )
            assert rc == 0, rc
        finally:
            srv.shutdown()
            srv.server_close()

    print("expert_budget_autoshed.py --offline-self-test PASS (hysteresis + tier2 + spike reject + atomic write + mock metrics)")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Hysteresis-gated queue-relief autoshed daemon for expert_budget_hook."
    )
    p.add_argument(
        "--metrics-url",
        default=os.environ.get("AUTOSHED_METRICS_URL", "http://127.0.0.1:8001/metrics"),
        help="vLLM Prometheus /metrics URL (default: http://127.0.0.1:8001/metrics).",
    )
    p.add_argument("--poll-s", type=float, default=1.0, help="Metrics poll interval seconds (default: 1.0).")
    p.add_argument("--arm-running", type=int, default=6, help="Tier-1 running threshold (default: 6).")
    p.add_argument("--arm-waiting", type=int, default=1, help="Tier-1 waiting threshold (default: 1).")
    p.add_argument("--tier1-p", type=float, default=0.95, help="Tier-1 mass fraction p (default: 0.95).")
    p.add_argument("--tier2-running", type=int, default=8, help="Tier-2 running threshold (default: 8).")
    p.add_argument("--tier2-waiting", type=int, default=3, help="Tier-2 waiting threshold (default: 3).")
    p.add_argument("--tier2-p", type=float, default=0.90, help="Tier-2 mass fraction p (default: 0.90).")
    p.add_argument("--arm-hold-s", type=float, default=3.0, help="Seconds above threshold before arming/escalating (default: 3.0).")
    p.add_argument("--disarm-running", type=int, default=4, help="Disarm running threshold when waiting==0 (default: 4).")
    p.add_argument("--disarm-hold-s", type=float, default=10.0, help="Seconds below threshold before disarming (default: 10.0).")
    p.add_argument("--kcap", type=int, default=0, help="Optional hard active-expert cap (default: 0).")
    p.add_argument(
        "--ctrl-paths",
        action="append",
        default=[],
        help="Comma-separated or repeatable local/SSH ([user@]host:/path) ctrl.json targets.",
    )
    p.add_argument("--stats-file", type=Path, default=None, help="Optional stats JSON file to compute at_calls.")
    p.add_argument("--at-calls-offset", type=int, default=0, help="Optional kernel call offset added to stats call_count.")
    p.add_argument("--state-file", type=Path, default=None, help="Optional local state JSON file persisting seq.")
    p.add_argument("--api-key", default="", help="Optional Bearer token for /metrics.")
    p.add_argument("--dry-run", action="store_true", help="Evaluate without writing control or state files.")
    p.add_argument("--once", action="store_true", help="Run a single metrics poll tick and exit.")
    p.add_argument(
        "--disarm-on-exit",
        action="store_true",
        help="Write armed=0 lossless payload on graceful SIGINT/SIGTERM if currently armed.",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON event lines.")
    p.add_argument("--offline-self-test", action="store_true", help="Run offline self-test and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()

    policy = AutoshedPolicy(
        arm_running=args.arm_running,
        arm_waiting=args.arm_waiting,
        tier1_p=args.tier1_p,
        tier2_running=args.tier2_running,
        tier2_waiting=args.tier2_waiting,
        tier2_p=args.tier2_p,
        arm_hold_s=args.arm_hold_s,
        disarm_running=args.disarm_running,
        disarm_hold_s=args.disarm_hold_s,
        kcap=args.kcap,
    )
    policy.validate()

    raw_paths = list(args.ctrl_paths)
    if not raw_paths:
        env_paths = os.environ.get("AUTOSHED_CTRL_PATHS", "").strip()
        if env_paths:
            raw_paths = [env_paths]
    targets = parse_ctrl_paths(raw_paths) if raw_paths else []

    init_seq = _load_initial_seq(args.state_file)
    sm = AutoshedStateMachine(policy, initial_seq=init_seq)
    pending_retry: list[CtrlTarget] = []
    last_payload: dict[str, Any] | None = None

    stop_flag = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    if threading.current_thread() is threading.main_thread() and not args.once:
        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)

    while not stop_flag:
        now_s = time.monotonic()
        ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            running, waiting = fetch_queue_metrics(
                args.metrics_url, api_key=args.api_key, timeout_s=min(3.0, max(1.0, args.poll_s))
            )
            changed, reason = sm.step(running, waiting, now_s)
            at_calls = 0
            if changed and args.at_calls_offset > 0:
                cur_calls = read_current_call_count(args.stats_file)
                if cur_calls is not None:
                    at_calls = cur_calls + args.at_calls_offset
            payload = sm.build_payload(at_calls=at_calls)

            was_retrying = bool(pending_retry) and not changed
            write_results, pending_retry, last_payload, did_dispatch = sync_targets_step(
                targets,
                changed=changed,
                payload=payload,
                pending_retry=pending_retry,
                last_payload=last_payload,
                dry_run=args.dry_run,
            )
            if did_dispatch and not args.dry_run:
                _save_state_file(
                    args.state_file,
                    {
                        "schema_version": SCHEMA_VERSION,
                        "updated_at": ts_utc,
                        "seq": sm.seq,
                        "tier": sm.tier,
                        "payload": last_payload,
                        "reason": "retry_sync" if was_retrying else reason,
                        "pending_retry": [t.raw for t in pending_retry],
                        "writes": write_results,
                    },
                )

            if changed or did_dispatch or args.once:
                event = {
                    "ts": ts_utc,
                    "running": running,
                    "waiting": waiting,
                    "tier": sm.tier,
                    "armed": sm.armed,
                    "p": sm.current_p,
                    "seq": sm.seq,
                    "changed": changed,
                    "retried": was_retrying,
                    "pending_retry": [t.raw for t in pending_retry],
                    "reason": "retry_sync" if was_retrying else reason,
                    "dry_run": args.dry_run,
                    "targets": len(targets),
                    "writes": write_results,
                }
                if args.json:
                    print(json.dumps(event), flush=True)
                else:
                    print(
                        f"[{ts_utc}] [autoshed] run={running} wait={waiting} tier={sm.tier} "
                        f"armed={sm.armed} p={sm.current_p:.2f} seq={sm.seq} "
                        f"changed={changed} pending={len(pending_retry)} "
                        f"reason={'retry_sync' if was_retrying else reason}",
                        flush=True,
                    )
        except Exception as exc:
            err_line = f"[{ts_utc}] [autoshed] metrics poll failed ({args.metrics_url}): {exc}"
            if args.json:
                print(json.dumps({"ts": ts_utc, "error": str(exc)}), file=sys.stderr, flush=True)
            else:
                print(err_line, file=sys.stderr, flush=True)
            if args.once:
                return 1

        if args.once:
            break
        time.sleep(max(0.1, args.poll_s))

    if args.disarm_on_exit and sm.armed and not args.dry_run:
        sm.tier = 0
        sm.seq += 1
        dispatch_ctrl_payload(targets, sm.build_payload(at_calls=0), dry_run=False)
        print(f"[autoshed] disarmed to lossless armed=0 on exit (seq={sm.seq})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
