"""Pluggable Remote VM SSH Shell Action (`vm_shell`).

Gives the agent an isolated Linux development environment (e.g., an Ubuntu Server VM in VMware)
accessed strictly via SSH key authentication (`BatchMode=yes`).
Disabled automatically via `is_available()` until `data/vm_config.json` is configured with
`enabled: true`, a reachable `host`, and an existing private key.
"""
from __future__ import annotations

import asyncio
import json
import logging
import shlex
import shutil
from pathlib import Path
from typing import Any

from core.protocols import ActionResult

logger = logging.getLogger("wechat_agent.action.vm_shell")

MAX_OUTPUT_CHARS = 6000
DEFAULT_TIMEOUT_SEC = 30
MIN_TIMEOUT_SEC = 5
MAX_TIMEOUT_SEC = 120


def _truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head - 60
    return (
        f"{text[:head]}\n"
        f"... [输出过长，已省略中间 {len(text) - head - tail} 字] ...\n"
        f"{text[-tail:]}"
    )


class VmShellAction:
    name = "vm_shell"
    description = (
        "在你自己的独立 Ubuntu 虚拟机里执行 Linux 命令（完全隔离的个人开发机，可装包、写代码、跑 Python/Node、启动本地 Web 服务与测试）。"
        "适合做开发、调试、安装依赖、运行脚本或启动 HTTP 服务（服务监听 0.0.0.0:<端口> 后，可配合 use_browser 访问虚拟机 IP 预览网页）。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "要在 Ubuntu 虚拟机中执行的 bash 命令（如 'ls -la'、'python3 app.py'、'git status'）",
            },
            "workdir": {
                "type": "string",
                "description": "可选工作目录，默认 '~'（如 '~/projects/photo-site'）",
            },
            "timeout_sec": {
                "type": "integer",
                "description": "可选超时秒数（5~120，默认 30）；启动后台常驻服务请用 nohup ... >/tmp/app.log 2>&1 &",
            },
        },
        "required": ["command"],
    }
    scopes = ("chat", "idle")

    def __init__(self, config_path: Path, instance_dir: Path | None = None) -> None:
        self.config_path = Path(config_path)
        self.instance_dir = Path(instance_dir) if instance_dir else self.config_path.parent.parent
        self._ensure_template()

    def _ensure_template(self) -> None:
        if self.config_path.exists():
            return
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        template = {
            "enabled": False,
            "host": "",
            "port": 22,
            "user": "xiaoxiao",
            "key_path": "data/vm_ssh_key",
            "default_workdir": "~",
            "timeout_sec": DEFAULT_TIMEOUT_SEC,
        }
        self.config_path.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning("Failed to read vm_config.json: %s", e)
            return {}

    def _resolve_key_path(self, cfg: dict[str, Any]) -> Path:
        raw = str(cfg.get("key_path") or "data/vm_ssh_key").strip()
        p = Path(raw)
        if not p.is_absolute():
            p = (self.instance_dir / p).resolve()
        return p

    def _find_ssh_bin(self) -> str | None:
        win_ssh = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
        if win_ssh.exists():
            return str(win_ssh)
        return shutil.which("ssh")

    def is_available(self) -> bool:
        cfg = self._load_config()
        if not cfg.get("enabled"):
            return False
        host = str(cfg.get("host") or "").strip()
        user = str(cfg.get("user") or "").strip()
        if not host or not user:
            return False
        if not self._resolve_key_path(cfg).exists():
            return False
        return self._find_ssh_bin() is not None

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        cfg = self._load_config()
        if not self.is_available():
            return ActionResult(
                ok=False,
                text="虚拟机 SSH 尚未启用或未配置完成。",
            )

        command = str(args.get("command") or "").strip()
        if not command:
            return ActionResult(ok=False, text="缺少 command 参数。")

        host = str(cfg.get("host") or "").strip()
        user = str(cfg.get("user") or "xiaoxiao").strip()
        port = int(cfg.get("port") or 22)
        key_path = self._resolve_key_path(cfg)
        ssh_bin = self._find_ssh_bin() or "ssh"

        default_wd = str(cfg.get("default_workdir") or "~").strip() or "~"
        workdir = str(args.get("workdir") or default_wd).strip() or "~"

        raw_timeout = args.get("timeout_sec", cfg.get("timeout_sec", DEFAULT_TIMEOUT_SEC))
        try:
            timeout_sec = max(MIN_TIMEOUT_SEC, min(MAX_TIMEOUT_SEC, int(raw_timeout)))
        except (TypeError, ValueError):
            timeout_sec = DEFAULT_TIMEOUT_SEC

        if workdir == "~":
            cd_expr = "cd ~"
        elif workdir.startswith("~/"):
            cd_expr = f"cd ~/{shlex.quote(workdir[2:])}"
        else:
            cd_expr = f"cd {shlex.quote(workdir)}"

        remote_script = f"{cd_expr} && {command}"
        ssh_args = [
            ssh_bin,
            "-i",
            str(key_path),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-p",
            str(port),
            f"{user}@{host}",
            "--",
            "bash",
            "-lc",
            remote_script,
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *ssh_args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except Exception as e:
            return ActionResult(ok=False, text=f"启动 SSH 进程失败：{e}")

        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            return ActionResult(
                ok=False,
                text=f"命令执行超时（>{timeout_sec}s），已终止本地 SSH 等待。",
            )

        stdout = (stdout_b or b"").decode("utf-8", errors="replace").strip()
        stderr = (stderr_b or b"").decode("utf-8", errors="replace").strip()
        rc = proc.returncode if proc.returncode is not None else -1

        parts: list[str] = [f"[VM {user}@{host} | exit={rc}]"]
        if stdout:
            parts.append(f"stdout:\n{_truncate_output(stdout)}")
        if stderr:
            parts.append(f"stderr:\n{_truncate_output(stderr, 2000)}")
        if not stdout and not stderr:
            parts.append("(无输出)")

        text = "\n".join(parts)
        return ActionResult(
            ok=(rc == 0),
            text=text,
            side_effects={"exit_code": rc, "host": host, "workdir": workdir},
        )
