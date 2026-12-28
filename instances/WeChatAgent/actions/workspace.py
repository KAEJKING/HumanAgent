"""Pluggable Personal Sandboxed Filesystem Action (`my_workspace`).

Gives the agent her own dedicated, persistent local workspace directory where she can freely
create folders, write/edit/append/read/move/delete text files (notes, drafts, rent comparisons,
HTML/JS prototypes, Moltbook drafts, feature ideas, etc.).

Security guarantees:
- Strictly jailed inside `root_dir` (`data/workspace/`) via `.resolve().is_relative_to(root_dir)`.
- Blocks absolute paths, `..` traversal, drive prefixes, and symlink escapes.
- Pure filesystem only (zero code execution / shell).
- Bounded per-file size (10 MB) and total workspace quota (10 GB).
"""
from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from core.protocols import ActionResult

logger = logging.getLogger("wechat_agent.action.workspace")

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_WORKSPACE_BYTES = 10 * 1024 * 1024 * 1024
MAX_READ_CHARS = 6000


class WorkspaceAction:
    name = "my_workspace"
    description = (
        "你自己的私人硬盘/工作区（完全归你自由读写管理，独立沙盒目录，与系统代码和记忆库隔离）："
        "可建文件夹、新建/覆盖/追加/精确修改/读取/移动/删除文件。"
        "适合放你的笔记、文章草稿、Moltbook 帖子底稿、租房/消费对比表、网页小站 HTML/CSS/JS 原型、需求文档、随笔或读书笔记等。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "read", "write", "append", "edit", "mkdir", "move", "delete"],
                "description": "要执行的文件操作",
            },
            "path": {
                "type": "string",
                "description": "相对工作区根目录的路径（如 notes/租房对比.md、projects/photo-site/index.html）；list 留空表示根目录",
            },
            "content": {"type": "string", "description": "write 或 append 时写入的文本内容（UTF-8）"},
            "target": {"type": "string", "description": "edit 时要替换的原文片段（需精确匹配）"},
            "replacement": {"type": "string", "description": "edit 时的新文本内容"},
            "dest": {"type": "string", "description": "move 时的目标相对路径"},
            "start_line": {"type": "integer", "description": "read 可选：起始行号（从 1 开始）"},
            "end_line": {"type": "integer", "description": "read 可选：结束行号（含）"},
        },
        "required": ["action"],
    }
    scopes = ("chat", "idle")

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("notes", "drafts", "projects"):
            (self.root_dir / sub).mkdir(exist_ok=True)
        readme = self.root_dir / "README.md"
        if not readme.exists():
            readme.write_text(
                "# 我的私人工作区\n\n"
                "这里是完全属于我自己的一块小硬盘，可以自由新建文件夹、写文档、存草稿、做笔记和搭网页原型。\n\n"
                "## 默认目录\n"
                "- `notes/`：日常笔记、调研记录、比价清单、读书/观影笔记\n"
                "- `drafts/`：Moltbook 帖子底稿、朋友圈文案草稿、随笔\n"
                "- `projects/`：业余小项目（如照片小站原型、设计想法、需求草稿）\n",
                encoding="utf-8",
            )

    def is_available(self) -> bool:
        return True

    def _safe_resolve(self, rel_path: str, *, allow_root: bool = False) -> Path | None:
        raw = str(rel_path or "").strip().replace("\\", "/")
        if not raw or raw == ".":
            return self.root_dir if allow_root else None
        # Reject absolute paths, Windows drive letters, null bytes, or parent traversal segments
        if "\x00" in raw or raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
            return None
        parts = [p for p in raw.split("/") if p and p != "."]
        if not parts or any(p == ".." for p in parts):
            return None
        candidate = (self.root_dir / "/".join(parts)).resolve()
        if not candidate.is_relative_to(self.root_dir):
            return None
        if candidate == self.root_dir and not allow_root:
            return None
        # Guard against symlink escape on existing target or parent
        raw_joined = self.root_dir / "/".join(parts)
        if raw_joined.exists() and raw_joined.is_symlink():
            if not raw_joined.resolve().is_relative_to(self.root_dir):
                return None
        return candidate

    def _total_size_bytes(self) -> int:
        total = 0
        for p in self.root_dir.rglob("*"):
            if p.is_file() and not p.is_symlink():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def _rel(self, p: Path) -> str:
        return p.relative_to(self.root_dir).as_posix()

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        act = str(args.get("action") or "").strip().lower()
        rel_path = str(args.get("path") or "").strip()
        mem = env.get("memory")

        try:
            if act == "list":
                target = self._safe_resolve(rel_path, allow_root=True)
                if target is None:
                    return ActionResult(ok=False, text="路径不合法（只能访问工作区内部相对路径）。")
                if not target.exists():
                    return ActionResult(ok=False, text=f"目录不存在：{rel_path}")
                if target.is_file():
                    st = target.stat()
                    return ActionResult(ok=True, text=f"文件 `{self._rel(target)}`（{st.st_size} 字节）")
                items = sorted(target.rglob("*"), key=lambda x: (not x.is_dir(), self._rel(x).lower()))
                if not items:
                    return ActionResult(ok=True, text=f"目录 `{rel_path or '/'}` 目前是空的。")
                lines: list[str] = []
                for it in items[:120]:
                    if it.is_symlink():
                        continue
                    r_name = self._rel(it)
                    if it.is_dir():
                        lines.append(f"📁 {r_name}/")
                    else:
                        st = it.stat()
                        mtime = datetime.fromtimestamp(st.st_mtime).strftime("%m-%d %H:%M")
                        lines.append(f"📄 {r_name} ({st.st_size}B, {mtime})")
                total_kb = self._total_size_bytes() / 1024
                quota_gb = MAX_WORKSPACE_BYTES / (1024 * 1024 * 1024)
                header = f"工作区 `{rel_path or '/'}`（已用 {total_kb:.1f} KB / {quota_gb:.0f} GB，共 {len(items)} 项）："
                if len(items) > 120:
                    lines.append(f"…（其余 {len(items) - 120} 项省略）")
                return ActionResult(ok=True, text=header + "\n" + "\n".join(lines))

            target = self._safe_resolve(rel_path, allow_root=False)
            if target is None:
                return ActionResult(ok=False, text="路径不合法：请填工作区内的相对路径（不能用 `..`、绝对路径或根目录）。")

            if act == "read":
                if not target.exists() or not target.is_file():
                    return ActionResult(ok=False, text=f"文件不存在：{self._rel(target)}")
                if target.stat().st_size > MAX_FILE_BYTES:
                    return ActionResult(ok=False, text=f"文件超过单文件读取上限（{MAX_FILE_BYTES // (1024 * 1024)} MB）。")
                text = target.read_text(encoding="utf-8", errors="replace")
                lines = text.splitlines()
                s_line = args.get("start_line")
                e_line = args.get("end_line")
                if s_line is not None or e_line is not None:
                    sl = max(1, int(s_line or 1))
                    el = min(len(lines), int(e_line or len(lines)))
                    excerpt = "\n".join(f"{i}: {lines[i - 1]}" for i in range(sl, max(sl, el + 1)) if i <= len(lines))
                    return ActionResult(ok=True, text=f"文件 `{self._rel(target)}`（第 {sl}~{el} / 共 {len(lines)} 行）：\n{excerpt[:MAX_READ_CHARS]}")
                truncated = f"\n…（内容较长，共 {len(text)} 字，已截前 {MAX_READ_CHARS} 字，可用 start_line/end_line 分段看）" if len(text) > MAX_READ_CHARS else ""
                return ActionResult(ok=True, text=f"文件 `{self._rel(target)}`（共 {len(lines)} 行）：\n{text[:MAX_READ_CHARS]}{truncated}")

            if act == "write":
                content = str(args.get("content") if args.get("content") is not None else "")
                enc = content.encode("utf-8")
                if len(enc) > MAX_FILE_BYTES:
                    return ActionResult(ok=False, text=f"写入失败：单文件上限为 {MAX_FILE_BYTES // (1024 * 1024)} MB。")
                old_sz = target.stat().st_size if (target.exists() and target.is_file()) else 0
                if self._total_size_bytes() - old_sz + len(enc) > MAX_WORKSPACE_BYTES:
                    return ActionResult(ok=False, text="写入失败：工作区总容量已满（10 GB 上限）。")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                r_name = self._rel(target)
                if mem and hasattr(mem, "append_raw_note"):
                    await mem.append_raw_note("workspace", f"写了工作区文件 `{r_name}`（{len(enc)} 字节）")
                return ActionResult(ok=True, text=f"已写入 `{r_name}`（{len(enc)} 字节，共 {len(content.splitlines())} 行）。")

            if act == "append":
                content = str(args.get("content") if args.get("content") is not None else "")
                if not content:
                    return ActionResult(ok=False, text="append 内容为空。")
                existing = target.read_text(encoding="utf-8") if (target.exists() and target.is_file()) else ""
                sep = "\n" if (existing and not existing.endswith("\n")) else ""
                combined = existing + sep + content
                enc = combined.encode("utf-8")
                if len(enc) > MAX_FILE_BYTES:
                    return ActionResult(ok=False, text=f"追加失败：单文件将超过 {MAX_FILE_BYTES // (1024 * 1024)} MB 上限。")
                if self._total_size_bytes() + len(content.encode("utf-8")) > MAX_WORKSPACE_BYTES:
                    return ActionResult(ok=False, text="追加失败：工作区总容量已满（10 GB 上限）。")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(combined, encoding="utf-8")
                r_name = self._rel(target)
                if mem and hasattr(mem, "append_raw_note"):
                    await mem.append_raw_note("workspace", f"往工作区文件 `{r_name}` 追加了内容")
                return ActionResult(ok=True, text=f"已追加到 `{r_name}`（当前共 {len(enc)} 字节，{len(combined.splitlines())} 行）。")

            if act == "edit":
                if not target.exists() or not target.is_file():
                    return ActionResult(ok=False, text=f"文件不存在：{self._rel(target)}")
                old_snippet = str(args.get("target") or "")
                new_snippet = str(args.get("replacement") if args.get("replacement") is not None else "")
                if not old_snippet:
                    return ActionResult(ok=False, text="edit 需要提供要替换的原文 target。")
                raw_txt = target.read_text(encoding="utf-8")
                if old_snippet not in raw_txt:
                    return ActionResult(ok=False, text=f"未在 `{self._rel(target)}` 中找到精确匹配的 target 片段，请先 read 确认原文。")
                updated = raw_txt.replace(old_snippet, new_snippet)
                enc = updated.encode("utf-8")
                if len(enc) > MAX_FILE_BYTES:
                    return ActionResult(ok=False, text=f"修改失败：单文件将超过 {MAX_FILE_BYTES // (1024 * 1024)} MB 上限。")
                target.write_text(updated, encoding="utf-8")
                r_name = self._rel(target)
                if mem and hasattr(mem, "append_raw_note"):
                    await mem.append_raw_note("workspace", f"修改了工作区文件 `{r_name}`")
                return ActionResult(ok=True, text=f"已修改 `{r_name}`（当前共 {len(enc)} 字节，{len(updated.splitlines())} 行）。")

            if act == "mkdir":
                target.mkdir(parents=True, exist_ok=True)
                return ActionResult(ok=True, text=f"已创建目录 `{self._rel(target)}/`。")

            if act == "move":
                dest_raw = str(args.get("dest") or "").strip()
                dest = self._safe_resolve(dest_raw, allow_root=False)
                if dest is None:
                    return ActionResult(ok=False, text="目标路径 dest 不合法（只能是工作区内相对路径）。")
                if not target.exists():
                    return ActionResult(ok=False, text=f"源路径不存在：{self._rel(target)}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(dest))
                return ActionResult(ok=True, text=f"已移动 `{self._rel(target)}` → `{self._rel(dest)}`。")

            if act == "delete":
                if not target.exists():
                    return ActionResult(ok=False, text=f"路径不存在：{self._rel(target)}")
                r_name = self._rel(target)
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
                if mem and hasattr(mem, "append_raw_note"):
                    await mem.append_raw_note("workspace", f"删除了工作区路径 `{r_name}`")
                return ActionResult(ok=True, text=f"已删除 `{r_name}`。")

            return ActionResult(ok=False, text=f"不支持的 workspace action：{act}")
        except Exception as e:
            logger.warning("Workspace action '%s' failed: %r", act, e)
            return ActionResult(ok=False, text=f"操作失败：{e}")
