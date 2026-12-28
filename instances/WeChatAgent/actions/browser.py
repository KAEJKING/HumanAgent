"""Pluggable Headless Chromium Browser Action (Playwright + local Chrome/Edge, auto-idle shutdown).

Gives the persona a real JavaScript-capable browser (`use_browser`) loaded on demand via `search_tools`:
- Opens dynamic JS pages (GitHub, Bilibili, news, blogs, web mini-games), clicks, types, presses keys, scrolls.
- Reads rendered DOM text + visible interactive links/buttons cleanly.
- Takes crisp screenshots (with optional Vision reading & direct WeChat image attachment via `send_to_chat=true`).
- Automatically closes Chromium after idle timeout so background RAM footprint returns to 0 MB.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

from core.protocols import ActionResult, Attachment

logger = logging.getLogger("wechat_agent.action.browser")

_BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

_BLOCKED_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def _find_chromium_executable() -> str | None:
    env_exe = os.getenv("BROWSER_EXECUTABLE_PATH", "").strip()
    if env_exe and Path(env_exe).exists():
        return env_exe
    for p in _BROWSER_CANDIDATES:
        if p and Path(p).exists():
            return p
    return None


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    try:
        u = urllib.parse.urlparse(url)
    except Exception:
        return False, "链接格式不合法"
    if u.scheme not in ("http", "https"):
        return False, "只允许访问 http/https 网页"
    host = (u.hostname or "").lower()
    if not host or host in _BLOCKED_HOSTS or host.startswith(("127.", "10.", "192.168.", "169.254.")):
        return False, "禁止访问本机或内网地址"
    return True, ""


class BrowserAction:
    name = "use_browser"
    description = (
        "打开你自己的真实无头 Chrome 浏览器逛任何动态网页（GitHub代码库、B站、知乎、博客、攻略、网页小游戏等）："
        "支持打开链接(open)、点击(click)、输入文字(type)、按键(press)、上下滚动(scroll)、读取渲染后页面正文(read)、"
        "以及截屏查看甚至把网页截图发到聊天里(screenshot，设 send_to_chat=true 可附带发出截图)。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["open", "click", "type", "press", "scroll", "read", "screenshot", "close"],
                "description": "浏览器操作类型",
            },
            "url": {
                "type": "string",
                "description": "当 action='open' 时要打开的 http/https 网址",
            },
            "target": {
                "type": "string",
                "description": "当 action='click' 或 'type' 时要操作的元素可见文字或 CSS 选择器",
            },
            "text": {
                "type": "string",
                "description": "当 action='type' 时输入的文字，或 action='press' 时的按键名（如 Enter / ArrowUp / ArrowDown / ArrowLeft / ArrowRight / Space）",
            },
            "press_enter": {
                "type": "boolean",
                "description": "当 action='type' 时输入完是否按回车",
            },
            "direction": {
                "type": "string",
                "enum": ["down", "up"],
                "description": "当 action='scroll' 时的滚动方向，默认 down",
            },
            "send_to_chat": {
                "type": "boolean",
                "description": "当 action='screenshot' 时，是否把当前网页截图直接发给对方看（默认 false，仅自己看）",
            },
        },
        "required": ["action"],
    }
    scopes = ("chat", "idle")

    def __init__(self, *, idle_timeout_sec: float = 180.0) -> None:
        self.idle_timeout_sec = float(idle_timeout_sec)
        self._lock = asyncio.Lock()
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._last_used_ts: float = 0.0
        self._reaper_task: asyncio.Task[Any] | None = None

    def is_available(self) -> bool:
        try:
            import playwright.async_api  # noqa: F401
            return True
        except Exception:
            return False

    async def _ensure_page(self) -> Any:
        if self._page is not None and not self._page.is_closed():
            self._last_used_ts = time.time()
            return self._page

        from playwright.async_api import async_playwright

        await self._close_internal()
        self._pw = await async_playwright().start()
        exe = _find_chromium_executable()
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": ["--disable-blink-features=AutomationControlled", "--no-first-run"],
        }
        if exe:
            launch_kwargs["executable_path"] = exe
        self._browser = await self._pw.chromium.launch(**launch_kwargs)
        self._context = await self._browser.new_context(
            viewport={"width": 1280, "height": 820},
            locale="zh-CN",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        )
        self._page = await self._context.new_page()
        self._page.set_default_timeout(12000)
        self._last_used_ts = time.time()
        logger.info("Launched headless Chromium browser (%s)", exe or "playwright-bundled")
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_task = asyncio.create_task(self._idle_reaper())
        return self._page

    async def _idle_reaper(self) -> None:
        try:
            while True:
                await asyncio.sleep(30.0)
                async with self._lock:
                    if self._browser is None:
                        return
                    if (time.time() - self._last_used_ts) >= self.idle_timeout_sec:
                        logger.info("Closing idle headless browser after %.0fs inactivity", self.idle_timeout_sec)
                        await self._close_internal()
                        return
        except asyncio.CancelledError:
            return

    async def _close_internal(self) -> None:
        for obj in (self._page, self._context, self._browser):
            if obj is not None:
                try:
                    await obj.close()
                except Exception:
                    pass
        if self._pw is not None:
            try:
                await self._pw.stop()
            except Exception:
                pass
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None

    async def _summarize_page(self, page: Any) -> str:
        title = ""
        try:
            title = (await page.title() or "").strip()
        except Exception:
            pass
        cur_url = str(page.url or "")
        try:
            info = await page.evaluate(
                """() => {
                    const codeEl = document.querySelector('#read-only-cursor-text-area, textarea[aria-label*="file content"], .react-code-lines, article.markdown-body');
                    const main = codeEl || document.querySelector('article, main, [role="main"]') || document.body;
                    let text = '';
                    if (main && main.tagName === 'TEXTAREA') {
                        text = main.value || '';
                    } else if (main) {
                        const clone = main.cloneNode(true);
                        clone.querySelectorAll('nav, header, footer, [role="navigation"]').forEach(n => n.remove());
                        text = (clone.innerText || main.innerText || '');
                    }
                    text = text.replace(/\\s+\\n/g, '\\n').replace(/\\n{3,}/g, '\\n\\n').trim();
                    const els = Array.from(document.querySelectorAll('a, button, input, [role="button"]'))
                        .filter(el => {
                            const r = el.getBoundingClientRect();
                            return r.width > 8 && r.height > 8 && r.top >= 0 && r.top <= 1000;
                        })
                        .map(el => {
                            const tag = el.tagName.toLowerCase();
                            const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || '').replace(/\\s+/g, ' ').trim();
                            return label ? `[${tag}] ${label.slice(0, 36)}` : '';
                        })
                        .filter(Boolean);
                    const uniq = Array.from(new Set(els)).slice(0, 14);
                    return { text: text.slice(0, 2800), interactives: uniq };
                }"""
            )
        except Exception as e:
            return f"标题：{title}\n网址：{cur_url}\n（页面正文读取受限：{e}）"

        txt = str((info or {}).get("text") or "").strip()
        inter = list((info or {}).get("interactives") or [])
        parts = [f"标题：{title or '（无标题）'}", f"网址：{cur_url}"]
        if txt:
            parts.append(f"页面正文：\n{txt}")
        if inter:
            parts.append("可交互按钮/链接：" + " ｜ ".join(inter))
        return "\n".join(parts)

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        act = str(args.get("action") or "read").strip().lower()
        mem = env.get("memory")
        llm = env.get("llm")

        async with self._lock:
            if act == "close":
                await self._close_internal()
                return ActionResult(ok=True, text="已经关掉浏览器窗口了。")

            try:
                page = await self._ensure_page()
            except Exception as e:
                logger.warning("Failed to launch browser: %r", e)
                return ActionResult(ok=False, text=f"浏览器没拉起来：{e}")

            try:
                if act == "open":
                    url = str(args.get("url") or "").strip()
                    if not url:
                        return ActionResult(ok=False, text="请提供要打开的 url")
                    if not url.startswith(("http://", "https://")):
                        url = "https://" + url
                    ok_url, reason = _is_safe_public_url(url)
                    if not ok_url:
                        return ActionResult(ok=False, text=reason)
                    await page.goto(url, wait_until="domcontentloaded", timeout=18000)
                    await asyncio.sleep(1.0)
                    summary = await self._summarize_page(page)
                    if mem and hasattr(mem, "append_raw_note"):
                        await mem.append_raw_note("web_browse", f"用浏览器打开({url[:80]})：{summary[:260]}")
                    return ActionResult(ok=True, text=summary[:3200])

                if act == "click":
                    target = str(args.get("target") or "").strip()
                    if not target:
                        return ActionResult(ok=False, text="请指定要点击的按钮文字或 CSS 选择器 target")
                    clicked = False
                    # Try link/button/text/href match before falling back to raw CSS selector
                    for finder in (
                        lambda: page.get_by_role("link", name=target, exact=False).first,
                        lambda: page.get_by_text(target, exact=False).first,
                        lambda: page.locator(f'a[href*="{target.replace(chr(34), "")}"]').first,
                    ):
                        try:
                            loc = finder()
                            if await loc.count() > 0:
                                await loc.click(timeout=5000)
                                clicked = True
                                break
                        except Exception:
                            pass
                    if not clicked:
                        if "/" in target and not target.startswith((".", "#", "[")):
                            return ActionResult(ok=False, text=f"页面上没找到可点击元素「{target}」，可以直接用 open 打开对应链接")
                        await page.locator(target).first.click(timeout=5000)
                    await asyncio.sleep(0.8)
                    return ActionResult(ok=True, text="已点击「" + target + "」\n" + (await self._summarize_page(page))[:2800])

                if act == "type":
                    target = str(args.get("target") or "").strip()
                    txt = str(args.get("text") or "")
                    if target:
                        try:
                            loc = page.get_by_placeholder(target, exact=False).first
                            if await loc.count() > 0:
                                await loc.fill(txt, timeout=5000)
                            else:
                                await page.locator(target).first.fill(txt, timeout=5000)
                        except Exception:
                            await page.locator(target).first.fill(txt, timeout=5000)
                    else:
                        await page.keyboard.type(txt)
                    if bool(args.get("press_enter")):
                        await page.keyboard.press("Enter")
                        await asyncio.sleep(1.0)
                    return ActionResult(ok=True, text=f"已输入「{txt[:40]}」\n" + (await self._summarize_page(page))[:1600])

                if act == "press":
                    key = str(args.get("text") or args.get("target") or "Enter").strip()
                    await page.keyboard.press(key)
                    await asyncio.sleep(0.5)
                    return ActionResult(ok=True, text=f"已按键 {key}\n" + (await self._summarize_page(page))[:1600])

                if act == "scroll":
                    direction = str(args.get("direction") or "down").strip().lower()
                    delta = -680 if direction == "up" else 680
                    await page.mouse.wheel(0, delta)
                    await asyncio.sleep(0.5)
                    return ActionResult(ok=True, text=f"已向{'上' if delta < 0 else '下'}滚动\n" + (await self._summarize_page(page))[:1800])

                if act == "read":
                    return ActionResult(ok=True, text=(await self._summarize_page(page))[:2100])

                if act == "screenshot":
                    raw_jpg = await page.screenshot(type="jpeg", quality=85, full_page=False)
                    jb64 = base64.b64encode(raw_jpg).decode("ascii")
                    title = ""
                    try:
                        title = (await page.title() or "").strip()
                    except Exception:
                        pass
                    vis_desc = ""
                    if llm and hasattr(llm, "vision_inspect"):
                        vis_desc = await llm.vision_inspect(
                            jb64,
                            "用2~3句简洁大白话客观描述这张网页截图里显示的主要内容、文字或画面。",
                            max_tokens=500,
                        )
                    send_flag = bool(args.get("send_to_chat", False))
                    caption = f"网页截图：{title or page.url}" + (f"（{vis_desc[:60]}）" if vis_desc else "")
                    if send_flag:
                        return ActionResult(
                            ok=True,
                            text=f"已截取当前网页并附带发出截图（{vis_desc or title}），顺口聊一句即可。",
                            attachments=[Attachment(kind="image", data_b64=jb64, caption=caption)],
                        )
                    return ActionResult(
                        ok=True,
                        text=f"已截取当前网页（{title}，{page.url}）。画面内容：{vis_desc or '（已截屏）'}",
                    )

                return ActionResult(ok=False, text=f"不支持的浏览器操作：{act}")
            except Exception as e:
                logger.warning("Browser action '%s' failed: %r", act, e)
                return ActionResult(ok=False, text=f"浏览器操作失败（{act}）：{str(e)[:140]}")
