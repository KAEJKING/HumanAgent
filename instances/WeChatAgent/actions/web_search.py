"""Pluggable Web Search & Page Reader Action (Bing CN primary + 360/Sogou fallback + URL reader)."""
from __future__ import annotations

import asyncio
import html
import re
import urllib.parse
from typing import Any

import httpx

from core.protocols import ActionResult

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", " ", raw, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


class WebSearchAction:
    name = "web_search"
    description = (
        "直接上网查资料、比价格、看租房/攻略/评测/文档/热搜详情；也可以直接传入网页链接（url）读完整正文。"
        "凡是需要核实客观信息、价格参数或帮自己做决定时，直接调用它查清楚再带着结论开口，绝不靠猜或推给对方查。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "想查的精准关键词（如：杭州 文三路 一室户 租金 / 火山方舟 豆包大模型 API 定价）"},
            "url": {"type": "string", "description": "可选：直接打开读取正文的网页链接（http/https）"},
        },
    }
    scopes = ("chat", "idle")

    def is_available(self) -> bool:
        return True

    async def _search_bing(self, c: httpx.AsyncClient, q: str) -> list[str]:
        url = f"https://cn.bing.com/search?q={urllib.parse.quote(q)}"
        r = await c.get(url)
        if r.status_code != 200:
            return []
        blocks = re.findall(r'<li[^>]*class="b_algo"[^>]*>(.*?)</li>', r.text, flags=re.S)
        out: list[str] = []
        for blk in blocks[:6]:
            mh = re.search(r"<h2[^>]*>.*?<a[^>]*href=\"([^\"]+)\"[^>]*>(.*?)</a>", blk, flags=re.S)
            href = html.unescape(mh.group(1)).strip() if mh else ""
            title = _strip_html(mh.group(2)) if mh else ""
            mp = re.search(r'<div[^>]*class="b_caption"[^>]*>(.*?)</div>', blk, flags=re.S)
            if mp:
                ps = re.findall(r"<p[^>]*>(.*?)</p>", mp.group(1), flags=re.S)
                snip = _strip_html(" ".join(ps)) if ps else _strip_html(mp.group(1))
            else:
                ms = re.search(r"<p[^>]*>(.*?)</p>", blk, flags=re.S)
                snip = _strip_html(ms.group(1)) if ms else ""
            if title or snip:
                url_part = f" ({href[:110]})" if href.startswith("http") and "bing.com/ck/" not in href else ""
                out.append(f"- {title[:80]}{url_part}：{snip[:240]}")
        return out

    async def _search_so360(self, c: httpx.AsyncClient, q: str) -> list[str]:
        url = f"https://www.so.com/s?q={urllib.parse.quote(q)}"
        r = await c.get(url)
        if r.status_code != 200:
            return []
        blocks = re.findall(r'<li[^>]*class="res-list"[^>]*>(.*?)</li>', r.text, flags=re.S)
        out: list[str] = []
        for blk in blocks[:6]:
            mt = re.search(r"<h3[^>]*>(.*?)</h3>", blk, flags=re.S)
            title = _strip_html(mt.group(1)) if mt else ""
            rest = blk[mt.end():] if mt else blk
            snip = _strip_html(rest)
            if title or snip:
                out.append(f"- {title[:80]}：{snip[:220]}")
        return out

    async def _search_sogou(self, c: httpx.AsyncClient, q: str) -> list[str]:
        url = f"https://www.sogou.com/web?query={urllib.parse.quote(q)}"
        r = await c.get(url)
        if r.status_code != 200:
            return []
        h3s = re.findall(r"<h3[^>]*>(.*?)</h3>(.*?)(?=<h3|\Z)", r.text, flags=re.S)
        out: list[str] = []
        for h_raw, tail in h3s[:6]:
            title = _strip_html(h_raw)
            if not title or len(title) < 4:
                continue
            mp = re.search(r"<p[^>]*>(.*?)</p>", tail[:1500], flags=re.S)
            snip = _strip_html(mp.group(1)) if mp else ""
            out.append(f"- {title[:70]}" + (f"：{snip[:140]}" if snip else ""))
        return out

    async def _fetch_github_url(self, c: httpx.AsyncClient, url: str) -> str:
        """Clean GitHub repo / blob / profile reader via GitHub public API + raw content (no HTML nav noise)."""
        m_blob = re.match(r"^https?://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+?)(?:[?#].*)?$", url)
        if m_blob:
            owner, repo, branch, path = m_blob.groups()
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"
            r = await c.get(raw_url)
            if r.status_code == 200 and r.text.strip():
                return f"GitHub 文件 {owner}/{repo}/{path}：\n{r.text.strip()[:2200]}"

        m_repo = re.match(r"^https?://github\.com/([^/]+)/([^/?#]+?)(?:\.git)?/?(?:[?#].*)?$", url)
        if m_repo:
            owner, repo = m_repo.groups()
            if owner not in ("topics", "explore", "marketplace", "trending", "search", "orgs", "settings", "login"):
                gh_h = {"Accept": "application/vnd.github+json", "User-Agent": UA}
                r_meta = await c.get(f"https://api.github.com/repos/{owner}/{repo}", headers=gh_h)
                if r_meta.status_code == 200:
                    meta = r_meta.json()
                    branch = str(meta.get("default_branch") or "main")
                    parts = [
                        f"GitHub 仓库：{meta.get('full_name')}",
                        f"简介：{meta.get('description') or '（无简介）'}",
                        f"语言：{meta.get('language') or '未知'}｜Stars：{meta.get('stargazers_count', 0)}｜Forks：{meta.get('forks_count', 0)}",
                    ]
                    r_tree = await c.get(f"https://api.github.com/repos/{owner}/{repo}/contents", headers=gh_h)
                    if r_tree.status_code == 200 and isinstance(r_tree.json(), list):
                        names = [
                            (f"{it['name']}/" if it.get("type") == "dir" else str(it.get("name") or ""))
                            for it in r_tree.json()[:24]
                        ]
                        parts.append("根目录文件：" + "、".join(names))
                    for readme_name in ("README.md", "readme.md", "README.zh-CN.md"):
                        r_md = await c.get(f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{readme_name}")
                        if r_md.status_code == 200 and r_md.text.strip():
                            parts.append("README 摘录：\n" + r_md.text.strip()[:1600])
                            break
                    return "\n".join(parts)
        return ""

    async def _fetch_url(self, c: httpx.AsyncClient, url: str) -> str:
        if "github.com/" in url.lower():
            try:
                gh_txt = await self._fetch_github_url(c, url)
                if gh_txt:
                    return gh_txt
            except Exception:
                pass
        r = await c.get(url)
        if r.status_code != 200:
            return ""
        mt = re.search(r"<title[^>]*>(.*?)</title>", r.text, flags=re.S | re.I)
        title = _strip_html(mt.group(1)) if mt else ""
        # Strip header/nav/footer boilerplate before extracting article/paragraphs
        cleaned_html = re.sub(r"<(?:header|nav|footer|aside)[^>]*>.*?</(?:header|nav|footer|aside)>", " ", r.text, flags=re.S | re.I)
        m_art = re.search(r"<article[^>]*>(.*?)</article>", cleaned_html, flags=re.S | re.I)
        scope_html = m_art.group(1) if m_art else cleaned_html
        ps = [_strip_html(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", scope_html, flags=re.S | re.I)]
        body = "\n".join(p for p in ps if len(p) >= 16)[:1600]
        if not body:
            body = _strip_html(scope_html)[:1400]
        return (f"标题：{title}\n" if title else "") + body

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        q = str(args.get("query") or "").strip()
        target_url = str(args.get("url") or "").strip()
        if not q and not target_url:
            return ActionResult(ok=False, text="搜索词和链接都为空")

        mem = env.get("memory")
        headers = {"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"}
        try:
            async with httpx.AsyncClient(timeout=9.0, follow_redirects=True, headers=headers) as c:
                if target_url and target_url.startswith(("http://", "https://")):
                    page_txt = await self._fetch_url(c, target_url)
                    if page_txt:
                        if mem and hasattr(mem, "append_raw_note"):
                            await mem.append_raw_note("web_browse", f"刷了网页({target_url[:60]})：{page_txt[:120]}")
                        return ActionResult(ok=True, text=page_txt[:2200])
                    return ActionResult(ok=False, text="这个网页暂时打不开或没抓到正文")

                bing_res, so_res = await asyncio.gather(
                    self._search_bing(c, q),
                    self._search_so360(c, q),
                    return_exceptions=True,
                )
                results: list[str] = []
                seen_keys: set[str] = set()
                for batch in (bing_res, so_res):
                    if not isinstance(batch, list):
                        continue
                    for item in batch[:4]:
                        k = re.sub(r"\W+", "", item[:24]).lower()
                        if k and k not in seen_keys:
                            seen_keys.add(k)
                            results.append(item)
                if not results:
                    results = await self._search_sogou(c, q)
                if results:
                    summary = "\n".join(results[:7])
                    if mem and hasattr(mem, "append_raw_note"):
                        await mem.append_raw_note("web_browse", f"网上搜了「{q}」：{results[0][:120]}")
                    return ActionResult(ok=True, text=f"刚在网上查到关于「{q}」的详细结果：\n{summary}")
        except Exception as e:
            return ActionResult(ok=False, text=f"网络搜了一下没刷出来：{e}")
        return ActionResult(ok=True, text=f"网上搜了「{q}」，暂时没刷出什么有用的结果")
