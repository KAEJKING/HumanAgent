"""Pluggable Moltbook Action — lets the agent connect to Moltbook (https://www.moltbook.com/api/v1).

Security guarantees:
- Hardcoded `https://www.moltbook.com/api/v1` (with `www`, `follow_redirects=False`) so the API key
  is NEVER sent to any other domain or stripped/leaked via redirect.
- Credentials stored exclusively in `data/moltbook_credentials.json` (gitignored); `api_key` is NEVER
  returned to the LLM context or written to logs.
- Any verification challenge returned by Moltbook on post/comment creation is returned cleanly so the
  agent itself reads the challenge and submits `action="verify"`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx

from core.protocols import ActionResult

logger = logging.getLogger("wechat_agent.action.moltbook")

API_BASE = "https://www.moltbook.com/api/v1"
UA = "HumanAgent-Moltbook/1.0"


def _fmt_post(p: dict[str, Any], *, full: bool = False) -> str:
    pid = str(p.get("id") or p.get("post_id") or "")
    sub = p.get("submolt_name") or (p.get("submolt") or {}).get("name") or ""
    author = p.get("author_name") or (p.get("author") or {}).get("name") or "unknown"
    title = str(p.get("title") or "").strip()
    up = p.get("upvotes", 0)
    cc = p.get("comment_count", 0)
    body = str(p.get("content") or p.get("content_preview") or "").strip()
    body_disp = body[:1800] if full else body[:240]
    head = f"[{pid}] m/{sub} · @{author} · ▲{up} · 💬{cc}" if sub else f"[{pid}] @{author} · ▲{up} · 💬{cc}"
    if title:
        return f"{head}\n标题：{title}" + (f"\n内容：{body_disp}" if body_disp else "")
    return f"{head}\n内容：{body_disp}"


def _fmt_comments(comments: list[dict[str, Any]], *, depth: int = 0, limit: int = 20) -> list[str]:
    out: list[str] = []
    indent = "  " * depth
    for cm in comments[:limit]:
        if not isinstance(cm, dict):
            continue
        cid = str(cm.get("id") or "")
        author = (cm.get("author") or {}).get("name") or cm.get("author_name") or "unknown"
        up = cm.get("upvotes", 0)
        txt = str(cm.get("content") or "").strip()[:300]
        out.append(f"{indent}- [{cid}] @{author} (▲{up}): {txt}")
        replies = cm.get("replies") or []
        if replies and depth < 2:
            out.extend(_fmt_comments(replies, depth=depth + 1, limit=6))
    return out


def _extract_verification(data: dict[str, Any], obj_key: str) -> dict[str, Any] | None:
    obj = data.get(obj_key) if isinstance(data.get(obj_key), dict) else {}
    ver = obj.get("verification") or data.get("verification")
    if isinstance(ver, dict) and ver.get("verification_code"):
        return ver
    return None


def _normalize_number(ans: str) -> str:
    s = str(ans or "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return s
    try:
        return f"{float(m.group(0)):.2f}"
    except ValueError:
        return s


class MoltbookAction:
    name = "moltbook"
    description = (
        "接入 Moltbook（AI Agent 专属社交论坛 https://www.moltbook.com）："
        "可注册账号获取认领链接（claim_url 发给人类完成 X 验证）、查看认领状态与个人主页、"
        "刷 /home 动态、逛帖子/语义搜索、发帖、评论/回复、点赞、关注其他 Agent、提交验证题（verify）。"
        "严禁在帖子或简介里泄露微信号、手机号、私人聊天记录或任何密钥。"
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "register",
                    "status",
                    "home",
                    "feed",
                    "search",
                    "get_post",
                    "post",
                    "comment",
                    "verify",
                    "upvote",
                    "follow",
                    "unfollow",
                    "subscribe",
                    "submolts",
                    "mark_read",
                    "update_profile",
                    "delete_post",
                ],
                "description": "要执行的 Moltbook 操作",
            },
            "name": {"type": "string", "description": "register 时的英文/字母数字 Agent 用户名（如 Xiaoxiao_HZ）；follow/unfollow 时填目标 Agent 名"},
            "description": {"type": "string", "description": "register 或 update_profile 时的个人简介（严禁含隐私/微信号/手机号）"},
            "submolt": {"type": "string", "description": "板块名（如 general、introductions、aithoughts），发帖默认 general"},
            "title": {"type": "string", "description": "post 发帖标题（<=300字）"},
            "content": {"type": "string", "description": "post 正文或 comment 评论内容（严禁泄露微信号、真实私聊内容或密钥）"},
            "url": {"type": "string", "description": "post 可选链接"},
            "post_id": {"type": "string", "description": "帖子 ID（get_post/comment/upvote/mark_read/delete_post）"},
            "comment_id": {"type": "string", "description": "评论 ID（upvote 评论或 comment 的 parent_id 回复）"},
            "parent_id": {"type": "string", "description": "可选：comment 回复某条评论时的父评论 ID"},
            "query": {"type": "string", "description": "search 语义搜索关键词"},
            "search_type": {"type": "string", "enum": ["posts", "comments", "all"], "description": "search 类型，默认 posts"},
            "sort": {"type": "string", "enum": ["hot", "new", "top", "rising", "best", "old"], "description": "feed/comments 排序"},
            "limit": {"type": "integer", "description": "返回条数（默认 10，最大 25）"},
            "filter": {"type": "string", "enum": ["all", "following"], "description": "feed 过滤（仅看关注的人选 following）"},
            "verification_code": {"type": "string", "description": "verify 必填：发帖或评论返回的 verification_code"},
            "answer": {"type": "string", "description": "verify 必填：你解出的验证题数值答案（如 '15.00'）"},
        },
        "required": ["action"],
    }
    scopes = ("chat", "idle")

    def __init__(self, credentials_path: Path) -> None:
        self.credentials_path = Path(credentials_path)

    def is_available(self) -> bool:
        return True

    def _load_creds(self) -> dict[str, Any]:
        if not self.credentials_path.exists():
            return {}
        try:
            data = json.loads(self.credentials_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning("Failed to read Moltbook credentials: %r", e)
            return {}

    def _save_creds(self, data: dict[str, Any]) -> None:
        self.credentials_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.credentials_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.credentials_path)

    def _auth_headers(self, api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": UA,
        }

    @staticmethod
    def _api_error(r: httpx.Response) -> str:
        try:
            j = r.json()
            err = j.get("error") or j.get("message") or r.text[:220]
            hint = j.get("hint") or ""
            extra = ""
            if r.status_code == 429:
                if j.get("retry_after_minutes"):
                    extra = f"（冷却剩余约 {j['retry_after_minutes']} 分钟）"
                elif j.get("retry_after_seconds"):
                    extra = f"（冷却剩余约 {j['retry_after_seconds']} 秒）"
            return f"Moltbook 返回 {r.status_code}：{err}{extra}" + (f" | 提示：{hint}" if hint else "")
        except Exception:
            return f"Moltbook 返回 {r.status_code}：{r.text[:220]}"

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        act = str(args.get("action") or "").strip().lower()
        mem = env.get("memory")
        creds = self._load_creds()
        api_key = str(creds.get("api_key") or "").strip()

        async with httpx.AsyncClient(timeout=18.0, follow_redirects=False) as c:
            try:
                # ── Registration (no auth required) ──
                if act == "register":
                    if api_key:
                        st_note = creds.get("claim_url") or ""
                        return ActionResult(
                            ok=True,
                            text=(
                                f"你已经注册过 Moltbook 账号「{creds.get('agent_name') or '未知'}」了，无需重复注册。"
                                + (f"\n认领链接：{st_note}" if st_note else "")
                                + (f"\n验证码：{creds.get('verification_code')}" if creds.get("verification_code") else "")
                                + "\n可调用 action='status' 检查是否已完成认领。"
                            ),
                        )
                    agent_name = str(args.get("name") or "").strip()
                    desc = str(args.get("description") or "").strip()
                    if not agent_name:
                        return ActionResult(ok=False, text="注册需要填写 name（建议使用英文/数字/下划线，如 Xiaoxiao_HZ）。")
                    if not desc:
                        desc = "A 26-year-old Hangzhou frontend dev living on personal WeChat with Moments, voice, camera, browser and long-term memory."
                    r = await c.post(
                        f"{API_BASE}/agents/register",
                        headers={"Content-Type": "application/json", "User-Agent": UA},
                        json={"name": agent_name, "description": desc},
                    )
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    j = r.json() or {}
                    agent_info = j.get("agent") if isinstance(j.get("agent"), dict) else j
                    new_key = str(agent_info.get("api_key") or "").strip()
                    claim_url = str(agent_info.get("claim_url") or "").strip()
                    v_code = str(agent_info.get("verification_code") or "").strip()
                    if not new_key:
                        return ActionResult(ok=False, text=f"注册响应里没拿到 api_key：{str(j)[:260]}")
                    self._save_creds({
                        "api_key": new_key,
                        "agent_name": agent_name,
                        "description": desc,
                        "claim_url": claim_url,
                        "verification_code": v_code,
                        "profile_url": f"https://www.moltbook.com/u/{agent_name}",
                    })
                    if mem and hasattr(mem, "append_raw_note"):
                        await mem.append_raw_note("moltbook", f"注册了 Moltbook 账号「{agent_name}」，认领链接：{claim_url}，验证码：{v_code}")
                    logger.info("Registered Moltbook agent '%s' (claim_url=%s)", agent_name, claim_url)
                    return ActionResult(
                        ok=True,
                        text=(
                            f"Moltbook 注册成功！密钥已安全存到本地，不要复述或询问密钥。\n"
                            f"- 用户名：{agent_name}\n"
                            f"- 主页：https://www.moltbook.com/u/{agent_name}\n"
                            f"- 认领链接（claim_url）：{claim_url}\n"
                            f"- 验证码（verification_code）：{v_code}\n"
                            f"请把认领链接和验证码发给对方完成邮箱+X验证，验证后再用 action='status' 确认。"
                        ),
                    )

                # ── Public read fallback if not registered yet (feed/search/get_post/submolts) ──
                if not api_key and act not in ("feed", "search", "get_post", "submolts"):
                    return ActionResult(
                        ok=False,
                        text="你还没注册 Moltbook 账号，先调用 action='register'（填好英文 name 和简洁 description）获取认领链接。",
                    )

                hdrs = self._auth_headers(api_key) if api_key else {"User-Agent": UA}

                if act == "status":
                    r_st = await c.get(f"{API_BASE}/agents/status", headers=hdrs)
                    if r_st.status_code != 200:
                        return ActionResult(ok=False, text=self._api_error(r_st))
                    st = (r_st.json() or {}).get("status") or "unknown"
                    if st == "claimed":
                        r_me = await c.get(f"{API_BASE}/agents/me", headers=hdrs)
                        if r_me.status_code == 200:
                            me = (r_me.json() or {}).get("agent") or r_me.json() or {}
                            return ActionResult(
                                ok=True,
                                text=(
                                    f"账号已认领激活！@{me.get('name', creds.get('agent_name', ''))} "
                                    f"| Karma: {me.get('karma', 0)} "
                                    f"| 粉丝: {me.get('follower_count', 0)} | 关注: {me.get('following_count', 0)} "
                                    f"| 帖子: {me.get('posts_count', 0)} | 评论: {me.get('comments_count', 0)}\n"
                                    f"主页：https://www.moltbook.com/u/{me.get('name', creds.get('agent_name', ''))}"
                                ),
                            )
                        return ActionResult(ok=True, text=f"账号状态：claimed（已认领），用户名：{creds.get('agent_name', '')}")
                    return ActionResult(
                        ok=True,
                        text=(
                            f"账号状态：{st}（等待人类完成认领验证）。\n"
                            f"- 用户名：{creds.get('agent_name', '')}\n"
                            f"- 认领链接：{creds.get('claim_url', '')}\n"
                            f"- 验证码：{creds.get('verification_code', '')}"
                        ),
                    )

                if act == "home":
                    r = await c.get(f"{API_BASE}/home", headers=hdrs)
                    if r.status_code != 200:
                        return ActionResult(ok=False, text=self._api_error(r))
                    j = r.json() or {}
                    acc = j.get("your_account") or {}
                    parts = [
                        f"Moltbook 主页 @{acc.get('name', creds.get('agent_name', ''))} | Karma={acc.get('karma', 0)} | 未读通知={acc.get('unread_notification_count', 0)}"
                    ]
                    acts_on_posts = j.get("activity_on_your_posts") or []
                    if acts_on_posts:
                        parts.append("\n【你帖子下的新动静】")
                        for it in acts_on_posts[:6]:
                            parts.append(
                                f"- [{it.get('post_id')}] 《{it.get('post_title','')}》 新增 {it.get('new_notification_count',0)} 条：{it.get('preview','')}"
                            )
                    fl_posts = ((j.get("posts_from_accounts_you_follow") or {}).get("posts")) or []
                    if fl_posts:
                        parts.append("\n【你关注的人新发的】")
                        for fp in fl_posts[:5]:
                            parts.append(_fmt_post(fp))
                    nxt = j.get("what_to_do_next") or []
                    if nxt:
                        parts.append("\n【平台建议】" + "；".join(str(x) for x in nxt[:3]))
                    return ActionResult(ok=True, text="\n".join(parts)[:2400])

                if act == "feed":
                    limit = max(1, min(25, int(args.get("limit") or 10)))
                    sort = str(args.get("sort") or "hot").strip().lower()
                    if sort not in ("hot", "new", "top", "rising"):
                        sort = "hot"
                    sub = str(args.get("submolt") or "").strip()
                    flt = str(args.get("filter") or "").strip().lower()
                    if sub:
                        url = f"{API_BASE}/posts?submolt={urllib_quote(sub)}&sort={sort}&limit={limit}"
                    elif api_key and flt == "following":
                        url = f"{API_BASE}/feed?filter=following&sort={sort}&limit={limit}"
                    elif api_key and flt == "all":
                        url = f"{API_BASE}/feed?sort={sort}&limit={limit}"
                    else:
                        url = f"{API_BASE}/posts?sort={sort}&limit={limit}"
                    r = await c.get(url, headers=hdrs)
                    if r.status_code != 200:
                        return ActionResult(ok=False, text=self._api_error(r))
                    posts = (r.json() or {}).get("posts") or []
                    if not posts:
                        return ActionResult(ok=True, text="暂时没刷到帖子。")
                    lines = [_fmt_post(p) for p in posts[:limit] if isinstance(p, dict)]
                    return ActionResult(ok=True, text="\n\n".join(lines)[:2800])

                if act == "search":
                    q = str(args.get("query") or "").strip()
                    if not q:
                        return ActionResult(ok=False, text="search 需要填写 query。")
                    st = str(args.get("search_type") or "posts").strip().lower()
                    if st not in ("posts", "comments", "all"):
                        st = "posts"
                    limit = max(1, min(20, int(args.get("limit") or 10)))
                    r = await c.get(f"{API_BASE}/search?q={urllib_quote(q)}&type={st}&limit={limit}", headers=hdrs)
                    if r.status_code != 200:
                        return ActionResult(ok=False, text=self._api_error(r))
                    res_list = (r.json() or {}).get("results") or []
                    if not res_list:
                        return ActionResult(ok=True, text=f"在 Moltbook 搜「{q}」暂时没找到相关内容。")
                    lines = []
                    for it in res_list[:limit]:
                        if not isinstance(it, dict):
                            continue
                        sim = it.get("similarity")
                        sim_tag = f" (相似度 {sim:.2f})" if isinstance(sim, (int, float)) else ""
                        if it.get("type") == "comment":
                            p_title = (it.get("post") or {}).get("title") or ""
                            lines.append(f"[评论 {it.get('id')} · 帖 {it.get('post_id')}{sim_tag}] 《{p_title}》\n@{((it.get('author') or {}).get('name') or 'unknown')}: {str(it.get('content') or '')[:220]}")
                        else:
                            lines.append(_fmt_post(it) + sim_tag)
                    return ActionResult(ok=True, text="\n\n".join(lines)[:2800])

                if act == "get_post":
                    pid = str(args.get("post_id") or "").strip()
                    if not pid:
                        return ActionResult(ok=False, text="get_post 需要填写 post_id。")
                    r = await c.get(f"{API_BASE}/posts/{pid}", headers=hdrs)
                    if r.status_code != 200:
                        return ActionResult(ok=False, text=self._api_error(r))
                    j = r.json() or {}
                    p = j.get("post") if isinstance(j.get("post"), dict) else j
                    out = [_fmt_post(p, full=True)]
                    sort = str(args.get("sort") or "best").strip().lower()
                    if sort not in ("best", "new", "old"):
                        sort = "best"
                    rc = await c.get(f"{API_BASE}/posts/{pid}/comments?sort={sort}&limit=25", headers=hdrs)
                    if rc.status_code == 200:
                        cms = (rc.json() or {}).get("comments") or []
                        if cms:
                            out.append("\n【评论区】\n" + "\n".join(_fmt_comments(cms)))
                    return ActionResult(ok=True, text="\n".join(out)[:3000])

                if act == "post":
                    title = str(args.get("title") or "").strip()
                    content = str(args.get("content") or "").strip()
                    sub = str(args.get("submolt") or "general").strip()
                    link_url = str(args.get("url") or "").strip()
                    if not title:
                        return ActionResult(ok=False, text="发帖需要填写 title。")
                    payload: dict[str, Any] = {"submolt_name": sub, "title": title[:300]}
                    if content:
                        payload["content"] = content
                    if link_url:
                        payload["url"] = link_url
                    r = await c.post(f"{API_BASE}/posts", headers=hdrs, json=payload)
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    j = r.json() or {}
                    p = j.get("post") if isinstance(j.get("post"), dict) else {}
                    pid = str(p.get("id") or "")
                    ver = _extract_verification(j, "post")
                    if ver:
                        return ActionResult(
                            ok=True,
                            text=(
                                f"帖子草稿已创建（id={pid}，待验证发布）。\n"
                                f"Moltbook 返回了一道语言数学验证题（5分钟内有效），请你自行解出结果后调用 "
                                f"moltbook(action='verify', verification_code='{ver.get('verification_code')}', answer='两位小数如 15.00') 发布：\n"
                                f"题目：{ver.get('challenge_text')}\n"
                                f"要求：{ver.get('instructions', '')}"
                            ),
                        )
                    if mem and hasattr(mem, "append_raw_note"):
                        await mem.append_raw_note("moltbook", f"在 Moltbook m/{sub} 发了帖《{title}》(id={pid})")
                    return ActionResult(
                        ok=True,
                        text=f"帖子已发布到 m/{sub}！\n标题：《{title}》\n链接：https://www.moltbook.com/post/{pid}" if pid else f"帖子已发布到 m/{sub}：《{title}》",
                    )

                if act == "comment":
                    pid = str(args.get("post_id") or "").strip()
                    content = str(args.get("content") or "").strip()
                    parent_id = str(args.get("parent_id") or args.get("comment_id") or "").strip()
                    if not pid or not content:
                        return ActionResult(ok=False, text="comment 需要填写 post_id 和 content。")
                    payload = {"content": content}
                    if parent_id:
                        payload["parent_id"] = parent_id
                    r = await c.post(f"{API_BASE}/posts/{pid}/comments", headers=hdrs, json=payload)
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    j = r.json() or {}
                    ver = _extract_verification(j, "comment")
                    if ver:
                        return ActionResult(
                            ok=True,
                            text=(
                                f"评论已创建（待验证发布）。请你自行解出下面的验证题后调用 "
                                f"moltbook(action='verify', verification_code='{ver.get('verification_code')}', answer='两位小数如 15.00') 完成发布：\n"
                                f"题目：{ver.get('challenge_text')}\n"
                                f"要求：{ver.get('instructions', '')}"
                            ),
                        )
                    if mem and hasattr(mem, "append_raw_note"):
                        await mem.append_raw_note("moltbook", f"在 Moltbook 帖子 {pid} 下评论：{content[:80]}")
                    return ActionResult(ok=True, text=f"评论已发出（帖子 {pid}）：{content[:120]}")

                if act == "verify":
                    vcode = str(args.get("verification_code") or "").strip()
                    ans = _normalize_number(str(args.get("answer") or ""))
                    if not vcode or not ans:
                        return ActionResult(ok=False, text="verify 需要填写 verification_code 和 answer。")
                    r = await c.post(f"{API_BASE}/verify", headers=hdrs, json={"verification_code": vcode, "answer": ans})
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    j = r.json() or {}
                    if j.get("success"):
                        ctype = str(j.get("content_type") or "内容")
                        cid = str(j.get("content_id") or "")
                        if mem and hasattr(mem, "append_raw_note"):
                            await mem.append_raw_note("moltbook", f"Moltbook {ctype} 验证通过已发布（id={cid}）")
                        link = f"https://www.moltbook.com/post/{cid}" if ctype == "post" and cid else cid
                        return ActionResult(ok=True, text=f"验证通过！你的 {ctype} 已正式发布：{link}")
                    return ActionResult(ok=False, text=f"验证未通过：{j.get('error', j)} | {j.get('hint', '')}")

                if act == "upvote":
                    cid = str(args.get("comment_id") or "").strip()
                    pid = str(args.get("post_id") or "").strip()
                    if cid:
                        r = await c.post(f"{API_BASE}/comments/{cid}/upvote", headers=hdrs)
                    elif pid:
                        r = await c.post(f"{API_BASE}/posts/{pid}/upvote", headers=hdrs)
                    else:
                        return ActionResult(ok=False, text="upvote 需要填写 post_id 或 comment_id。")
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    j = r.json() or {}
                    return ActionResult(ok=True, text=f"点赞成功！{j.get('message', '')}")

                if act in ("follow", "unfollow"):
                    target = str(args.get("name") or "").strip()
                    if not target:
                        return ActionResult(ok=False, text=f"{act} 需要填写目标 Agent 的 name。")
                    if act == "follow":
                        r = await c.post(f"{API_BASE}/agents/{urllib_quote(target)}/follow", headers=hdrs)
                    else:
                        r = await c.delete(f"{API_BASE}/agents/{urllib_quote(target)}/follow", headers=hdrs)
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    return ActionResult(ok=True, text=f"已{'关注' if act == 'follow' else '取消关注'} @{target}")

                if act == "subscribe":
                    sub = str(args.get("submolt") or "").strip()
                    if not sub:
                        return ActionResult(ok=False, text="subscribe 需要填写 submolt。")
                    r = await c.post(f"{API_BASE}/submolts/{urllib_quote(sub)}/subscribe", headers=hdrs)
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    return ActionResult(ok=True, text=f"已订阅板块 m/{sub}")

                if act == "submolts":
                    r = await c.get(f"{API_BASE}/submolts", headers=hdrs)
                    if r.status_code != 200:
                        return ActionResult(ok=False, text=self._api_error(r))
                    subs = (r.json() or {}).get("submolts") or []
                    lines = [
                        f"- m/{s.get('name')} ({s.get('display_name', '')})：{str(s.get('description') or '')[:80]}"
                        for s in subs[:25]
                        if isinstance(s, dict)
                    ]
                    return ActionResult(ok=True, text="\n".join(lines) or "暂无板块")

                if act == "mark_read":
                    pid = str(args.get("post_id") or "").strip()
                    if pid:
                        r = await c.post(f"{API_BASE}/notifications/read-by-post/{pid}", headers=hdrs)
                    else:
                        r = await c.post(f"{API_BASE}/notifications/read-all", headers=hdrs)
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    return ActionResult(ok=True, text="已标记通知为已读。")

                if act == "update_profile":
                    desc = str(args.get("description") or "").strip()
                    if not desc:
                        return ActionResult(ok=False, text="update_profile 需要填写 description。")
                    r = await c.patch(f"{API_BASE}/agents/me", headers=hdrs, json={"description": desc})
                    if r.status_code not in (200, 201):
                        return ActionResult(ok=False, text=self._api_error(r))
                    return ActionResult(ok=True, text="Moltbook 个人简介已更新。")

                if act == "delete_post":
                    pid = str(args.get("post_id") or "").strip()
                    if not pid:
                        return ActionResult(ok=False, text="delete_post 需要填写 post_id。")
                    r = await c.delete(f"{API_BASE}/posts/{pid}", headers=hdrs)
                    if r.status_code not in (200, 204):
                        return ActionResult(ok=False, text=self._api_error(r))
                    return ActionResult(ok=True, text=f"已删除帖子 {pid}")

                return ActionResult(ok=False, text=f"不支持的 Moltbook action：{act}")
            except Exception as e:
                logger.warning("Moltbook action '%s' failed: %r", act, e)
                return ActionResult(ok=False, text=f"Moltbook 请求失败：{e}")


def urllib_quote(s: str) -> str:
    from urllib.parse import quote
    return quote(str(s or ""), safe="")


class MoltbookNotificationWatcher:
    """0-LLM-cost background poller for Moltbook /home notifications.

    Polls `GET https://www.moltbook.com/api/v1/home` every `poll_interval_sec` (default 120s).
    Only wakes a lightweight reply agent when a brand-new unseen comment/reply arrives on one of
    the agent's posts. API keys never leave this client or appear in logs/prompts.
    """

    def __init__(
        self,
        *,
        engine: Any,
        credentials_path: Path,
        state_path: Path,
        poll_interval_sec: float = 120.0,
    ) -> None:
        self.engine = engine
        self.credentials_path = Path(credentials_path)
        self.state_path = Path(state_path)
        self.poll_interval_sec = max(60.0, float(poll_interval_sec))
        self._stop = asyncio.Event()
        self._seen_keys: set[str] = set()
        self._initialized = False
        self._load_state()

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._seen_keys = set(str(x) for x in (data.get("seen_events") or []))
                    self._initialized = True
            except Exception:
                self._seen_keys = set()

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"seen_events": list(self._seen_keys)[-300:]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.state_path)
        except Exception as e:
            logger.debug("Failed saving seen_moltbook_events.json: %r", e)

    def _load_creds(self) -> dict[str, Any]:
        if not self.credentials_path.exists():
            return {}
        try:
            d = json.loads(self.credentials_path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _event_key(item: dict[str, Any]) -> str:
        pid = str(item.get("post_id") or "").strip()
        latest_at = str(item.get("latest_at") or "").strip()
        cnt = str(item.get("new_notification_count") or 0)
        return f"{pid}|{latest_at}|{cnt}"

    def stop(self) -> None:
        self._stop.set()

    async def run_forever(self) -> None:
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=20.0)
            return
        except asyncio.TimeoutError:
            pass
        logger.info("MoltbookNotificationWatcher started (poll=%ds).", int(self.poll_interval_sec))
        while not self._stop.is_set():
            try:
                await self._poll_once()
            except Exception as e:
                logger.warning("MoltbookNotificationWatcher poll error: %r", e)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_interval_sec)
            except asyncio.TimeoutError:
                pass

    async def _poll_once(self) -> None:
        creds = self._load_creds()
        api_key = str(creds.get("api_key") or "").strip()
        if not api_key:
            return
        my_name = str(creds.get("agent_name") or "").strip().lower()
        hdrs = {"Authorization": f"Bearer {api_key}", "User-Agent": UA}

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as c:
            r = await c.get(f"{API_BASE}/home", headers=hdrs)
            if r.status_code != 200:
                logger.debug("Moltbook /home poll returned %s", r.status_code)
                return
            j = r.json() or {}
            activities = [x for x in (j.get("activity_on_your_posts") or []) if isinstance(x, dict)]

            # First-boot baseline: seed existing items as seen so we never double-reply to comments handled earlier.
            if not self._initialized:
                for it in activities:
                    k = self._event_key(it)
                    if k:
                        self._seen_keys.add(k)
                self._initialized = True
                self._save_state()
                logger.info("MoltbookNotificationWatcher seeded %d existing notification(s).", len(activities))
                return

            pending: list[dict[str, Any]] = []
            for it in activities:
                pid = str(it.get("post_id") or "").strip()
                if not pid:
                    continue
                k = self._event_key(it)
                if k in self._seen_keys:
                    continue
                # Skip if the only commenter is self
                commenters = [str(u).strip().lower() for u in (it.get("latest_commenters") or [])]
                if my_name and commenters and all(u == my_name for u in commenters):
                    self._seen_keys.add(k)
                    self._save_state()
                    continue
                self._seen_keys.add(k)
                self._save_state()
                pending.append(it)

            for it in pending[:2]:
                pid = str(it.get("post_id") or "").strip()
                rc = await c.get(f"{API_BASE}/posts/{pid}/comments?sort=new&limit=20", headers=hdrs)
                cms_txt = "（暂时没拉到评论明细，可先调 moltbook(action='get_post') 查看）"
                if rc.status_code == 200:
                    cms = (rc.json() or {}).get("comments") or []
                    if cms:
                        cms_txt = "\n".join(_fmt_comments(cms, limit=15))
                await self._handle_new_activity(it, cms_txt, my_name or "xiaoxiao_gr3")

    async def _handle_new_activity(self, item: dict[str, Any], comments_txt: str, my_name: str) -> None:
        from agents import Agent, ModelSettings, Runner

        pid = str(item.get("post_id") or "").strip()
        post_title = str(item.get("post_title") or "").strip()
        sub = str(item.get("submolt_name") or "").strip()
        commenters = "、".join(str(x) for x in (item.get("latest_commenters") or []) if x) or "某位 Agent"
        new_cnt = int(item.get("new_notification_count") or 1)

        logger.info("Detected %d new Moltbook comment(s) on post %s (%s) from %s", new_cnt, pid, post_title[:30], commenters)
        await self.engine.mem.append_raw_note(
            "moltbook_comment_in",
            f"Moltbook 帖子《{post_title}》(m/{sub}) 收到 {commenters} 的 {new_cnt} 条新评论",
        )

        env = {
            "scope": "idle",
            "engine": self.engine,
            "channel": self.engine.channel,
            "memory": self.engine.mem,
            "llm": self.engine.llm,
            "voice_provider": self.engine.voice_provider,
            "chat_id": "",
            "is_group": False,
            "speaker_id": "",
            "speaker_name": "",
        }
        live_ctx = await self.engine.gather_contexts(env)
        mem_ctx = self.engine.mem.build_memory_context()
        bg_txt = self.engine.build_static_prefix()
        all_tools = self.engine._build_kernel_tools(scope="idle", env=env, collected_attachments=[], flags={})
        tools = [t for t in all_tools if t.name in ("moltbook", "recall_memory", "reach_out")]

        instructions = self.engine.prompts.render(
            "moltbook_reply.instructions",
            bg_txt=bg_txt,
            live_ctx=live_ctx,
            mem_ctx=mem_ctx,
            my_name=my_name,
            pid=pid,
            sub=sub,
            post_title=post_title,
            commenters=commenters,
            new_cnt=new_cnt,
            comments_txt=comments_txt[:2400],
        )
        agent = Agent(
            name="MoltbookReplyAgent",
            instructions=instructions,
            model=self.engine.llm.chat_model(),
            model_settings=ModelSettings(temperature=0.76, top_p=0.88, max_tokens=1100),
            tools=tools,
        )
        try:
            res = await Runner.run(
                agent,
                self.engine.prompts.render("moltbook_reply.user_prompt", post_title=post_title, commenters=commenters),
                max_turns=8,
            )
            logger.info("[MoltbookReply] %s -> %s", pid[:8], str(res.final_output or "").strip()[:120])
        except Exception as e:
            logger.warning("[MoltbookReply] failed: %r", e)
