"""Pluggable Voice Message Action using VoiceProviderProtocol."""
from __future__ import annotations

import logging
import re
from typing import Any

from core.engine import clean_speech
from core.protocols import ActionResult, VoiceProviderProtocol

logger = logging.getLogger("wechat_agent.action.voice")


class SendVoiceAction:
    name = "send_voice"
    description = "用你自己的声音给当前聊天发一条生动自然的微信语音条（务必结合上下文带出真实情绪起伏与动态语速，别永远平平淡淡；发完语音不用重复打字，直接回复 [SILENT] 即可）。"
    input_schema = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": (
                    "要说出口的 1~3 句生动微信口语（10~55字）：务必把当下真实情绪带进声音里，拒绝平平淡淡念稿！"
                    "直接在对应句子或转折前嵌入英文语气/情绪/气声控制标签（支持任意自然英文描述，常用如："
                    "[chuckle] 轻笑、[laugh] 笑出声、[teasing] 打趣逗人、[playful] 俏皮、[excited] 开心雀跃、"
                    "[surprised] 惊讶、[annoyed] 小嫌弃/嗔怪、[sarcastic] 吐槽调侃、[sigh] 轻叹、"
                    "[soft tone] 轻声温柔、[whisper] 贴耳悄悄话、[empathetic] 心疼哄人、[sleepy] 犯困慵懒、"
                    "[hesitating] 害羞犹豫、[speaking quickly] 语速加快、[speaking slowly] 放慢语速、[pause] 停顿）；"
                    "每次发语音按真实心情灵活组合 1~3 个贴合语境的标签，不要放中文微信表情如[大笑]或动作括号。"
                ),
            },
            "speed": {
                "type": "number",
                "description": (
                    "必填动态语速（0.86~1.22）：务必随情绪与场景拉开差距，不要每次都填 1.0！"
                    "犯困/慵懒/哄人/温柔慢聊/悄悄话用 0.88~0.95；轻松闲聊用 1.0~1.05；"
                    "开心/吐槽/反驳/逗人/急着接话用 1.08~1.20。"
                ),
            },
        },
        "required": ["text", "speed"],
    }
    scopes = ("chat",)

    def __init__(self, provider: VoiceProviderProtocol) -> None:
        self.provider = provider

    def is_available(self) -> bool:
        return True

    async def run(self, args: dict[str, Any], env: dict[str, Any]) -> ActionResult:
        raw = str(args.get("text") or "").strip()
        raw_spd = args.get("speed")
        try:
            speed = max(0.86, min(1.22, float(raw_spd))) if raw_spd is not None else 1.0
        except Exception:
            speed = 1.0

        # Keep English inline emotion/prosody tags (e.g. [teasing], [chuckle], [soft tone]) for TTS, strip Chinese WeChat emoji tags
        tts_txt = clean_speech(raw)
        tts_txt = re.sub(r"\[[^\x00-\x7f]{1,10}\]", "", tts_txt).strip()
        tts_txt = re.sub(r"(?:偷笑|捂脸|笑哭|狗头|呲牙|撇嘴|白眼|破涕为笑|旺柴|吃瓜)$", "", tts_txt).strip()[:220]

        # Clean plain transcript for chat memory & text fallback (no [chuckle] tags leaking into text!)
        plain_txt = re.sub(r"\[[^\]]{1,36}\]", "", tts_txt)
        plain_txt = re.sub(r"\s{2,}", " ", plain_txt).strip()[:130]
        if not plain_txt:
            return ActionResult(ok=False, text="语音内容为空")

        logger.info("Voice TTS [speed=%.2f]: %s", speed, tts_txt)
        try:
            audio = await self.provider.tts(tts_txt, speed=speed)
        except TypeError:
            audio = await self.provider.tts(plain_txt)
        channel = env.get("channel")
        chat_id = str(env.get("chat_id") or "")
        mem = env.get("memory")
        engine = env.get("engine")
        if channel and chat_id:
            if audio and await channel.send_voice(chat_id, audio, transcript=plain_txt):
                if mem:
                    await mem.append_message(
                        chat_id=chat_id,
                        is_group=bool(env.get("is_group")),
                        role="assistant",
                        sender_id="__self__",
                        sender_name=(engine.self_display_name if engine else "我"),
                        text=f"[语音] {plain_txt}",
                        kind="voice",
                    )
                return ActionResult(
                    ok=True,
                    text="语音已发出！请勿再打字重复内容，现在直接输出本轮结构化结果：填好这一刻的 inner_feeling、mood、warmth，并将 reply 严格填为 [SILENT]。",
                    side_effects={"voice_sent_directly": True, "voice_transcript": plain_txt},
                )
            # Graceful fallback to text bubble if voice synthesis/upload hiccups
            if await channel.send_text(chat_id, plain_txt):
                if mem:
                    await mem.append_message(
                        chat_id=chat_id,
                        is_group=bool(env.get("is_group")),
                        role="assistant",
                        sender_id="__self__",
                        sender_name=(engine.self_display_name if engine else "我"),
                        text=plain_txt,
                        kind="text",
                    )
                return ActionResult(
                    ok=True,
                    text="语音合成暂失败已自动改发文字，请勿再重复发送；直接填好 inner_feeling、mood、warmth，并将 reply 填为 [SILENT]。",
                    side_effects={"voice_sent_directly": True, "voice_transcript": plain_txt},
                )
        return ActionResult(ok=False, text="[SILENT]")
