"""统一 OpenAI 兼容大模型客户端 + Pydantic 强校验与错误回喂自修正。"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


class StructuredLLM(Protocol):
    """结构化输出模型接口，便于在单元测试中注入 Fake/Mock 实现。"""

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        *,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> T: ...

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
    ) -> str: ...


def load_env_config(project_root: Path | None = None) -> tuple[str, str | None, str]:
    """从项目 .env 或环境变量加载 LLM 配置。"""
    root = project_root or Path(__file__).resolve().parents[2]
    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "").strip() or None
    model = (os.getenv("LLM_MODEL") or "deepseek-chat").strip()
    if not api_key:
        raise RuntimeError(
            "未检测到 LLM_API_KEY。请复制 .env.example 为 .env 并填入可用的 OpenAI 兼容 API Key。"
        )
    return api_key, base_url, model


def _extract_json_text(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = JSON_FENCE_RE.sub("", text).strip()
    # 兜底：截取最外层 JSON 对象
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class OpenAICompatibleLLM:
    """OpenAI 兼容接口封装，内置 JSON 解析 + Pydantic 校验 + 错误回喂自修正。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        if api_key is None:
            api_key, env_base_url, env_model = load_env_config()
            base_url = base_url or env_base_url
            model = model or env_model
        self.model = model or "deepseek-chat"
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        *,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> T:
        schema_hint = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "你必须只输出合法的 JSON 对象，不要包含额外解释文字。"
                    f"JSON 必须严格符合以下 Schema：\n{schema_hint}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    messages=messages,
                )
            except Exception:
                # 兼容不支持 response_format 的 OpenAI 兼容服务端
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=temperature,
                    messages=messages,
                )

            raw_text = (response.choices[0].message.content or "").strip()
            try:
                parsed = json.loads(_extract_json_text(raw_text))
                return response_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                # 错误回喂：把具体校验错误退给模型自我修正
                messages.append({"role": "assistant", "content": raw_text or "{}"})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"你的上一次 JSON 输出校验失败，错误信息：{exc}\n"
                            "请严格按要求修正并重新只输出合法 JSON 对象。"
                        ),
                    }
                )

        raise RuntimeError(
            f"模型结构化输出在 {max_retries + 1} 次尝试后仍未通过校验：{last_error}"
        )
