"""
V1 统一模型网关客户端（复用第 1 周打磨的主备降级 + 超时保护 + 429 退避重试）。

面试加分设计点：
使用 LangGraph 做状态图编排、Checkpoint 持久化和 HITL 中断恢复，
而底层模型调用保持轻量可控（原生 OpenAI SDK），避免被重型黑盒框架屏蔽限流重试、降级与 Token 观测。
"""

from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from deep_research_v1.tracing import default_tracer


class ResilientLLMClient:
    def __init__(self) -> None:
        load_dotenv()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        primary = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()
        fallback_raw = os.getenv("LLM_FALLBACK_MODELS", "").strip()

        if not api_key or "粘贴在这里" in api_key:
            raise RuntimeError("未检测到有效的 LLM_API_KEY，请先检查 .env 文件。")

        models = [primary]
        if fallback_raw:
            models.extend(m.strip() for m in fallback_raw.split(",") if m.strip())
        elif "generativelanguage.googleapis.com" in base_url:
            models.extend(["gemini-3.5-flash-lite", "gemini-3.5-flash"])

        self._api_key = api_key
        self._base_url = base_url or None
        self.model_chain: list[str] = list(dict.fromkeys(models))
        self.client = self.new_client()

    def new_client(self) -> OpenAI:
        """创建全新客户端实例，用于在代理/TLS 瞬断后避开损坏的旧连接池。"""
        return OpenAI(api_key=self._api_key, base_url=self._base_url, max_retries=1)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        timeout: float = 25.0,
        json_mode: bool = False,
        span_name: str = "llm.chat",
    ) -> tuple[Any, str]:
        """带 429/503/SSL连接瞬断/超时自动重试、主备降级与自动 Trace 埋点的统一调用入口。"""
        last_exc: Exception | None = None
        last_err_cat = "llm_error"
        retries_used = 0
        fallback_events: list[str] = []

        with default_tracer.span(
            name=span_name,
            span_type="llm",
            attributes={"temperature": temperature, "json_mode": json_mode, "has_tools": bool(tools)},
        ) as sp:
            for model_name in list(self.model_chain):
                use_fresh_client = False
                for attempt in range(1, 4):
                    temp_client: OpenAI | None = None
                    try:
                        kwargs: dict[str, Any] = {
                            "model": model_name,
                            "messages": messages,
                            "temperature": temperature,
                            "timeout": timeout,
                        }
                        if tools:
                            kwargs["tools"] = tools
                            kwargs["tool_choice"] = "auto"
                        if json_mode:
                            kwargs["response_format"] = {"type": "json_object"}

                        if use_fresh_client:
                            temp_client = self.new_client()
                            resp = temp_client.chat.completions.create(**kwargs)
                        else:
                            resp = self.client.chat.completions.create(**kwargs)

                        # 成功调用后把当前健康模型置顶，避免后续节点重复踩雷
                        if model_name != self.model_chain[0]:
                            self.model_chain = [model_name] + [m for m in self.model_chain if m != model_name]

                        # 提取 Token 用量与缓存命中数写入 Trace Span（自动核算美元成本）
                        usage = getattr(resp, "usage", None)
                        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
                        out_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
                        details = getattr(usage, "prompt_tokens_details", None) if usage else None
                        cached_tok = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
                        sp.set_llm_usage(
                            model=model_name,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cached_tokens=cached_tok,
                        )
                        if retries_used:
                            sp.attributes["retries"] = retries_used
                        if fallback_events:
                            sp.attributes["fallbacks"] = fallback_events
                        return resp, model_name

                    except APIConnectionError as exc:
                        last_exc = exc
                        last_err_cat = "network_tls_error"
                        use_fresh_client = True
                        if attempt < 3:
                            retries_used += 1
                            wait = 1.5 * attempt
                            print(f"  [NetRetry] {model_name} 网络/TLS 握手瞬断，{wait:.1f}s 后重建连接重试（第 {attempt}/2 次）...")
                            time.sleep(wait)
                            continue
                        fallback_events.append(f"{model_name}:network_tls_error")
                        print(f"  [Fallback] {model_name} 连续连接失败，尝试下一模型或退出...")
                        break
                    except APITimeoutError as exc:
                        last_exc = exc
                        last_err_cat = "llm_timeout"
                        fallback_events.append(f"{model_name}:timeout")
                        print(f"  [Fallback] {model_name} 超过 {timeout:.0f}s 未响应，切换备选模型...")
                        break
                    except APIStatusError as exc:
                        last_exc = exc
                        if exc.status_code in (429, 500, 502, 503, 504):
                            last_err_cat = "llm_rate_limit" if exc.status_code == 429 else "llm_unavailable"
                            if attempt < 3:
                                retries_used += 1
                                wait = 4.0 * attempt if exc.status_code == 429 else 1.5 * attempt
                                print(f"  [Retry]    {model_name} 返回 HTTP {exc.status_code}，{wait:.1f}s 后重试...")
                                time.sleep(wait)
                                continue
                            fallback_events.append(f"{model_name}:HTTP_{exc.status_code}")
                            print(f"  [Fallback] {model_name} 仍返回 HTTP {exc.status_code}，切换备选模型...")
                            break
                        sp.mark_error(f"http_{exc.status_code}", str(exc))
                        raise
                    finally:
                        if temp_client is not None:
                            temp_client.close()

            assert last_exc is not None
            sp.mark_error(last_err_cat, str(last_exc))
            raise RuntimeError(f"所有候选模型均不可用：{self.model_chain}，最后错误：{last_exc}") from last_exc
