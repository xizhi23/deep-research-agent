"""
API 连通性与可用模型一键诊断脚本（不会打印完整 API Key）。

运行方式：
    python -m day01_minimal_agent.check_api
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI


def main() -> None:
    load_dotenv()

    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    masked_key = f"{api_key[:6]}...({len(api_key)} chars)" if len(api_key) >= 6 else "(未配置)"
    print("=== 当前 .env 配置诊断 ===")
    print(f"LLM_API_KEY : {masked_key}")
    print(f"LLM_BASE_URL: {base_url or '(空)'}")
    print(f"LLM_MODEL   : {model or '(空)'}")
    print(f"HTTPS_PROXY : {os.getenv('HTTPS_PROXY') or '(未设置)'}")

    if not api_key or "粘贴在这里" in api_key:
        print("\n❌ 请先在 .env 中填入真实的 LLM_API_KEY。")
        return

    print("\n=== 1. 尝试通过 OpenAI 兼容接口获取可用模型列表 ===")
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    try:
        models = client.models.list()
        ids = [m.id for m in models.data]
        flash_models = [mid for mid in ids if "flash" in mid.lower()]
        print(f"✅ 成功获取到 {len(ids)} 个模型！其中 Flash 系列模型：")
        for mid in flash_models[:15]:
            print(f"  - {mid}")
        if not flash_models:
            print("前 15 个模型：", ids[:15])
    except Exception as exc:
        print(f"⚠️ OpenAI 兼容 /models 接口失败: {exc}")

    print("\n=== 2. 实测 /chat/completions 可用模型 ===")
    candidates = [
        model,
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-flash-latest",
        "models/gemini-3.5-flash",
    ]
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            resp = client.chat.completions.create(
                model=cand,
                messages=[{"role": "user", "content": "回复OK"}],
                max_tokens=16,
            )
            reply = (resp.choices[0].message.content or "").strip()
            print(f"✅ 模型可用: {cand}  -->  返回: {reply!r}")
            break
        except APIStatusError as api_exc:
            req_url = api_exc.response.request.url if api_exc.response is not None else "?"
            body = api_exc.response.text[:300] if api_exc.response is not None else ""
            print(f"❌ {cand} 失败: HTTP {api_exc.status_code} | URL={req_url} | body={body}")
        except Exception as err:
            print(f"❌ {cand} 异常: {type(err).__name__}: {err}")


if __name__ == "__main__":
    main()
