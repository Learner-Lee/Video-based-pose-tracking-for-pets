"""VLM 后端：Claude 原生 + OpenAI 兼容接口（覆盖主流国产多模态 API）。

国产厂商基本都提供 OpenAI 兼容接口，所以一个通用后端就能覆盖
通义千问 / 智谱 / 豆包 / Kimi / 阶跃 / 硅基流动 等。

两类后端的关键差异（已在各自实现里处理）：
  - Claude 支持 json_schema 严格结构化输出，能用 enum 把标签锁死；
  - OpenAI 兼容接口普遍只有 JSON mode（不保证 schema），
    所以必须在 prompt 里列出候选标签，并对返回值做**校验**，
    模型胡编一个不在候选里的标签时退回「无法判断」。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def load_env(path: str | None = None) -> None:
    """把项目根目录 .env 里的键值读进环境变量（已存在的不覆盖）。

    只为了免去每次 export，不引入 python-dotenv 依赖。
    """
    p = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# 预设：厂商 -> (兼容接口 base_url, 默认视觉模型, API key 环境变量)
# 注意：各家模型名会随版本更新，跑不通时先去官方文档查当前可用的视觉模型名，
# 用 --vlm-model 覆盖即可。
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "qwen":    ("https://dashscope.aliyuncs.com/compatible-mode/v1",
                "qwen-vl-max", "DASHSCOPE_API_KEY"),
    "glm":     ("https://open.bigmodel.cn/api/paas/v4",
                "glm-4v-plus", "ZHIPUAI_API_KEY"),
    "doubao":  ("https://ark.cn-beijing.volces.com/api/v3",
                "doubao-vision-pro-32k", "ARK_API_KEY"),
    "kimi":    ("https://api.moonshot.cn/v1",
                "moonshot-v1-8k-vision-preview", "MOONSHOT_API_KEY"),
    "stepfun": ("https://api.stepfun.com/v1",
                "step-1v-8k", "STEPFUN_API_KEY"),
    "siliconflow": ("https://api.siliconflow.cn/v1",
                    "Qwen/Qwen2.5-VL-72B-Instruct", "SILICONFLOW_API_KEY"),
}

SYSTEM_PROMPT = (
    "你是识别猫咪细粒度行为的专家。用户会给你若干张按时间顺序排列的图片，"
    "它们是固定机位视频里【同一只猫】的裁剪帧。请判断这只猫正在做的动作，"
    "只能从给定候选标签里选一个最贴切的；证据不足时选『无法判断』。"
)


def _validate(action: str, labels: list[str]) -> str:
    """把模型返回的标签校验回候选集合，防止它胡编。"""
    if action in labels:
        return action
    for l in labels:            # 容忍多余空格/标点
        if l and l in action:
            return l
    return "无法判断"


class AnthropicBackend:
    """Claude 原生：支持 json_schema 严格结构化输出，标签用 enum 锁死。"""

    def __init__(self, cfg):
        import anthropic

        self.cfg = cfg
        self.client = anthropic.Anthropic()

    def classify(self, frames_b64: list[str], labels: list[str]):
        content = []
        for i, b64 in enumerate(frames_b64):
            content.append({"type": "text", "text": f"第 {i + 1} 帧："})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg", "data": b64}})
        content.append({"type": "text", "text":
                        f"从以下候选标签中选一个最贴切的：{labels}。"
                        "给出你的置信度(0~1)和一句简短理由。"})

        resp = self.client.messages.create(
            model=self.cfg.vlm_model,
            max_tokens=self.cfg.vlm_max_tokens,
            thinking={"type": "adaptive"},
            output_config={
                "effort": self.cfg.vlm_effort,
                "format": {"type": "json_schema", "schema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": labels},
                        "confidence": {"type": "number"},
                        "reason": {"type": "string"},
                    },
                    "required": ["action", "confidence", "reason"],
                    "additionalProperties": False,
                }},
            },
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": content}],
        )
        text = next(b.text for b in resp.content if b.type == "text")
        d = json.loads(text)
        return _validate(d["action"], labels), float(d.get("confidence", 0.5)), d.get("reason", "")


class OpenAICompatBackend:
    """OpenAI 兼容接口：覆盖通义千问/智谱/豆包/Kimi 等国产多模态。

    这些接口普遍没有 json_schema 严格模式，只有 JSON mode，
    所以标签靠 prompt 约束 + 返回值校验来保证。
    """

    def __init__(self, cfg):
        from openai import OpenAI

        load_env()          # 读取项目根目录的 .env
        self.cfg = cfg
        base_url = cfg.vlm_base_url
        key_env = cfg.vlm_api_key_env
        if cfg.vlm_provider in PROVIDERS:
            d_url, _d_model, d_env = PROVIDERS[cfg.vlm_provider]
            base_url = base_url or d_url
            key_env = key_env or d_env
        api_key = os.environ.get(key_env or "OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                f"没找到 API key：请设置环境变量 {key_env or 'OPENAI_API_KEY'}")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def classify(self, frames_b64: list[str], labels: list[str]):
        content = []
        for i, b64 in enumerate(frames_b64):
            content.append({"type": "text", "text": f"第 {i + 1} 帧："})
            content.append({"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text":
                        f"从以下候选标签中选一个最贴切的：{labels}。\n"
                        '只输出 JSON，格式为 '
                        '{"action": "候选标签之一", "confidence": 0~1的数字, "reason": "简短理由"}。'
                        "action 必须严格等于候选标签里的某一个，不要自创。"})

        kwargs = dict(
            model=self.cfg.vlm_model,
            max_tokens=self.cfg.vlm_max_tokens,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": content}],
        )
        try:   # 有的厂商支持 JSON mode，不支持就退回纯 prompt 约束
            resp = self.client.chat.completions.create(
                response_format={"type": "json_object"}, **kwargs)
        except Exception:
            resp = self.client.chat.completions.create(**kwargs)

        text = resp.choices[0].message.content or ""
        d = _parse_json_loose(text)
        if not d:
            return "无法判断", 0.0, f"返回无法解析: {text[:80]}"
        return (_validate(str(d.get("action", "")), labels),
                float(d.get("confidence", 0.5) or 0.5),
                str(d.get("reason", "")))


def _parse_json_loose(text: str) -> dict | None:
    """宽松解析：有些模型会给 JSON 裹上 ```json 代码块或前后说明文字。"""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def make_backend(cfg):
    if cfg.vlm_provider == "anthropic":
        return AnthropicBackend(cfg)
    return OpenAICompatBackend(cfg)
