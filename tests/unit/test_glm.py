import json

import httpx
import pytest
from pydantic import SecretStr

from app.config.settings import Settings
from app.providers.deepseek import DeepSeekProvider, GLMProvider


@pytest.mark.parametrize("model", ["glm-4.5-air", "glm-4.7"])
async def test_glm_structured_and_stream(model):
    settings = Settings(
        llm_provider="glm",
        glm_model=model,
        glm_api_key=SecretStr("glm-example"),
        deepseek_api_key=SecretStr("separate-example"),
    )

    def reply(request):
        body = json.loads(request.content)
        assert str(request.url) == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        assert request.headers["Authorization"] == "Bearer glm-example"
        assert body["model"] == model
        assert body["thinking"] == {"type": "disabled"}
        if body.get("stream"):
            return httpx.Response(
                200, text='data:{"choices":[{"delta":{"content":"你好"}}]}\n\ndata: [DONE]\n'
            )
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    async with httpx.AsyncClient(
        base_url=GLMProvider._base_url, transport=httpx.MockTransport(reply)
    ) as client:
        provider = GLMProvider(settings, client)
        messages = [{"role": "user", "content": "返回 JSON"}]
        result = await provider.generate(messages, response_format={"type": "json_object"})
        assert result.content == "{}" and result.usage.total_tokens == 7
        assert [part async for part in provider.stream(messages)] == ["你好"]
        await provider.aclose()
        assert not client.is_closed


async def test_separate_keys_and_deepseek_payload():
    settings = Settings(
        llm_provider="glm", glm_api_key=SecretStr(""), deepseek_api_key=SecretStr("other")
    )
    assert not settings.llm_configured

    def reply(request):
        assert "thinking" not in json.loads(request.content)
        assert request.headers["Authorization"] == "Bearer other"
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(reply)
    ) as client:
        assert (await DeepSeekProvider(settings, client).generate([])).content == "ok"
