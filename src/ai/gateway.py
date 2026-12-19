from __future__ import annotations

import base64
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from config.settings import Settings


class AIGateway:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat_model: BaseChatModel | None = None
        self._vision_chat_model: BaseChatModel | None = None

    def get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            self._chat_model = self._build_chat_model(self.settings.ai_model)
        return self._chat_model

    def get_vision_model(self) -> BaseChatModel:
        if self.settings.ai_vision_model == self.settings.ai_model:
            return self.get_chat_model()
        if self._vision_chat_model is None:
            self._vision_chat_model = self._build_chat_model(
                self.settings.ai_vision_model
            )
        return self._vision_chat_model

    def _build_chat_model(self, model_name: str) -> BaseChatModel:
        if self.settings.ai_provider == "azure_openai":
            return AzureChatOpenAI(
                azure_deployment=model_name,
                azure_endpoint=self.settings.azure_openai_endpoint,
                api_key=self.settings.azure_openai_api_key,
                api_version=self.settings.azure_openai_api_version,
                temperature=0.4,
                max_tokens=self.settings.max_completion_tokens,
            )
        if self.settings.ai_provider == "openai":
            return ChatOpenAI(
                model=model_name,
                api_key=self.settings.openai_api_key,
                temperature=0.4,
                max_tokens=self.settings.max_completion_tokens,
            )
        return ChatOllama(
            model=model_name,
            base_url=self.settings.ollama_base_url,
            temperature=0.4,
            num_predict=self.settings.max_completion_tokens,
        )

    async def analyze_image(self, image: bytes, mimetype: str) -> str:
        encoded_image = base64.b64encode(image).decode("ascii")
        image_content: dict[str, Any] = {
            "type": "image_url",
            "image_url": {"url": f"data:{mimetype};base64,{encoded_image}"},
        }

        response = await self.get_vision_model().ainvoke(
            [
                SystemMessage(
                    content=(
                        "Analyze the meal photo for likely glycemic impact and "
                        "inflammation potential. State uncertainty, do not diagnose "
                        "medical conditions, and avoid presenting estimates as facts."
                    )
                ),
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Describe the visible meal and its likely nutrition considerations.",
                        },
                        image_content,
                    ]
                ),
            ]
        )
        return _message_text(response.content)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return str(content)
