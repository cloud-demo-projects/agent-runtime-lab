import base64
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from ai.gateway import AIGateway
from config.settings import load_settings


class AIGatewayTests(unittest.TestCase):
    def test_explicit_ollama_selection(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AI_PROVIDER": "ollama",
                "AI_MODEL": "test-local-model",
                "STATE_BACKEND": "memory",
            },
            clear=True,
        ):
            model = AIGateway(load_settings()).get_chat_model()

        self.assertIsInstance(model, ChatOllama)
        self.assertEqual(model.model, "test-local-model")

    def test_ollama_can_use_a_separate_vision_model(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AI_PROVIDER": "ollama",
                "AI_MODEL": "test-chat-model",
                "AI_VISION_MODEL": "test-vision-model",
                "STATE_BACKEND": "memory",
            },
            clear=True,
        ):
            gateway = AIGateway(load_settings())

        chat_model = gateway.get_chat_model()
        vision_model = gateway.get_vision_model()
        self.assertIsInstance(vision_model, ChatOllama)
        self.assertEqual(chat_model.model, "test-chat-model")
        self.assertEqual(vision_model.model, "test-vision-model")
        self.assertIsNot(chat_model, vision_model)

    def test_explicit_openai_selection_requires_and_uses_config(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AI_PROVIDER": "openai",
                "AI_MODEL": "test-cloud-model",
                "OPENAI_API_KEY": "test-key-not-a-secret",
                "AI_INPUT_COST_PER_MILLION_TOKENS": "1",
                "AI_OUTPUT_COST_PER_MILLION_TOKENS": "2",
                "STATE_BACKEND": "memory",
            },
            clear=True,
        ):
            model = AIGateway(load_settings()).get_chat_model()

        self.assertIsInstance(model, ChatOpenAI)
        self.assertEqual(model.model_name, "test-cloud-model")

    def test_explicit_azure_openai_selection_uses_deployment_settings(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AI_PROVIDER": "azure_openai",
                "AI_MODEL": "test-deployment",
                "AZURE_OPENAI_API_KEY": "test-key-not-a-secret",
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com",
                "AZURE_OPENAI_API_VERSION": "2024-05-01-preview",
                "AI_INPUT_COST_PER_MILLION_TOKENS": "1",
                "AI_OUTPUT_COST_PER_MILLION_TOKENS": "2",
                "STATE_BACKEND": "memory",
            },
            clear=True,
        ):
            model = AIGateway(load_settings()).get_chat_model()

        self.assertIsInstance(model, AzureChatOpenAI)
        self.assertEqual(model.deployment_name, "test-deployment")


class AIGatewayImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_photo_uses_standard_data_url_content_block(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AI_PROVIDER": "ollama",
                "AI_MODEL": "test-model",
                "STATE_BACKEND": "memory",
            },
            clear=True,
        ):
            gateway = AIGateway(load_settings())

        model = SimpleNamespace(
            ainvoke=AsyncMock(return_value=AIMessage(content="Meal analysis"))
        )
        with patch.object(gateway, "get_vision_model", return_value=model):
            result = await gateway.analyze_image(b"image-bytes", "image/png")

        self.assertEqual(result, "Meal analysis")
        message = model.ainvoke.await_args.args[0][1]
        self.assertIsInstance(message, HumanMessage)
        content = message.content
        if not isinstance(content, list):
            self.fail("Image analysis must use multimodal message content.")
        image_block = content[1]
        self.assertEqual(image_block["type"], "image_url")
        self.assertEqual(
            image_block["image_url"]["url"],
            "data:image/png;base64,"
            + base64.b64encode(b"image-bytes").decode("ascii"),
        )


if __name__ == "__main__":
    unittest.main()
