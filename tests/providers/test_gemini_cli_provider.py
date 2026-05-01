import json
import pytest
from unittest.mock import AsyncMock, patch
from nanobot.providers.gemini_cli_provider import GeminiCliProvider

@pytest.mark.asyncio
async def test_gemini_cli_chat_stream():
    provider = GeminiCliProvider()
    messages = [{"role": "user", "content": "hello"}]
    
    mock_process = AsyncMock()
    mock_process.stdout.readline.side_effect = [
        json.dumps({"type": "message", "role": "assistant", "content": "hi"}).encode("utf-8") + b"\n",
        json.dumps({"type": "message", "role": "assistant", "content": " there"}).encode("utf-8") + b"\n",
        b""
    ]
    mock_process.wait.return_value = 0
    mock_process.returncode = 0

    on_content_delta = AsyncMock()

    with patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_exec, patch("nanobot.providers.gemini_cli_provider._check_docker", new_callable=AsyncMock, return_value=False):
        response = await provider.chat_stream(
            messages=messages,
            on_content_delta=on_content_delta,
        )
            
        assert response.content == "hi there"
        
        mock_exec.assert_called_once()
        cmd_args = mock_exec.call_args[0]
        assert "gemini" in cmd_args
        assert "-e" in cmd_args
        assert "none" in cmd_args
        assert "--prompt" in cmd_args
        assert "User: hello" in cmd_args[cmd_args.index("--prompt") + 1]

        # Check env
        env = mock_exec.call_args[1].get("env")
        assert env is not None
        assert env.get("GEMINI_SYSTEM_MD") == "/dev/null"
        assert env.get("GEMINI_SKILLS_PATH") == "/dev/null"

        assert on_content_delta.call_count == 2
        on_content_delta.assert_any_call("hi")
        on_content_delta.assert_any_call(" there")

@pytest.mark.asyncio
async def test_gemini_cli_chat():
    provider = GeminiCliProvider()
    messages = [{"role": "user", "content": "hello"}]
    
    mock_process = AsyncMock()
    mock_process.stdout.readline.side_effect = [
        json.dumps({"type": "message", "role": "assistant", "content": "full response"}).encode("utf-8") + b"\n",
        b""
    ]
    mock_process.wait.return_value = 0
    mock_process.returncode = 0

    with patch("asyncio.create_subprocess_exec", return_value=mock_process), patch("nanobot.providers.gemini_cli_provider._check_docker", new_callable=AsyncMock, return_value=False):
        response = await provider.chat(messages=messages)
        assert response.content == "full response"
