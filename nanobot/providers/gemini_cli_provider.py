import asyncio
import json
import os
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger

from nanobot.providers.base import LLMProvider, GenerationSettings, LLMResponse

_DOCKER_AVAILABLE = None
_DOCKER_IMAGE_NAME = "isolated-gemini"
_DOCKER_IMAGE_BUILT = False
_ISOLATED_SETTINGS_PATH = None

async def _check_docker() -> bool:
    global _DOCKER_AVAILABLE
    if _DOCKER_AVAILABLE is not None:
        return _DOCKER_AVAILABLE
    
    if shutil.which("docker") is None:
        _DOCKER_AVAILABLE = False
        return False
        
    process = await asyncio.create_subprocess_exec(
        "docker", "info",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await process.wait()
    _DOCKER_AVAILABLE = (process.returncode == 0)
    return _DOCKER_AVAILABLE

async def _get_docker_cmd() -> list[str]:
    global _DOCKER_AVAILABLE, _DOCKER_IMAGE_BUILT, _ISOLATED_SETTINGS_PATH
    
    if not _DOCKER_IMAGE_BUILT:
        # Check if image exists
        process = await asyncio.create_subprocess_exec(
            "docker", "image", "inspect", _DOCKER_IMAGE_NAME,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await process.wait()
        if process.returncode != 0:
            logger.info("Building isolated-gemini Docker image...")
            with tempfile.TemporaryDirectory() as temp_dir:
                dockerfile_path = os.path.join(temp_dir, "Dockerfile")
                with open(dockerfile_path, "w") as f:
                    f.write('FROM node:22-alpine\nRUN npm install -g @google/gemini-cli@latest\nENTRYPOINT ["gemini"]')
                
                build_proc = await asyncio.create_subprocess_exec(
                    "docker", "build", "-t", _DOCKER_IMAGE_NAME, ".",
                    cwd=temp_dir,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await build_proc.wait()
                if build_proc.returncode != 0:
                    logger.warning("Failed to build isolated-gemini Docker image. Falling back to native execution.")
                    _DOCKER_AVAILABLE = False
                    return ["gemini"]
        _DOCKER_IMAGE_BUILT = True
        
    if not _ISOLATED_SETTINGS_PATH:
        gemini_dir = os.path.expanduser("~/.gemini")
        os.makedirs(gemini_dir, exist_ok=True)
        _ISOLATED_SETTINGS_PATH = os.path.join(gemini_dir, "isolated_settings.json")
        if not os.path.exists(_ISOLATED_SETTINGS_PATH):
            with open(_ISOLATED_SETTINGS_PATH, "w") as f:
                json.dump({"security": {"auth": {"selectedType": "oauth-personal"}}}, f, indent=2)
                
    gemini_dir = os.path.expanduser("~/.gemini")
    oauth_creds = os.path.join(gemini_dir, "oauth_creds.json")
    google_accounts = os.path.join(gemini_dir, "google_accounts.json")
    
    cmd = ["docker", "run", "--rm", "-i"]
    
    # Mount settings
    cmd.extend(["-v", f"{_ISOLATED_SETTINGS_PATH}:/root/.gemini/settings.json:ro"])
    
    # Mount creds if they exist
    if os.path.exists(oauth_creds):
        cmd.extend(["-v", f"{oauth_creds}:/root/.gemini/oauth_creds.json:ro"])
    if os.path.exists(google_accounts):
        cmd.extend(["-v", f"{google_accounts}:/root/.gemini/google_accounts.json:ro"])
        
    # Pass API key if set
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        cmd.extend(["-e", f"GEMINI_API_KEY={api_key}"])
        
    cmd.append(_DOCKER_IMAGE_NAME)
    return cmd

class GeminiCliProvider(LLMProvider):
    def __init__(self, default_model: str = "gemini-cli"):
        super().__init__()
        self.default_model = default_model

    def get_default_model(self) -> str:
        return self.default_model

    def _format_messages(self, messages: list[dict[str, Any]]) -> str:
        formatted = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    c.get("text", "") for c in content 
                    if isinstance(c, dict) and c.get("type") in ("text", "input_text")
                ]
                content = " ".join(text_parts)
            formatted.append(f"{role.capitalize()}: {content}")
        return "\n".join(formatted)

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        prompt = self._format_messages(messages)
        
        use_docker = await _check_docker()
        base_cmd = await _get_docker_cmd() if use_docker else ["gemini"]
        
        cli_args = [
            "-e", "none",
            "--skip-trust",
            "--prompt", prompt,
            "--approval-mode", "yolo",
            "-o", "stream-json"
        ]
        
        full_cmd = base_cmd + cli_args
        cmd_str = " ".join(full_cmd)
        logger.debug(f"Executing gemini CLI: {cmd_str}")
        
        env = os.environ.copy()
        if not use_docker:
            env["GEMINI_SYSTEM_MD"] = "/dev/null"
            env["GEMINI_SKILLS_PATH"] = "/dev/null"
        
        process = await asyncio.create_subprocess_exec(
            *full_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )

        if not process.stdout:
            raise RuntimeError("Subprocess stdout is not available")

        full_content = ""

        while True:
            line = await process.stdout.readline()
            if not line:
                break
                
            try:
                data = json.loads(line.decode("utf-8"))
                if data.get("type") == "message" and data.get("role") == "assistant":
                    content = data.get("content", "")
                    if content:
                        logger.debug(f"Gemini CLI streamed content: {content!r}")
                        full_content += content
                        if on_content_delta:
                            await on_content_delta(content)
                elif data.get("type") == "error":
                    err_msg = data.get("error", {}).get("message", "Unknown error")
                    raise RuntimeError(f"Gemini CLI Error: {err_msg}")
            except json.JSONDecodeError:
                continue

        await process.wait()
        if process.returncode != 0:
            stderr = await process.stderr.read() if process.stderr else b""
            raise RuntimeError(f"Gemini CLI failed with code {process.returncode}: {stderr.decode('utf-8')}")

        return LLMResponse(content=full_content)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        return await self.chat_stream(
            messages=messages,
            tools=tools,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            tool_choice=tool_choice,
        )
