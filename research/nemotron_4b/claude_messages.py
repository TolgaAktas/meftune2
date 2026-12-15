"""NeMo Skills text-generation adapter for the native Anthropic Messages API."""
import os

from anthropic import AsyncAnthropic


class ClaudeMessages:
    def __init__(self, *, model, effort, base_url, api_key_env_var, **kwargs):
        self.model = model
        self.effort = effort
        workspace = os.getenv("ANTHROPIC_WORKSPACE_ID")
        self.client = AsyncAnthropic(
            api_key=os.getenv(api_key_env_var) or "unused-for-local-prefills",
            base_url=base_url.rstrip("/").removesuffix("/v1"),
            default_headers={"anthropic-workspace-id": workspace} if workspace else {},
        )

    async def generate_async(self, *, prompt, tokens_to_generate, stop_phrases=None, **kwargs):
        options = {}
        messages = list(prompt)
        if messages and messages[0]["role"] == "system":
            options["system"] = messages.pop(0)["content"]
        if stop_phrases:
            options["stop_sequences"] = stop_phrases
        async with self.client.messages.stream(
            model=self.model, messages=messages, max_tokens=tokens_to_generate,
            thinking={"type": "adaptive"}, output_config={"effort": self.effort}, **options,
        ) as stream:
            result = await stream.get_final_message()
        return {
            "generation": "\n".join(block.text for block in result.content if block.type == "text"),
            "finish_reason": {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}.get(
                result.stop_reason, result.stop_reason),
            "num_input_tokens": result.usage.input_tokens,
            "num_generated_tokens": result.usage.output_tokens,
            "judge_response_model": result.model,
        }
