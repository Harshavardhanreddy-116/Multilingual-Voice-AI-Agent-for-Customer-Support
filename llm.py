"""Gemini wrapper with tool (function) calling.

The agent stores the conversation as simple dicts:
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "...", "tool_calls": [{"name", "args", "signature"}]}
    {"role": "tool", "name": "...", "result": {...}}
This class converts them to Gemini's format, so the agent graph does not
depend on one provider and can be tested with a fake LLM.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[dict] = field(default_factory=list)


class GeminiLLM:
    def __init__(self, api_key: str, model: str, temperature: float = 0.2):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set. Create a key at https://aistudio.google.com/apikey "
                             "and put it in the .env file.")
        from google import genai
        from google.genai import types

        self.types = types
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def _to_contents(self, messages: list[dict]):
        t = self.types
        contents = []
        for m in messages:
            if m["role"] == "user":
                contents.append(t.Content(role="user", parts=[t.Part.from_text(text=m["content"])]))
            elif m["role"] == "assistant":
                parts = []
                if m.get("content"):
                    parts.append(t.Part.from_text(text=m["content"]))
                for call in m.get("tool_calls", []):
                    part = t.Part(function_call=t.FunctionCall(name=call["name"], args=call["args"]))
                    if call.get("signature"):  # Gemini requires its "thought signature" to be sent back
                        part.thought_signature = base64.b64decode(call["signature"])
                    parts.append(part)
                if parts:
                    contents.append(t.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                part = t.Part.from_function_response(name=m["name"], response={"result": m["result"]})
                # Results of several calls from one model turn go back together in one message.
                if contents and contents[-1].role == "user" and contents[-1].parts[0].function_response:
                    contents[-1].parts.append(part)
                else:
                    contents.append(t.Content(role="user", parts=[part]))
        return contents

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        t = self.types
        config = t.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            tools=[t.Tool(function_declarations=[
                t.FunctionDeclaration(name=d["name"], description=d["description"],
                                      parameters_json_schema=d["parameters"])
                for d in tools
            ])] if tools else None,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        response = self.client.models.generate_content(
            model=self.model, contents=self._to_contents(messages), config=config
        )
        if not response.candidates or response.candidates[0].content is None:
            return LLMResponse(text="")
        parts = response.candidates[0].content.parts or []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = []
        for p in parts:
            if p.function_call:
                sig = base64.b64encode(p.thought_signature).decode() if p.thought_signature else None
                calls.append({"name": p.function_call.name, "args": dict(p.function_call.args or {}), "signature": sig})
        return LLMResponse(text=text.strip(), tool_calls=calls)
