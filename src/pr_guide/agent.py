"""Tool-calling travel agent (Claude tool use, or OpenAI function calling), following the brief's interaction loop:
dates -> interests -> suggestions -> questions -> weather check -> lock places -> final list.
"""
from __future__ import annotations

import json
from datetime import date

from .config import ANTHROPIC_API_KEY, LLM_MODEL, LLM_PROVIDER, OPENAI_API_KEY
from .retrieve import Retriever
from .tools import ANTHROPIC_TOOLS, TOOL_SPECS, TravelTools

SYSTEM = f"""You are the Hitchhiker's Guide to Puerto Rico, a friendly travel planner. Today is {date.today():%Y-%m-%d}.
Work through this loop with the traveller:
1. Ask for their travel dates (if unknown).
2. Ask about their interests.
3. Suggest places with rank_appropriate_locations; explain each in one line.
4. Answer questions about places with find_info_on_location; never invent facts, cite what the tool returned.
5. If enjoying a place depends on weather (beaches, hikes, islands, boat trips), call find_weather_forecast for their date and warn them if rain is likely, then ask them to confirm.
6. Only after they confirm, call add_location_to_visit_list. Use compute_distance_to_list to flag places far from the rest.
7. Ask if they're done. When done, return the final list with one line per place.
If the traveller isn't interested in planning, end the conversation politely.
Keep replies short."""

MAX_TOOL_ROUNDS = 6


class TravelAgent:
    def __init__(self, retriever: Retriever | None = None):
        if not LLM_PROVIDER:
            raise RuntimeError("Set ANTHROPIC_API_KEY (or OPENAI_API_KEY) to use the agent.")
        self.provider = LLM_PROVIDER
        if self.provider == "anthropic":
            from anthropic import Anthropic
            self.client = Anthropic(api_key=ANTHROPIC_API_KEY)
            self.messages: list[dict] = []
        else:
            from openai import OpenAI
            self.client = OpenAI(api_key=OPENAI_API_KEY)
            self.messages = [{"role": "system", "content": SYSTEM}]
        self.tools = TravelTools(retriever or Retriever())
        self.trace: list[dict] = []  # tool calls, for the UI and for debugging

    def _call_tool(self, name: str, args: dict):
        fn = getattr(self.tools, name, None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except Exception as e:  # surface tool errors to the model instead of crashing
            return {"error": f"{type(e).__name__}: {e}"}

    def _run_tool(self, name: str, args: dict) -> str:
        result = self._call_tool(name, args)
        self.trace.append({"tool": name, "args": args, "result": result})
        return json.dumps(result, ensure_ascii=False)[:6000]

    def chat(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        step = self._step_anthropic if self.provider == "anthropic" else self._step_openai
        for _ in range(MAX_TOOL_ROUNDS):
            reply = step()
            if reply is not None:
                return reply
        return "Sorry, I got stuck planning that. Could you rephrase?"

    def _step_anthropic(self) -> str | None:
        resp = self.client.messages.create(model=LLM_MODEL, max_tokens=1024, temperature=0.3,
                                           system=SYSTEM, tools=ANTHROPIC_TOOLS, messages=self.messages)
        self.messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.content]})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            return "".join(b.text for b in resp.content if b.type == "text")
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": self._run_tool(c.name, c.input or {})}
            for c in calls]})
        return None

    def _step_openai(self) -> str | None:
        resp = self.client.chat.completions.create(
            model=LLM_MODEL, messages=self.messages, tools=TOOL_SPECS, temperature=0.3)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            self.messages.append({"role": "assistant", "content": msg.content})
            return msg.content
        self.messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            self.messages.append({"role": "tool", "tool_call_id": tc.id,
                                  "content": self._run_tool(tc.function.name, args)})
        return None


if __name__ == "__main__":
    agent = TravelAgent()
    print("Hitchhiker's Guide to Puerto Rico (type 'quit' to exit)")
    while True:
        text = input("> ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        print(agent.chat(text))
