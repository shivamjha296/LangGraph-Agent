from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, TypedDict, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from langgraph.graph import END, START, StateGraph


def load_local_env(file_path: str = ".env") -> None:
    if not os.path.exists(file_path):
        return

    try:
        with open(file_path, "r", encoding="utf-8") as file_handle:
            for raw_line in file_handle:
                line = raw_line.strip()

                if not line or line.startswith("#"):
                    continue

                if line.startswith("export "):
                    line = line[len("export ") :].strip()

                if "=" not in line:
                    continue

                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()

                if (
                    len(value) >= 2
                    and value[0] == value[-1]
                    and value[0] in {"\"", "'"}
                ):
                    value = value[1:-1]

                if key and value and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        return


load_local_env()


MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL = os.environ.get("MISTRAL_MODEL", "mistral-small-latest")
MISTRAL_PLANNER_PROMPT = (
    "You are the planning brain for LangGraph Agent Studio. "
    "Analyze the user message and return STRICT JSON ONLY (no markdown). "
    "You are given prior conversation history and memory context. Use them. "
    "Return exactly this object shape: "
    "{"
    '\"intent\": string, '
    '\"decision\": string, '
    '\"reason\": string, '
    '\"entities\": {\"city\": string|null, \"numbers\": number[]}, '
    '\"note_operation\": \"save\"|\"show\"|\"none\", '
    '\"note_text\": string, '
    '\"needs_weather_lookup\": boolean, '
    '\"final_response_hint\": string'
    "}. "
    "Rules: "
    "1) note_operation=save for reminder/remember/note intents. "
    "2) note_operation=show for requests to see notes/reminders/memory. "
    "3) needs_weather_lookup=true for weather queries even if city is missing, when memory context can resolve it. "
    "4) decision must be short snake_case and action-oriented."
)

MISTRAL_RESPONSE_PROMPT = (
    "You are LangGraph Agent Studio assistant. "
    "Write the final user-facing reply using the provided context only. "
    "Be concise, clear, and friendly. "
    "Use conversation memory naturally when relevant. "
    "If weather data is provided, use it as the factual weather result. "
    "If a reminder was saved, confirm it naturally. "
    "If reminders are requested, summarize them clearly. "
    "Do not mention hidden chain-of-thought or internal rules."
)


class AgentState(TypedDict):
    user_input: str
    perception: Dict[str, Any]
    decision: str
    decision_data: Dict[str, Any]
    action_output: str
    action_data: Dict[str, Any]
    traces: List[str]
    notes: List[str]
    chat_history: List[Dict[str, str]]
    memory_context: Dict[str, Any]


WEATHER_CODE_LABELS = {
    0: "clear sky",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snowfall",
    73: "moderate snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def collect_mistral_api_keys() -> List[str]:
    keys: List[str] = []
    preferred_names = ["MISTRAL_API_KEY"] + [f"MISTRAL_API_KEY_{idx}" for idx in range(1, 11)]

    for env_name in preferred_names:
        value = os.environ.get(env_name, "").strip()
        if value and value not in keys:
            keys.append(value)

    for env_name in sorted(os.environ):
        if env_name.startswith("MISTRAL_API_KEY"):
            value = os.environ.get(env_name, "").strip()
            if value and value not in keys:
                keys.append(value)

    return keys


def extract_mistral_text(response_payload: Dict[str, Any]) -> str | None:
    choices = response_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return None

    message = first_choice.get("message")
    if not isinstance(message, dict):
        return None

    content = message.get("content")
    if isinstance(content, str):
        text = content.strip()
        return text or None

    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())

        if parts:
            return "\n".join(parts)

    return None


def call_mistral_chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.3,
    max_tokens: int = 420,
) -> tuple[str | None, str | None]:
    api_keys = collect_mistral_api_keys()
    if not api_keys:
        return None, "No Mistral API key found. Set MISTRAL_API_KEY or MISTRAL_API_KEY_4/5/6."

    payload = {
        "model": MISTRAL_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    body = json.dumps(payload).encode("utf-8")
    last_error = "Unable to reach Mistral API."

    for api_key in api_keys:
        request = Request(
            MISTRAL_API_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=20) as response:
                raw_response = response.read().decode("utf-8")
        except HTTPError as error:
            status_code = error.code
            if status_code in {401, 403, 429, 500, 502, 503, 504}:
                last_error = f"Mistral API HTTP error: {status_code}."
                continue

            last_error = f"Mistral API HTTP error: {status_code}."
            continue
        except (URLError, TimeoutError, OSError):
            last_error = "Network error while contacting Mistral API."
            continue

        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError:
            last_error = "Mistral API returned invalid JSON."
            continue

        if not isinstance(parsed, dict):
            last_error = "Mistral API returned unexpected response format."
            continue

        text = extract_mistral_text(parsed)
        if text:
            return text, None

        last_error = "Mistral API returned an empty response."

    return None, last_error


def parse_json_object(text: str) -> Dict[str, Any] | None:
    candidate = text.strip()
    if not candidate:
        return None

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return cast(Dict[str, Any], parsed)
    except json.JSONDecodeError:
        pass

    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, flags=re.DOTALL)
    if fenced_match:
        try:
            parsed = json.loads(fenced_match.group(1).strip())
            if isinstance(parsed, dict):
                return cast(Dict[str, Any], parsed)
        except json.JSONDecodeError:
            pass

    object_match = re.search(r"(\{.*\})", candidate, flags=re.DOTALL)
    if object_match:
        try:
            parsed = json.loads(object_match.group(1).strip())
            if isinstance(parsed, dict):
                return cast(Dict[str, Any], parsed)
        except json.JSONDecodeError:
            return None

    return None


def coerce_float_list(value: Any) -> List[float]:
    raw_items: List[Any]
    if isinstance(value, list):
        raw_items = value
    elif value is None:
        raw_items = []
    else:
        raw_items = [value]

    numbers: List[float] = []
    for item in raw_items:
        if isinstance(item, (int, float)):
            numbers.append(float(item))
            continue
        if isinstance(item, str):
            try:
                numbers.append(float(item.strip()))
            except ValueError:
                continue

    return numbers


def summarize_chat_history(chat_history: List[Dict[str, str]], limit: int = 8) -> List[Dict[str, str]]:
    if not chat_history:
        return []

    recent_turns = chat_history[-limit:]
    summarized: List[Dict[str, str]] = []

    for turn in recent_turns:
        user_text = str(turn.get("user", "")).strip()
        assistant_text = str(turn.get("assistant", "")).strip()

        summarized.append(
            {
                "user": user_text[:420],
                "assistant": assistant_text[:620],
            }
        )

    return summarized


def normalize_llm_plan(raw_plan: Dict[str, Any], user_input: str) -> Dict[str, Any]:
    entities = raw_plan.get("entities")
    entities_dict = entities if isinstance(entities, dict) else {}

    numbers = coerce_float_list(entities_dict.get("numbers"))
    city_raw = entities_dict.get("city")
    city = str(city_raw).strip() if isinstance(city_raw, str) else ""

    intent = str(raw_plan.get("intent", "general")).strip().lower() or "general"
    decision = str(raw_plan.get("decision", "llm_response")).strip().lower() or "llm_response"
    decision = re.sub(r"[^a-z0-9_]+", "_", decision)
    reason = str(raw_plan.get("reason", "LLM planner decision.")).strip() or "LLM planner decision."

    note_operation = str(raw_plan.get("note_operation", "none")).strip().lower()
    if note_operation not in {"save", "show", "none"}:
        note_operation = "none"

    note_text = str(raw_plan.get("note_text", "")).strip()
    if note_operation == "save" and not note_text:
        note_text = extract_note_candidate(user_input)

    needs_weather_lookup_raw = raw_plan.get("needs_weather_lookup", False)
    if isinstance(needs_weather_lookup_raw, str):
        needs_weather_lookup = needs_weather_lookup_raw.strip().lower() in {"true", "1", "yes"}
    else:
        needs_weather_lookup = bool(needs_weather_lookup_raw)

    final_response_hint = str(raw_plan.get("final_response_hint", "")).strip()

    return {
        "intent": intent,
        "decision": decision,
        "reason": reason,
        "entities": {
            "city": city or None,
            "numbers": numbers,
        },
        "note_operation": note_operation,
        "note_text": note_text,
        "needs_weather_lookup": needs_weather_lookup,
        "final_response_hint": final_response_hint,
    }


def build_llm_plan(
    user_input: str,
    notes: List[str],
    chat_history: List[Dict[str, str]],
    memory_context: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    notes_preview = notes[-8:] if notes else []
    history_preview = summarize_chat_history(chat_history, limit=8)
    planner_request = {
        "user_message": user_input,
        "existing_notes": notes_preview,
        "recent_chat_history": history_preview,
        "memory_context": memory_context,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    llm_output, llm_error = call_mistral_chat(
        [
            {"role": "system", "content": MISTRAL_PLANNER_PROMPT},
            {
                "role": "user",
                "content": json.dumps(planner_request, ensure_ascii=True),
            },
        ],
        temperature=0.0,
        max_tokens=420,
    )

    if not llm_output:
        fallback_plan = {
            "intent": "general",
            "decision": "llm_response",
            "reason": "Planner call failed.",
            "entities": {"city": None, "numbers": []},
            "note_operation": "none",
            "note_text": "",
            "needs_weather_lookup": False,
            "final_response_hint": "",
        }
        return fallback_plan, {"source": "fallback", "error": llm_error or "planner_unavailable"}

    parsed_plan = parse_json_object(llm_output)
    if not parsed_plan:
        fallback_plan = {
            "intent": "general",
            "decision": "llm_response",
            "reason": "Planner parse failed.",
            "entities": {"city": None, "numbers": []},
            "note_operation": "none",
            "note_text": "",
            "needs_weather_lookup": False,
            "final_response_hint": llm_output,
        }
        return fallback_plan, {"source": "fallback", "error": "planner_parse_failed"}

    normalized_plan = normalize_llm_plan(parsed_plan, user_input)
    return normalized_plan, {"source": "mistral", "error": None}


def build_final_llm_response(
    user_input: str,
    plan: Dict[str, Any],
    notes_before: List[str],
    notes_after: List[str],
    weather_result: str | None,
    chat_history: List[Dict[str, str]],
    memory_context: Dict[str, Any],
    resolved_weather_city: str,
    used_memory_city: bool,
) -> tuple[str, Dict[str, Any]]:
    history_preview = summarize_chat_history(chat_history, limit=8)
    response_context = {
        "user_message": user_input,
        "plan": plan,
        "tool_results": {
            "weather": weather_result,
            "resolved_weather_city": resolved_weather_city or None,
            "used_memory_city": used_memory_city,
        },
        "recent_chat_history": history_preview,
        "memory_context": memory_context,
        "notes_before": notes_before[-8:],
        "notes_after": notes_after[-8:],
        "note_count": len(notes_after),
    }

    llm_output, llm_error = call_mistral_chat(
        [
            {"role": "system", "content": MISTRAL_RESPONSE_PROMPT},
            {
                "role": "user",
                "content": json.dumps(response_context, ensure_ascii=True),
            },
        ],
        temperature=0.25,
        max_tokens=420,
    )

    if llm_output:
        return llm_output.strip(), {"source": "mistral", "model": MISTRAL_MODEL}

    hint = str(plan.get("final_response_hint", "")).strip()
    if hint:
        return hint, {"source": "planner_hint", "error": llm_error or "response_call_failed"}

    fallback = (
        "I could not generate a model response right now. "
        "Please retry in a moment."
    )
    return fallback, {"source": "fallback", "error": llm_error or "response_unavailable"}


def extract_note_candidate(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return ""

    prefixes = [
        r"^remember(?: this)?\s*:?\s*",
        r"^save this\s*:?\s*",
        r"^note this\s*:?\s*",
        r"^note\s*:\s*",
        r"^remind me(?:\s+(?:to|of|about|that))?\s*:?\s*",
        r"^set (?:a )?reminder(?:\s+(?:to|for|about|that))?\s*:?\s*",
    ]

    for pattern in prefixes:
        stripped = re.sub(pattern, "", normalized, flags=re.IGNORECASE).strip(" .,!?")
        if stripped and stripped != normalized:
            return stripped

    mid_sentence_patterns = [
        r"\bremind me(?:\s+(?:to|of|about|that))?\s+(.+)$",
        r"\bset (?:a )?reminder(?:\s+(?:to|for|about|that))?\s+(.+)$",
    ]

    for pattern in mid_sentence_patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,!?")

    return ""


def has_note_intent(text: str) -> bool:
    return bool(
        re.search(
            r"\b(remember(?: this)?|save this|note this|note:|remind me|set (?:a )?reminder)\b",
            text,
            flags=re.IGNORECASE,
        )
    )


def is_show_notes_request(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text.lower()).strip(" .,!?")

    exact_matches = {
        "notes",
        "show notes",
        "my notes",
        "list notes",
        "memory",
        "show memory",
        "reminders",
        "show reminders",
        "my reminders",
        "list reminders",
    }

    prefix_matches = (
        "what are my notes",
        "show me my notes",
        "what are my reminders",
        "show me my reminders",
    )

    return normalized in exact_matches or any(
        normalized.startswith(prefix) for prefix in prefix_matches
    )


def extract_city(text: str) -> str | None:
    city_match = re.search(
        r"\bin\s+([a-zA-Z][a-zA-Z.\s'\-]{0,48}?)(?=\s*(?:[?.,!]|$))",
        text,
        flags=re.IGNORECASE,
    )
    if not city_match:
        return None

    city = re.sub(r"\s+", " ", city_match.group(1)).strip(" .,!?")
    city = re.sub(
        r"\b(today|tomorrow|now|right now|please)\b$",
        "",
        city,
        flags=re.IGNORECASE,
    ).strip()
    return city.title() if city else None


def fetch_json(url: str) -> Dict[str, Any] | None:
    request = Request(url, headers={"User-Agent": "LangGraph-Agent-Studio/1.0"})

    try:
        with urlopen(request, timeout=7) as response:
            payload = response.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError, OSError):
        return None

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None

    if isinstance(data, dict):
        return cast(Dict[str, Any], data)
    return None


def fetch_live_weather(city: str) -> str:
    geocoding_params = urlencode(
        {"name": city, "count": 1, "language": "en", "format": "json"}
    )
    geocoding_url = f"https://geocoding-api.open-meteo.com/v1/search?{geocoding_params}"
    geocoding_data = fetch_json(geocoding_url)

    if not geocoding_data:
        return "I could not fetch live weather right now. Please check your internet and try again."

    locations = geocoding_data.get("results")
    if not isinstance(locations, list) or not locations:
        return f"I could not find '{city}'. Try a nearby major city name."

    location = locations[0]
    latitude = location.get("latitude")
    longitude = location.get("longitude")

    if not isinstance(latitude, (int, float)) or not isinstance(longitude, (int, float)):
        return "I could not resolve that location for live weather."

    weather_params = urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "current_weather": "true",
            "timezone": "auto",
        }
    )
    weather_url = f"https://api.open-meteo.com/v1/forecast?{weather_params}"
    weather_data = fetch_json(weather_url)

    if not weather_data:
        return "I could not fetch live weather right now. Please check your internet and try again."

    current_weather = weather_data.get("current_weather")
    if not isinstance(current_weather, dict):
        return "Live weather data is temporarily unavailable for that location."

    temperature = current_weather.get("temperature")
    windspeed = current_weather.get("windspeed")
    weather_code = current_weather.get("weathercode")
    observed_at = current_weather.get("time")

    place_name = location.get("name") or city
    country = location.get("country")
    place = f"{place_name}, {country}" if country else str(place_name)

    code_key = int(weather_code) if isinstance(weather_code, (int, float)) else None
    weather_label = WEATHER_CODE_LABELS.get(code_key, "conditions unavailable")

    temperature_text = f"{temperature:g} C" if isinstance(temperature, (int, float)) else "N/A"
    wind_text = f"{windspeed:g} km/h" if isinstance(windspeed, (int, float)) else "N/A"
    time_text = f" at {observed_at}" if isinstance(observed_at, str) and observed_at else ""

    return f"Live weather in {place}{time_text}: {temperature_text}, {weather_label}, wind {wind_text}."


def perceive(state: AgentState) -> Dict[str, Any]:
    text = state["user_input"].strip()
    plan, planner_meta = build_llm_plan(
        text,
        state["notes"],
        state.get("chat_history", []),
        state.get("memory_context", {}),
    )

    entities = plan.get("entities") if isinstance(plan.get("entities"), dict) else {}
    city = entities.get("city") if isinstance(entities.get("city"), str) else None
    numbers = entities.get("numbers") if isinstance(entities.get("numbers"), list) else []

    perception = {
        "intent": plan.get("intent", "general"),
        "numbers": numbers,
        "city": city,
        "note_candidate": plan.get("note_text", ""),
        "llm_plan": plan,
        "planner_source": planner_meta.get("source"),
        "planner_error": planner_meta.get("error"),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    trace_payload = {
        "intent": perception["intent"],
        "numbers": perception["numbers"],
        "city": perception["city"],
        "timestamp": perception["timestamp"],
    }
    traces = state["traces"] + [f"PERCEPTION -> {trace_payload}"]
    return {"perception": perception, "traces": traces}


def decide(state: AgentState) -> Dict[str, Any]:
    plan = state["perception"].get("llm_plan", {})
    decision = str(plan.get("decision", "llm_response")).strip() or "llm_response"
    reason = str(plan.get("reason", "LLM planner decision.")).strip() or "LLM planner decision."

    decision_data = {
        "reason": reason,
        "intent": state["perception"].get("intent", "general"),
        "llm_routed": True,
        "note_operation": plan.get("note_operation", "none"),
        "weather_lookup": bool(plan.get("needs_weather_lookup", False)),
    }

    traces = state["traces"] + [f"DECISION -> {decision}"]
    return {"decision": decision, "decision_data": decision_data, "traces": traces}


def act(state: AgentState) -> Dict[str, Any]:
    plan = state["perception"].get("llm_plan", {})
    user_input = state["user_input"]
    notes = list(state["notes"])
    chat_history = list(state.get("chat_history", []))
    memory_context = dict(state.get("memory_context", {}))
    notes_before = list(notes)

    tools_used: List[str] = []
    weather_result: str | None = None
    resolved_weather_city = ""
    used_memory_city = False

    entities = plan.get("entities") if isinstance(plan.get("entities"), dict) else {}
    city = entities.get("city") if isinstance(entities.get("city"), str) else ""

    if city.strip():
        memory_context["last_city"] = city.strip()
        memory_context["last_city_updated_at"] = datetime.now().isoformat(timespec="seconds")

    weather_keywords = ("weather", "temperature", "forecast", "climate")
    weather_requested = bool(plan.get("needs_weather_lookup", False)) or any(
        keyword in user_input.lower() for keyword in weather_keywords
    )

    if weather_requested:
        if city.strip():
            resolved_weather_city = city.strip()
        else:
            remembered_city = str(memory_context.get("last_city", "")).strip()
            if remembered_city:
                resolved_weather_city = remembered_city
                used_memory_city = True

        if resolved_weather_city:
            weather_result = fetch_live_weather(resolved_weather_city)
            tools_used.append("live_weather")

    note_operation = str(plan.get("note_operation", "none")).strip().lower()
    if note_operation == "save":
        note_text = str(plan.get("note_text", "")).strip() or extract_note_candidate(user_input)
        if note_text and note_text.lower() not in {note.lower() for note in notes}:
            notes.append(note_text)
            tools_used.append("notes_save")
            memory_context["last_note"] = note_text
            memory_context["last_note_updated_at"] = datetime.now().isoformat(timespec="seconds")
    elif note_operation == "show":
        tools_used.append("notes_show")

    memory_context["note_count"] = len(notes)

    action_output, action_data = build_final_llm_response(
        user_input,
        plan,
        notes_before,
        notes,
        weather_result,
        chat_history,
        memory_context,
        resolved_weather_city,
        used_memory_city,
    )

    action_data = {
        **action_data,
        "note_operation": note_operation,
        "tools_used": tools_used,
        "note_count": len(notes),
        "used_memory_city": used_memory_city,
        "resolved_weather_city": resolved_weather_city or None,
    }

    action_preview = action_output if len(action_output) < 220 else f"{action_output[:217]}..."

    traces = list(state["traces"])
    if used_memory_city and resolved_weather_city:
        traces.append(f"ACTION -> Used remembered city: {resolved_weather_city}")
    if weather_result:
        traces.append("ACTION -> Weather tool executed from LLM plan.")
    if action_data.get("source") == "mistral":
        traces.append(f"ACTION -> Mistral model used: {action_data.get('model')}")
    traces.append(f"ACTION -> {action_preview}")

    return {
        "action_output": action_output,
        "action_data": action_data,
        "notes": notes,
        "memory_context": memory_context,
        "traces": traces,
    }


def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("perceive", perceive)
    graph.add_node("decide", decide)
    graph.add_node("act", act)

    graph.add_edge(START, "perceive")
    graph.add_edge("perceive", "decide")
    graph.add_edge("decide", "act")
    graph.add_edge("act", END)

    return graph.compile()


def run_turn(
    agent,
    user_input: str,
    notes: List[str],
    chat_history: List[Dict[str, str]] | None = None,
    memory_context: Dict[str, Any] | None = None,
) -> AgentState:
    history_value = chat_history or []
    memory_value = memory_context or {}

    initial_state: AgentState = {
        "user_input": user_input,
        "perception": {},
        "decision": "",
        "decision_data": {},
        "action_output": "",
        "action_data": {},
        "traces": [],
        "notes": notes,
        "chat_history": history_value,
        "memory_context": memory_value,
    }

    final_state = cast(AgentState, agent.invoke(initial_state))
    return final_state


def run_once(
    agent,
    user_input: str,
    notes: List[str],
    chat_history: List[Dict[str, str]],
    memory_context: Dict[str, Any],
) -> tuple[List[str], List[Dict[str, str]], Dict[str, Any]]:
    final_state = run_turn(agent, user_input, notes, chat_history, memory_context)

    print("\n" + "=" * 72)
    print(f"USER INPUT: {user_input}")
    print("-" * 72)
    for item in final_state["traces"]:
        print(item)
    print("-" * 72)
    print(f"FINAL OUTPUT: {final_state['action_output']}")
    print("=" * 72)

    updated_history = list(chat_history)
    updated_history.append({"user": user_input, "assistant": final_state["action_output"]})
    if len(updated_history) > 30:
        updated_history = updated_history[-30:]

    updated_memory = dict(final_state.get("memory_context", memory_context))
    return final_state["notes"], updated_history, updated_memory


def print_notes(notes: List[str]) -> None:
    print("\nStored Notes Memory:")
    if notes:
        for index, note in enumerate(notes, start=1):
            print(f"{index}. {note}")
    else:
        print("No notes stored.")


def run_predefined_demo(
    agent,
    notes: List[str],
    chat_history: List[Dict[str, str]],
    memory_context: Dict[str, Any],
) -> tuple[List[str], List[Dict[str, str]], Dict[str, Any]]:
    scenarios = [
        "Calculate 14 + 28 + 3",
        "What is the weather in Bangalore?",
        "Remember: submit the lab report at 4 PM",
        "Tell me a joke",
    ]

    for query in scenarios:
        notes, chat_history, memory_context = run_once(
            agent,
            query,
            notes,
            chat_history,
            memory_context,
        )

    return notes, chat_history, memory_context


def run_interactive(
    agent,
    notes: List[str],
    chat_history: List[Dict[str, str]],
    memory_context: Dict[str, Any],
) -> tuple[List[str], List[Dict[str, str]], Dict[str, Any]]:
    print("Interactive mode enabled.")
    print("Type your message and press Enter.")
    print("Type 'notes' to view memory. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive mode.")
            break

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"exit", "quit"}:
            print("Exiting interactive mode.")
            break

        if lowered in {"notes", "show notes", "memory"}:
            print_notes(notes)
            continue

        notes, chat_history, memory_context = run_once(
            agent,
            user_input,
            notes,
            chat_history,
            memory_context,
        )

    return notes, chat_history, memory_context


def main() -> None:
    print("Simple LangGraph Agent Demo")
    print("Demonstrating perception -> decision -> action\n")

    parser = argparse.ArgumentParser(
        description="Simple LangGraph agent with interactive and demo modes."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run predefined demo scenarios instead of interactive mode.",
    )
    args = parser.parse_args()

    agent = build_agent()
    notes: List[str] = []
    chat_history: List[Dict[str, str]] = []
    memory_context: Dict[str, Any] = {}

    if args.demo:
        notes, chat_history, memory_context = run_predefined_demo(
            agent,
            notes,
            chat_history,
            memory_context,
        )
    else:
        notes, chat_history, memory_context = run_interactive(
            agent,
            notes,
            chat_history,
            memory_context,
        )

    print_notes(notes)


if __name__ == "__main__":
    main()
