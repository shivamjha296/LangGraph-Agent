from __future__ import annotations

import os
from typing import Any, Dict, List, TypedDict
from uuid import uuid4

from flask import Flask, jsonify, render_template, request, session

from agent_demo import build_agent, run_turn


class ChatTurn(TypedDict):
    user: str
    assistant: str
    perception: Dict[str, Any]
    decision: str
    decision_data: Dict[str, Any]
    action_data: Dict[str, Any]
    traces: List[str]


class SessionState(TypedDict):
    notes: List[str]
    history: List[ChatTurn]
    memory_context: Dict[str, Any]


app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-only-change-me")
app.config["JSON_SORT_KEYS"] = False

AGENT = build_agent()
SESSIONS: Dict[str, SessionState] = {}
MAX_HISTORY = 60
MAX_SESSIONS = 200


def ensure_session_state() -> SessionState:
    session_id = session.get("sid")
    if not session_id:
        session_id = str(uuid4())
        session["sid"] = session_id

    if session_id not in SESSIONS:
        SESSIONS[session_id] = {"notes": [], "history": [], "memory_context": {}}

        if len(SESSIONS) > MAX_SESSIONS:
            oldest_key = next(iter(SESSIONS))
            del SESSIONS[oldest_key]

    return SESSIONS[session_id]


@app.get("/")
def index():
    state = ensure_session_state()
    return render_template("index.html", history=state["history"], notes=state["notes"])


@app.post("/api/chat")
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()

    if not message:
        return jsonify({"error": "Message is required."}), 400

    state = ensure_session_state()
    final_state = run_turn(
        AGENT,
        message,
        state["notes"],
        [
            {
                "user": turn.get("user", ""),
                "assistant": turn.get("assistant", ""),
            }
            for turn in state["history"]
        ],
        state.get("memory_context", {}),
    )

    turn: ChatTurn = {
        "user": message,
        "assistant": final_state["action_output"],
        "perception": final_state["perception"],
        "decision": final_state["decision"],
        "decision_data": final_state.get("decision_data", {}),
        "action_data": final_state.get("action_data", {}),
        "traces": final_state["traces"],
    }

    state["notes"] = final_state["notes"]
    state["memory_context"] = final_state.get("memory_context", state.get("memory_context", {}))
    state["history"].append(turn)

    if len(state["history"]) > MAX_HISTORY:
        state["history"] = state["history"][-MAX_HISTORY:]

    return jsonify(
        {
            "turn": turn,
            "notes": state["notes"],
            "memoryContext": state.get("memory_context", {}),
            "historyCount": len(state["history"]),
        }
    )


@app.post("/api/reset")
def api_reset():
    state = ensure_session_state()
    state["notes"] = []
    state["history"] = []
    state["memory_context"] = {}
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
