# Simple Agent with LangGraph (Free)

This project builds a very simple agent using **LangGraph** and demonstrates:

- Perception: reads user input and extracts intent + context
- Decision: chooses the next action based on perceived intent
- Action: executes a tool-like function and returns output

## Why this is mostly free

- Live weather uses Open-Meteo free endpoints (no weather API key needed)
- General assistant replies use Mistral API keys from environment variables

## Files

- `agent_demo.py`: main demo script
- `web_ui.py`: local web app for an interactive UI
- `templates/index.html`: UI markup
- `static/styles.css`: custom UI styling
- `static/app.js`: frontend behavior
- `requirements.txt`: dependencies

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a local environment file named `.env` with your keys:

```text
MISTRAL_API_KEY_4="your_key_here"
MISTRAL_API_KEY_5="your_key_here"
MISTRAL_API_KEY_6=""
MISTRAL_MODEL="mistral-small-latest"
```

## Run

Interactive mode (default):

```bash
python agent_demo.py
```

Predefined scenario demo:

```bash
python agent_demo.py --demo
```

Web UI mode:

```bash
python web_ui.py
```

Then open:

```text
http://127.0.0.1:8000
```

## First-Time User Guide

If you are new, start with these 3 simple steps:

1. Ask one general question in natural language.
2. Send a follow-up message without repeating all details.
3. Try a reminder or weather query to see memory and tools in action.

Good beginner examples:

- `Explain cloud computing like I am a beginner.`
- `I am in Panvel. What is the weather near me?`
- `Remind me to submit SEA lab tomorrow at 5 PM.`
- `Create a 2-hour AI revision plan for tonight.`

Tip:

- You can continue the same topic in multiple messages. The assistant keeps conversational context per session.

## What you will see

For each request, the script prints:

1. PERCEPTION step output
2. DECISION step output
3. ACTION step output
4. Final response

In interactive mode, use:

- `notes` to view saved notes
- `exit` or `quit` to stop

It keeps a tiny memory list for saved notes to show state across turns.

In Web UI mode, you get:

- Styled chat interface with quick prompts
- Live Perception panel (intent, numbers, city, timestamp)
- Decision chip and Action trace list
- Notes memory list and reset button

## Live Weather Notes

- Weather requests use live data from Open-Meteo (free API)
- Internet connection is required for live weather responses

## Mistral Notes

- Fallback/general chat responses are generated via Mistral
- The app auto-loads `.env` and rotates across available `MISTRAL_API_KEY*` entries
