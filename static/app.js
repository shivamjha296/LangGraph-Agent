const chatFeed = document.getElementById("chatFeed");
const perceptionPanel = document.getElementById("perceptionPanel");
const decisionPanel = document.getElementById("decisionPanel");
const traceList = document.getElementById("traceList");
const notesList = document.getElementById("notesList");
const statusLine = document.getElementById("statusLine");
const sendButton = document.getElementById("sendButton");
const messageInput = document.getElementById("messageInput");
const composer = document.getElementById("composer");
const resetButton = document.getElementById("resetButton");
const chips = document.querySelectorAll(".chip");

const state = {
    history: Array.isArray(window.__INITIAL_HISTORY__) ? window.__INITIAL_HISTORY__ : [],
    notes: Array.isArray(window.__INITIAL_NOTES__) ? window.__INITIAL_NOTES__ : [],
};

const ANIMATION = {
    stageDelayMs: 320,
    traceDelayMs: 180,
    fastTypeDelayMs: 14,
    normalTypeDelayMs: 24,
};

function setStatus(text, isError = false) {
    statusLine.textContent = text;
    statusLine.classList.toggle("error", isError);
}

function sleep(ms) {
    return new Promise((resolve) => {
        setTimeout(resolve, ms);
    });
}

function scrollChatToBottom() {
    chatFeed.scrollTop = chatFeed.scrollHeight;
}

function escapeHtml(rawText) {
    return String(rawText)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/\"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function formatAssistantMarkup(text) {
    const escaped = escapeHtml(text || "");

    // Basic safe inline markdown support for bold and italic styles.
    return escaped
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/__(.+?)__/g, "<strong>$1</strong>")
        .replace(/(^|[\s(])\*([^*\n]+?)\*(?=([\s).,!?:;]|$))/g, "$1<em>$2</em>")
        .replace(/(^|[\s(])_([^_\n]+?)_(?=([\s).,!?:;]|$))/g, "$1<em>$2</em>")
        .replace(/\n/g, "<br>");
}

function stripSimpleMarkdown(text) {
    return String(text || "")
        .replace(/\*\*(.+?)\*\*/g, "$1")
        .replace(/__(.+?)__/g, "$1")
        .replace(/(^|[\s(])\*([^*\n]+?)\*(?=([\s).,!?:;]|$))/g, "$1$2")
        .replace(/(^|[\s(])_([^_\n]+?)_(?=([\s).,!?:;]|$))/g, "$1$2");
}

function formatValue(value) {
    if (value === null || value === undefined || value === "") {
        return "-";
    }

    if (Array.isArray(value)) {
        return value.length ? value.join(", ") : "none";
    }

    return String(value);
}

function renderWelcome() {
    const card = document.createElement("article");
    card.className = "welcome-card";

    const title = document.createElement("h4");
    title.textContent = "Welcome";

    const lead = document.createElement("p");
    lead.className = "welcome-lead";
    lead.textContent = "This is your AI assistant for everyday help. Ask questions, plan tasks, brainstorm ideas, and continue with natural follow-up messages.";

    const list = document.createElement("ul");
    list.className = "welcome-list";

    const capabilities = [
        "Clear answers and explanations",
        "Planning and idea generation",
        "Context-aware follow-up chat",
    ];

    capabilities.forEach((itemText) => {
        const item = document.createElement("li");
        item.textContent = itemText;
        list.appendChild(item);
    });

    const hint = document.createElement("p");
    hint.className = "welcome-hint";
    hint.textContent = "Example: I have a presentation tomorrow. Help me make a 3-step prep plan and draft a short opening paragraph.";

    card.appendChild(title);
    card.appendChild(lead);
    card.appendChild(list);
    card.appendChild(hint);
    chatFeed.appendChild(card);
}

function createBubble(role, text, type) {
    const bubble = document.createElement("div");
    bubble.className = `bubble ${type}`;

    const label = document.createElement("span");
    label.className = "bubble-label";
    label.textContent = role;

    const content = document.createElement("span");
    if (type === "assistant") {
        content.innerHTML = formatAssistantMarkup(text);
    } else {
        content.textContent = text;
    }

    bubble.appendChild(label);
    bubble.appendChild(content);
    return bubble;
}

function createFlowChip(text, pending = false) {
    const chip = document.createElement("span");
    chip.className = "flow-chip";

    if (pending) {
        chip.classList.add("pending");
    }

    chip.textContent = text;
    return chip;
}

function appendTurn(turn, withAnimation) {
    const turnCard = document.createElement("article");
    turnCard.className = "turn";

    if (withAnimation) {
        turnCard.classList.add("rise");
    }

    turnCard.appendChild(createBubble("You", turn.user, "user"));
    turnCard.appendChild(createBubble("Agent", turn.assistant, "assistant"));

    const metaRow = document.createElement("div");
    metaRow.className = "meta-row";

    const chip = createFlowChip(`Decision: ${turn.decision || "unknown"}`);

    metaRow.appendChild(chip);
    turnCard.appendChild(metaRow);

    chatFeed.appendChild(turnCard);
    scrollChatToBottom();
}

function appendPendingTurn(userText) {
    const turnCard = document.createElement("article");
    turnCard.className = "turn rise";

    turnCard.appendChild(createBubble("You", userText, "user"));

    const assistantBubble = document.createElement("div");
    assistantBubble.className = "bubble assistant typing";

    const label = document.createElement("span");
    label.className = "bubble-label";
    label.textContent = "Agent";

    const typingDots = document.createElement("span");
    typingDots.className = "typing-dots";
    typingDots.innerHTML = "<span></span><span></span><span></span>";

    assistantBubble.appendChild(label);
    assistantBubble.appendChild(typingDots);
    turnCard.appendChild(assistantBubble);

    const metaRow = document.createElement("div");
    metaRow.className = "meta-row";

    const chip = createFlowChip("Stage: waiting", true);
    metaRow.appendChild(chip);
    turnCard.appendChild(metaRow);

    chatFeed.appendChild(turnCard);
    scrollChatToBottom();

    return {
        assistantBubble,
        flowChip: chip,
        typingDots,
    };
}

function setPendingStage(pendingTurn, text) {
    pendingTurn.flowChip.textContent = text;
}

async function typeIntoElement(element, text) {
    const safeText = String(text || "").trim();
    if (!safeText) {
        element.textContent = "";
        return;
    }

    const words = safeText.split(/\s+/);
    const delay = words.length > 28 ? ANIMATION.fastTypeDelayMs : ANIMATION.normalTypeDelayMs;

    element.textContent = "";
    for (let index = 0; index < words.length; index += 1) {
        element.textContent += `${index === 0 ? "" : " "}${words[index]}`;
        scrollChatToBottom();

        if (index < words.length - 1) {
            await sleep(delay);
        }
    }
}

async function finalizePendingTurn(pendingTurn, turn) {
    pendingTurn.assistantBubble.classList.remove("typing");

    if (pendingTurn.typingDots && pendingTurn.typingDots.parentNode) {
        pendingTurn.typingDots.parentNode.removeChild(pendingTurn.typingDots);
    }

    const assistantText = document.createElement("span");
    pendingTurn.assistantBubble.appendChild(assistantText);

    await typeIntoElement(assistantText, stripSimpleMarkdown(turn.assistant || ""));
    assistantText.innerHTML = formatAssistantMarkup(turn.assistant || "");
}

function renderPerception(perception) {
    perceptionPanel.innerHTML = "";

    const entries = [
        ["intent", perception.intent],
        ["numbers", formatValue(perception.numbers)],
        ["city", perception.city],
        ["time", perception.timestamp],
    ];

    entries.forEach(([key, value]) => {
        const row = document.createElement("div");
        row.className = "kv-row";

        const keyEl = document.createElement("span");
        keyEl.className = "kv-key";
        keyEl.textContent = key;

        const valueEl = document.createElement("span");
        valueEl.className = "kv-value";
        valueEl.textContent = formatValue(value);

        row.appendChild(keyEl);
        row.appendChild(valueEl);
        perceptionPanel.appendChild(row);
    });
}

function renderDecision(decision) {
    decisionPanel.textContent = decision || "No decision yet.";
}

function renderTraces(traces) {
    traceList.innerHTML = "";

    if (!Array.isArray(traces) || traces.length === 0) {
        const item = document.createElement("li");
        item.textContent = "No trace yet.";
        traceList.appendChild(item);
        return;
    }

    traces.forEach((line) => {
        const item = document.createElement("li");
        item.textContent = line;
        traceList.appendChild(item);
    });
}

async function renderTraceProgress(traces) {
    traceList.innerHTML = "";

    if (!Array.isArray(traces) || traces.length === 0) {
        const item = document.createElement("li");
        item.textContent = "No trace yet.";
        traceList.appendChild(item);
        return;
    }

    for (const line of traces) {
        const item = document.createElement("li");
        item.textContent = line;
        traceList.appendChild(item);
        await sleep(ANIMATION.traceDelayMs);
    }
}

function renderNotes() {
    notesList.innerHTML = "";

    if (!state.notes.length) {
        const item = document.createElement("li");
        item.textContent = "No notes stored.";
        notesList.appendChild(item);
        return;
    }

    state.notes.forEach((note) => {
        const item = document.createElement("li");
        item.textContent = note;
        notesList.appendChild(item);
    });
}

function syncBrainPanel() {
    if (!state.history.length) {
        renderPerception({});
        renderDecision("");
        renderTraces([]);
        renderNotes();
        return;
    }

    const last = state.history[state.history.length - 1];
    renderPerception(last.perception || {});
    renderDecision(last.decision || "");
    renderTraces(last.traces || []);
    renderNotes();
}

function renderAllTurns() {
    chatFeed.innerHTML = "";

    if (!state.history.length) {
        renderWelcome();
    } else {
        state.history.forEach((turn) => appendTurn(turn, false));
    }

    syncBrainPanel();
}

async function playReasoningAnimation(turn, pendingTurn) {
    const perception = turn.perception || {};
    const decision = turn.decision || "fallback_response";
    const traces = turn.traces || [];

    setPendingStage(pendingTurn, "Stage: perception");
    setStatus("Perceiving your message...");
    renderPerception({
        intent: "analyzing...",
        numbers: "pending",
        city: "pending",
        timestamp: new Date().toISOString().slice(0, 19),
    });
    renderDecision("thinking...");
    renderTraces(["Collecting context..."]);
    await sleep(ANIMATION.stageDelayMs);

    renderPerception(perception);
    await sleep(ANIMATION.stageDelayMs);

    setPendingStage(pendingTurn, "Stage: decision");
    setStatus("Choosing best action...");
    renderDecision(decision);
    await sleep(ANIMATION.stageDelayMs);

    setPendingStage(pendingTurn, "Stage: action");
    setStatus("Executing action...");
    await renderTraceProgress(traces);

    await finalizePendingTurn(pendingTurn, turn);
    pendingTurn.flowChip.classList.remove("pending");
    pendingTurn.flowChip.textContent = `Decision: ${decision}`;
}

async function sendMessage(text) {
    const message = text.trim();
    if (!message) {
        return;
    }

    if (chatFeed.querySelector(".welcome-card")) {
        chatFeed.innerHTML = "";
    }

    const pendingTurn = appendPendingTurn(message);
    setPendingStage(pendingTurn, "Stage: request");
    setStatus("Sending request...");
    renderPerception({
        intent: "queued",
        numbers: "-",
        city: "-",
        timestamp: new Date().toISOString().slice(0, 19),
    });
    renderDecision("waiting...");
    renderTraces(["Waiting for server response..."]);

    sendButton.disabled = true;

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ message }),
        });

        let payload;
        try {
            payload = await response.json();
        } catch (parseError) {
            throw new Error("Server returned an invalid response.");
        }

        if (!response.ok) {
            throw new Error(payload.error || "Request failed.");
        }

        if (!payload || typeof payload !== "object" || !payload.turn) {
            throw new Error("Malformed server response.");
        }

        const turn = payload.turn;
        state.notes = Array.isArray(payload.notes) ? payload.notes : state.notes;

        await playReasoningAnimation(turn, pendingTurn);

        state.history.push(turn);
        renderNotes();

        setStatus("Ready");
    } catch (error) {
        pendingTurn.assistantBubble.classList.remove("typing");

        if (pendingTurn.typingDots && pendingTurn.typingDots.parentNode) {
            pendingTurn.typingDots.parentNode.removeChild(pendingTurn.typingDots);
        }

        const errorText = document.createElement("span");
        const messageText = error instanceof Error ? error.message : "Something went wrong.";
        errorText.textContent = `I hit an error: ${messageText}`;
        pendingTurn.assistantBubble.appendChild(errorText);

        pendingTurn.flowChip.classList.remove("pending");
        pendingTurn.flowChip.textContent = "Decision: error";
        setStatus(messageText, true);
    } finally {
        sendButton.disabled = false;
        messageInput.focus();
        scrollChatToBottom();
    }
}

composer.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = messageInput.value;
    messageInput.value = "";
    await sendMessage(message);
});

chips.forEach((chip) => {
    chip.addEventListener("click", async () => {
        const text = chip.dataset.chip || "";
        messageInput.value = text;
        await sendMessage(text);
        messageInput.value = "";
    });
});

resetButton.addEventListener("click", async () => {
    setStatus("Resetting session...");

    try {
        const response = await fetch("/api/reset", {
            method: "POST",
        });

        if (!response.ok) {
            throw new Error("Failed to reset session.");
        }

        state.history = [];
        state.notes = [];
        renderAllTurns();
        setStatus("Session reset. Ready");
    } catch (error) {
        setStatus(error.message || "Could not reset session.", true);
    }
});

renderAllTurns();
messageInput.focus();
