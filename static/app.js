const messagesEl = document.getElementById("messages");
const welcomeEl = document.getElementById("welcome");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");

const fileInput = document.getElementById("file-input");
const uploadBtn = document.getElementById("upload-btn");
const dropzone = document.getElementById("dropzone");
const uploadStatus = document.getElementById("upload-status");

let history = [];
let busy = false;

function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
}

function addMessage(role, text) {
    if (welcomeEl) {
        welcomeEl.remove();
    }

    const row = document.createElement("div");
    row.className = "msg " + role;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    row.appendChild(bubble);
    messagesEl.appendChild(row);
    scrollToBottom();
    return bubble;
}

function addPending() {
    const bubble = addMessage("assistant", "");

    const dots = document.createElement("span");
    dots.className = "dots";
    for (let i = 0; i < 3; i += 1) {
        dots.appendChild(document.createElement("i"));
    }

    bubble.appendChild(dots);
    return bubble;
}

function addSources(bubble, sources) {
    if (!sources || sources.length === 0) {
        return;
    }

    const details = document.createElement("details");
    details.className = "sources";

    const summary = document.createElement("summary");
    const label = document.createElement("span");
    label.textContent = "Источники";

    const count = document.createElement("span");
    count.className = "count";
    count.textContent = sources.length;

    summary.appendChild(label);
    summary.appendChild(count);
    details.appendChild(summary);

    const list = document.createElement("div");
    list.className = "source-list";

    for (const source of sources) {
        const card = document.createElement("div");
        card.className = "source-card";

        const head = document.createElement("div");
        head.className = "source-head";

        const idEl = document.createElement("span");
        idEl.className = "source-id";
        idEl.textContent = source.id;

        const title = document.createElement("span");
        title.textContent = source.document + " · п. " + source.clause;

        head.appendChild(idEl);
        head.appendChild(title);

        const text = document.createElement("div");
        text.className = "source-text";
        text.textContent = source.text;

        card.appendChild(head);
        card.appendChild(text);
        list.appendChild(card);
    }

    details.appendChild(list);
    bubble.appendChild(details);
    scrollToBottom();
}

async function sendQuestion(question) {
    if (busy) {
        return;
    }

    busy = true;
    sendBtn.disabled = true;

    addMessage("user", question);
    const bubble = addPending();
    const requestHistory = history.slice(-8);

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({question: question, history: requestHistory}),
        });

        const data = await response.json();

        if (!response.ok) {
            bubble.classList.add("error");
            bubble.textContent = data.detail || "Ошибка сервера";
            return;
        }

        bubble.textContent = data.answer || "Пустой ответ";
        addSources(bubble, data.sources);

        history.push({role: "user", content: question});
        history.push({role: "assistant", content: data.answer});
    } catch (error) {
        bubble.classList.add("error");
        bubble.textContent = "Не удалось получить ответ: " + error.message;
    } finally {
        busy = false;
        sendBtn.disabled = false;
        inputEl.focus();
        scrollToBottom();
    }
}

formEl.addEventListener("submit", (event) => {
    event.preventDefault();

    const question = inputEl.value.trim();
    if (!question || busy) {
        return;
    }

    inputEl.value = "";
    sendQuestion(question);
});

for (const chip of document.querySelectorAll(".chip")) {
    chip.addEventListener("click", () => {
        sendQuestion(chip.dataset.question);
    });
}

/* Загрузка PDF */

function setUploadStatus(text, state) {
    uploadStatus.textContent = text;
    if (state) {
        dropzone.dataset.state = state;
    } else {
        delete dropzone.dataset.state;
    }
}

async function uploadFiles(files) {
    if (!files || files.length === 0) {
        return;
    }

    const formData = new FormData();
    for (const file of files) {
        formData.append("files", file);
    }

    dropzone.classList.add("busy");
    setUploadStatus("Загружаю и индексирую…");

    try {
        const response = await fetch("/upload", {
            method: "POST",
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) {
            setUploadStatus(data.detail || "Ошибка загрузки", "error");
        } else {
            setUploadStatus(
                "Готово: " + data.files.join(", ") + " · чанков: " + data.chunks,
                "success"
            );
        }
    } catch (error) {
        setUploadStatus("Ошибка загрузки: " + error.message, "error");
    } finally {
        dropzone.classList.remove("busy");
    }
}

uploadBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
    uploadFiles(fileInput.files);
    fileInput.value = "";
});

dropzone.addEventListener("click", () => {
    if (!dropzone.classList.contains("busy")) {
        fileInput.click();
    }
});

dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");

    if (!dropzone.classList.contains("busy")) {
        uploadFiles(event.dataTransfer.files);
    }
});

window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());
