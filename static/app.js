const form = document.querySelector("#promptForm");
const messages = document.querySelector("#messages");
const themeInput = document.querySelector("#themeInput");
const generateButton = document.querySelector("#generateButton");
const statusText = document.querySelector("#statusText");

const lengthInput = document.querySelector("#lengthInput");
const lengthValue = document.querySelector("#lengthValue");
const temperatureInput = document.querySelector("#temperatureInput");
const temperatureValue = document.querySelector("#temperatureValue");
const topKInput = document.querySelector("#topKInput");
const topKValue = document.querySelector("#topKValue");

function syncOutput(input, output) {
  output.value = input.value;
  input.addEventListener("input", () => {
    output.value = input.value;
  });
}

syncOutput(lengthInput, lengthValue);
syncOutput(temperatureInput, temperatureValue);
syncOutput(topKInput, topKValue);

function scrollToBottom() {
  messages.scrollTop = messages.scrollHeight;
}

function addMessage(role, content, isLyrics = false) {
  const article = document.createElement("article");
  article.className = `message ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "TOI" : "AI";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (isLyrics) {
    const pre = document.createElement("pre");
    pre.className = "lyrics";
    pre.textContent = content;
    bubble.appendChild(pre);
  } else {
    const p = document.createElement("p");
    p.textContent = content;
    bubble.appendChild(p);
  }

  article.appendChild(avatar);
  article.appendChild(bubble);
  messages.appendChild(article);
  scrollToBottom();
  return article;
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    statusText.textContent = data.ready ? "Mode entrainé" : "Mode demo";
    statusText.title = data.status || "";
  } catch {
    statusText.textContent = "API indisponible";
  }
}

async function generate(theme) {
  generateButton.disabled = true;
  generateButton.textContent = "En cours";
  const thinking = addMessage("assistant", "Generation...", false);

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        theme,
        max_new_chars: Number(lengthInput.value),
        temperature: Number(temperatureInput.value),
        top_k: Number(topKInput.value),
      }),
    });

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    const data = await res.json();
    thinking.remove();
    addMessage("assistant", data.lyrics, true);

    if (!data.model_ready) {
      const note = "Le modele n'est pas encore entraine. Lance prepare.py puis train.py pour remplacer ce mode demo.";
      addMessage("assistant", note, false).querySelector(".bubble").classList.add("notice");
    }
  } catch (err) {
    thinking.remove();
    addMessage("assistant", `Erreur: ${err.message}`, false);
  } finally {
    generateButton.disabled = false;
    generateButton.textContent = "Generer";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const theme = themeInput.value.trim();
  if (!theme) {
    return;
  }
  addMessage("user", theme, false);
  generate(theme);
});

document.querySelectorAll("[data-theme]").forEach((button) => {
  button.addEventListener("click", () => {
    themeInput.value = button.dataset.theme;
    themeInput.focus();
  });
});

loadStatus();
