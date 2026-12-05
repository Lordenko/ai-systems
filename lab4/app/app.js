// Інтерфейс: збирає конспект, показує картки під час генерації, режим повторення й експорт.
import { DEFAULTS, generateCards, toTsv } from "./cards.js";

const $ = (id) => document.getElementById(id);
let cards = [];
let controller = null;
let queue = [], flipped = false, total = 0;

function updateCharCount() {
  const length = $("notes").value.trim().length;
  $("chars").textContent = `${length} / ${DEFAULTS.maxNotesChars} символів`;
  $("chars").classList.toggle("bad", length > DEFAULTS.maxNotesChars);
}

function setBusy(busy) {
  $("generate").hidden = busy;
  $("stop").hidden = !busy;
  $("status").hidden = !busy;
  $("study").disabled = busy; // черга повторення має містити всі картки
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function element(tag, text, className) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

// Текст моделі вставляємо лише через textContent: відповідь моделі — це дані, а не HTML
function renderCard(card) {
  const item = document.createElement("li");
  item.append(element("p", card.question, "question"), element("p", card.answer, "answer"));
  const source = element("p", card.quote ? `«${card.quote}»` : "без цитати", "quote");
  const problems = [];
  if (!card.grounded) problems.push("цитати немає в конспекті");
  if (!card.numbersOk) problems.push("число не збігається з конспектом");
  const badge = element("span", problems.length ? `перевірте: ${problems.join(", ")}` : "є в конспекті",
    problems.length ? "badge warn" : "badge ok");
  const remove = element("button", "Видалити", "remove");
  remove.addEventListener("click", () => {
    cards = cards.filter((c) => c !== card);
    item.remove();
    updateTitle();
  });
  const footer = element("div", "", "card-footer");
  footer.append(badge, remove);
  item.append(source, footer);
  $("cards").append(item);
}

function updateTitle() {
  $("result-title").textContent = `Картки (${cards.length})`;
}

async function generate() {
  showError("");
  $("warnings").replaceChildren();
  $("cards").replaceChildren();
  $("study-section").hidden = true;
  cards = [];
  controller = new AbortController();
  setBusy(true);
  const started = Date.now();
  let stage = "Модель читає конспект…";
  const timer = setInterval(() => {
    const seconds = Math.round((Date.now() - started) / 1000);
    const hint = !cards.length && seconds > 15 ? " Перший запит ще завантажує модель у памʼять — це до 2–3 хвилин." : "";
    $("status-text").textContent = `${stage} ${seconds} с, карток: ${cards.length}.${hint}`;
  }, 500);
  $("status-text").textContent = stage;

  try {
    const result = await generateCards({
      notes: $("notes").value,
      count: Number($("count").value),
      config: { baseUrl: $("baseUrl").value.trim(), model: $("model").value.trim() },
      signal: controller.signal,
      onStatus: (text) => { stage = text; },
      onCard: (card) => {
        cards.push(card);
        $("result").hidden = false;
        renderCard(card);
        updateTitle();
      },
    });
    const messages = [...result.warnings, `Готово за ${result.seconds.toFixed(1)} с.`];
    $("warnings").replaceChildren(...messages.map((m) => element("li", m)));
    if (!result.cards.length) {
      showError("Модель не знайшла в цьому тексті навчального матеріалу для карток.");
    }
  } catch (error) {
    showError(error.message);
    if (error.kind !== "aborted") console.error(error);
  } finally {
    clearInterval(timer);
    setBusy(false);
    $("result").hidden = !cards.length;
  }
}

function showFlashcard() {
  if (!queue.length) {
    $("flashcard").textContent = "Усі картки вивчено 🎉";
    $("progress").textContent = `${total} з ${total}`;
    return;
  }
  const card = queue[0];
  $("flashcard").textContent = flipped ? card.answer : card.question;
  $("flashcard").classList.toggle("flipped", flipped);
  $("progress").textContent = `Вивчено ${total - queue.length} з ${total} · ${flipped ? "відповідь" : "питання"}`;
}

function startStudy() {
  if (!cards.length) return;
  queue = [...cards];
  total = queue.length;
  flipped = false;
  $("result").hidden = true;
  $("input-section").hidden = true;
  $("warnings").hidden = true;
  showError("");
  $("study-section").hidden = false;
  showFlashcard();
}

function answer(known) {
  if (!queue.length) return;
  const card = queue.shift();
  if (!known) queue.push(card);
  flipped = false;
  showFlashcard();
}

function flip() {
  if (!queue.length) return;
  flipped = !flipped;
  showFlashcard();
}

function download(name, content, type) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], { type }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

$("generate").addEventListener("click", generate);
$("stop").addEventListener("click", () => controller?.abort());
$("notes").addEventListener("input", updateCharCount);
$("file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 200_000) return showError("Файл завеликий: потрібен текстовий конспект до 200 КБ.");
  showError("");
  $("notes").value = await file.text();
  updateCharCount();
});
$("study").addEventListener("click", startStudy);
$("flashcard").addEventListener("click", flip);
$("again").addEventListener("click", () => answer(false));
$("known").addEventListener("click", () => answer(true));
$("exit-study").addEventListener("click", () => {
  $("study-section").hidden = true;
  $("input-section").hidden = false;
  $("warnings").hidden = false;
  $("result").hidden = false;
});
document.addEventListener("keydown", (event) => {
  if ($("study-section").hidden) return;
  if (event.code === "Space") { event.preventDefault(); flip(); }
  if (event.key === "1") answer(false);
  if (event.key === "2") answer(true);
});
$("export-tsv").addEventListener("click", () => download("cards.tsv", toTsv(cards), "text/tab-separated-values"));
$("export-json").addEventListener("click", () => download("cards.json", JSON.stringify(cards, null, 2), "application/json"));
updateCharCount();
