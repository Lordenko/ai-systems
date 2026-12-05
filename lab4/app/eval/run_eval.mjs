// Перевірка якості на 10 фіксованих промптах (конспектах) — тими самими умовами для кожної моделі.
// Запуск: node eval/run_eval.mjs <назва моделі в Ollama> <мітка>
// Результат: eval/results_<мітка>.md (відповіді моделі) і eval/results_<мітка>.json (метрики).
import { readFileSync, writeFileSync } from "node:fs";
import { generateCards } from "../cards.js";

const [model, label] = process.argv.slice(2);
if (!model || !label) {
  console.error("Використання: node eval/run_eval.mjs <модель> <мітка>");
  process.exit(1);
}
const here = (name) => new URL(name, import.meta.url);
const prompts = JSON.parse(readFileSync(here("./prompts.json"), "utf-8"));
// temperature 0 — щоб порівнювати моделі, а не випадковість
const config = { model, temperature: 0 };

await generateCards({ notes: prompts[0].notes, count: 1, config }); // прогрів: завантаження моделі

const rows = [];
let report = `# Відповіді моделі \`${model}\` (${label}) на 10 промптів\n`;
for (const prompt of prompts) {
  let cards = [], warnings = [], seconds = 0, tokens = 0, error = "";
  try {
    ({ cards, warnings, seconds, tokens } = await generateCards({ notes: prompt.notes, count: prompt.count, config }));
  } catch (e) {
    error = `${e.kind}: ${e.message}`;
  }
  // чи згадано очікуваний факт хоч в одному питанні або відповіді
  const unify = (s) => s.replace(/[ʼ’]/g, "'");
  const answers = unify(cards.map((c) => `${c.question} ${c.answer}`).join(" "));
  const covered = prompt.facts.filter((f) => new RegExp(unify(f), "iu").test(answers));
  const row = {
    id: prompt.id, title: prompt.title, requested: prompt.count, cards: cards.length,
    grounded: cards.filter((c) => c.grounded).length, factsCovered: covered.length, factsTotal: prompt.facts.length,
    seconds: Number(seconds.toFixed(1)), tokens, error,
  };
  rows.push(row);
  console.log(`${prompt.id}. ${prompt.title}: карток ${row.cards}/${row.requested}, цитати ${row.grounded}/${row.cards}, ` +
    `факти ${row.factsCovered}/${row.factsTotal}, ${row.seconds} с ${error}`);

  report += `\n## ${prompt.id}. ${prompt.title}\n\n> ${prompt.notes.replace(/\n/g, "\n> ")}\n\n`;
  report += error ? `**Помилка:** ${error}\n` : cards.map((c, i) =>
    `${i + 1}. **${c.question}**<br>${c.answer}<br><sub>цитата${c.grounded ? "" : " (немає в конспекті!)"}: ${c.quote}</sub>`
  ).join("\n") + "\n";
  if (warnings.length) report += `\n_${warnings.join(" ")}_\n`;
}

const sum = (key) => rows.reduce((total, r) => total + r[key], 0);
const totals = {
  model, label, cards: sum("cards"), requested: sum("requested"), grounded: sum("grounded"),
  factsCovered: sum("factsCovered"), factsTotal: sum("factsTotal"), seconds: Number(sum("seconds").toFixed(1)),
  tokens: sum("tokens"), errors: rows.filter((r) => r.error).length,
};
report += `\n## Підсумок\n\n| Показник | Значення |\n|---|---|\n` +
  `| Карток (отримано / замовлено) | ${totals.cards} / ${totals.requested} |\n` +
  `| Карток з цитатою, що є в конспекті | ${totals.grounded} / ${totals.cards} |\n` +
  `| Очікуваних фактів охоплено | ${totals.factsCovered} / ${totals.factsTotal} |\n` +
  `| Час на всі 10 промптів, с | ${totals.seconds} |\n` +
  `| Згенеровано токенів | ${totals.tokens} |\n` +
  `| Помилок | ${totals.errors} |\n`;
writeFileSync(here(`./results_${label}.md`), report, "utf-8");
writeFileSync(here(`./results_${label}.json`), JSON.stringify({ totals, rows }, null, 2), "utf-8");
console.log(totals);
