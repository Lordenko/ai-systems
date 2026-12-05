"""Логіка обліку витрат: промпт, розбір відповіді моделі, перевірки, порівняння, журнали.

Модуль не залежить від torch і Gradio, тому тестується на будь-якому компʼютері.
"""

import csv
import json
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

CATEGORIES = json.loads(
    (Path(__file__).parent / "categories.json").read_text(encoding="utf-8")
)
OTHER = "Інше"
TOTAL_TOLERANCE = 0.005  # у Німеччині чеки не округлюють
LINE_TOLERANCE = 0.05
DEPOSIT = next(category for category in CATEGORIES if "Pfand" in category)

# що належить до кожної категорії: без пояснень модель вагалася навіть щодо тостового хліба
CATEGORY_HINTS = [
    "молоко, сир, йогурт, масло, яйця",
    "мʼясо, фарш, ковбаси, шинка, риба",
    "свіжі овочі й фрукти",
    "хліб, тостовий хліб, булочки",
    "рис, крупи, макарони, спеції та трави, соуси, томатна паста, консерви",
    "печиво, шоколад, солодкі пасти, чипси",
    "вода, соки, лимонади, енергетики, чай, кава та кавові напої",
    "пиво, вино, міцні напої, сигарети",
    "готові страви, піца, заморожені овочеві суміші й напівфабрикати",
    "мийні засоби, таблетки для посудомийки, папір, косметика",
    "лише рядки Pfand і Leergut",
    "сумки й пакети та все, що не підходить вище",
]
assert len(CATEGORY_HINTS) == len(CATEGORIES)

PROMPT = """На фото — касовий чек із магазину в Німеччині, суми в євро. Перепиши з нього дані.

Поверни лише JSON без пояснень:
{"store": "назва мережі", "date": "РРРР-ММ-ДД", "total": 0.00,
 "items": [{"name": "назва", "qty": 1, "price": 0.00, "sum": 0.00, "discount": 0.00, "category": "категорія"}]}

Правила:
- items — усі товари чека по порядку, жодного не пропускай і не вигадуй; однакові рядки чека лишай окремими позиціями.
- name — назва, як надрукована, без артикулу на початку.
- qty — кількість або вага в кг; price — ціна за одиницю. Рядок «2 Stk x 1,69», «6 x» чи «2 * 1,89» — це кількість і ціна сусіднього товару, а не окремий товар.
- sum — вартість рядка, як надрукована в правому стовпці, разом зі знаком.
- Pfand (застава за тару) — окрема позиція. Leergut і повернення тари мають відʼємну суму.
- Кожна сума належить назві на тому самому рядку. На зімʼятому чи нахиленому чеку не зсувай суми на сусідні назви: спершу знайди пару «назва — сума», тоді переходь далі.
- discount — знижка саме на цю позицію додатним числом, 0 якщо її немає. Рядок «Rabatt» не є товаром: це знижка на товар над ним.
- total — сума до сплати (SUMME, Zu zahlen, ALDI PREIS). Це не податки (Netto, MwSt, Brutto) і не дані картки.
- date — дата покупки; у чеку вона у форматі ДД.ММ.РР.
- Якщо чогось не видно, постав null. Числа пиши з крапкою.
- category — назва однієї з категорій, дослівно:
""" + "\n".join(
    f"  {category} — {hint}" for category, hint in zip(CATEGORIES, CATEGORY_HINTS)
)


def to_number(value):
    """Перетворює «1 234,50», «45.90 А» тощо на float; None, якщо числа немає."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return None if value != value else float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(" ", "").replace(",", "."))
    return float(match.group()) if match else None


def normalize_date(value):
    """Повертає дату у форматі РРРР-ММ-ДД або порожній рядок."""
    parts = str(value or "").split()
    text = parts[0].rstrip(",") if parts else ""
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%y"):
        try:
            return datetime.strptime(text[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _load_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _salvage(text):
    """Витягує завершені позиції з обрізаної або зіпсованої відповіді."""
    items = []
    for chunk in re.findall(r"\{[^{}]*\}", text):
        try:
            item = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if "name" in item:
            items.append(item)
    head = {}
    for key in ("store", "date", "total"):
        match = re.search(rf'"{key}"\s*:\s*("(?:[^"\\]|\\.)*"|-?[\d.]+)', text)
        if match:
            head[key] = json.loads(match.group(1))
    return {**head, "items": items} if items else None


def parse_output(text):
    """Відповідь моделі → чек. Кидає ValueError, якщо позицій дістати не вдалося."""
    data = _load_json(text)
    truncated = False
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        data, truncated = _salvage(text), True
    if data is None:
        raise ValueError("у відповіді моделі немає списку товарів")

    items = []
    for raw in data["items"]:
        if not isinstance(raw, dict):
            continue
        # артикул на початку назви (Aldi) нічого не означає для покупця
        name = re.sub(r"^\d{5,}\s+", "", str(raw.get("name") or "").strip())
        line = to_number(raw.get("sum"))
        discount = abs(to_number(raw.get("discount")) or 0.0)
        qty = to_number(raw.get("qty"))
        price = to_number(raw.get("price"))
        if not name and line is None:
            continue
        category = str(raw.get("category") or "").strip()
        items.append(
            {
                "name": name,
                "qty": 1.0 if qty is None else qty,
                "price": price,
                "line": line,
                "discount": discount,
                # у таблицю йде те, що реально заплачено за позицію
                "sum": None if line is None else round(line - discount, 2),
                "category": category if category in CATEGORIES else OTHER,
            }
        )
    if not items:
        raise ValueError("модель не знайшла жодного товару")

    return {
        "store": str(data.get("store") or "").strip(),
        "date": normalize_date(data.get("date")),
        "total": to_number(data.get("total")),
        "items": items,
        "truncated": truncated,
    }


def total_difference(items, total):
    """Сума позицій мінус сума чека; None, якщо суми чека немає."""
    if total is None:
        return None
    return round(sum(item["sum"] or 0.0 for item in items) - total, 2)


def total_matches(items, total):
    difference = total_difference(items, total)
    return difference is not None and abs(difference) <= TOTAL_TOLERANCE + 1e-9


def row_warning(item):
    """Коротке пояснення, чому рядок варто звірити з фото."""
    if item.get("sum") is None:
        return "немає суми"
    if item["sum"] == 0:
        return "нульова сума"
    if item["sum"] < 0 and item.get("category") != DEPOSIT:
        return "відʼємна сума"
    price, line, qty = item.get("price"), item.get("line"), item.get("qty")
    if price is not None and line is not None and qty is not None:
        if abs(price * qty - line) > LINE_TOLERANCE:
            return "ціна × к-сть ≠ сума"
    return ""


def receipt_warnings(receipt):
    warnings = []
    if receipt.get("truncated"):
        warnings.append("Відповідь моделі обрізана або пошкоджена: перевірте, чи всі товари на місці.")
    if receipt["total"] is None:
        warnings.append("Не знайдено суму чека: впишіть її, щоб спрацювала перевірка.")
    elif not total_matches(receipt["items"], receipt["total"]):
        difference = total_difference(receipt["items"], receipt["total"])
        warnings.append(f"Сума позицій відрізняється від суми чека на {difference:+.2f} €.")
    if not receipt["date"]:
        warnings.append("Не розпізнано дату.")
    return warnings


def recognize(extractor, path):
    """Розпізнає фото: (чек або None, відповідь моделі, секунди, опис помилки).

    Чек, що лежав боком, міг бути повернутий не в той бік: якщо суми не сходяться,
    пробуємо другий поворот і беремо його лише тоді, коли він кращий.
    """
    def attempt(**options):
        answer, seconds = extractor(path, **options)
        try:
            return parse_output(answer), answer, seconds, ""
        except ValueError as error:
            return None, answer, seconds, str(error)

    def passes(receipt):
        return receipt is not None and total_matches(receipt["items"], receipt["total"])

    first = attempt()
    sideways = getattr(extractor, "is_sideways", None)
    if passes(first[0]) or sideways is None or not sideways(path):
        return first
    second = attempt(flip=True)
    seconds = first[2] + second[2]
    best = second if passes(second[0]) or (first[0] is None and second[0] is not None) else first
    return best[0], best[1], seconds, best[3]


def find_duplicate(data_dir, receipt_id, receipt):
    """Той самий чек, сфотографований удруге: збігаються дата й сума, а фото інше."""
    totals = {}
    for row in read_rows(Path(data_dir) / "ledger.csv"):
        key = (row["receipt_id"], row["date"])
        totals[key] = totals.get(key, 0.0) + (to_number(row["sum"]) or 0.0)
    for (other, date), total in totals.items():
        if other != receipt_id and date and date == receipt["date"] and receipt["total"] is not None:
            if abs(total - receipt["total"]) <= TOTAL_TOLERANCE:
                return other
    return None


def name_key(name):
    return " ".join(str(name).lower().split())


def similarity(first, second):
    return SequenceMatcher(None, name_key(first), name_key(second)).ratio()


def match_by_sum(predicted, reference):
    """Пари (i, j) позицій з однаковою сумою; серед кандидатів — найближча назва."""
    candidates = []
    for i, pred in enumerate(predicted):
        for j, ref in enumerate(reference):
            if pred["sum"] is None or ref["sum"] is None:
                continue
            if abs(pred["sum"] - ref["sum"]) < 0.005:
                candidates.append((similarity(pred["name"], ref["name"]), i, j))
    pairs, used_pred, used_ref = [], set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in used_pred and j not in used_ref:
            pairs.append((i, j))
            used_pred.add(i)
            used_ref.add(j)
    return pairs


def same_product(first, second):
    """Чи це назва того самого товару: схожа або одна є частиною іншої."""
    first, second = name_key(first), name_key(second)
    return bool(first and second) and (
        first in second or second in first or similarity(first, second) >= 0.6
    )


def match_items(predicted, reference):
    """Пари позицій, де збігаються і сума, і назва: сума сама по собі не ловить зсув рядків."""
    return [
        (i, j)
        for i, j in match_by_sum(predicted, reference)
        if same_product(predicted[i]["name"], reference[j]["name"])
    ]


def _same(first, second):
    if isinstance(first, float) or isinstance(second, float):
        if first is None or second is None:
            return first is None and second is None
        return abs(first - second) < 0.005
    return str(first).strip() == str(second).strip()


def count_edits(before, after):
    """Скільки ручних виправлень людина зробила в таблиці моделі."""
    fields = ("name", "qty", "sum", "category")
    candidates = []
    for i, old in enumerate(before):
        for j, new in enumerate(after):
            score = similarity(old["name"], new["name"])
            if old["sum"] is not None and new["sum"] is not None and _same(old["sum"], new["sum"]):
                score += 0.5
            if score >= 0.5:
                candidates.append((score, -abs(i - j), i, j))
    pairs, used_old, used_new = [], set(), set()
    for _, _, i, j in sorted(candidates, reverse=True):
        if i not in used_old and j not in used_new:
            pairs.append((i, j))
            used_old.add(i)
            used_new.add(j)
    cells = sum(
        not _same(before[i][field], after[j][field]) for i, j in pairs for field in fields
    )
    return {
        "cells_edited": cells,
        "rows_added": len(after) - len(pairs),
        "rows_deleted": len(before) - len(pairs),
    }


class CategoryMemory:
    """Памʼятає категорії, які людина підтвердила: наступного разу вони мають пріоритет."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = (
            json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        )

    def apply(self, items):
        for item in items:
            known = self.data.get(name_key(item["name"]))
            if known in CATEGORIES:
                item["category"] = known

    def remember(self, items):
        for item in items:
            if item["name"]:
                self.data[name_key(item["name"])] = item["category"]
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8"
        )


LEDGER_FIELDS = ["receipt_id", "date", "store", "name", "qty", "sum", "category"]
RUN_FIELDS = [
    "receipt_id", "file", "model", "saved_at", "model_seconds", "total_seconds",
    "items_model", "items_saved", "cells_edited", "rows_added", "rows_deleted",
    "header_edited", "total_ok_model", "total_ok_saved",
]


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, fields, rows):
    # utf-8-sig, щоб Excel правильно відкривав кирилицю
    with Path(path).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_receipt(data_dir, receipt_id, header, items):
    """Додає чек у ledger.csv; повторне збереження того самого фото замінює записи."""
    path = Path(data_dir) / "ledger.csv"
    rows = [row for row in read_rows(path) if row["receipt_id"] != receipt_id]
    for item in items:
        rows.append(
            {
                "receipt_id": receipt_id,
                "date": header["date"],
                "store": header["store"],
                "name": item["name"],
                "qty": item["qty"],
                "sum": item["sum"],
                "category": item["category"],
            }
        )
    write_rows(path, LEDGER_FIELDS, rows)


def log_run(data_dir, record):
    path = Path(data_dir) / "runs.csv"
    write_rows(path, RUN_FIELDS, read_rows(path) + [record])
