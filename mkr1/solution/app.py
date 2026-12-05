"""Вебінтерфейс «Чек → таблиця витрат» на Gradio.

У Colab запускається з receipts_app.ipynb. Локально без GPU (перевірка інтерфейсу):
    python app.py --mock
"""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd

from image_prep import cropped
from receipts import (
    CATEGORIES,
    CategoryMemory,
    count_edits,
    find_duplicate,
    log_run,
    normalize_date,
    read_rows,
    receipt_warnings,
    recognize,
    row_warning,
    save_receipt,
    to_number,
    total_matches,
)

COLUMNS = ["Назва", "К-сть", "Сума, €", "Категорія", "Увага"]
CHART_COLUMNS = ["Категорія", "Сума, €"]


def items_to_frame(items):
    rows = [
        [
            item["name"],
            f'{item["qty"]:g}' if item["qty"] is not None else "",
            "" if item["sum"] is None else f'{item["sum"]:.2f}',
            item["category"],
            row_warning(item),
        ]
        for item in items
    ]
    return pd.DataFrame(rows or [["", "", "", "", ""]], columns=COLUMNS)


def full_category(text):
    """Дозволяє вписати початок назви категорії: «мол» → «Молочне та яйця»."""
    typed = text.strip().lower()
    found = [category for category in CATEGORIES if category.lower().startswith(typed)]
    return found[0] if typed and len(found) == 1 else None


def frame_to_items(frame):
    """Рядки таблиці → позиції; порожні рядки (без назви й суми) відкидаються."""
    items, errors = [], []
    for number, row in enumerate(frame.fillna("").astype(str).values.tolist(), start=1):
        name, qty, amount, category = (cell.strip() for cell in row[:4])
        if not name and not amount:
            continue
        item = {
            "name": name,
            "qty": to_number(qty) if qty else 1.0,
            "sum": to_number(amount),
            "category": full_category(category),
        }
        if not name:
            errors.append(f"Рядок {number}: немає назви.")
        if item["sum"] is None:
            errors.append(f"Рядок {number}: немає суми.")
        if item["category"] is None:
            errors.append(f"Рядок {number}: невідома категорія «{category}».")
        items.append(item)
    return items, errors


def check_text(frame, total_text):
    """Живий результат перевірки: чи сходиться сума рядків із сумою чека."""
    amounts = [to_number(value) or 0.0 for value in frame.fillna("")["Сума, €"]]
    total = to_number(total_text)
    if total is None:
        return f"Сума рядків: **{sum(amounts):.2f}** €. Впишіть суму чека, щоб перевірити."
    difference = sum(amounts) - total
    if total_matches([{"sum": value} for value in amounts], total):
        return f"✅ Сума рядків **{sum(amounts):.2f}** € збігається з сумою чека."
    return f"⚠️ Сума рядків **{sum(amounts):.2f}** €, різниця з чеком **{difference:+.2f}** €."


def summary(data_dir):
    rows = read_rows(Path(data_dir) / "ledger.csv")
    if not rows:
        empty = pd.DataFrame(columns=CHART_COLUMNS)
        return "Ще немає збережених чеків.", empty, empty
    data = pd.DataFrame(rows)
    data["sum"] = data["sum"].astype(float)
    data["Місяць"] = data["date"].str[:7]
    pivot = (
        data.pivot_table(index="category", columns="Місяць", values="sum", aggfunc="sum", fill_value=0)
        .round(2)
        .reset_index()
        .rename(columns={"category": "Категорія"})
    )
    chart = (
        data.groupby("category", as_index=False)["sum"].sum().sort_values("sum", ascending=False)
    )
    chart.columns = CHART_COLUMNS
    text = (
        f"Чеків: **{data['receipt_id'].nunique()}**, позицій: **{len(data)}**, "
        f"разом **{data['sum'].sum():.2f}** €."
    )
    return text, pivot, chart


def build_app(extractor, data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    memory = CategoryMemory(data_dir / "category_memory.json")

    def read_photo(path):
        if not path:
            return None, "", "", "", items_to_frame([]), "", None
        started = time.time()
        context = {
            "receipt_id": hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12],
            "file": Path(path).name,
            "started": started,
            "model_seconds": None,
            "items": [],
            "header": ("", "", None),
            "total_ok": False,
        }
        try:
            view = cropped(path)  # великий чек замість кадру з тканиною навколо
            receipt, _, context["model_seconds"], error = recognize(extractor, path)
        except Exception as error:  # модель не має «ронити» інтерфейс
            if "out of memory" in str(error).lower():
                import torch

                torch.cuda.empty_cache()
                message = "❌ Не вистачило памʼяті GPU. Спробуйте ще раз або перезапустіть середовище."
            else:
                message = f"❌ Помилка моделі ({type(error).__name__}). Таблицю можна заповнити вручну."
            return context, "", "", "", items_to_frame([]), message, path
        if receipt is None:
            message = f"❌ Не вдалося розібрати відповідь: {error}. Спробуйте чіткіше фото або заповніть таблицю вручну."
            return context, "", "", "", items_to_frame([]), message, view

        memory.apply(receipt["items"])
        context["items"] = receipt["items"]
        context["header"] = (receipt["date"], receipt["store"], receipt["total"])
        context["total_ok"] = total_matches(receipt["items"], receipt["total"])
        total = "" if receipt["total"] is None else f'{receipt["total"]:.2f}'
        warnings = receipt_warnings(receipt)
        if find_duplicate(data_dir, context["receipt_id"], receipt):
            warnings.append("Чек із такою датою й сумою вже збережено: перевірте, чи це не друге фото того самого.")
        message = f"Розпізнано {len(receipt['items'])} позицій за {context['model_seconds']:.0f} с. Звірте з фото."
        if warnings:
            message += "\n\n" + "\n".join(f"- ⚠️ {warning}" for warning in warnings)
        return context, receipt["date"], receipt["store"], total, items_to_frame(receipt["items"]), message, view

    def save(context, date, store, total_text, frame):
        if not context:
            raise gr.Error("Спочатку завантажте фото чека.")
        items, errors = frame_to_items(frame)
        if not normalize_date(date):
            errors.append("Дата потрібна у форматі РРРР-ММ-ДД або ДД.ММ.РРРР.")
        if not items:
            errors.append("У таблиці немає жодної позиції.")
        if errors:
            raise gr.Error(" ".join(errors[:5]))

        total = to_number(total_text)
        header = {"date": normalize_date(date), "store": store.strip()}
        save_receipt(data_dir, context["receipt_id"], header, items)
        memory.remember(items)

        edits = count_edits(context["items"], items)
        old_date, old_store, old_total = context["header"]
        header_edited = sum(
            [header["date"] != old_date, header["store"] != old_store, total != old_total]
        )
        log_run(
            data_dir,
            {
                "receipt_id": context["receipt_id"],
                "file": context["file"],
                "model": getattr(extractor, "name", "?"),
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "model_seconds": ""
                if context["model_seconds"] is None
                else round(context["model_seconds"], 1),
                "total_seconds": round(time.time() - context["started"], 1),
                "items_model": len(context["items"]),
                "items_saved": len(items),
                **edits,
                "header_edited": header_edited,
                "total_ok_model": int(context["total_ok"]),
                "total_ok_saved": int(total_matches(items, total)),
            },
        )
        return f"💾 Збережено: {len(items)} позицій. Можна завантажувати наступний чек."

    with gr.Blocks(title="Чек → витрати", analytics_enabled=False) as app:
        gr.Markdown("## Чек → таблиця витрат")
        context = gr.State(None)
        with gr.Tab("Новий чек"):
            with gr.Row():
                with gr.Column(scale=2):
                    photo = gr.Image(type="filepath", sources=["upload"], label="Фото чека", height=720)
                with gr.Column(scale=3):
                    status = gr.Markdown("Завантажте фото: розпізнавання почнеться саме.")
                    with gr.Row():
                        date = gr.Textbox(label="Дата")
                        store = gr.Textbox(label="Магазин")
                        total = gr.Textbox(label="Сума чека, €")
                    table = gr.Dataframe(
                        value=items_to_frame([]),
                        headers=COLUMNS,
                        datatype=["str"] * len(COLUMNS),
                        interactive=True,
                        wrap=True,
                        column_widths=["32%", "11%", "17%", "27%", "13%"],
                        label="Позиції (клацніть клітинку, щоб виправити)",
                    )
                    check = gr.Markdown()
                    save_button = gr.Button("Зберегти чек", variant="primary")
                    saved = gr.Markdown()
                    gr.Markdown(
                        "Категорії (досить вписати початок): " + "; ".join(CATEGORIES)
                        + ".\n\nЩоб прибрати рядок, очистіть назву й суму. Модель помиляється: "
                        "звіряйте таблицю з фото перед збереженням."
                    )
        with gr.Tab("Мої витрати") as report_tab:
            totals = gr.Markdown()
            pivot = gr.Dataframe(label="Категорії по місяцях, €", interactive=False)
            chart = gr.BarPlot(
                x=CHART_COLUMNS[0], y=CHART_COLUMNS[1], title="Витрати за категоріями",
                x_label_angle=-35, height=420, sort="-y", y_lim=[0, None],
            )
            download = gr.DownloadButton("Завантажити ledger.csv")

        photo.upload(read_photo, photo, [context, date, store, total, table, status, photo]).then(
            lambda: "", None, saved
        )
        for component in (table, total):
            component.change(check_text, [table, total], check)
        save_button.click(save, [context, date, store, total, table], saved)
        report_tab.select(lambda: summary(data_dir), None, [totals, pivot, chart])
        report_tab.select(
            lambda: str(data_dir / "ledger.csv") if (data_dir / "ledger.csv").exists() else None,
            None,
            download,
        )
    return app


class MockExtractor:
    """Замість моделі повертає вигаданий чек — лише для перевірки інтерфейсу."""

    name = "mock"

    def __call__(self, path, flip=False):
        time.sleep(1)
        answer = {
            "store": "Testmarkt",
            "date": "2026-01-15",
            "total": 118.40,
            "items": [
                {"name": "Молоко 2,5% 900г", "qty": 2, "price": 42.5, "sum": 85.0, "discount": 10.0, "category": CATEGORIES[0]},
                {"name": "Хліб білий нарізний", "qty": 1, "price": 28.9, "sum": 28.9, "discount": 0, "category": CATEGORIES[3]},
                {"name": "Банани", "qty": 0.5, "price": 69.0, "sum": 34.5, "discount": 0, "category": "фрукти"},
            ],
        }
        return json.dumps(answer, ensure_ascii=False), 1.0


def main():
    parser = argparse.ArgumentParser(description="Чек → таблиця витрат")
    parser.add_argument("--mock", action="store_true", help="без моделі, для перевірки інтерфейсу")
    parser.add_argument("--data-dir", default="data", help="куди писати ledger.csv і runs.csv")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.mock:
        extractor = MockExtractor()
    else:
        from model import VisionExtractor

        extractor = VisionExtractor()
    build_app(extractor, args.data_dir).launch(server_port=args.port, max_file_size="20mb")


if __name__ == "__main__":
    main()
