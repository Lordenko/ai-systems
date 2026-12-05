"""Вимірювання: пакетне розпізнавання фото та порівняння з ручним еталоном."""

import json
from pathlib import Path

import pandas as pd

from receipts import match_by_sum, match_items, read_rows, recognize, to_number, total_matches

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def list_photos(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def run_batch(extractor, paths, output_path=None):
    """Розпізнає фото без участі людини; повертає {файл: результат} і пише JSON."""
    predictions = {}
    for number, path in enumerate(paths, start=1):
        receipt, answer, seconds, error = recognize(extractor, path)
        predictions[path.name] = {
            "seconds": round(seconds, 1),
            "receipt": receipt,
            "error": error,
            "answer": answer,
        }
        found = 0 if receipt is None else len(receipt["items"])
        print(f"{number}/{len(paths)} {path.name}: {found} позицій, {seconds:.1f} с {error}")
        if output_path:  # зберігаємо після кожного фото: сесія Colab може обірватися
            Path(output_path).write_text(
                json.dumps(predictions, ensure_ascii=False, indent=1), encoding="utf-8"
            )
    return predictions


def check_rate(predictions):
    """Метрика без еталона: частка чеків, де сума позицій сходиться з сумою чека."""
    passed = [
        p["receipt"] is not None and total_matches(p["receipt"]["items"], p["receipt"]["total"])
        for p in predictions.values()
    ]
    return sum(passed) / len(passed) if passed else 0.0


def score(predictions, reference):
    """Таблиця по чеках: сирий результат моделі (без виправлень) проти ручного еталона."""
    rows = []
    for name, truth in reference.items():
        if name not in predictions:
            continue
        receipt = predictions[name]["receipt"] or {"items": [], "total": None}
        ref_items = [
            {**item, "sum": to_number(item["sum"])} for item in truth["items"]
        ]
        pairs = match_items(receipt["items"], ref_items)
        rows.append(
            {
                "файл": name,
                "позицій_еталон": len(ref_items),
                "позицій_модель": len(receipt["items"]),
                "сума_знайдена": len(match_by_sum(receipt["items"], ref_items)),
                "вірні_назва_й_сума": len(pairs),
                "категорія_збіглася": sum(
                    receipt["items"][i]["category"] == ref_items[j]["category"] for i, j in pairs
                ),
                "сума_чека_вірна": receipt["total"] is not None
                and abs(receipt["total"] - truth["total"]) < 0.005,
                "перевірка_суми_пройдена": total_matches(receipt["items"], receipt["total"]),
                "секунд_моделі": predictions[name]["seconds"],
            }
        )
    return pd.DataFrame(rows)


def aggregate(table):
    """Зведені метрики по всіх чеках таблиці score()."""
    reference, predicted = table["позицій_еталон"].sum(), table["позицій_модель"].sum()
    matched = table["вірні_назва_й_сума"].sum()
    sums = table["сума_знайдена"].sum()
    return {
        "чеків": len(table),
        "позицій в еталоні": int(reference),
        "суми знайдено (без звірки назв)": round(sums / reference, 3),
        "повнота (recall) позицій": round(matched / reference, 3),
        "точність (precision) позицій": round(matched / predicted, 3) if predicted else 0.0,
        "категорії збіглися": round(table["категорія_збіглася"].sum() / matched, 3) if matched else 0.0,
        "сума чека вірна": round(table["сума_чека_вірна"].mean(), 3),
        "перевірка суми пройдена": round(table["перевірка_суми_пройдена"].mean(), 3),
        "медіана часу моделі, с": float(table["секунд_моделі"].median()),
    }


def manual_timing(manual, notes):
    """Замір «до» з manual_entry.json.

    notes каже, скільки позицій надруковано на кожному засіченому чеку, і які записи
    не є замірами. Ділимо на надруковані позиції, а не на вписані: так пропущений
    рядок не збільшує «ручний час на позицію» й не завищує економію.
    """
    seconds, positions, wrong_total = [], 0, 0
    for name, entry in manual.items():
        if "exclude" in notes[name]:
            continue
        seconds.append(entry["seconds"])
        positions += notes[name]["positions"]
        wrong_total += not total_matches(
            [{"sum": item["sum"]} for item in entry["items"]], entry["total"]
        )
    return {
        "чеків": len(seconds),
        "позицій": positions,
        "медіана часу на чек, с": float(pd.Series(seconds).median()),
        "час на позицію, с": round(sum(seconds) / positions, 1),
        "ручних дій на чек": round(4 * positions / len(seconds) + 3, 1),
        "чеків із невірною сумою позицій": wrong_total,
    }


def first_runs(data_dir):
    """Перше збереження кожного чека: повторні проходи вже не показують реальний час."""
    runs = {}
    for row in read_rows(Path(data_dir) / "runs.csv"):
        runs.setdefault(row["receipt_id"], row)
    return pd.DataFrame(runs.values())


def usage_summary(data_dir):
    """Що показує журнал роботи із застосунком («після»)."""
    runs = first_runs(data_dir)
    if runs.empty:
        raise ValueError("runs.csv порожній: спочатку збережіть чеки в застосунку.")
    for column in ("total_seconds", "items_saved", "cells_edited", "rows_added",
                   "rows_deleted", "header_edited", "total_ok_model", "total_ok_saved"):
        runs[column] = runs[column].astype(float)
    operations = runs[["cells_edited", "rows_added", "rows_deleted", "header_edited"]].sum(axis=1)
    return {
        "чеків": len(runs),
        "позицій збережено": int(runs["items_saved"].sum()),
        "медіана часу на чек, с": float(runs["total_seconds"].median()),
        "час на позицію, с": round(runs["total_seconds"].sum() / runs["items_saved"].sum(), 1),
        "виправлень на чек (середнє)": round(float(operations.mean()), 1),
        "чеків без жодного виправлення": round(float((operations == 0).mean()), 3),
        "сума збігалась одразу": round(float(runs["total_ok_model"].mean()), 3),
        "сума збігається після перевірки": round(float(runs["total_ok_saved"].mean()), 3),
    }


def saved_against_reference(data_dir, reference):
    """Що залишилось у таблиці після перевірки людиною, проти ручного еталона."""
    ledger = read_rows(Path(data_dir) / "ledger.csv")
    receipt_ids = {run["file"]: run["receipt_id"] for run in read_rows(Path(data_dir) / "runs.csv")}
    rows = []
    for name, truth in reference.items():
        if name not in receipt_ids:
            continue
        saved = [
            {"name": row["name"], "sum": to_number(row["sum"]), "category": row["category"]}
            for row in ledger
            if row["receipt_id"] == receipt_ids[name]
        ]
        ref_items = [{**item, "sum": to_number(item["sum"])} for item in truth["items"]]
        matched = len(match_by_sum(saved, ref_items))
        rows.append(
            {
                "файл": name,
                "позицій_еталон": len(ref_items),
                "позицій_збережено": len(saved),
                "розбіжностей": max(len(ref_items), len(saved)) - matched,
            }
        )
    return pd.DataFrame(rows)


def mismatches(predictions, reference):
    """Позиції, що не зійшлися, — матеріал для аналізу помилок (звіряти з фото)."""
    rows = []
    for name, truth in reference.items():
        if name not in predictions:
            continue
        receipt = predictions[name]["receipt"] or {"items": []}
        ref_items = [{**item, "sum": to_number(item["sum"])} for item in truth["items"]]
        pairs = match_items(receipt["items"], ref_items)
        matched_pred, matched_ref = {i for i, _ in pairs}, {j for _, j in pairs}
        rows += [
            {"файл": name, "звідки": "модель", "назва": item["name"], "сума": item["sum"]}
            for i, item in enumerate(receipt["items"]) if i not in matched_pred
        ]
        rows += [
            {"файл": name, "звідки": "вручну", "назва": item["name"], "сума": item["sum"]}
            for j, item in enumerate(ref_items) if j not in matched_ref
        ]
    return pd.DataFrame(rows, columns=["файл", "звідки", "назва", "сума"])
