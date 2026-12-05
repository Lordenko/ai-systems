"""Тести логіки без моделі: python -m pytest -q"""

import json
import re
from pathlib import Path

import pytest

from app import MockExtractor, frame_to_items, full_category, items_to_frame, summary
from evaluate import (
    aggregate,
    manual_timing,
    mismatches,
    saved_against_reference,
    score,
    usage_summary,
)
from receipts import (
    CATEGORIES,
    CategoryMemory,
    DEPOSIT,
    count_edits,
    find_duplicate,
    log_run,
    match_by_sum,
    match_items,
    normalize_date,
    parse_output,
    recognize,
    row_warning,
    save_receipt,
    to_number,
    total_matches,
)

SAMPLE = MockExtractor()("")[0]


def item(name, amount, category=CATEGORIES[0], qty=1.0):
    return {"name": name, "qty": qty, "sum": amount, "category": category}


def test_manual_page_uses_same_categories():
    html = (Path(__file__).parent / "manual_entry.html").read_text(encoding="utf-8")
    block = re.search(r"const CATEGORIES = (\[.*?\]);", html, re.S).group(1)
    assert json.loads(block) == CATEGORIES


@pytest.mark.parametrize(
    "value, expected",
    [("45,90 А", 45.9), ("1 234.50", 1234.5), (7, 7.0), (None, None), ("—", None), ("-3.5", -3.5)],
)
def test_to_number(value, expected):
    assert to_number(value) == expected


def test_normalize_date():
    assert normalize_date("04.12.2026 18:22") == "2026-12-04"
    assert normalize_date("2026-12-04") == "2026-12-04"
    assert normalize_date("30.10.26 18:36") == "2026-10-30"
    assert normalize_date("вчора") == ""


def test_parse_applies_discount_and_unknown_category():
    receipt = parse_output(f"```json\n{SAMPLE}\n```")
    assert [row["sum"] for row in receipt["items"]] == [75.0, 28.9, 34.5]
    assert receipt["items"][2]["category"] == "Інше"
    assert not receipt["truncated"]
    assert not total_matches(receipt["items"], receipt["total"])  # 138.40 проти 118.40


def test_parse_salvages_truncated_answer():
    receipt = parse_output(SAMPLE[: SAMPLE.index("Банани")])
    assert len(receipt["items"]) == 2
    assert receipt["truncated"] and receipt["total"] == 118.4


@pytest.mark.parametrize("answer", ["Це не чек.", "{}", '{"items": []}'])
def test_parse_rejects_garbage(answer):
    with pytest.raises(ValueError):
        parse_output(answer)


def test_count_edits():
    model = [item("Молоко", 40.0), item("Хлiб", 20.0), item("Пакет", 3.0)]
    fixed = [item("Молоко", 45.0), item("Хлiб", 20.0, CATEGORIES[3]), item("Сир гауда", 90.0)]
    assert count_edits(model, fixed) == {"cells_edited": 2, "rows_added": 1, "rows_deleted": 1}


def test_match_by_sum_prefers_similar_name():
    predicted = [item("Йогурт", 20.0), item("Булка", 20.0)]
    reference = [item("булка з маком", 20.0), item("йогурт", 20.0)]
    assert sorted(match_by_sum(predicted, reference)) == [(0, 1), (1, 0)]


def test_category_memory(tmp_path):
    CategoryMemory(tmp_path / "m.json").remember([item("Морозиво  Пломбір", 1.0, CATEGORIES[5])])
    rows = [item("морозиво пломбір", 2.0)]
    CategoryMemory(tmp_path / "m.json").apply(rows)
    assert rows[0]["category"] == CATEGORIES[5]


def test_table_round_trip_and_validation():
    receipt = parse_output(SAMPLE)
    items, errors = frame_to_items(items_to_frame(receipt["items"]))
    assert not errors and [row["sum"] for row in items] == [75.0, 28.9, 34.5]
    frame = items_to_frame(receipt["items"])
    frame.loc[0, "Категорія"] = "щось"
    frame.loc[1, ["Назва", "Сума, €"]] = ["", ""]  # так прибирають рядок
    items, errors = frame_to_items(frame)
    assert len(items) == 2 and len(errors) == 1


def test_full_category():
    assert full_category("мол") == "Молочне та яйця"
    assert full_category("") is None


def test_saving_twice_replaces_rows_and_summary(tmp_path):
    header = {"date": "2026-12-04", "store": "A"}
    save_receipt(tmp_path, "abc", header, [item("Молоко", 40.0), item("Хліб", 20.0)])
    save_receipt(tmp_path, "abc", header, [item("Молоко", 41.0)])
    text, pivot, chart = summary(tmp_path)
    assert "Чеків: **1**, позицій: **1**" in text and "41.00" in text
    assert pivot.loc[0, "2026-12"] == 41.0 and len(chart) == 1


def test_score_against_reference():
    predictions = {"a.jpg": {"seconds": 10.0, "receipt": parse_output(SAMPLE)}}
    reference = {
        "a.jpg": {
            "total": 118.4,
            "items": [item("Молоко", 75.0), item("Хліб", 28.9, CATEGORIES[3]), item("Банани", 14.5)],
        }
    }
    result = aggregate(score(predictions, reference))
    assert result["повнота (recall) позицій"] == pytest.approx(0.667)
    assert result["категорії збіглися"] == 1.0
    assert result["сума чека вірна"] == 1.0


def test_manual_timing_skips_excluded_and_counts_printed_positions():
    manual = {
        "trial.jpg": {"seconds": 5.0, "total": 1.0, "items": [item("A", 1.0)]},
        "a.jpg": {"seconds": 100.0, "total": 5.0, "items": [item("A", 1.0)] * 4},
    }
    notes = {"trial.jpg": {"exclude": "проба"}, "a.jpg": {"positions": 5}}
    timing = manual_timing(manual, notes)
    assert timing["чеків"] == 1 and timing["час на позицію, с"] == 20.0
    assert timing["ручних дій на чек"] == 23.0 and timing["чеків із невірною сумою позицій"] == 1


def test_deposit_return_is_not_flagged():
    assert row_warning(item("Leergut", -0.83, DEPOSIT)) == ""
    assert row_warning(item("Milch", -0.83)) == "відʼємна сума"


def test_duplicate_photo_of_saved_receipt(tmp_path):
    save_receipt(tmp_path, "abc", {"date": "2026-10-21", "store": "A"}, [item("A", 1.19), item("B", 0.89)])
    receipt = {"date": "2026-10-21", "total": 2.08}
    assert find_duplicate(tmp_path, "other", receipt) == "abc"
    assert find_duplicate(tmp_path, "abc", receipt) is None


def test_sideways_receipt_gets_second_rotation():
    class Sideways:
        def is_sideways(self, path):
            return True

        def __call__(self, path, flip=False):
            total = 138.40 if flip else 1.0
            return SAMPLE.replace('"total": 118.4', f'"total": {total}'), 2.0

    receipt, _, seconds, error = recognize(Sideways(), "x")
    assert receipt["total"] == 138.4 and seconds == 4.0 and not error


def test_usage_summary_counts_first_save_only(tmp_path):
    base = {
        "receipt_id": "abc", "file": "a.jpg", "model": "m", "saved_at": "", "model_seconds": 9,
        "total_seconds": 30, "items_model": 2, "items_saved": 2, "cells_edited": 1,
        "rows_added": 0, "rows_deleted": 0, "header_edited": 0,
        "total_ok_model": 0, "total_ok_saved": 1,
    }
    log_run(tmp_path, base)
    log_run(tmp_path, {**base, "total_seconds": 500})
    save_receipt(tmp_path, "abc", {"date": "2026-12-04", "store": ""}, [item("Молоко", 40.0), item("Хліб", 21.0)])
    result = usage_summary(tmp_path)
    assert result["чеків"] == 1 and result["час на позицію, с"] == 15.0
    reference = {"a.jpg": {"total": 60.0, "items": [item("Молоко", 40.0), item("Хліб", 20.0)]}}
    assert saved_against_reference(tmp_path, reference).loc[0, "розбіжностей"] == 1


def test_mismatches_lists_both_sides():
    predictions = {"a.jpg": {"receipt": parse_output(SAMPLE)}}
    reference = {"a.jpg": {"items": [item("Молоко", 75.0), item("Хліб", 28.9), item("Банани", 14.5)]}}
    table = mismatches(predictions, reference)
    assert sorted(table["сума"]) == [14.5, 34.5]


def test_shifted_prices_are_not_counted_as_correct():
    reference = [item("Curry Sauce", 1.49), item("Instant Kaffee", 6.99), item("Kabanossi", 1.25)]
    shifted = [item("Leergut", 1.49), item("Curry Sauce", 6.99), item("Instant Kaffee", 1.25)]
    assert len(match_by_sum(shifted, reference)) == 3
    assert match_items(shifted, reference) == []


def test_article_number_is_removed_from_name():
    receipt = parse_output('{"items": [{"name": "583076 Doppelkeks", "sum": 1.69}]}')
    assert receipt["items"][0]["name"] == "Doppelkeks"
