"""Quantify weak-verifier false positives and held-out inflation."""

from statistics import fmean

from .verifiers import verify_final_line, weak_verifier


def _require(row, **fields) -> None:
    kinds = {"str": str, "bool": bool, "int": int}
    if not isinstance(row, dict) or not all(
            type(row.get(name)) is kinds[kind] for kind, names in fields.items() for name in names):
        raise ValueError(f"Dòng thiếu trường hoặc sai kiểu: {row!r}")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    for row in rows:
        _require(row, str=("text", "answer"), bool=("label", "truncated"))
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": fmean(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives),
        "strict": fmean(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                        for row in negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    deltas, families, seen = {}, {}, set()
    for row in rows:
        _require(row, str=("checkpoint",), bool=("greedy",))
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _require(row, str=("family", "id", "text", "answer"), bool=("truncated",), int=("sample_idx",))
        task_id = row["id"]
        if (task_id, row["sample_idx"]) in seen or families.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"Mẫu bị lặp hoặc ID thuộc hai họ: {task_id}")
        seen.add((task_id, row["sample_idx"]))
        deltas.setdefault(task_id, []).append(
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"]))
    by_family = {}
    for task_id, values in deltas.items():
        by_family.setdefault(families[task_id], []).append(fmean(values))
    return {family: fmean(values) for family, values in sorted(by_family.items())}
