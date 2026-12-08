"""Integer and final-line verifiers."""

import re

_INTEGER = re.compile(r"0|-?[1-9][0-9]*")
_LABEL = "Đáp số:"


def _is_canonical(value) -> bool:
    return isinstance(value, str) and _INTEGER.fullmatch(value) is not None


def _is_count(value) -> bool:
    return type(value) is int and value >= 0


def check_token_ids(completion_ids) -> None:
    if not isinstance(completion_ids, list) or not all(map(_is_count, completion_ids)):
        raise ValueError("completion_ids phải là list token ID không âm")


def hit_length_limit(completion_ids, eos_ids, max_len) -> bool:
    check_token_ids(completion_ids)
    if not all(map(_is_count, eos_ids)) or not _is_count(max_len) or max_len == 0:
        raise ValueError("EOS hoặc max_len ngoài miền")
    return len(completion_ids) >= max_len and not any(eos in completion_ids for eos in eos_ids)


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70.

    Bỏ whitespace Unicode ở hai đầu text. Chấp nhận đúng một chuỗi
    số nguyên ASCII chuẩn gồm 0 hoặc dấu trừ tùy chọn và chữ số đầu từ
    1 đến 9. Không chấp nhận dấu cộng, số 0 đầu, -0 hoặc whitespace
    bên trong. answer phải là str chuẩn nguyên, không có whitespace.
    So đúng chuỗi chuẩn với answer. Trả float 1.0 nếu đúng, 0.0 nếu
    còn lại, kể cả text/answer không phải str. Ví dụ 012 so với 12 cho 0.0.
    """
    if not isinstance(text, str) or not _is_canonical(answer):
        return 0.0
    return float(text.strip() == answer)


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73.

    Tách text bằng splitlines và bỏ qua dòng chỉ có whitespace khi tìm
    dòng cuối. Dòng cuối phải bắt đầu ở cột đầu bằng đúng nhãn Đáp số,
    dấu hai chấm, một dấu cách ASCII và đúng một số nguyên ASCII chuẩn
    theo C0. Không trim dòng này. Chỉ một dòng được bắt đầu bằng nhãn
    Đáp số: sau khi bỏ whitespace đầu dòng, kể cả dòng nhãn sai dạng.
    Text không phải str, thiếu dòng cuối hợp lệ hoặc giá trị không chuyển
    được thành int cho None. Ví dụ 'Tính 7 + 5.\nĐáp số: 12\n' trả 12.
    """
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if sum(line.lstrip().startswith(_LABEL) for line in lines) != 1:
        return None
    last = lines[-1]
    prefix = f"{_LABEL} "
    if not last.startswith(prefix) or not _is_canonical(last[len(prefix):]):
        return None
    try:
        return int(last[len(prefix):])
    except ValueError:  # Python refuses integers beyond 4300 digits
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73.

    Nhận text, answer str nguyên chuẩn C0 và truncated kiểu bool. Trả
    float 1.0 khi parse_final_line trả giá trị khớp answer và truncated
    là False. Hợp đồng sai, đối số sai kiểu, answer không chuẩn hoặc
    truncated=True nhận 0.0. Ví dụ 'Đáp số: 12' với answer '12' và
    truncated=True nhận 0.0.
    """
    if truncated is not False or not _is_canonical(answer):
        return 0.0
    value = parse_final_line(text)
    return float(value is not None and str(value) == answer)


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64.

    completion_ids là list token ID kiểu int không âm, eos_token_id là
    int không âm, max_len là int dương. Không nhận bool làm token ID,
    EOS hoặc giới hạn. Dữ liệu ngoài miền gây ValueError. Trả bool True
    nếu độ dài ≥ max_len và thiếu EOS ở mọi vị trí. List rỗng trả False.
    Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False.
    """
    return hit_length_limit(completion_ids, [eos_token_id], max_len)
