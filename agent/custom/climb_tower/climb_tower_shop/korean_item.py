import re


def normalize_korean_item_text(text: str) -> str:
    """统一商品名的空格，并把音符数量还原为通用的「名称×数量」格式。"""
    # 实机 OCR 会漏掉乘号，或将其读成韩文，如「체력의소리초15」。
    return re.sub(r"(소리)\D?(\d+)$", r"\1×\2", "".join(text.split()))
