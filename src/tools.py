"""Mock JSON data lookup tools and OpenAI function schemas for the Helpdesk Agent."""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ORDERS_FILE = DATA_DIR / "orders.json"
INVENTORY_FILE = DATA_DIR / "inventory.json"


def _load_json(path: Path) -> list[dict[str, Any]]:
    """Read a JSON list file with UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return data


def _normalize_text(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics for flexible keyword matching."""
    normalized = unicodedata.normalize("NFD", text.lower().strip())
    without_accents = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return without_accents.replace("đ", "d")


def _normalize_phone(phone: str) -> str:
    """Normalize phone numbers to digits starting with 0 when +84 is given."""
    digits = re.sub(r"\D", "", phone)
    if digits.startswith("84") and len(digits) >= 10:
        digits = "0" + digits[2:]
    return digits


def lookup_order(order_id: str | None = None, phone: str | None = None) -> dict[str, Any]:
    """Tra cứu thông tin đơn hàng theo mã đơn hàng (order_id) hoặc số điện thoại (phone).

    Args:
        order_id: Mã đơn hàng cần tra cứu, ví dụ 'DH1001'.
        phone: Số điện thoại khách hàng đặt đơn, ví dụ '0901234567'.

    Returns:
        Dictionary chứa trạng thái tìm thấy, số lượng đơn khớp và chi tiết từng đơn hàng.
    """
    norm_id = order_id.strip().upper() if order_id and order_id.strip() else None
    norm_phone = _normalize_phone(phone) if phone and phone.strip() else None

    if not norm_id and not norm_phone:
        return {
            "found": False,
            "count": 0,
            "orders": [],
            "message": "Vui lòng cung cấp ít nhất mã đơn hàng (order_id) hoặc số điện thoại (phone).",
        }

    orders = _load_json(ORDERS_FILE)
    matches: list[dict[str, Any]] = []
    for order in orders:
        id_match = norm_id is None or str(order.get("order_id", "")).strip().upper() == norm_id
        phone_match = (
            norm_phone is None
            or _normalize_phone(str(order.get("phone", ""))) == norm_phone
        )
        if id_match and phone_match:
            matches.append(order)

    return {
        "found": len(matches) > 0,
        "count": len(matches),
        "query": {"order_id": norm_id, "phone": norm_phone},
        "orders": matches,
    }


def lookup_inventory(keyword: str) -> dict[str, Any]:
    """Tra cứu số lượng tồn kho, giá bán và kho hàng theo tên sản phẩm hoặc mã SKU.

    Args:
        keyword: Từ khóa tên sản phẩm, danh mục hoặc mã SKU (ví dụ 'Keychron', 'TN-KB-K2').

    Returns:
        Dictionary chứa kết quả tìm kiếm và danh sách sản phẩm khớp kèm trạng thái còn hàng.
    """
    clean_keyword = keyword.strip() if keyword else ""
    if not clean_keyword:
        return {
            "found": False,
            "count": 0,
            "keyword": "",
            "products": [],
            "message": "Vui lòng cung cấp từ khóa tên sản phẩm hoặc mã SKU.",
        }

    norm_query = _normalize_text(clean_keyword)
    tokens = [tok for tok in re.split(r"[\s,;/]+", norm_query) if tok]
    inventory = _load_json(INVENTORY_FILE)

    matches: list[dict[str, Any]] = []
    for item in inventory:
        searchable = _normalize_text(
            f"{item.get('sku', '')} {item.get('product_name', '')} {item.get('category', '')}"
        )
        if norm_query in searchable or (tokens and all(tok in searchable for tok in tokens)):
            enriched = dict(item)
            enriched["in_stock"] = int(item.get("stock_qty", 0)) > 0
            matches.append(enriched)

    return {
        "found": len(matches) > 0,
        "count": len(matches),
        "keyword": clean_keyword,
        "products": matches,
    }


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": (
                "Tra cứu trạng thái đơn hàng, sản phẩm trong đơn, thời gian cập nhật và ghi chú vận chuyển "
                "dựa trên mã đơn hàng (order_id) hoặc số điện thoại khách hàng (phone)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": ["string", "null"],
                        "description": "Mã đơn hàng, ví dụ 'DH1001'. Để null nếu chỉ tra theo số điện thoại.",
                    },
                    "phone": {
                        "type": ["string", "null"],
                        "description": "Số điện thoại khách hàng, ví dụ '0901234567'. Để null nếu chỉ tra theo mã đơn.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_inventory",
            "description": (
                "Tra cứu thông tin tồn kho, số lượng còn lại, giá bán (VNĐ) và kho hàng "
                "theo tên sản phẩm, loại sản phẩm hoặc mã SKU."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "Từ khóa tên sản phẩm hoặc mã SKU, ví dụ 'Keychron K2' hoặc 'TN-HP-WH5'.",
                    }
                },
                "required": ["keyword"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order": lookup_order,
    "lookup_inventory": lookup_inventory,
}


def execute_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a tool call by name and return a JSON-serializable result dictionary."""
    tool_fn = TOOL_REGISTRY.get(tool_name)
    if tool_fn is None:
        return {"error": f"Unknown tool: {tool_name}"}
    try:
        return tool_fn(**arguments)
    except TypeError as exc:
        return {"error": f"Invalid arguments for {tool_name}: {exc}"}
