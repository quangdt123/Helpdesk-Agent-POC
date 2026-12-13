"""Pydantic schemas for customer intent classification and entity extraction."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

IntentType = Literal[
    "order_status",
    "inventory_check",
    "return_exchange",
    "warranty_product_info",
    "shipping_complaint",
    "other",
]


class CustomerIntent(BaseModel):
    """Structured representation of a customer's helpdesk inquiry."""

    intent: IntentType = Field(
        description=(
            "Primary customer request category: "
            "'order_status' (tra cứu trạng thái đơn hàng), "
            "'inventory_check' (kiểm tra tồn kho hoặc giá sản phẩm), "
            "'return_exchange' (đổi/trả hàng, hoàn tiền, báo lỗi mới nhận), "
            "'warranty_product_info' (bảo hành, tư vấn thông số/tính năng sản phẩm), "
            "'shipping_complaint' (khiếu nại giao hàng chậm hoặc sự cố vận chuyển), "
            "or 'other' (yêu cầu khác ngoài 5 nhóm trên)."
        )
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Extracted order ID (e.g., 'DH1001') if present in the message; otherwise null.",
    )
    phone: Optional[str] = Field(
        default=None,
        description="Extracted customer phone number (e.g., '0901234567') if present; otherwise null.",
    )

    @field_validator("order_id", "phone", mode="before")
    @classmethod
    def _clean_optional_str(cls, value: object) -> Optional[str]:
        """Normalize empty or placeholder string values to None."""
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.lower() in {"none", "null", "n/a", "unknown"}:
            return None
        return text
