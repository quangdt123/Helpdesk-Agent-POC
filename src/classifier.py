"""Intent classification module using LLM Structured Output."""

import json
import re
from typing import Optional

from openai import BadRequestError, OpenAI

from src.config import create_llm_client, get_model_name
from src.schemas import CustomerIntent

CLASSIFIER_SYSTEM_PROMPT = """Bạn là bộ phân loại ý định khách hàng cho cửa hàng thiết bị công nghệ TechNova Store.
Hãy phân tích tin nhắn của khách hàng và trả về đúng cấu trúc dữ liệu:
1. intent: Chọn 1 trong 6 giá trị hợp lệ:
   - "order_status": Khách hỏi tiến độ/trạng thái đơn hàng, mã vận đơn hoặc thời gian giao dự kiến.
   - "inventory_check": Khách hỏi sản phẩm/mã SKU còn hàng không, số lượng tồn kho, kho hàng hoặc giá bán.
   - "return_exchange": Khách yêu cầu đổi hàng, trả hàng hoàn tiền hoặc báo lỗi để đổi mới.
   - "warranty_product_info": Khách hỏi chính sách/thời hạn bảo hành hoặc thông số, tư vấn sản phẩm.
   - "shipping_complaint": Khách khiếu nại giao hàng chậm, trễ hẹn, shipper chưa giao hoặc kiện hàng gặp sự cố.
   - "other": Câu chào hỏi xã giao hoặc câu hỏi không thuộc 5 nhóm trên.
   Lưu ý: Nếu khách hỏi kết hợp vừa kiểm tra đơn hàng vừa hỏi tồn kho sản phẩm, hãy ưu tiên "order_status" nếu có mã đơn/SĐT hoặc ý định chính là kiểm tra đơn, vẫn trích xuất đầy đủ order_id và phone nếu có.
2. order_id: Trích xuất mã đơn hàng (ví dụ: DH1001) nếu khách cung cấp, ngược lại trả null.
3. phone: Trích xuất số điện thoại (ví dụ: 0901234567) nếu khách cung cấp, ngược lại trả null."""


def _strip_code_fences(raw_text: str) -> str:
    """Strip optional markdown JSON code fences from model output."""
    cleaned = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else cleaned


def classify_intent(
    user_message: str,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
) -> CustomerIntent:
    """Classify a customer message into CustomerIntent using LLM Structured Output."""
    active_client = client or create_llm_client()
    active_model = model or get_model_name()

    messages = [
        {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    try:
        completion = active_client.chat.completions.parse(
            model=active_model,
            messages=messages,
            response_format=CustomerIntent,
            temperature=0,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is not None:
            return parsed
        raw_content = completion.choices[0].message.content or "{}"
        return CustomerIntent.model_validate_json(_strip_code_fences(raw_content))
    except (BadRequestError, AttributeError):
        # Fallback for OpenAI-compatible endpoints without json_schema parse support.
        schema_json = json.dumps(CustomerIntent.model_json_schema(), ensure_ascii=False)
        fallback_messages = [
            {
                "role": "system",
                "content": (
                    f"{CLASSIFIER_SYSTEM_PROMPT}\n\n"
                    f"Chỉ trả về duy nhất 1 JSON object hợp lệ khớp JSON Schema sau:\n{schema_json}"
                ),
            },
            {"role": "user", "content": user_message},
        ]
        response = active_client.chat.completions.create(
            model=active_model,
            messages=fallback_messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw_content = response.choices[0].message.content or "{}"
        return CustomerIntent.model_validate_json(_strip_code_fences(raw_content))
