"""Helpdesk Agent loop with intent classification, step budget, and loop detection."""

from dataclasses import dataclass, field
import json
import re
from typing import Any, Optional

from openai import OpenAI

from src.classifier import classify_intent
from src.config import create_llm_client, get_model_name
from src.schemas import CustomerIntent
from src.tools import TOOLS_SCHEMA, execute_tool

DEFAULT_MAX_STEPS = 5
DEFAULT_REPEAT_THRESHOLD = 2

# Keep system prompt fixed at message index 0 to benefit from FIT-AI prefix caching.
AGENT_SYSTEM_PROMPT = """Bạn là Trợ lý Chăm sóc Khách hàng (Helpdesk Agent) của TechNova Store — cửa hàng bán lẻ laptop, màn hình, thiết bị ngoại vi và phụ kiện công nghệ chính hãng.

Thông tin chính sách cơ bản của TechNova Store:
- Giao hàng: Nội thành TP.HCM & Hà Nội trong 24–48 giờ; toàn quốc 2–5 ngày làm việc. Miễn phí vận chuyển cho đơn từ 1.000.000 VNĐ.
- Đổi / trả hàng: Hỗ trợ đổi mới 1-1 hoặc hoàn tiền trong 7 ngày kể từ khi nhận hàng nếu còn nguyên tem/hộp hoặc lỗi kỹ thuật từ nhà sản xuất.
- Bảo hành: Bảo hành chính hãng 12–24 tháng tùy dòng sản phẩm (tra cứu theo mã đơn hàng hoặc số điện thoại).
- Giờ hỗ trợ CSKH: 08:30 – 21:00 hằng ngày.

Nguyên tắc xử lý:
1. Khi khách hỏi về đơn hàng hoặc khiếu nại giao hàng, hãy gọi tool `lookup_order` với `order_id` hoặc `phone` trước khi trả lời.
2. Khi khách hỏi sản phẩm còn hàng hay không, số lượng tồn kho, giá bán hoặc kho hàng, hãy gọi tool `lookup_inventory` với `keyword` phù hợp.
3. Nếu câu hỏi có nhiều vế (ví dụ vừa hỏi đơn hàng vừa hỏi tồn kho sản phẩm), hãy tra cứu đầy đủ cả hai bằng các tool tương ứng.
4. Tuyệt đối chỉ dựa vào dữ liệu từ tool trả về, không tự bịa trạng thái đơn hàng hay số lượng tồn kho.
5. Không gọi lặp lại cùng một tool với tham số giống hệt nhau. Khi đã có kết quả (kể cả không tìm thấy), hãy trả lời ngắn gọn, lịch sự và rõ ràng bằng tiếng Việt."""


@dataclass
class ToolTrace:
    """Record of a single tool invocation attempt inside the agent loop."""

    step: int
    tool_name: str
    arguments: dict[str, Any]
    normalized_signature: tuple[str, str]
    status: str
    result: Optional[dict[str, Any]] = None


@dataclass
class AgentRunResult:
    """Complete execution trace and final output of a Helpdesk Agent run."""

    query: str
    classification: CustomerIntent
    steps_used: int
    max_steps: int
    stop_reason: str
    loop_detected: bool
    step_budget_exceeded: bool
    tool_traces: list[ToolTrace] = field(default_factory=list)
    final_answer: str = ""
    logs: list[str] = field(default_factory=list)


def _normalize_tool_signature(tool_name: str, arguments: dict[str, Any]) -> tuple[str, str]:
    """Create a canonical (tool_name, normalized_args_json) signature for loop detection."""
    cleaned: dict[str, Any] = {}
    for key, value in arguments.items():
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
            if not text:
                continue
            if tool_name == "lookup_order" and key == "order_id":
                text = text.upper()
            elif tool_name == "lookup_order" and key == "phone":
                digits = re.sub(r"\D", "", text)
                if digits.startswith("84") and len(digits) >= 10:
                    digits = "0" + digits[2:]
                text = digits
            elif tool_name == "lookup_inventory" and key == "keyword":
                text = re.sub(r"\s+", " ", text.lower())
            cleaned[key] = text
        else:
            cleaned[key] = value
    canonical_args = json.dumps(cleaned, ensure_ascii=False, sort_keys=True)
    return (tool_name, canonical_args)


def _parse_tool_arguments(raw_arguments: Optional[str]) -> tuple[dict[str, Any], Optional[str]]:
    """Safely parse JSON tool arguments returned by the model."""
    if not raw_arguments or not raw_arguments.strip():
        return {}, None
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        return {}, f"JSON arguments không hợp lệ: {exc}"
    if not isinstance(parsed, dict):
        return {}, "Tool arguments phải là JSON object."
    return parsed, None


def _build_fallback_answer(reason: str, tool_traces: list[ToolTrace]) -> str:
    """Construct a safe Vietnamese fallback response when guards terminate the loop."""
    collected_parts: list[str] = []
    for trace in tool_traces:
        if trace.status == "executed" and trace.result is not None:
            collected_parts.append(
                f"- Kết quả {trace.tool_name}({json.dumps(trace.arguments, ensure_ascii=False)}): "
                f"{json.dumps(trace.result, ensure_ascii=False)}"
            )

    if reason == "loop_detected":
        header = (
            "Hệ thống phát hiện vòng lặp tra cứu dữ liệu nên đã tạm dừng gọi công cụ "
            "để đảm bảo phản hồi an toàn."
        )
    else:
        header = (
            "Yêu cầu của bạn đã vượt quá giới hạn số bước xử lý tự động của hệ thống "
            "nên trợ lý xin tạm dừng để tránh lặp vô hạn."
        )

    if collected_parts:
        summary = "\n".join(collected_parts)
        return (
            f"{header}\n\nThông tin đã tra cứu được:\n{summary}\n\n"
            "Nếu bạn cần hỗ trợ thêm, vui lòng liên hệ tổng đài CSKH TechNova Store (08:30 – 21:00)."
        )
    return (
        f"{header}\nVui lòng cung cấp rõ mã đơn hàng / tên sản phẩm hoặc liên hệ "
        "CSKH TechNova Store (08:30 – 21:00) để được hỗ trợ trực tiếp."
    )


def _synthesize_after_loop_guard(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tool_traces: list[ToolTrace],
    logs: list[str],
) -> str:
    """Ask the LLM for a final plain-text response after loop detection blocks tool calls."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="none",
            temperature=0.2,
        )
        content = (response.choices[0].message.content or "").strip()
        if content:
            logs.append("[Loop Guard] Đã ép model tổng hợp câu trả lời cuối cùng từ dữ liệu đã có.")
            return content
    except Exception as exc:
        logs.append(f"[Loop Guard] Không thể gọi bước tổng hợp ({type(exc).__name__}), dùng fallback.")
    return _build_fallback_answer("loop_detected", tool_traces)


def run_helpdesk_agent(
    user_message: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    repeat_threshold: int = DEFAULT_REPEAT_THRESHOLD,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
) -> AgentRunResult:
    """Run intent classification followed by a guarded tool-calling agent loop."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if repeat_threshold < 2:
        raise ValueError("repeat_threshold must be >= 2")

    active_client = client or create_llm_client()
    active_model = model or get_model_name()
    logs: list[str] = []

    classification = classify_intent(user_message, client=active_client, model=active_model)
    logs.append(
        f"[Intent Classifier] intent={classification.intent}, "
        f"order_id={classification.order_id}, phone={classification.phone}"
    )

    user_context = (
        f"Tin nhắn khách hàng: {user_message}\n\n"
        f"[Kết quả phân loại sơ bộ] "
        f"intent={classification.intent}, "
        f"order_id={classification.order_id}, "
        f"phone={classification.phone}"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_context},
    ]

    seen_signatures: dict[tuple[str, str], int] = {}
    tool_traces: list[ToolTrace] = []
    steps_used = 0
    loop_detected = False
    step_budget_exceeded = False
    stop_reason = "completed"
    final_answer = ""

    for step in range(1, max_steps + 1):
        steps_used = step
        logs.append(f"[Step {step}/{max_steps}] Gọi LLM quyết định hành động...")

        response = active_client.chat.completions.create(
            model=active_model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.2,
        )
        assistant_msg = response.choices[0].message
        tool_calls = getattr(assistant_msg, "tool_calls", None) or []

        if not tool_calls:
            final_answer = (assistant_msg.content or "").strip()
            if not final_answer:
                final_answer = _build_fallback_answer("step_budget_exceeded", tool_traces)
            logs.append(f"[Step {step}/{max_steps}] Agent hoàn tất câu trả lời trực tiếp (không gọi thêm tool).")
            stop_reason = "completed"
            break

        # Record assistant message with tool_calls in conversation history.
        serialized_tool_calls = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
            for tc in tool_calls
        ]
        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": serialized_tool_calls,
            }
        )

        # Evaluate each tool call in this step against loop detection.
        for tc in tool_calls:
            tool_name = tc.function.name
            parsed_args, parse_error = _parse_tool_arguments(tc.function.arguments)
            if parse_error:
                error_payload = {"error": parse_error}
                logs.append(f"[Step {step}/{max_steps}] Lỗi tham số tool {tool_name}: {parse_error}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(error_payload, ensure_ascii=False),
                    }
                )
                continue

            signature = _normalize_tool_signature(tool_name, parsed_args)
            next_count = seen_signatures.get(signature, 0) + 1
            seen_signatures[signature] = next_count

            if next_count >= repeat_threshold:
                loop_detected = True
                stop_reason = "loop_detected"
                logs.append(
                    f"[Loop Guard] Phát hiện lặp tại bước {step}/{max_steps}: "
                    f"tool={signature[0]}, normalized_args={signature[1]} (lần thứ {next_count}). "
                    "Ngắt vòng lặp."
                )
                tool_traces.append(
                    ToolTrace(
                        step=step,
                        tool_name=tool_name,
                        arguments=parsed_args,
                        normalized_signature=signature,
                        status="blocked_loop",
                        result=None,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(
                            {
                                "error": "LOOP_DETECTED",
                                "message": (
                                    "Lời gọi tool bị chặn vì lặp lại cùng tham số trước đó. "
                                    "Hãy dừng gọi tool và tổng hợp câu trả lời cuối cùng cho khách hàng."
                                ),
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            else:
                logs.append(
                    f"[Step {step}/{max_steps}] Gọi tool {tool_name}({json.dumps(parsed_args, ensure_ascii=False)}) "
                    f"[signature={signature[1]}]"
                )
                result = execute_tool(tool_name, parsed_args)
                tool_traces.append(
                    ToolTrace(
                        step=step,
                        tool_name=tool_name,
                        arguments=parsed_args,
                        normalized_signature=signature,
                        status="executed",
                        result=result,
                    )
                )
                logs.append(
                    f"[Step {step}/{max_steps}] Kết quả {tool_name}: "
                    f"{json.dumps(result, ensure_ascii=False)}"
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        if loop_detected:
            final_answer = _synthesize_after_loop_guard(
                active_client, active_model, messages, tool_traces, logs
            )
            break
    else:
        # Exhausted all max_steps without a final plain-text completion.
        step_budget_exceeded = True
        stop_reason = "step_budget_exceeded"
        logs.append(
            f"[Step Budget] Đã hết ngân sách bước ({max_steps}/{max_steps}). "
            "Dừng an toàn và trả về thông báo fallback."
        )
        final_answer = _build_fallback_answer("step_budget_exceeded", tool_traces)

    logs.append(
        f"[Summary] stop_reason={stop_reason}, steps_used={steps_used}/{max_steps}, "
        f"loop_detected={loop_detected}, step_budget_exceeded={step_budget_exceeded}"
    )

    return AgentRunResult(
        query=user_message,
        classification=classification,
        steps_used=steps_used,
        max_steps=max_steps,
        stop_reason=stop_reason,
        loop_detected=loop_detected,
        step_budget_exceeded=step_budget_exceeded,
        tool_traces=tool_traces,
        final_answer=final_answer,
        logs=logs,
    )
