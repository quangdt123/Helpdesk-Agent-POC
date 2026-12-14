"""Demo runner for 3 sample customer queries with TechNova Store Helpdesk Agent."""

from datetime import datetime
from pathlib import Path
import sys

from src.agent import AgentRunResult, DEFAULT_MAX_STEPS, run_helpdesk_agent
from src.config import get_model_name

RUNS_DIR = Path(__file__).resolve().parent / "runs"
OUTPUT_LOG_FILE = RUNS_DIR / "buoi1.txt"

SAMPLE_QUERIES: list[tuple[str, str]] = [
    (
        "Tình huống 1 — Tra cứu trạng thái đơn hàng (kèm mã đơn & SĐT)",
        "Chào shop, mình muốn kiểm tra trạng thái đơn hàng DH1002 của số điện thoại 0912345678 xem đã giao tới đâu rồi ạ?",
    ),
    (
        "Tình huống 2 — Kiểm tra tồn kho nhiều sản phẩm (còn hàng & hết hàng)",
        "Bên cửa hàng còn bàn phím cơ Keychron K2 Pro và tai nghe Sony WH-1000XM5 không, giá bao nhiêu vậy?",
    ),
    (
        "Tình huống 3 — Câu hỏi phức hợp (tra cứu đơn theo SĐT + kiểm tra tồn kho)",
        "SĐT 0901234567 của mình có những đơn hàng nào vậy shop, và cho mình hỏi thêm màn hình Dell UltraSharp U2723QE hiện còn hàng không?",
    ),
]


def _format_run_report(index: int, title: str, result: AgentRunResult) -> str:
    """Format a single agent run result into a readable log block."""
    lines = [
        "=" * 80,
        f"MẪU {index}: {title}",
        "=" * 80,
        f"Câu hỏi khách hàng: {result.query}",
        "",
        "1) Phân loại ý định (Pydantic Structured Output):",
        f"   {result.classification.model_dump_json()}",
        "",
        "2) Nhật ký thực thi Agent Loop & Bộ bảo vệ (Step Budget / Loop Guard):",
    ]
    for entry in result.logs:
        lines.append(f"   {entry}")

    lines.extend(
        [
            "",
            "3) Trạng thái kết thúc:",
            f"   - stop_reason          : {result.stop_reason}",
            f"   - steps_used / max     : {result.steps_used}/{result.max_steps}",
            f"   - loop_detected        : {result.loop_detected}",
            f"   - step_budget_exceeded : {result.step_budget_exceeded}",
            "",
            "4) Câu trả lời cuối cùng của Helpdesk Agent:",
            result.final_answer,
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run all 3 sample queries and persist execution logs to runs/buoi1.txt."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    model_name = get_model_name()
    header = [
        "TECHNOVA STORE — HELPDESK AGENT POC (LAB BUỔI 1)",
        f"Thời gian chạy : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model sử dụng  : {model_name}",
        f"Step Budget    : max_steps={DEFAULT_MAX_STEPS}",
        "",
    ]

    report_sections: list[str] = ["\n".join(header)]
    for idx, (title, query) in enumerate(SAMPLE_QUERIES, start=1):
        result = run_helpdesk_agent(query, max_steps=DEFAULT_MAX_STEPS)
        report_sections.append(_format_run_report(idx, title, result))

    full_report = "\n".join(report_sections)
    OUTPUT_LOG_FILE.write_text(full_report, encoding="utf-8")
    print(full_report)
    print(f"Đã lưu toàn bộ log thực thi vào: {OUTPUT_LOG_FILE}")


if __name__ == "__main__":
    main()
