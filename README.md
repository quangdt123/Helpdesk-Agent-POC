# Helpdesk-Agent-POC

**Lab Buổi 1 · Helpdesk Agent tối thiểu** — Xây dựng trợ lý chăm sóc khách hàng (Helpdesk Agent) cho một doanh nghiệp bán lẻ hư cấu, tích hợp:
1. Phân loại ý định khách hàng & trích xuất thực thể bằng **Pydantic Structured Output**.
2. Tra cứu dữ liệu đơn hàng và tồn kho từ JSON thông qua **Tool Calling**.
3. Vòng lặp Agent có kiểm soát **ngân sách bước (`max_steps`)** và **bộ phát hiện lặp (`loop detection`)**.

---

## 1. Hồ sơ doanh nghiệp hư cấu

- **Thương hiệu:** **TechNova Store** (Cửa hàng Thiết bị Công nghệ & Phụ kiện TechNova)
- **Lĩnh vực kinh doanh:** Bán lẻ laptop, màn hình, thiết bị ngoại vi (bàn phím cơ, chuột không dây, tai nghe) và phụ kiện công nghệ chính hãng tại Việt Nam.
- **Kênh hỗ trợ:** Tổng đài CSKH, Live Chat & Helpdesk Agent (08:30 – 21:00 hằng ngày).
- **Chính sách cơ bản:**
  - **Vận chuyển:** Giao nhanh nội thành TP.HCM & Hà Nội trong 24–48 giờ; giao hàng toàn quốc từ 2–5 ngày làm việc. Miễn phí giao hàng cho đơn từ `1.000.000 VNĐ`.
  - **Đổi / Trả hàng:** Hỗ trợ đổi mới 1–1 hoặc hoàn tiền trong vòng **7 ngày** kể từ ngày nhận hàng nếu sản phẩm còn nguyên tem/hộp hoặc phát sinh lỗi phần cứng từ nhà sản xuất.
  - **Bảo hành:** Bảo hành chính hãng **12–24 tháng** tùy dòng sản phẩm (tra cứu theo mã đơn hàng hoặc số điện thoại mua hàng).

---

## 2. 5 loại yêu cầu khách hàng thường gặp

Hệ thống phân loại tin nhắn đầu vào thành 1 trong 5 nhóm ý định nghiệp vụ chính (cùng nhóm `other` cho các câu hỏi ngoài phạm vi):

| Mã `intent` | Tên loại yêu cầu | Mô tả & thông tin thường đi kèm |
|---|---|---|
| `order_status` | **Tra cứu trạng thái đơn hàng** | Khách hỏi đơn hàng đang xử lý/đang giao tới đâu, dự kiến khi nào nhận (thường kèm `order_id` như `DH1001` hoặc `phone`). |
| `inventory_check` | **Kiểm tra tồn kho sản phẩm** | Khách hỏi sản phẩm còn hàng hay hết hàng, số lượng tồn kho, kho lưu trữ hoặc giá bán theo tên sản phẩm / mã SKU. |
| `return_exchange` | **Yêu cầu đổi / trả hàng** | Khách muốn đổi mẫu/đổi mới, trả hàng hoàn tiền trong hạn 7 ngày hoặc báo sản phẩm bị lỗi kỹ thuật sau khi nhận. |
| `warranty_product_info` | **Thông tin bảo hành & sản phẩm** | Khách hỏi thời hạn bảo hành, quy trình gửi bảo hành hoặc thông số, tư vấn tương thích sản phẩm. |
| `shipping_complaint` | **Khiếu nại giao hàng chậm / vận chuyển** | Khách phản ánh đơn hàng giao trễ hạn dự kiến, shipper chưa liên hệ hoặc tình trạng kiện hàng có vấn đề. |

---

## 3. Cấu trúc thư mục dự án

```text
Helpdesk-Agent-POC/
├── .env                  # Biến môi trường API key (không commit lên Git)
├── .gitignore            # Bỏ qua .env, __pycache__/, .venv/
├── README.md             # Hồ sơ doanh nghiệp & tài liệu dự án
├── main.py               # Script chạy thử nghiệm 3 tình huống mẫu
├── data/
│   ├── orders.json       # Dữ liệu đơn hàng mẫu
│   └── inventory.json    # Dữ liệu tồn kho sản phẩm mẫu
├── runs/
│   └── buoi1.txt         # Log thực thi 3 câu hỏi mẫu
└── src/
    ├── __init__.py
    ├── schemas.py        # Pydantic schema phân loại ý định & trích xuất thực thể
    ├── classifier.py     # Hàm phân loại ý định bằng LLM Structured Output
    ├── tools.py          # Công cụ tra cứu đơn hàng (lookup_order) & tồn kho (lookup_inventory)
    └── agent.py          # Helpdesk Agent loop với step budget & loop detection
```

---

## 4. Hướng dẫn cài đặt & chạy thử

### Cài đặt môi trường
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install openai pydantic python-dotenv
```

### Cấu hình `.env`
```env
FITAI_API_KEY=your_api_key_here
FITAI_BASE_URL=https://api-fit.hcmus.edu.vn/v1
FITAI_MODEL=Qwen-27B
```

### Chạy demo 3 câu hỏi mẫu
```powershell
python main.py
```
Kết quả thực thi sẽ được hiển thị trên console và lưu vào `runs/buoi1.txt`.
