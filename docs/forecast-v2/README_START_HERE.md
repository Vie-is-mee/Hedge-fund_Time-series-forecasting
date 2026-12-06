# Start here — Forecast V2 agent pack

Dự án: `Vie-is-mee/Hedge-fund_Time-series-forecasting`. POSEIDON không thuộc phạm vi, giữ nguyên bản dự thi. Đây là bộ chỉ dẫn xây dựng, không phải mã nguồn V2 đã hoàn tất. Giải nén ZIP tại root repo; ZIP chứa đúng `docs/forecast-v2/` và không overwrite code gốc. Kiểm tra git status, tránh ghi đè docs nếu đã có; nếu có file trùng, so sánh và sao lưu trước khi chép. Các file:

- `FORECAST_V2_TECHNICAL_SPEC.md` — đầy đủ audit, kiến trúc, data contract, split, preprocessing, models, metrics, public/synthetic datasets, performance, gates.
- `FORECAST_V2_AGENT_MASTER_PROMPT.md` — toàn ngữ cảnh và hướng dẫn thực thi.
- `FORECAST_V2_TASK_GRAPH.json` — machine-readable DAG và nghiệm thu.
- `README_START_HERE.md` — file này.

## Prompt khởi động (copy vào phiên agent mới ở root repo)

```text
Đọc đầy đủ docs/forecast-v2/FORECAST_V2_AGENT_MASTER_PROMPT.md, docs/forecast-v2/FORECAST_V2_TECHNICAL_SPEC.md, docs/forecast-v2/FORECAST_V2_TASK_GRAPH.json và README_START_HERE.md trong cùng thư mục. Bạn là Principal ML Engineer và Time-series Research Engineer. Kiểm tra repo thực tế, phản biện ngắn có căn cứ, ghi các điều chỉnh vào DECISIONS.md rồi thực thi ngay T00–T07 theo dependency. Giữ nguyên notebook/script lịch sử và thành tích TIU; không đụng POSEIDON. Kaggle TRAIN-only nếu có quyền, horizon là mã nhóm không phải số bước, không đọc test, không dùng external data cho competition lane, không tạo submission. PUBLIC_FORECAST và SYNTHETIC_LAB hoàn toàn riêng. Ưu tiên schema, split theo timestamp, fold-local preprocessing, leakage tests, baseline CPU thực, ChronoShiftBench, benchmark và streaming Parquet. Thiếu data/GPU thì chạy CPU synthetic và ghi blocker, không giả số liệu. Lưu PROGRESS/DECISIONS/AUDIT_REGISTER/RUN_REGISTRY và CV_EVIDENCE sau mỗi gate, trước compact. Chỉ tiến tới P1/P2 khi đủ điều kiện, không push/merge/deploy hay chạy dịch vụ trả phí. Bắt đầu thực thi ngay, không dừng ở kế hoạch.
```

## Khi có ít thời gian

T00–T04 là phần quan trọng nhất; sau đó actual CPU models + benchmark nhỏ (T05–T06) và streaming/README (T07). Nếu có data Kaggle TRAIN được phép, chạy lane riêng; nếu không, không tải test và không cần hỏi lại để chạy synthetic. Public Beijing là pilot ưu tiên khi có mạng/quyền; electricity là P1. Không mặc định phải train neural hoặc GPU. Mọi lệnh trong spec là giao diện cần hiện thực, không phải lệnh đã tồn tại.

## Kết quả mong muốn

Repo sạch có module V2 riêng, CPU tests và run artifacts thật, benchmark so sánh đúng, tài liệu tiếng Anh, dataset/model cards, minh chứng CV. Không có số liệu đã đo trong pack; thông tin lịch sử là thành tích đội TIU xác minh từ Kaggle. Agent cần kiểm tra môi trường, nguồn dữ liệu, quyền, code và kết quả thực tế trước khi công bố. Đừng biến nghiên cứu này thành lời khuyên đầu tư hoặc sản phẩm giao dịch.
