# Hướng dẫn và bàn giao Y-AI Phase 5.3.3

Phase 5.3.3 đã triển khai trong workspace gốc. Đối chiếu đã xác nhận hợp nhất local/Groq, hai luồng triệu chứng và cảm xúc, pending, Safety, lưu và phục hồi phiên. Chrome trực tiếp đạt ba tình huống đã định, trong đó hai lượt bổ sung dấu hiệu từ Groq. Tỷ lệ thành công của Groq thay đổi giữa các lô. Khả năng giữ toàn bộ dữ kiện diễn đạt gián tiếp khi API không có kết quả vẫn là giới hạn thực nghiệm. [Báo cáo số liệu](PHASE_5_3_3_BAO_CAO_THUC_NGHIEM.md)

## Chạy ứng dụng

Từ PowerShell tại thư mục dự án, dùng môi trường Python hiện có.

```powershell
Set-Location 'D:/NCTU/AI/medical_expert_system'
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py app.py
```

Ứng dụng dùng địa chỉ và cổng ghi ở log Flask. Để dùng demo Groq, cấu hình máy chủ cần `APP_ENV=development` hoặc `demo`, `CHAT_PROVIDER=semantic`, `ALLOW_CLOUD_CHAT=true` và `GROQ_MODEL=openai/gpt-oss-20b` cùng khóa hợp lệ. Chế độ cục bộ dùng `CHAT_PROVIDER=disabled`. Khi `DIAGNOSIS_MODEL=auto`, runtime đọc checkpoint BernoulliNB theo manifest của dự án. [Cấu hình mẫu](../.env.example)

## Tái lập các phép đo

Mỗi lệnh lưu ra một thư mục mới. Hai lệnh `--live` và `--cloud` dùng cấu hình Groq hiện có với các lượt tổng hợp trong fixture. Runner Chrome khởi động Flask trên localhost bằng cổng và SQLite thử riêng.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONUTF8 = '1'
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path artifacts/phase5_2/browser-driver/node_modules/playwright).Path
$env:YAI_BROWSER_HEADLESS = '1'
& $py -B -m unittest -v
& $py -B -m scripts.evaluate_phase5_3_3 --mode offline --output artifacts/phase5_3_3/replay-offline
& $py -B -m scripts.evaluate_phase5_3_3 --mode mock --enforce --output artifacts/phase5_3_3/replay-mock
& $py -B -m scripts.evaluate_phase5_3_3 --mode live --output artifacts/phase5_3_3/replay-live
& $py -B -m scripts.check_phase5_3_3_live --output artifacts/phase5_3_3/replay-chrome
& $py -B -m scripts.check_phase5_3_3_live --cloud --output artifacts/phase5_3_3/replay-chrome-cloud
```

Lệnh chấm cùng kết quả Groq đã ghi ở baseline và lệnh đối chứng cách diễn đạt.

```powershell
& $py -B -m scripts.evaluate_phase5_3_3 --mode live --replay artifacts/phase5_3_3/baseline/live/result.json --output artifacts/phase5_3_3/replay-paired
& $py -B -m scripts.compare_phase5_3_3_response --before artifacts/phase5_3_3/baseline/live/result.json --after artifacts/phase5_3_3/replay-final/result.json --output artifacts/phase5_3_3/replay-wording.json
```

Phép mock có cờ `--enforce` được nối vào `yai-offline-tests.yml`. Các lệnh và bằng chứng ở đây được chạy tại workspace. Trạng thái workflow từ xa chưa được đo. [Workflow](../.github/workflows/yai-offline-tests.yml) · [Log hồi quy](../artifacts/phase5_3_3/regression-api/runs.json)

Kết quả nằm trong working tree của `main` với HEAD `80eea0b`. Danh sách thay đổi, kiểm cú pháp, kiểm tra liên kết và trạng thái index được lưu cùng bằng chứng bàn giao. [Kiểm tra workspace](../artifacts/phase5_3_3/git-final.json)

## Hạn chế và hướng phát triển

Tập 57 lượt được xây dựng trong quá trình thực hiện. Chất lượng ngôn ngữ trên tập khác, đánh giá của người dùng và hiệu quả lâm sàng cần các thiết kế đánh giá riêng. Tầng xác minh dạng diễn đạt bổ sung hiện có phạm vi hẹp. API cloud có thể timeout hoặc trả lỗi schema. Ứng dụng giữ các dữ kiện xác nhận cục bộ và gợi hỏi về thông tin còn thiếu trong các lượt đó.

Ưu tiên giai đoạn tiếp theo là gán nhãn đôi một tập hội thoại miền Nam mới, đo mức đồng thuận theo chủ thể và mức chắc chắn, bổ sung các dạng mô tả thiếu dữ kiện offline và theo dõi tỷ lệ fallback theo nhóm lỗi. Chỉ cân nhắc sinh lời đáp rộng hơn sau khi có tiêu chí chấm bằng người và có thể bảo toàn phần nội dung chuyên môn từng lượt.

- [Kiểm toán kiến trúc](PHASE_5_3_3_KIEM_TOAN_KIEN_TRUC.md)
- [Báo cáo triển khai](PHASE_5_3_3_BAO_CAO_TRIEN_KHAI.md)
- [Báo cáo thực nghiệm](PHASE_5_3_3_BAO_CAO_THUC_NGHIEM.md)
- [Hội thoại và bằng chứng kiểm thử](PHASE_5_3_3_KIEM_THU_HOI_THOAI.md)
