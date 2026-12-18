# Kế hoạch Phase 6 và danh mục bảo vệ Đồ án 2

Đây là danh mục đề xuất. Phase 5.3.6 giữ nguyên tài sản, chưa dọn thư mục hay thay checkpoint.

## Những gì cần giữ

| Nhóm | Vị trí và lý do |
|---|---|
| Chạy ứng dụng | `app.py`, `conversation.py`, `chatbot.py`, `intent_router.py`, các module NLP, Safety, ngữ nghĩa, tri thức, chẩn đoán, provider, `storage.py`, `templates/`, `static/`, `requirements.txt` cùng các import liên quan. Giữ chế độ offline làm đường chạy mặc định cho hội đồng. |
| Nghiên cứu | Giữ `train.py`, `diagnosis_training.py`, `diagnosis_data.py`, `engine.py`, `rules_vie.py`, các script so sánh và đánh giá trong `scripts/`. Phân biệt baseline nghiên cứu với đường gọi khi chat. |
| Dữ liệu | Giữ nguyên DDXPlus, Early Diabetes và Acute Inflammations ở `data/raw/`, manifest, split và điều kiện sử dụng. Không gộp nhãn. Giữ các nguồn NLP riêng. |
| Checkpoint | Giữ ba tệp `*_best.joblib`, hai checkpoint assertion cùng manifest và mã băm. Không suy ra mô hình đang phục vụ chỉ từ sự tồn tại của tệp. |
| Bằng chứng nghiên cứu | Giữ `artifacts/experiments.csv` và `.json` cùng báo cáo lựa chọn 21 tổ hợp. Tách ma trận này khỏi 21 câu thử Groq. |
| Kiểm thử | Giữ `test_app.py`, `tests/`, các fixture trong `data/`, các phiên bản oracle gốc và revision, workflow. Giữ cả trường hợp sai. |
| Báo cáo | Giữ `docs/phases/`, tài liệu NLP và mốc lịch sử để giải thích thay đổi hợp đồng. |
| Chứng cứ cục bộ | Giữ `artifacts/phase5_3_6/a23cdbb/`, nhất là ảnh, transcript, SHA, điểm lần mở đầu, log gốc và SQLite tổng hợp. Tệp bị ignore không tự đi theo Git. |
| Trung gian | `.codex/work/phase_5_3_6/` chứa script dựng ca, kiểm tra, phát lại và tổng hợp riêng cho máy. Giữ tới khi tái lập được từ một quy trình ổn định. |
| Có thể xem xét sau | Cache Python, log lặp và DB tạm do chính runner tạo. Chỉ lập danh sách sau khi đối chiếu hash và xác nhận không phải dữ liệu thật. Không xóa tệp theo tên thư mục đơn thuần. |

## Thứ tự đề xuất

1. Hai người chấm riêng các ca quá khứ, triệu chứng chưa rõ và câu nhiều nghĩa. Đánh dấu bất đồng, lưu lý do, tạo phiên bản mới tách khỏi oracle hiện hành. Khóa theo nhóm hội thoại trước khi chạy.
2. Ưu tiên kiểm tra lại báo cáo thời gian, liên kết câu trả lời với đích câu hỏi và nội dung cần hỏi thêm. Giữ kiểm soát tuổi, chủ thể, dữ kiện, nguồn và Safety ở backend.
3. Chạy kiểm thử trên cấu hình máy trình diễn. Dùng SQLite trống và ca mô phỏng, trình diễn đổi chủ đề, phủ nhận tuổi, hỏi lại kết quả, reset và khôi phục. Đối chiếu ảnh với `/api/case` và bản lưu.
4. Khi trình bày, tách điểm trích xuất, tỷ lệ từ chối, độ nhất quán lưu trữ và chất lượng lời đáp. Không dùng điểm của bộ phân loại để diễn giải xác suất mắc bệnh. Không cấp quyền chẩn đoán cho provider.
5. Chỉ đóng gói dữ liệu được phép chia sẻ. Loại cấu hình bí mật, hội thoại thật và thông tin định danh khỏi bộ trình chiếu. Lưu riêng hướng dẫn phục dựng môi trường.

