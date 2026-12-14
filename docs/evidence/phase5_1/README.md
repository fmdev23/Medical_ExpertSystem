# Bằng chứng đồ án · Y-AI Phase 5.1

Biểu đồ dùng cùng bộ phát triển đã khóa gồm 61 lượt và 16 phiên. Cột lượt đạt yêu cầu toàn bộ điều kiện được gán cho lượt. Các cột còn lại dùng từng mẫu số của phép đo. Các bài kiểm thử mô phỏng tình huống hội thoại, nhãn đang chờ rà soát lần hai. [Phương pháp, mẫu số theo nhóm và giới hạn](../../PHASE5_1_IMPLEMENTATION_REPORT.md)

![So sánh trước và sau về F1 triệu chứng, trạng thái, slot, pending và lượt đạt](hoi-thoai-va-slot.svg)

| Chỉ số | Phase 5 | Phase 5.1 |
| --- | ---: | ---: |
| Micro-F1 theo mã triệu chứng | 95,24% | 100% |
| Trạng thái | 77/88 | 88/88 |
| Slots | 18/45 | 45/45 |
| Trả lời câu hỏi chờ | 4/10 | 10/10 |
| Lượt đạt toàn bộ điều kiện | 37/61 | 61/61 |

Tập thử thách khóa riêng đạt 19/23 ở lần mở đầu và 23/23 khi được phát lại làm hồi quy sau sửa. Unit/API cuối đạt 199/199. Chrome có cửa sổ gửi 33 lượt với checkpoint ở `research_only`, 24 lượt với model tắt và 4 lượt với checkpoint thiếu. Thử nghiệm tích hợp shadow timeout dùng mock. Hai lô DeepSeek chạy thật qua TokenRouter có 27/74 lượt đạt kiểm tra JSON, 44 timeout và 3 đầu ra bị loại. Trên 27 lượt có thể đối chiếu, A/B/C đạt 27/27, 26/27 và 27/27. [Báo cáo nghiệm thu](../../PHASE5_1_IMPLEMENTATION_REPORT.md)

Hồ sơ cục bộ trong `artifacts/phase5_1/` chứa ảnh Chrome, log, bản chụp SQLite QA và transcript. Phần có thể công bố dùng số liệu tổng hợp. [Bằng chứng huấn luyện ba bộ dữ liệu và 21 tổ hợp](../../PHASE5_IMPLEMENTATION_REPORT.md)
