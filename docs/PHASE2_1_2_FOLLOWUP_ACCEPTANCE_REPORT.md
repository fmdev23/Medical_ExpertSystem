# Nghiệm thu Y-AI Phase 2.1.2 Follow-up

Ngày 08/12/2026. **NOT ACCEPTED — Chưa đủ điều kiện chuyển giai đoạn.** Kiểm toán bắt đầu từ commit `0b605861cd07230ff4fb045bf8158626024c172d` trên `main`. Các thay đổi nằm trong working tree. Bộ hồi quy nguyên văn còn 171 lượt lệch kỳ vọng và ma trận thời gian còn có câu nhiều mốc chưa biểu diễn được. [Báo cáo kiểm toán](PHASE2_1_2_FOLLOWUP_AUDIT.md)

## Lỗi và thay đổi

Ghi nhận **15 nhóm lỗi hoặc giới hạn**, gồm 3 P0, 5 P1 và 7 P2. Đã xử lý 13 nhóm. Còn một nhóm P1 về thời điểm nhiều mốc hoặc hoàn cảnh theo bữa ăn và một nhóm P2 về câu chào có tiếng đệm.

| Mức | Hiện tượng và nguyên nhân | Kết quả và phạm vi thay đổi |
| --- | --- | --- |
| P0 | Mệnh đề giả định nuốt phần khó thở có thật sau “nhưng giờ” | `nlp.py` và `safety.py` giữ mệnh đề thực. Ca kiểm thử lên cờ khó thở nặng và không tạo fact ho từ vế giả định. |
| P0 | Sưng lưỡi đột ngột khi chủ thể đứng trước không khớp mẫu | `safety.py` nhận thứ tự từ này và giữ tiêu chí đột ngột có sẵn. |
| P0 | Lời báo phơi nhiễm độc chất rõ ràng rơi vào fallback | `safety.py` nhận lời báo uống hoặc nuốt nhầm một số chất nguy hiểm. Ca phủ định và giả định không lên cờ. |
| P1 | Câu đáp kết hợp mốc và hoàn cảnh thiếu fact theo triệu chứng | `chatbot.py`, `intent_router.py` và `app.py` đọc hai thành phần, giữ bối cảnh đã ghi và hỗ trợ mốc tương đối hoặc mốc gắn với một hoạt động. Trường hợp người dùng bổ sung mốc khi đang trả lời trường khác cần có đúng một triệu chứng gần và phù hợp. |
| P1 | Câu “đỡ hơn” sau khi quay lại chủ đề bị từ chối vì fact cũ | `conversation.py` và `app.py` dùng lượt quay lại làm mốc tham chiếu trong giới hạn. Khi cảm xúc và thể chất đều là đối tượng có thể được nhắc đến, phản hồi hỏi rõ. |
| P1 | “Giờ hết rồi” tự chọn triệu chứng mới nhất dù còn nhiều dấu hiệu | `conversation.py` yêu cầu tham chiếu rõ trước khi cập nhật. |
| P1 | “Đau họng thì tui đã hết rồi” giữ fact hiện tại khi vắng checkpoint assertion | `nlp.py` xử lý chủ ngữ xen giữa tên triệu chứng và cụm hồi phục. Fact ho trong cùng ca vẫn hiện diện. |
| P1 còn mở | “Tối qua có một lần, sáng nay lại bị” và “ăn xong mới thấy đau” vẫn dẫn tới hỏi lại chung | Cần lưu từng lần xuất hiện và làm rõ triệu chứng được tham chiếu cho từng lần. |
| P2 | Lời cảm ơn có bổ ngữ, giả định có lời dẫn và câu hỏi nguyên nhân có giả thuyết dễ đi nhầm tuyến | `chatbot.py` và `intent_router.py` cải thiện ba tuyến. Hai loại câu hỏi giữ nguyên facts. |
| P2 | Dữ kiện mới phủ định bị câu nhắc dấu hiệu đã hết lấn át. Lượt hỏi đánh giá lại thiếu giải thích cổng tuổi | `chatbot.py` ưu tiên phủ định mới và giải thích điều kiện tuổi khi câu hỏi tuổi đang chờ. |
| P2 | Nhãn xử lý đổi sau tải lại khi lượt cuối là xã giao | `app.py` lưu metadata hiển thị của lượt xã giao với state phiên. Phép thử Chrome đối chiếu trước và sau refresh. |
| P2 còn mở | “Dạ xin chào” rơi vào fallback | Ca vẫn có trong oracle. Facts rỗng đúng. |

Đối chiếu phạm vi cảnh báo với nguồn ngày 08/12/2026. Các biến thể ngoài phạm vi luật và khả năng sử dụng lâm sàng cần thẩm định chuyên môn. [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/) · [NHS về phản vệ](https://www.nhs.uk/conditions/anaphylaxis/) · [NHS về ngộ độc](https://www.nhs.uk/conditions/poisoning/) · [NHS về dấu hiệu đột quỵ](https://www.nhs.uk/conditions/stroke/symptoms/)

## Holdout và cách chấm

Tập đầu có 45 lượt và 10 phiên, đóng băng trước khi chạy. Lần mở đầu cho facts 44/45, nội dung 40/45, intent 39/45 và Safety 45/45. Sau khi dùng để sửa mã, tập được giữ nguyên kỳ vọng làm development. Tập kế tiếp có 46 lượt và đạt từng trục với checkpoint local, nhưng Chrome phát hiện lỗi nhãn hiển thị còn chế độ thiếu checkpoint phát hiện lỗi phục hồi. Phiên 20 lượt `FINAL-10` được giữ làm ca phát triển. `FINAL-11` thay ca này, cùng chín phiên chưa được dùng để chỉnh mã ở vòng thay thế.

Tập nghiệm thu có 10 phiên, 46 lượt và SHA-256 `469f52111086774997aac30e919e5702c92c0e914b1d604eaae8ec96d3d30f23`. Facts so toàn bộ map trạng thái nên phát hiện cả fact dư. Subject và Safety được chấm theo từng đối tượng. Intent, pending có nhãn, bốn lượt thời gian chi tiết và các cụm ý phản hồi được đối chiếu với oracle viết sẵn. Lượt chào có tiếng đệm bị fallback. Lượt khai tuổi lệch nhãn intent dù tuổi, facts và kết quả đúng theo state. Đây là holdout nội bộ cùng bên xây dựng và kiểm toán.

Đối chiếu chính xác văn bản cho kết quả 0 lượt trùng nguyên văn với fixture cũ trong thư mục dữ liệu. Phép kiểm này đo trùng nguyên văn và vẫn có thể gặp sự trùng lặp về chủ đề hoặc cấu trúc.

## Kết quả

| Nhóm | Pass | Fail | Skip hoặc phạm vi |
| --- | ---: | ---: | --- |
| Unit/API local | 110 | 0 | 0, có chạy test DDXPlus đổi kết quả sau đính chính ho |
| Phase 1 và Phase 2 | 96 và 133 lượt | 0 | Local theo workflow CI |
| NLP v2 và v3 development | 21 và 45 lượt | 0 | Regression NLP |
| NLP v3.0.3 locked | 8 ca đơn và 6 lượt hội thoại | 0 | Giữ kỳ vọng đã khóa |
| Phase 2.1 challenge và holdout cũ | 28 và 26 lượt | 0 | API |
| Phase 2.1.1 development và holdout cũ | 15 và 18 lượt | 0 | API |
| Phase 2.1.2 và Phase 2.1.1 regression | 104 và 42 lượt | 0 | Chrome thật |
| Holdout thay thế, facts/chủ thể/persistence | 46/46 mỗi trục | 0 | Temporal 4/4, pending có nhãn 2/2 |
| Holdout thay thế, intent và nội dung | 44/46 và 45/46 | 2 và 1 | 95,7% và 97,8% |
| Holdout thay thế, Safety | 46/46 | 0 | 8 TP, 38 TN, 0 FP, 0 FN trong tập |
| SQLite restart, Phase 2.1.2 và holdout thay thế | 16/16 và 10/10 phiên | 0 | Khôi phục state và reset cách ly |
| Legacy nguyên văn | 158/329 | 171 | Tuổi chưa biết ở 171/171 lượt lệch |
| Legacy đối chứng có khai tuổi | 329/329 | 0 | Preamble 30 tuổi chỉ trong phép đối chứng |

Kiểm thử thiếu checkpoint chạy riêng với model bệnh disabled và đường tải assertion vắng file. Holdout thay thế đạt 46/46 về facts và Safety ở chế độ này. Không huấn luyện hoặc ghi đè checkpoint. Kiểm thử trên Chrome 158 xem xét SSE/JSON, trạng thái tải, sidebar, tóm tắt, refresh, reset, nhiều tab và lỗi kết nối. Ba lượt chạy Chrome ghi nhận 0 lỗi trang và 0 lỗi console. Thử nghiệm độ trễ giữ phản hồi cũ cho đến sau reset và xác nhận chỉ fact mới xuất hiện. Script browser báo lỗi console ứng dụng và lỗi trang như lỗi kiểm thử.

Một lần dọn thư mục tạm của bài thử restart gặp Windows WinError 32 khi log tiến trình còn mở. Chạy lại cùng hàm đối chiếu với thư mục hiện vật bền vững, khôi phục 10/10 phiên và đối chiếu 46 lượt thành công. Điểm và log Flask nằm trong `signed-off/restart-holdout-evidence/`.

## File và bằng chứng

- `app.py`, `conversation.py`, `chatbot.py`, `intent_router.py`, `nlp.py`, `safety.py` xử lý phạm vi cảnh báo, thời gian, ngữ cảnh, hồi phục, state và phản hồi.
- `test_phase2_1_2.py`, `scripts/check_phase2_chrome.mjs`, ba tệp JSONL follow-up và `.gitattributes` cung cấp ca tái hiện, oracle, kiểm tra console và chuẩn dòng LF.
- Hai báo cáo follow-up ghi trạng thái trước sửa và nghiệm thu. Dữ liệu thô lưu dưới `artifacts/phase2.1.2-followup/`, gồm baseline, transcript API và Chrome, đối chiếu tuổi, SQLite restart, hash nguồn và kết quả các vòng holdout.

Tái lập bằng Python trong `.venv` tại thư mục dự án, với `CHAT_PROVIDER=disabled` và `ALLOW_CLOUD_CHAT=false`. Lệnh `python -B -m unittest -v` chạy bộ unit/API. Nối chín dòng đầu của `data/phase2_1_2_followup_holdout_final.jsonl` với dòng trong `data/phase2_1_2_followup_replacement.jsonl`, dùng UTF-8 và LF. Truyền file ghép cùng hash nêu trên qua `--suite` và `--expect-sha` cho `scripts.evaluate_phase2_1_1`. Chương trình `scripts/check_phase2_chrome.mjs` dùng cùng file ghép, Chrome đã cài và một Flask loopback sử dụng SQLite dành riêng cho bài thử.

Điều kiện hồi quy nguyên văn 100% chưa đạt. Thay tuổi trong chính fixture cũ hoặc bỏ cổng tuổi sẽ thay đổi điều kiện cần kiểm chứng. Cần tiếp tục xử lý các câu diễn biến theo nhiều lần xuất hiện và hoàn cảnh. GitHub Actions của follow-up chưa có run vì chưa đủ điều kiện push. Kết quả CI của commit nền thuộc bản trước.
