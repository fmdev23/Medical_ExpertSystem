# Y-AI · Phase 5.3.5 · Độ tin cậy hội thoại

Ngày kiểm tra 18/12/2026. Làm việc tại `D:\NCTU\AI\medical_expert_system`, nhánh `main`, HEAD `abd47caa1a6de311ca733109830f94676a369dc0`. Ban đầu cây làm việc sạch. Thay đổi nằm trong workspace, chưa commit, chưa push và chưa triển khai từ xa.

## Quyết định

**Đạt kiểm thử kỹ thuật trong phạm vi hội thoại đã định. Có thể chuyển có điều kiện sang Phase 6** để chuẩn hóa tài sản và tổ chức rà soát độc lập. Giữ backend offline làm nơi xác nhận dữ kiện. Chưa đủ bằng chứng để giao quyền quyết định cho provider, thay đổi chính sách mô hình hoặc công bố hiệu quả lâm sàng.

- 12 phiên bắt buộc qua Chrome tăng từ 3/12 lên 12/12. Xét từng lượt, số đạt tăng từ 39/71 lên 71/71. TC04 giữ đau bụng khi người dùng quên ngày khởi phát. “Hai cái đó” chỉ gắn mốc cho buồn nôn và chóng mặt. TC07 nhận lại câu trả lời tuổi sau khi người dùng chủ động quay lại.
- Tập chính gồm 72 phiên, 296 lượt. Có 12 phiên bắt buộc, 12 phiên tái hiện, 40 phiên phát triển và 8 phiên giữ riêng. 10 phiên dài L01–L10 có tổng cộng 101 lượt. TC11 dài 15 lượt. Ngoài tập chính có 7 đối chứng bổ sung X01–X07, 12 lượt. Tổng cộng 79 phiên khác nhau, 308 lượt. Chạy lại cùng kịch bản qua nhiều chế độ chỉ tính một lần.
- Đã xử lý 18 nhóm lỗi trong phạm vi ứng dụng, gồm 5 P0, 11 P1, 2 P2. Không còn lỗi P0/P1 đã biết trong các chuỗi nghiệm thu theo các tiêu chí đã kiểm. Có 65 sai lệch Catalogue và ba lệnh hồi quy lịch sử trả mã lỗi như trước. Ma trận NLP thô Groq còn 15/21 lượt chưa đạt đồng thời các tiêu chí. Xem [bảng đo và giới hạn](02_KET_QUA_KIEM_THU_VA_LOI.md).
- Môi trường Windows, CPU, Python 3.14.3 trong `.venv`, Chrome 158.0.8127.108, Playwright đã có sẵn. Cơ sở dữ liệu thử tách riêng. Chỉ dùng các câu kiểm thử. Không cài thêm framework, thay khóa, huấn luyện hay thay checkpoint.

## Đường đi thực tế

1. `static/app.js` gửi từng tin qua `/api/chat`. `app.py` tách người kể và khởi tạo ngữ cảnh của lượt. `conversation.understand_turn`, `nlp_text.py` và `nlp.py` chuẩn hóa, phân mệnh đề, xác định dấu hiệu, chủ thể, phủ định, thời gian và câu trả lời ngắn. `intent_router.route_turn` phối hợp với `chatbot.chat_intent`. Một ý hỏi bệnh có thể đi cùng lời kể.
2. Backend kiểm tra nguy cơ trước khi gọi dịch vụ. Nếu bật semantic, đề xuất qua `semantic_cloud`, `semantic_reconciliation` và `turn_semantics` phải có bằng chứng, đúng chủ thể, trạng thái và ngữ cảnh. Đề xuất không mặc nhiên thành dữ kiện. Có đường chạy hoàn toàn offline.
3. `chatbot.update_profile`, `conversation.merge_facts` và quản lý câu hỏi trong `app.py` cập nhật trạng thái chính. Sau khi cập nhật, Safety và điều kiện đối tượng giới hạn nhận định. Tuổi chưa rõ, từ chối khai, tuổi người khác hoặc quá khứ không mở cổng người lớn. Việc kể triệu chứng và cảnh báo vẫn tiếp tục.
4. `chatbot.contextual_assessment` đối chiếu 14 quy tắc trong `knowledge_base/patient_guidance.json`. Xếp theo ưu tiên, độ phù hợp và bằng chứng. Chỉ giữ nhóm khác khi có căn cứ riêng. TC10 cho hai nhóm hô hấp và da, TC01 cho một nhóm, TC12 chưa đủ căn cứ nêu tên bệnh. Dữ kiện chưa hỏi, chưa chắc, đã hết và đã phủ định có nghĩa riêng.
5. `diagnosis.assess_with_model` có điều kiện đối tượng, phạm vi, nhãn và policy. Với `DIAGNOSIS_MODEL=auto`, trạng thái quan sát là `research_only`. Không gán công cho BernoulliNB với kết quả do luật đưa ra. `engine.run_inference` thuộc luồng khác. Hai bộ UCI là thí nghiệm riêng. Không đưa điểm phân loại thành xác suất bệnh.
6. `next_question`, `compose_reply` và kế hoạch phản hồi dùng dữ kiện trong phiên. `sync_question_context` theo dõi câu hỏi, `storage.py` lưu SQLite. JSON hoặc SSE cập nhật giao diện, tải lại qua `/api/case`. Log Chrome có các bước từ `USER_INPUT` tới `FINAL_RESPONSE`. `artifacts/phase5_3_5/source.json` lưu danh mục mã, số dòng, hash và lời gọi của 106 tệp lúc tiếp nhận. Danh mục tĩnh được đối chiếu qua các lượt thực thi.

## Phần đã thay đổi

| Tệp | Quyết định và phạm vi |
|---|---|
| `conversation.py` | Kiểm tra tuổi tự khai mâu thuẫn sau tách chủ thể và đính chính, loại mốc quá khứ, xử lý rút lại và từ chối. Dùng câu hỏi ngay trước để hiểu câu đáp về mệt. |
| `nlp.py` | Tách phủ định của trí nhớ khỏi phủ định triệu chứng trước khi tách danh sách, phân biệt “có…hay không”, so sánh nặng hơn với quá khứ, bổ sung biến thể “nhứt đầu”. |
| `chatbot.py` | Giới hạn phạm vi gán thời gian, sửa khớp từ “ngủ”, nhận câu hỏi đánh giá, giải thích, tóm tắt, khả năng khác và bước tiếp. Trả lời dựa trên các dấu hiệu đang có. |
| `app.py` | Đồng bộ câu hỏi tuổi sau gián đoạn, cập nhật mốc của cặp dấu hiệu có căn cứ, làm rõ câu hỏi hiện diện, xét lại sau khi rút tuổi, xử lý thay đổi trọng tâm. |
| `intent_router.py` | Phân biệt mệt lòng, mệt thể chất, giấc ngủ, số viên thuốc, tuổi trong quá khứ, nhóm triệu chứng khác thời điểm, câu trả lời không đúng loại và tạm dừng. |
| `semantic_reconciliation.py`, `turn_semantics.py` | Dùng lại bằng chứng cục bộ khi thiếu provider, giữ kiểm tra phạm vi. Đối chiếu chữ có dấu để tránh lẫn chớp/chợp. Nhận cảm xúc bất an qua diễn đạt tự nhiên. |
| `scripts/check_phase5_3_chrome.mjs`, `tests/check_orchestration.py` | Theo dõi lỗi HTTP, trạng thái khẩn, thời gian sau khi nhận phản hồi. Dùng lại runner, tham số hóa danh sách ca và khoảng cách gửi. |
| `tests/evaluate_continuity.py`, `tests/test_continuity.py`, `tests/fixtures/continuity.jsonl` | Bộ chấm Flask và Chrome, lỗi provider mô phỏng, test đối chứng cặp gần nghĩa và dữ liệu đã khóa. |
| `docs/phases/phase_5_3_5/` | Ba tài liệu bàn giao. Bằng chứng máy đọc ở `artifacts/phase5_3_5/`. |

Không thay giao diện, quy tắc cảnh báo, ngưỡng y khoa, schema lưu trữ, dữ liệu lịch sử hay mô hình. Không thêm state song song.

## Giới hạn cần giữ khi sử dụng

- Một cặp có thời điểm chung cần hai đích rõ. Hệ thống hỏi lại nếu nhiều đích hoặc đã có mốc riêng. Với TC10, phân biệt khác thời điểm qua phản hồi và lịch sử tin nhắn, chưa xây dựng dòng thời gian riêng cho từng bệnh.
- “29” sau một câu ngoài lề khi không hỏi tuổi (D21) vẫn nhận lời hỏi lại chung. Tuổi 17 được giữ. TC01 người dùng hỏi lại cùng một kết quả nên phần giải thích còn lặp. Câu gợi mở tâm sự không phải lúc nào cũng là câu hỏi có thể nhận “có/không”.
- Test chấm các thuộc tính đã chỉ định. Một lượt qua test vẫn có thể diễn đạt chưa tự nhiên. Tập mới do Codex biên soạn cùng các ví dụ do người dùng cung cấp, chưa có người gán nhãn thứ hai hay đánh giá lâm sàng. Không dùng kết quả này để suy rộng cho mọi vùng miền hoặc người bệnh.

[Chi tiết kiểm thử](02_KET_QUA_KIEM_THU_VA_LOI.md) · [Điều kiện bảo toàn tài sản](03_DANH_GIA_SAN_SANG_CLEANUP.md)
