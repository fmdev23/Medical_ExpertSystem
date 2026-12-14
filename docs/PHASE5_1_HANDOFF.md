# Bàn giao Y-AI Phase 5.1

## 14/12/2026 · Tiếp quản

- Workspace gốc ở nhánh `main`. HEAD `da5c7500d6e7f6aa062db5b23ae05dc604f62662` là commit Phase 5. Working tree sạch trước khi viết nhật ký này.
- Đã đọc prompt Phase 5.1. Phạm vi gồm hội thoại và slot theo từng triệu chứng, Safety, kiểm thử Chrome, cùng benchmark DeepSeek tách khỏi runtime. Các tập nguồn và checkpoint Phase 5 được giữ nguyên.
- Python 3.14.3, Chrome 158.0.8127.108, Node 22.12.0 có sẵn. Chưa tìm thấy cấu hình TokenRouter opt-in và API key trong môi trường hiện hành hoặc các biến tương ứng của `.env`.
- Tiếp theo chạy baseline unit/API và Flask/Chrome trên SQLite QA, ghi lại sáu tình huống trong prompt trước khi sửa runtime.

## 14/12/2026 · Baseline và tái hiện

- Chạy `python -B -m unittest -v` đạt 187/187. Chrome có cửa sổ chạy Flask thật tại `127.0.0.1:10000`, 33 lượt trong 7 phiên trên SQLite QA. `/api/status` xác nhận BernoulliNB ở `research_only`. Đã lưu 61 lượt đối chiếu API và kiểm 7/7 SHA của dữ liệu/checkpoint. [Unit](../artifacts/phase5_1/baseline/unit.log) · [Chrome](../artifacts/phase5_1/baseline/chrome/result.json) · [Trace](../artifacts/phase5_1/baseline/comparison.json)
- Tái hiện `mới có hồi sáng nay` và `ngoài ra tôi còn bị choáng khi đột ngột đứng dậy` vào nhánh chưa hiểu. Số `2` trong vị trí đau đầu chưa vào ô laterality và vị trí cụ thể chưa nằm trong fact. Thời lượng cơn chỉ nằm trong profile ở dạng bỏ dấu. Câu `đau đầu nhưng giờ hết rồi` giữ sai trạng thái hiện tại.
- TokenRouter công bố đúng model và Chat Completions. Thử GET công khai `/v1/models` nhận HTTP 401. Môi trường chưa có API key hoặc opt-in. Đánh dấu inference thật BLOCKED. Phần lab sẽ kiểm bằng đối chứng giả lập giao thức trên dữ liệu kỹ thuật. [Trang model](https://www.tokenrouter.com/models/deepseek/deepseek-v4.1-flash-1017-free/) · [Địa chỉ API](https://www.tokenrouter.com/docs/zcode-setup/)
- Đã bắt đầu sửa lớp resolver, cách gắn slot trong facts và phân biệt tư thế với cảm giác choáng mơ hồ. Bước tiếp theo là kiểm hồi quy theo ca, hiển thị sidebar và chuẩn hóa đường xuất báo cáo.

## 14/12/2026 · Hội thoại, sidebar và Shadow Mode

- Slot lưu trong fact của từng triệu chứng. Đã tách khởi phát, vị trí, thời lượng mỗi cơn, tần suất nói rõ và tư thế gây choáng. Giữ đoạn bằng chứng nguyên văn và số lượt. Đính chính mốc cũ chỉ sửa khi tìm được một đích, trạng thái đã hết giữ phần chi tiết của đợt cũ. Sidebar lấy cùng dữ liệu với bản tóm tắt và đọc được hồ sơ JSON đời trước.
- Đợt hồi quy đầu phát hiện phạm vi phủ định độ nhạy ánh sáng và thời điểm đau bụng có thể làm lệch hợp đồng cũ. Đã chỉnh bộ gắn slot, chạy lại test migraine và Phase 3 Follow-up 33/33. Bộ phát triển đạt 61/61 lượt. Tập thử thách đạt 19/23 lần mở đầu, sau sửa các cụm tư thế, mốc buổi chiều và tai đặt đầu câu đạt 23/23 khi chạy lại. Tập đã mở được dùng làm hồi quy. [Phát triển](../artifacts/phase5_1/development-verified/result.json) · [Lần mở](../artifacts/phase5_1/challenge-first/result.json) · [Sau sửa](../artifacts/phase5_1/challenge-regression/result.json)
- Đã thêm adapter và runner Shadow trong lab. Kiểm schema, đoạn trích đúng nguyên văn, mã triệu chứng, chủ thể, loại slot và lối vào từ fixture tổng hợp. Cơ chế hybrid chỉ xây bản chiếu để chấm. Đã kiểm đối chứng timeout, JSON lỗi, sai chủ thể và tách Flask khỏi đường gọi bên ngoài. Chưa có phép đo DeepSeek thật.
- Chrome có cửa sổ đã gửi 33 lượt core và 24 lượt dài tại cổng 10000. Lần dài kiểm thêm tóm tắt tải xuống, nhiều tab, reset và retry SSE không tạo tin nhắn trùng. Test đối chứng phát hiện câu chuyển chủ đề có cấu trúc hỏi nhưng dấu chấm vẫn cần tạm dừng pending. Đã sửa và đang chốt lần kiểm cuối. [Chrome core](../artifacts/phase5_1/chrome-core/result.json) · [Chrome dài](../artifacts/phase5_1/chrome-long/result.json)

## 14/12/2026 · Nghiệm thu cục bộ

- Xác minh 199/199 unit/API, phát triển 61/61 và thử thách phát lại 23/23. Sau khi phát hiện lệch ở một lượt khai ý định hỏi ngoài lề, phân biệt lời nêu ý định với câu hỏi cạnh tranh. Phase 1 chạy lại 96/96. Ba bộ cũ còn sai lệch giữ nguyên như Phase 5. [Hồi quy](../artifacts/phase5_1/acceptance-api/runs.json)
- Chrome có cửa sổ đạt 33 lượt `auto`, 24 lượt `disabled` và 4 lượt với checkpoint thiếu. Đã đối chiếu SQLite sau reload và restart, chạy 8/8 ca đồng thời. Chrome lịch sử đạt 269/269 và Follow-up thêm 33/33. Bộ chọn nguồn đại diện đạt 56/56. [Chrome](../artifacts/phase5_1/acceptance/) · [Đối chiếu nguồn](../artifacts/phase5_1/source-spot/chrome-results.json)
- Flask và Chrome xử lý năm lượt liên quan Safety trong lúc transport Shadow giả lập đang chờ rồi trả timeout. Phép gọi suy luận thật còn BLOCKED. Kết luận kỹ thuật là giữ DeepSeek trong lab. [Timeout mock](../artifacts/phase5_1/acceptance-shadow-timeout-verified/result.json)
- Đã ghi báo cáo nghiệm thu và biểu đồ tổng hợp. Dùng `artifacts/phase5_1/release-git.json` để tra SHA sau khi đối chiếu local với remote. [Báo cáo](PHASE5_1_IMPLEMENTATION_REPORT.md) · [Biểu đồ](evidence/phase5_1/README.md)

## 14/12/2026 · Bắt đầu phép đo DeepSeek có xác thực

- Đã nạp thông tin xác thực vào tiến trình lab qua terminal nhập ẩn. `GET /v1/models` trả danh mục có đúng model yêu cầu. Lượt Chat Completions tổng hợp đầu tiên trả JSON hợp lệ sau 9,87 giây. Đã khóa timeout I/O 12 giây cho loạt thực nghiệm; mặc định CLI còn 4 giây. [Phép thử đầu](../artifacts/phase5_1/tokenrouter-live/probe.json)
- Runner đang ghi kết quả phát triển và thử thách tại `artifacts/phase5_1/tokenrouter-live/`. Sau khi hoàn tất, đọc mẫu số từng nhóm, cập nhật nghiệm thu và rà soát index trước khi phát hành. Key chỉ nằm trong môi trường tiến trình thực nghiệm.
- Lô phát triển đã hoàn tất 51/51 request, gồm 16 JSON đạt, 32 timeout và 3 đầu ra bị loại. Trong 16 cặp có JSON đạt, A/B/C lần lượt đạt 16/16, 15/16 và 16/16. C giữ nguyên kết quả A. Tập thử thách đang chạy. [Kết quả phát triển](../artifacts/phase5_1/tokenrouter-live/development/result.json)

## 14/12/2026 · Kết thúc phép đo live

- Cả hai lô hoàn tất với 74 lượt gọi thật. Có 27 JSON đạt, 44 timeout, 3 đầu ra bị loại. A/B/C đạt 27/27, 26/27, 27/27 trên cùng 27 lượt có JSON hợp lệ. C không bổ sung fact hay slot nào. Giữ DeepSeek ở Shadow Mode. [Tổng hợp](../artifacts/phase5_1/tokenrouter-live/summary.json)
- Tiến trình dùng key đã kết thúc. Toàn bộ 199 unit/API chạy lại và đạt sau khi bổ sung test loại bỏ credential nếu nhà cung cấp trả nó trong JSON. Báo cáo và bảng bằng chứng Git chỉ dùng số liệu tổng hợp. [Unit cuối](../artifacts/phase5_1/final-after-shadow-unit.log)
