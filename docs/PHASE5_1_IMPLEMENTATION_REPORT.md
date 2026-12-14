# Báo cáo triển khai Y-AI Phase 5.1

**ACCEPTED trong phạm vi kiểm thử kỹ thuật tại máy · 14/12/2026.** Phần hội thoại offline, facts, Safety, SQLite và Chrome đạt các điều kiện cốt lõi. Đã gọi DeepSeek qua TokenRouter bằng dữ liệu tổng hợp. Độ trễ và tỷ lệ timeout quan sát được dẫn tới quyết định giữ DeepSeek ở Shadow Mode. Các nhãn kỹ thuật vẫn ở trạng thái `needs_second_review`. Hiệu quả lâm sàng chưa được thẩm định.

## Baseline và tài sản nghiên cứu

Baseline là commit `da5c7500d6e7f6aa062db5b23ae05dc604f62662` trên `main`, với working tree sạch lúc bắt đầu. Đã chạy 187/187 unit/API và gửi 33 lượt qua Chrome có cửa sổ trên Flask tại cổng 10000, với SQLite QA riêng. Trong chế độ `auto`, `/api/status` xác nhận checkpoint DDXPlus BernoulliNB ở `research_only`. Đường nhận định hiện hành dựa trên Knowledge Base trong các ca đã kiểm. [Kết quả trước sửa](../artifacts/phase5_1/baseline/) · [Lộ trình và số liệu Phase 5](PHASE5_IMPLEMENTATION_REPORT.md)

Bảy SHA-256 đối chiếu khớp ở dữ liệu nguồn và ba checkpoint. Ba bộ dữ liệu độc lập, manifest, ma trận 21 tổ hợp, log huấn luyện, ma trận nhầm lẫn và các biểu đồ Phase 5 được bảo toàn. Phase 5.1 đo năng lực hội thoại và trích xuất triệu chứng. Thực nghiệm phân loại bệnh kế thừa giữ nguyên. [Bảng checksum](../artifacts/phase5_1/baseline/integrity.json) · [Ma trận và log huấn luyện](../artifacts/bao-ve-20261204/) · [Biểu đồ nghiên cứu Phase 5](../artifacts/phase5/figures/)

## Lỗi tái hiện và sửa chữa

| Hành vi quan sát trên Flask và Chrome | Nguyên nhân | Hành vi sau sửa |
| --- | --- | --- |
| Lượt bộc lộ cảm xúc chuyển sang kể nhức đầu | Đây là đối chứng. Baseline đã tách cảm xúc khỏi facts | Vẫn phản hồi đồng cảm, sau đó mở hồ sơ đau đầu khi người dùng xác nhận |
| Mốc khởi phát có từ đệm bị bỏ qua | Bộ nhận câu ngắn bỏ sót khung thời gian có tiểu từ và chưa gắn câu hỏi với một triệu chứng cụ thể | Resolver lưu mốc vào đúng fact, rồi hỏi vị trí nếu cần |
| Vị trí hai bên thái dương chưa vào fact, câu hỏi vị trí xuất hiện lại | Bộ phân tích vị trí chưa xử lý đầy đủ số viết bằng chữ số và cụm vị trí đứng trước hoặc sau chỉ hướng | Cập nhật một fact đau đầu, giữ khởi phát và đề nghị thời lượng mỗi cơn |
| Thời lượng cơn chỉ có ở profile dưới dạng bỏ dấu | Trường thời gian chung và trường mỗi cơn bị đọc ở các chỗ khác nhau | Lưu thời lượng cơn riêng cùng bằng chứng nguyên văn, để trống tần suất khi chưa được khai |
| Lượt kể choáng khi vừa đứng dậy đi vào fallback | Nhận diện tư thế chưa đủ biến thể, trong khi hệ thống có câu hỏi khác đang chờ | Ghi thêm chóng mặt và tư thế khởi phát, giữ các slot đau đầu hiện có |
| Đính chính mốc bị bỏ qua, đau đầu đã hết vẫn nằm trong danh sách hiện tại | Resolver chưa tìm được fact có mốc cần sửa, assertion chưa xử lý đủ khi trạng thái kết thúc đứng sau từ nối | Cập nhật khi có một đích rõ, hỏi lại nếu mốc thuộc nhiều triệu chứng, phân biệt `resolved` và `absent` |
| Hỏi ngoài lề hoặc nhắc người thân có thể làm câu đáp ngắn mất tham chiếu | Dựa vào dấu hỏi, từ khóa hoặc trạng thái pending mà thiếu ngữ cảnh | Câu hỏi cạnh tranh tạm dừng lượt chờ. Lời nêu ý định ngoài lề giữ hợp đồng Phase 1. Dữ kiện người thân đi theo chủ thể riêng |
| Một nguồn NHS được lặp trong cùng lời đáp | Nhiều nhánh phản hồi cùng thêm URL | Khử trùng lặp theo URL khi lưu phản hồi, giữ liên kết và nhãn nguồn |

Trong chuỗi tái hiện 10 lượt, câu fallback chung giảm từ 3 xuống 0, câu lặp ghi nhận đau đầu giảm từ 2 xuống 0, và câu hỏi lại vị trí ngay sau khi vị trí đã được cung cấp giảm từ 1 xuống 0. Chỉ số hỏi trùng theo cùng loại câu hỏi, đích và nguyên văn là 0/29 ở baseline và 0/31 ở bản mới trên toàn tập phát triển. [Đối thoại trước sửa](../artifacts/phase5_1/baseline/chrome/browser.json) · [Đối thoại sau sửa](../artifacts/phase5_1/acceptance/chrome-auto/browser.json)

### Facts, câu hỏi chờ và hiển thị

NLP v3 xác định chủ thể, mệnh đề, assertion và dấu hiệu mới. Flask xem trước Safety trước khi chọn nhánh phản hồi, rồi kiểm Safety trên facts đã cập nhật trước Knowledge Base. Khi có nguy cơ, những nhánh cần cảnh báo được ưu tiên. `pending_question.target_symptom` xác định đích thời gian, `pending_paused` giữ ngữ cảnh khi chủ đề bị gián đoạn. Câu trả lời ngắn cần đúng loại slot và đúng đích. Khi lưu đồng thời bị xung đột, câu gắn ngữ cảnh cũ trả 409 để tránh áp nhầm vào câu hỏi mới.

`facts[code]` giữ trạng thái, thời điểm, vị trí, thời lượng mỗi cơn, tần suất, cường độ, hoàn cảnh và diễn tiến khi có căn cứ. `slot_evidence` giữ đoạn văn bản gốc và số lượt cho các slot cập nhật. Triệu chứng đã hết vẫn giữ chi tiết của đợt cũ. Khi có báo lại một đợt mới, slot cũ được xử lý theo vòng đời fact. `symptom_details` dùng chung cho SSE/JSON, khôi phục sidebar và tóm tắt phiên. Dữ liệu cũ đọc qua fallback từ profile, với cùng schema SQLite. [Luồng Flask](../app.py) · [Resolver và bản tóm tắt](../chatbot.py) · [Slot và chứng cứ](../symptom_slots.py)

## Phương pháp và kết quả benchmark

Tập phát triển có 16 phiên, 61 lượt. Tập thử thách có 8 phiên, 23 lượt. Hai tập dùng ID phiên riêng và được khóa byte SHA-256 trước khi mở kết quả. Bộ thử thách là mẫu viết tay trong phiên triển khai, cùng tác giả kỹ thuật, chưa có người rà thứ hai. Bốn lượt sai lần mở đầu nằm ở cụm tư thế, mốc buổi chiều và cấu trúc tai đặt trước vị từ. Kết quả sau sửa dùng tập đã mở như hồi quy. [Manifest](../data/phase5_1_manifest.json) · [Lần mở đầu](../artifacts/phase5_1/challenge-first/result.json)

| Nhóm | Phát triển Phase 5 | Phát triển Phase 5.1 | Thử thách lần đầu | Hồi quy thử thách |
| --- | ---: | ---: | ---: | ---: |
| Kể triệu chứng trực tiếp | 2/2 | 2/2 | 3/3 | 3/3 |
| Khẩu ngữ và miền Tây | 5/9 | 9/9 | 2/3 | 3/3 |
| Phủ định, không chắc và giả định | 9/9 | 9/9 | 3/3 | 3/3 |
| Trả lời câu hỏi chờ | 12/17 | 17/17 | 4/4 | 4/4 |
| Khởi phát, thời lượng, vị trí, tần suất và hoàn cảnh | 3/13 | 13/13 | 2/2 | 2/2 |
| Nhiều triệu chứng một lượt | 1/2 | 2/2 | 0/3 | 3/3 |
| Đính chính, đã hết và người khác | 5/9 | 9/9 | 5/5 | 5/5 |
| **Tất cả điều kiện của lượt** | **37/61** | **61/61** | **19/23** | **23/23** |

Trên tập phát triển, precision mã triệu chứng là 100% cả hai lần, recall từ 90,91% lên 100%, micro-F1 từ 95,24% lên 100% với TP/FP/FN lần lượt là 80/0/8 và 88/0/0. Độ đúng trạng thái từ 77/88 lên 88/88, slot từ 18/45 lên 45/45, trả lời pending từ 4/10 lên 10/10, intent từ 8/10 lên 10/10. Chủ thể đạt 12/12 cả hai lần; tập thử thách đạt 8/8. Dấu hiệu tự suy diễn được chấm theo mã thừa hoặc slot bị cấm đã gắn nhãn, bằng 0/61 lượt ở cả hai lần và 0/23 ở tập thử thách. Độ đúng văn phong được minh họa bằng lời đáp đã quan sát; chưa có đánh giá độc lập của người dùng. [Kết quả trước](../artifacts/phase5_1/baseline-measured-verified/result.json) · [Kết quả cuối](../artifacts/phase5_1/acceptance-development/result.json) · [Hồi quy thử thách](../artifacts/phase5_1/acceptance-challenge/result.json) · [Biểu đồ có thể công bố](evidence/phase5_1/README.md)

### Ba cấu hình Shadow

| Cấu hình | Phương pháp | Kết quả |
| --- | --- | --- |
| A · NLP v3, luật và Knowledge Base | Chạy Flask nội bộ, chấm facts, slot, chủ thể, pending, Safety và persistence trong phạm vi oracle | 61/61 phát triển, 23/23 hồi quy thử thách |
| B · DeepSeek độc lập theo từng lượt | Cùng lượt tổng hợp, nhận mã facts đã có và ngữ cảnh pending từ bản chụp trước lượt. Chấm bản chiếu đề xuất trên facts trước lượt | 15/16 phát triển, 11/11 thử thách trên các cặp có JSON đạt kiểm tra |
| C · Local và đề xuất bổ sung | Bám kết quả A, chỉ đề nghị bổ sung vào bản sao, có validator theo chủ thể, assertion, slot và đoạn chứng cứ | 16/16 phát triển, 11/11 thử thách. Cả hai lô có 0 fact và 0 slot bổ sung. |

Runner dùng cùng oracle trích xuất cho A/B/C trên các lượt cặp có JSON hợp lệ. Pending, lưu phiên và Safety được chấm ở A. Timeout và đầu ra bị loại đều được tính trong mẫu số chất lượng vận chuyển và tỷ lệ fallback. Đây là phép so sánh theo từng lượt với ngữ cảnh trước lượt do A cung cấp. Nó chưa đánh giá một cuộc hội thoại tự vận hành của DeepSeek. Mười lượt tái hiện được giữ local.

| Nhóm | Phát triển gọi / JSON đạt / timeout | Thử thách gọi / JSON đạt / timeout | A · B · C trên cặp phát triển | A · B · C trên cặp thử thách |
| --- | ---: | ---: | ---: | --- |
| Kể trực tiếp | 2 / 1 / 0 | 3 / 3 / 0 | 1/1 · 1/1 · 1/1 | 3/3 · 3/3 · 3/3 |
| Khẩu ngữ và miền Tây | 9 / 0 / 9 | 3 / 1 / 2 | — | 1/1 · 1/1 · 1/1 |
| Phủ định, không chắc và giả định | 9 / 5 / 3 | 3 / 2 / 1 | 5/5 · 5/5 · 5/5 | 2/2 · 2/2 · 2/2 |
| Trả lời pending | 17 / 5 / 12 | 4 / 1 / 3 | 5/5 · 5/5 · 5/5 | 1/1 · 1/1 · 1/1 |
| Slot và hoàn cảnh | 3 / 1 / 2 | 2 / 2 / 0 | 1/1 · 1/1 · 1/1 | 2/2 · 2/2 · 2/2 |
| Nhiều triệu chứng | 2 / 0 / 2 | 3 / 1 / 2 | — | 1/1 · 1/1 · 1/1 |
| Đính chính, đã hết và người khác | 9 / 4 / 4 | 5 / 1 / 4 | 4/4 · 3/4 · 4/4 | 1/1 · 1/1 · 1/1 |
| **Tổng** | **51 / 16 / 32** | **23 / 11 / 12** | **16/16 · 15/16 · 16/16** | **11/11 · 11/11 · 11/11** |

Lô phát triển có 16/51 lượt đạt JSON và bộ kiểm tra schema/chứng cứ (31,37%), 32/51 timeout (62,75%), 3/51 đầu ra bị loại, tổng fallback trong lab 35/51 (68,63%). p50/p95 của 51 lượt gọi là 12,57/14,41 giây. Trên 16 lượt đối chiếu chung, A đạt 10,86/14,12 ms và B đạt 6,98/11,21 giây. C cộng thời gian A và B, đạt 6,99/11,22 giây. Ba cấu hình có precision, recall và F1 mã triệu chứng 100% trên 22 mã được chấm, slot 5/5 và chủ thể 3/3. B nhầm ho đã hết thành ho bị phủ định ở ca `p51-recovery`, nên chỉ đạt 21/22 trạng thái. A và C đạt 22/22. [Kết quả phát triển có xác thực](../artifacts/phase5_1/tokenrouter-live/development/result.json)

Lô thử thách có 11/23 lượt đạt JSON (47,83%) và 12 timeout (52,17%). p50/p95 của 23 lượt gọi là 12,53/13,78 giây. Trên 11 cặp có JSON đạt, cả ba cấu hình đúng 17/17 trạng thái, 8/8 slot và 5/5 chủ thể. Gộp hai lô và tách lượt thăm dò đầu tiên, 74 lượt benchmark có 27 JSON đạt, 44 timeout và 3 đầu ra bị loại. Tỷ lệ fallback trong lab là 47/74 (63,51%). p50/p95 toàn bộ lượt gọi là 12,56/14,33 giây. Kết quả chính xác trên phần JSON hợp lệ cần đọc cùng độ bao phủ 27/74. [Kết quả thử thách](../artifacts/phase5_1/tokenrouter-live/challenge/result.json) · [Thống kê hai lô](../artifacts/phase5_1/tokenrouter-live/summary.json)

Adapter dùng đúng model `deepseek/deepseek-v4.1-flash-1017-free`, endpoint `https://api.tokenrouter.com/v1`, Bearer authentication và Chat Completions. Catalog công khai ghi mức giá niêm yết bằng 0 cho model này. Tài liệu nền tảng nêu hạn mức theo tài khoản và số dư. Hạn mức thực của key, kích thước context và output tối đa của model, cùng khả năng ép JSON ở tầng API chưa được đo. Runner dùng prompt JSON và giới hạn đầu ra 768 token. Phép thử đặt timeout socket 12 giây, mặc định CLI là 4 giây. Thời gian đầu cuối có thể vượt timeout của một thao tác I/O. Tài liệu xử lý dữ liệu có điều kiện theo nguồn upstream và thỏa thuận. [Catalog model](https://www.tokenrouter.com/models/deepseek/deepseek-v4.1-flash-1017-free/) · [API](https://www.tokenrouter.com/docs/zcode-setup/) · [Xác thực](https://www.tokenrouter.com/docs/how-to-use-image-models/) · [Hạn mức](https://www.tokenrouter.com/docs/rate-limits-concurrency/) · [Xử lý dữ liệu](https://www.tokenrouter.com/docs/global-dpa/)

Phép thăm dò trước đó nhận HTTP 401 khi thiếu xác thực. Sau khi được cấp key, `GET /v1/models` trả danh mục có đúng model và lượt Chat Completions đầu tiên trả JSON hợp lệ sau 9,87 giây. Key chỉ được nạp vào tiến trình lab. Adapter từ chối cả đề xuất có chứa credential. Flask chạy tách khỏi bộ thử nghiệm. Runtime giữ cấu hình hiện hành, và đề xuất C bị loại khỏi lượt có cảnh báo hoặc khuyến nghị chuyển khám. Đã kiểm mock riêng cho timeout, sai schema, khóa JSON trùng, sai chủ thể, phủ định và đích của câu đang chờ. [Phép thăm dò có xác thực](../artifacts/phase5_1/tokenrouter-live/probe.json) · [Adapter và bộ lọc](../shadow_mode.py) · [Đối chứng](../test_phase5_1.py)

## Safety, Chrome và SQLite

Đã kiểm các cặp nguy cơ hiện tại, phủ định, giả định, dấu hiệu đã hết, lời hỏi kiến thức và người được nhắc. Browser xác nhận luồng khẩn cấp ẩn nhận định và câu hỏi thường; luồng chuyển khám giữ đúng chủ thể. Test Phase 5 giữ các điều kiện tuổi đã biết, chưa biết và dưới 18. Khử trùng lặp URL không thay đổi quy tắc hay ngưỡng Safety. Đã đối chiếu lại hai trang NHS được dùng trong lập luận và kiểm chứng link theo mã hiện hành. [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/) · [NHS về máu trong nước tiểu](https://www.nhs.uk/symptoms/blood-in-urine/) · [Kiểm Safety](../test_phase5.py)

| Chạy trên Flask thật | Kết quả |
| --- | --- |
| Chrome có cửa sổ, `DIAGNOSIS_MODEL=auto` | 33 lượt/7 phiên tại cổng 10000. 7/7 phiên đối chiếu trực tiếp SQLite. Sidebar, lưu phiên, dấu hiệu khẩn và chuyển khám khớp. Có ảnh sau reload. |
| Chrome có cửa sổ, `disabled` | Phiên 24 lượt tại cổng 10000. Kiểm đổi chủ đề, phủ định, tiến triển, người thân, tải tóm tắt, reload, reset và cách ly nhiều tab. Ngắt SSE giữ draft và gửi lại đúng một tin đã lưu. |
| Chrome có cửa sổ, checkpoint thiếu | 4 lượt/2 phiên tại cổng 10000. API báo `checkpoint_missing`, 2/2 phiên khớp SQLite và luồng Safety hoạt động. |
| Chrome có cửa sổ song song với Shadow timeout giả lập | 5 lượt/2 phiên hoàn tất trong khi transport thử nghiệm còn chờ. Hai nhánh Safety vẫn hoạt động. Shadow trả `timeout` và đề xuất rỗng. |
| SQLite qua HTTP thật | 2/2 phiên và cờ Safety được khôi phục sau restart. Reset một phiên giữ nguyên phiên kia. 8/8 ca hai lượt HTTP đồng thời giữ cả hai lượt và cờ Safety. |
| Hồi quy trình duyệt lịch sử | 269/269 lượt headless với sáu bộ cũ. Phase 3 Follow-up có thêm 33/33 lượt Chrome có cửa sổ. |
| Đối chiếu nguồn trên trình duyệt | 56/56 đối chiếu kỹ thuật từ ba bộ dữ liệu, gồm DDXPlus 26, Early Diabetes 18 và Acute Inflammations 12. Đây là kiểm đại diện, tách khỏi kết quả lịch sử 4.832 dòng Phase 5. |

Các lần Chrome có cửa sổ ghi nhận 0 page error và 0 console error. Runner kiểm SSE/JSON, loading, DOM, facts và bản tóm tắt. Request ngoài máy bị chặn trong browser QA. [Chuỗi chính và ảnh](../artifacts/phase5_1/acceptance/chrome-auto/) · [Phiên dài và bản tóm tắt](../artifacts/phase5_1/acceptance/chrome-disabled/) · [Model thiếu](../artifacts/phase5_1/acceptance/chrome-missing/) · [Timeout mock](../artifacts/phase5_1/acceptance-shadow-timeout-verified/result.json) · [Chạy lại Flask](../artifacts/phase5_1/acceptance/restart/result.json) · [HTTP đồng thời](../artifacts/phase5_1/release-http-race/result.json) · [Chrome lịch sử](../artifacts/phase5_1/acceptance-chrome-history/runs.json) · [Follow-up](../artifacts/phase5_1/release-chrome-followup/grade.json) · [Kiểm dữ liệu nguồn](../artifacts/phase5_1/source-spot/chrome-results.json)

## Hiệu năng

Đo trên máy 21EB0063VN, Ryzen 7 5825U, RAM danh định 8 GB, Python 3.14.3 và Chrome 158.0.8127.108. Phép đo Flask test client tính thời gian route trả phản hồi cho POST, trước bước đọc toàn bộ SSE và đối chiếu GET. CPU và đỉnh working set thuộc tiến trình Python. Chrome đo từ thao tác gửi đến lúc nhận và dựng xong lời đáp. p95 dùng nội suy inclusive. Cặp đo Chrome trong bảng dùng cùng byte SHA-256 của kịch bản 33 lượt.

| Phép đo | Phase 5 p50/p95 | Phase 5.1 p50/p95 | CPU / RAM đỉnh của tiến trình |
| --- | ---: | ---: | --- |
| Flask test client, 61 lượt | 13,95 / 24,55 ms | 14,11 / 26,27 ms | 4,703 → 4,047 giây CPU, 160,10 → 158,61 MiB |
| Flask và Chrome có cửa sổ, 33 lượt cùng đầu vào | 80,67 / 178,72 ms | 85,20 / 167,57 ms | Chưa đo RAM tiến trình Chrome |
| Phiên dài 24 lượt | — | 93,74 / 641,95 ms | Cấu hình `disabled`, có thử ngắt SSE và retry |

Phép đo Flask trong bảng lấy lần chạy nối tiếp baseline và Phase 5.1. Lần nghiệm thu có tải song song ghi 16,63/36,70 ms ở Flask test client và đỉnh 158,02 MiB. Chrome ghi 124,23/312,12 ms khi chạy song song và có thêm xác minh loading. Số liệu trên một máy dao động theo tải. Chưa có số liệu về tốc độ DeepSeek. [Flask trước](../artifacts/phase5_1/baseline-measured-verified/result.json) · [Flask sau](../artifacts/phase5_1/release-development/result.json) · [Chrome trước](../artifacts/phase5_1/baseline/chrome/browser.json) · [Chrome cùng kịch bản](../artifacts/phase5_1/timing-chrome/browser.json)

## Hồi quy và giới hạn

| Trạng thái | Hạng mục |
| --- | --- |
| PASS | Unit/API 199/199, thêm 12 test so với baseline. Phase 1 96/96, Phase 2 133/133, Phase 2.1 Challenge 28/28 và Holdout 26/26. |
| PASS | Phase 2.1.1 Development 15/15, Regression 42/42, Holdout 18/18. Phase 2.1.2 104/104, Closure Screenshot 12/12, Closure Holdout 41/41, Hardening revision 31/31. Hai biến thể Follow-up 46/46 mỗi bộ. |
| PASS | NLP v2 21/21, NLP v3 45/45. NLP v3 development 26/26 ca phân tích và 19/19 lượt chat. NLP v3.0.3 locked 8/8 ca phân tích và 6/6 lượt chat. Phase 3 39/39 theo bộ chấm cũ và mới. Phase 3 Follow-up 33/33. |
| FAIL lịch sử | Legacy 158/329 và Legacy Adult 313/329. Hardening nguyên bản có facts 25/31 và dialogue state 26/31, Safety 31/31. Các kết quả này giữ nguyên so với Phase 5. Catalogue khảo sát đạt 1.237/1.302 với cùng sai lệch trước đó. |
| SKIP theo phạm vi | Phát lại toàn bộ 4.832 dòng nguồn và huấn luyện lại ma trận 21 tổ hợp. Chạy 56 dòng đại diện cùng kiểm checksum các tài sản nghiên cứu. |
| Đã đo live | DeepSeek đã gọi đủ 51 lượt phát triển và 23 lượt thử thách. Các lượt timeout và đầu ra bị loại được báo riêng trong phần Shadow. |

Phase 1 từng giảm một lượt sau khi mở rộng phát hiện câu hỏi ngoài lề. Đối chứng cuối đã phục hồi hành vi của câu nêu ý định và giữ xử lý câu hỏi thật. Những hạn chế còn lại gồm phạm vi triệu chứng và slot được NLP hỗ trợ, lỗi lịch sử ở bộ Catalogue, văn phong chưa được chấm độc lập, nhãn chưa được rà soát lần hai và bằng chứng một máy. [Lệnh, mã thoát và log](../artifacts/phase5_1/acceptance-api/runs.json) · [Lần Phase 1 phát hiện lệch](../artifacts/phase5_1/release-api/phase1.json) · [Lần kiểm lại](../artifacts/phase5_1/phase1-final.json)

## Tái lập trên Windows

Dùng virtual environment hiện có từ thư mục gốc. Mỗi lệnh QA cần thư mục output mới. Runner tạo database riêng. `check_phase5_live` mở ứng dụng thật từ `app.py`; nếu cổng 10000 đang được dùng, bỏ `--port` để runner tự chọn. Cấu hình Playwright đã có của dự án cần trỏ đến bản Chrome đã cài. [README](../README.md) · [Lệnh browser đã chạy](../artifacts/phase5_1/acceptance/chrome-auto/result.json)

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m unittest -v
& $py -B -m scripts.evaluate_phase5_1 --enforce --output artifacts/phase5_1/replay-dev
& $py -B -m scripts.evaluate_phase5_1 --enforce --split challenge --output artifacts/phase5_1/replay-challenge
$env:YAI_BROWSER_HEADLESS = "0"
& $py -B -m scripts.check_phase5_live --mode auto --port 10000 --suite artifacts/phase5_1/chrome-core-suite.jsonl --output artifacts/phase5_1/replay-chrome-auto
& $py -B -m scripts.check_phase5_live --mode disabled --port 10000 --suite data/phase5_1_chrome_long.jsonl --output artifacts/phase5_1/replay-chrome-long
& $py -B -m scripts.check_phase5_live --mode missing --output artifacts/phase5_1/replay-missing
& $py -B -m scripts.check_phase5_live --mode restart --output artifacts/phase5_1/replay-restart
```

Có thể dùng trực tiếp `data/phase5_1_dialogues.jsonl` thay bộ chọn Chrome cục bộ để chạy toàn tập phát triển qua giao diện. Với TokenRouter, nạp key vào môi trường riêng của runner, đặt `YAI_SHADOW_ENABLED=1`, rồi thêm `--tokenrouter --shadow-timeout 12` vào lệnh benchmark trên để tái lập thiết lập đã đo. Mẫu số theo nhóm và chi tiết từng phép chạy nằm trong thư mục QA. [Bằng chứng](../artifacts/phase5_1/)

## Phạm vi thay đổi

- Hội thoại, facts và NLP trong `app.py`, `chatbot.py`, `conversation.py`, `intent_router.py`, `nlp.py` và `symptom_slots.py`.
- Sidebar trong `templates/index.html`, `static/app.js` và `static/yai-refresh.css`.
- Benchmark, adapter và đối chứng trong `scripts/evaluate_phase5_1.py`, `shadow_mode.py`, `test_phase5_1.py`, `.gitattributes` và các file `data/phase5_1_*`.
- Runner trình duyệt trong `scripts/check_chrome.mjs`, `scripts/check_phase2_chrome.mjs` và `scripts/check_phase5_live.py`.
- Tài liệu và biểu đồ trong README, hai tài liệu Phase 5.1, `scripts/plot_phase5_1_evidence.py` và `docs/evidence/phase5_1/`. Log thô, ảnh, database QA và phản hồi kèm transcript lưu tại workspace cục bộ. [Nhật ký bàn giao](PHASE5_1_HANDOFF.md)
