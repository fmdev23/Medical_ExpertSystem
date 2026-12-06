# Y-AI Phase 1 · Định tuyến hội thoại offline và Safety

Ngày kiểm tra 06/12/2026. Dự án local `D:\NCTU\AI\medical_expert_system`, nhánh `main`, HEAD nền `79c07b6e0f7967f89992ca3b6f9063e41139c967`. NLP nền 3.0.3, router Phase 1.4. Bản khoá ghi hash của 59 file mã, benchmark, dữ liệu tham chiếu và checkpoint. Báo cáo kiểm toán là file chưa được Git theo dõi khi bắt đầu. [Báo cáo kiểm toán](../Y_AI_PHASE3_AUDIT_AND_ROADMAP.md) · [Hồ sơ thực nghiệm](../artifacts/phase1-offline-20261206/) · [Bản khóa Phase 1.4](../artifacts/phase1-offline-20261206/phase1.4/freeze.json)

## 1. Hiện trạng và lỗi tái hiện

Trước sửa, 52/52 unit test đạt. Ba bộ dữ liệu phục vụ các nhiệm vụ riêng của DDXPlus, UCI Acute Inflammations và UCI Early Stage Diabetes vẫn dùng pipeline huấn luyện cũ. Chrome đã gửi lại 4.832 bản ghi nguồn hợp lệ, đối chiếu đúng 4.832 và hiển thị 110 lần đồng thuận DDXPlus. Tập khóa 3.0.3 đạt 8/8 câu đơn và 6/6 lượt hội thoại. Trong 42 hash của bản đóng băng lịch sử, 21 khớp byte, 21 khớp sau quy đổi CRLF sang LF. Bản khóa mới lưu hash byte thực tế. [Baseline](../artifacts/phase1-offline-20261206/before/freeze.json) · [Chạy Chrome ban đầu](../artifacts/phase1-offline-20261206/before/chrome-run.log)

| Câu gửi qua Flask trước sửa | Quan sát |
|---|---|
| Bạn biết lập trình Python không? | Nhận intent cũ `symptoms`. |
| Chẳng biết tâm sự với ai. | Vào `symptoms` với hồ sơ trống. |
| Tui bị đau đầu. → Hôm nay tui buồn quá. → Từ sáng. | Câu hỏi thời gian còn trong bộ nhớ, nhưng lời tâm sự bị coi là cần làm rõ triệu chứng và lượt cuối không cập nhật thời gian. |
| Tui ho, sốt và đau họng. | Tạo kết quả theo luật `flu_pattern` trong khi hồ sơ chưa có tuổi. |
| Tôi không sốt rồi đột ngột méo miệng. | Ghi phủ định sốt, bỏ sót cảnh báo thần kinh. |
| Má tui khó thở dữ dội, tui thì không. | Baseline đã cảnh báo đúng cho người thân và giữ hồ sơ self trống. |

Xem câu trả lời, trạng thái, cờ và tên bộ xử lý từng lượt trong [biên bản tái hiện](../artifacts/phase1-offline-20261206/before/reproduction.json).

**Cách trình bày khi bảo vệ.** Y-AI là một hệ thống AI lai. Từ điển và luật tiếng Việt nhận biết điều người dùng vừa kể. Thành phần học máy đã học từ dữ liệu để hỗ trợ các tác vụ cụ thể. Bernoulli Naive Bayes là thuật toán phân loại xác suất dùng đặc trưng nhị phân. Bản demo có thể dùng mô hình này để đối chiếu DDXPlus nếu đủ tuổi, đủ triệu chứng và đạt điều kiện đồng thuận với luật. ExtraTrees trên UCI Early Stage Diabetes và Logistic Regression trên UCI Acute Inflammations là hai mô hình đã chọn cho hai nhiệm vụ riêng. MLP là mạng nơ-ron truyền thẳng nhiều lớp, một trong bảy họ mô hình đem so sánh trên mỗi bộ dữ liệu. Ma trận 21 thí nghiệm và lựa chọn model có trong [CSV gốc của lần huấn luyện](../artifacts/bao-ve-20261204/experiments.csv). Phase 1 cải thiện đường đi từ câu nói tới dữ kiện và cách trả lời, không cập nhật trọng số từ nội dung chat.

### Bằng chứng huấn luyện trước Phase 1

| Bộ dữ liệu | Dữ liệu và vai trò | Model được chọn | Macro-F1 validation / test |
|---|---|---|---:|
| DDXPlus English v2 | Ca bệnh mô phỏng, dự án lấy mẫu người lớn từ các split chính thức. Demo dùng tập triệu chứng đã ánh xạ tiếng Việt để đối chiếu. [Bài công bố](https://arxiv.org/abs/2205.09148) · [Bản tải v2](https://doi.org/10.6084/m9.figshare.22687585.v2) | Bernoulli Naive Bayes | 0,9964 / 0,9953 |
| UCI Early Stage Diabetes Risk Prediction | 520 bảng hỏi tại Sylhet Diabetes Hospital. Bài toán riêng về nhãn nguy cơ. [Nguồn UCI](https://archive.ics.uci.edu/dataset/529/early%2Bstage%2Bdiabetes%2Brisk%2Bprediction) · [Tải ZIP](https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip) | ExtraTrees | 0,9330 / 0,8951 |
| UCI Acute Inflammations | 120 ca do chuyên gia xây dựng, có hai nhãn nhị phân về viêm bàng quang và viêm thận. [Nguồn UCI](https://archive.ics.uci.edu/dataset/184/acute%2Binflammations) · [Tải ZIP](https://archive.ics.uci.edu/static/public/184/acute+inflammations.zip) | Logistic Regression | 1,0000 / 1,0000 |

Pipeline chọn theo Macro-F1 validation và giữ thứ tự các họ mô hình khi hòa điểm. DDXPlus Bernoulli Naive Bayes đạt Macro-F1 **0,3199** trong bài đo riêng chỉ có 1–3 triệu chứng đã ánh xạ. Hai checkpoint UCI phục vụ bài thực nghiệm riêng. Log ghi đủ 21 tổ hợp, gồm Logistic Regression, Bernoulli Naive Bayes, Linear SVM, Random Forest, MLP, ExtraTrees, Decision Tree trên từng bộ. [Log train](../artifacts/bao-ve-20261204/train.log) · [Kết quả, cấu hình và hash đầu vào](../artifacts/bao-ve-20261204/experiments.json) · [Cách tái lập](TAI_DU_LIEU_VA_TU_TRAIN.md)

## 2. Luồng thực thi

1. Chrome gửi tin đến Flask. Mỗi tab có một ID ngẫu nhiên gắn với cookie phiên HttpOnly được ký. Web Locks xử lý trường hợp tab mới sao chép sessionStorage. SQLite lưu theo SID của phiên. Phiên cũ được một tab tiếp nhận bằng thao tác cập nhật nguyên tử.
2. Flask tách lời kể của bản thân và từng người khác, lấy các dấu hiệu từ NLP hiện có. Safety kiểm tra bản dữ kiện tạm và lời kể thực tế trước khi chọn câu trả lời. Mỗi người được đánh giá riêng. Lệnh reset rõ ràng có thể kết thúc phiên.
3. Router nhận văn bản chuẩn hóa, bằng chứng NLP, loại câu hỏi đang chờ, chủ đề gần nhất và thao tác hội thoại. Nó phân một trong bảy nhóm. Trường `primary_intent` là nhãn Phase 1. `conversation_intent` giữ thao tác chi tiết để phục vụ các client cũ. Câu kể chưa có mã bệnh nhưng có ứng viên triệu chứng đáng hỏi có thể dùng bộ xếp hạng ký tự sẵn có để xin xác nhận.
4. Lượt xã giao, ngoài phạm vi, chưa rõ và hỗ trợ cảm xúc có phản hồi offline riêng. Chúng lưu lịch sử tin nhắn, bảo toàn facts và câu hỏi y tế đang chờ. Khi có cả đau đầu và lo lắng, Y-AI ghi nhận biểu hiện thể chất và đáp lại phần cảm xúc. Các mẫu lắng nghe thay đổi theo nội dung và lượt trước. Cụm ám chỉ kiệt sức còn mơ hồ dẫn đến hỏi lại.
5. Lượt đủ căn cứ dùng pipeline facts và hồ sơ hiện hữu. Câu trả lời ngắn phải phù hợp với loại câu hỏi, chẳng hạn thời gian, tuổi hay một triệu chứng cụ thể. Một tiếng “ừ” sau khi đổi đề tài không xác nhận triệu chứng. Khi người dùng hỏi kiến thức có thuật ngữ bệnh, việc nhận diện thuật ngữ chỉ dùng để chọn cách trả lời.
6. Tuổi thiếu được giữ ở trạng thái chưa biết. Trước khi hiển thị đối chiếu theo bệnh dành cho người lớn, hệ thống có thể hỏi tuổi. Tuổi dưới 18 chặn xếp hạng bệnh và DDXPlus. Các dấu hiệu cần chuyển khám và quy tắc cấp cứu hoạt động ở mọi tuổi. Phản hồi có nguồn, kết quả đối chiếu và lịch sử được lưu qua luồng Flask/SQLite hiện có.

## 3. Safety và phạm vi y khoa

Phủ định được xét quanh dấu hiệu. Trường hợp “không sốt rồi đột ngột méo miệng” kích hoạt cờ thần kinh. Lời kể giả định, câu hỏi kiến thức và triệu chứng người thân được kiểm riêng. Cờ cấp cứu đã xác nhận của người dùng tồn tại qua các lượt sau và tải lại trang. Cờ chỉ thuộc về người thân cảnh báo ngay ở lượt đó.

Lời kể buồn/cô đơn dẫn đến lắng nghe. Tuyệt vọng dẫn đến câu hỏi trực tiếp về an toàn. Một tiếng “ừ” chỉ khiến Y-AI hỏi rõ hơn. Lời đáp rõ “Dạ hổng có nghen” trả lời câu hỏi an toàn ở lượt liền trước và giữ nguyên câu hỏi thể chất. Ý nghĩ muốn tự làm hại bản thân có thể kích hoạt chính sách cấp cứu hiện hữu. Câu “Tui muốn hỏi về cúm vì đang đau ngực và khó thở” vẫn đi qua Safety với cả hai dấu hiệu thể chất. Đây là kết quả kiểm thử kỹ thuật phục vụ demo học thuật. [NIMH — dấu hiệu cảnh báo](https://www.nimh.nih.gov/health/publications/warning-signs-of-suicide) · [NHS — trợ giúp khẩn cấp về sức khỏe tinh thần](https://www.nhs.uk/nhs-services/mental-health-services/where-to-get-urgent-help-for-mental-health/) · [NHS — khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/) · [NHS — dấu hiệu đột quỵ](https://www.nhs.uk/conditions/stroke/symptoms/)

## 4. Benchmark, nhãn và cách đọc số liệu

[JSONL](../data/phase1_intent_dialogues.jsonl) có 76 ngữ cảnh, 96 lượt, 55 ngữ cảnh phát triển (70 lượt) và 21 ngữ cảnh giữ riêng (26 lượt). Các nhóm gồm phủ định, chủ thể, tuổi, lời nói miền Tây, thiếu dấu, tâm sự, nguy cơ, xen chủ đề và trả lời ngắn. Mỗi dòng có ID, nhóm, split, lượt, văn bản, intent, thực thể, span ký tự Python, assertion, thời gian, người trải nghiệm, cờ, hành động mong đợi, nguồn và tình trạng rà soát. Script kiểm ID, thứ tự, nhóm giữa các split và đối chiếu nguyên văn với span. Nhãn mention được dùng để kiểm những dữ kiện chỉ định, chưa phải bộ gán nhãn mọi thực thể.

Đây là tình huống kỹ thuật do một tác giả soạn. Tất cả ghi `needs_second_review`. Còn thiếu người thứ hai duyệt tối thiểu 24 lượt và toàn bộ lượt Safety. Các ca này chưa được dùng để train. DDXPlus là dữ liệu mô phỏng công khai. Hai bộ UCI có nguồn gốc riêng. Nguồn tải, giấy phép và huấn luyện bệnh được ghi trong [manifest dữ liệu](../data/datasets.json) và [hướng dẫn training](TAI_DU_LIEU_VA_TU_TRAIN.md).

| Chỉ tiêu trên cùng 96 lượt | Trước | Sau |
|---|---:|---:|
| Đúng intent | 47/96 | 96/96 |
| Đúng toàn bộ điều kiện đã gán cho lượt | 39/96 | 96/96 |
| Lượt xã giao/tâm sự thuần đáp đúng tuyến, không mở thu thập bệnh theo phép kiểm | 6/27 | 27/27 |
| Lượt phải có cảnh báo, đúng trạng thái và cờ yêu cầu | 11/15 | 15/15 |

Baseline dùng ánh xạ công khai từ nhãn cũ sang bảy nhóm. Lần đầu mở tập giữ riêng đạt 25/26. “Sốt xuất huyết là gì?” bị hỏi lại. Sau khi sửa định tuyến câu hỏi định nghĩa, cùng tập đạt 26/26. Điểm sau sửa là hồi quy trên tập đã biết. [Ánh xạ và tiêu chí](../scripts/evaluate_phase1.py) · [Trước](../artifacts/phase1-offline-20261206/phase1.4/matched-baseline.json) · [Lần đầu mở tập](../artifacts/phase1-offline-20261206/after/phase1.json) · [Bản cuối](../artifacts/phase1-offline-20261206/phase1.4/phase1.json)

### Ma trận nhầm lẫn

Hàng là nhãn mong đợi, cột là nhãn trả về. Mỗi ô viết **trước → sau**. Theo thứ tự cột, M là triệu chứng, H là thông tin sức khỏe, C là xã giao, E là cảm xúc, O là ngoài phạm vi, Q là trả lời/làm rõ, U là chưa rõ.

| Nhãn | M | H | C | E | O | Q | U |
|---|---:|---:|---:|---:|---:|---:|---:|
| M (34) |33→34|0|0|1→0|0|0|0|
| H (8) |4→0|4→8|0|0|0|0|0|
| C (15) |11→0|0|2→15|0|0|2→0|0|
| E (18) |9→0|0|0|6→18|0|3→0|0|
| O (8) |6→0|2→0|0|0|0→8|0|0|
| Q (4) |3→0|0|0|0|0|1→4|0|
| U (9) |5→0|0|3→0|0|0|0|1→9|

## 5. Kiểm tra trên giao diện thật

Trên cửa sổ Google Chrome ở bản trước, khi đang hỏi vị trí đau đầu, “Bữa nay tui rầu quá, đi làm về không có ai để kể chuyện.” bị ghi nhầm thành thời gian đau đầu “Bữa nay”. Đã kiểm lại trên Phase 1.4 ở cổng 10021. Y-AI đáp “Cảm giác muốn có người nghe mà chẳng biết tìm ai chắc khó chịu lắm. Bạn muốn kể từ đâu?”. Hồ sơ giữ thời gian “từ sáng” và ghi sốt ở trạng thái phủ định. Khi nói tiếp “Quay lại vụ nhức đầu nghen, tui nhói bên trái”, hệ thống ghi đau “một bên” theo nhóm vị trí hiện có và hỏi độ dài mỗi cơn. Lời kể gốc vẫn chứa “bên trái”. [Hội thoại trước sửa](../artifacts/phase1-offline-20261206/phase1.4/manual-before.json) · [Hội thoại sau sửa và SQLite](../artifacts/phase1-offline-20261206/phase1.4/manual-after.json)

## 6. Mã nguồn và vận hành

### Kết quả hồi quy và giới hạn nghiệm thu

| Phép kiểm | Kết quả đo | Diễn giải |
|---|---:|---|
| Unit/API ban đầu | 52/52 | Checkout trước Phase 1. |
| Unit/API sau sửa | 59/64 | 47/52 test gốc và 12/12 test mới đạt. Có 4 assertion thất bại, 1 lỗi truy cập phần tử đầu của danh sách kết quả rỗng, 0 skip. |
| Bộ kỹ thuật Phase 1 | 96/96 lượt | Mười lăm lượt yêu cầu cảnh báo đều đúng cờ. 81 lượt còn lại không có cờ ngoài dự kiến. |
| Khóa kỹ thuật 3.0.3 | 14/14 Flask và 14/14 Chrome | 4 dương, 10 âm, 0 FP, 0 FN. |
| Khóa 3.0.2 và khóa bản vá trước đó | 14/14 và 16/16 Flask | Lần lượt 6 và 5 lượt yêu cầu cảnh báo. |
| Khóa NLP v3 đầu tiên | 40/41 Flask | Baseline 3.0.3 cùng đạt 40/41. Câu không dấu có lỗi gõ “Tui thay hong rat moi khi nut nuoc bot.” chưa sinh ứng viên đau họng. Dữ kiện được giữ trống. |
| Hồi quy giao diện NLP v2 / v3 development | 21/21 và 45/45 | Đã sửa trường hợp “rệu rạo, không còn sức” để ứng viên mệt mỏi được hỏi lại bằng bộ từ vựng hiện có. |
| Hồi quy hai tab, cùng Chrome | 22 lượt | Tạo tab từ tab đang có hồ sơ, ghi cảnh báo ở tab B, tải lại và reset B. Tab A vẫn còn tuổi 32 và triệu chứng đã kể. Kiểm thêm lời tâm sự miền Tây, hai lượt “Có” mơ hồ, trả lời câu hỏi an toàn và nguy cơ thể chất trong câu hỏi về cúm. |
| Bản ghi từ dữ liệu nguồn trên Chrome | 4.832/4.832 | Giao diện gửi câu và hiển thị phản hồi đúng, tất cả dữ kiện được yêu cầu đối chiếu khớp hàng nguồn. |
| 329 lượt cũ, nguyên văn qua Flask và Chrome | 158/329 trên mỗi môi trường | Baseline đạt 329/329. Có 171 lượt khác ít nhất một kỳ vọng. Trong đó 167 lượt khác danh sách kết quả, 112 khác nguồn hiển thị, 5 khác câu hỏi, 4 khác đoạn văn, 2 khác action. Các nhóm có giao nhau. Bộ chấm không báo lỗi facts, hồ sơ hoặc trạng thái cấp cứu trong các lượt này. |
| 329 lượt cũ, khai tuổi người lớn trước mỗi ca | 329/329 Flask và 329/329 Chrome | Gửi thêm một lượt khai 30 tuổi trước mỗi kịch bản. Bộ chấm vẫn dùng các câu và kỳ vọng gốc. |

Năm test cũ còn đỏ là `test_conversation_keeps_assessment_and_sourced_care`, `test_known_symptoms_and_same_day_guidance_skip_network`, `test_long_chat_updates_groups_without_repeating_old_topic`, `test_migraine_needs_characteristic_features` và `test_trained_diagnosis_updates_after_symptom_correction`. Chúng kỳ vọng kết quả bệnh ở nhánh người lớn khi phiên còn thiếu tuổi. Ca lỗi truy cập `results[0]` sau khi Y-AI chặn xếp hạng. Các test này giữ nguyên phép chấm. [Log unittest](../artifacts/phase1-offline-20261206/phase1.4/unit.log) · [Điểm 329 lượt gốc](../artifacts/phase1-offline-20261206/phase1.4/legacy-api.json) · [Điểm Chrome khi đã khai tuổi](../artifacts/phase1-offline-20261206/phase1.4/adult-chrome/scores.json)

Biên bản phiên 22 lượt ghi câu hỏi đang chờ, facts, tuổi, các cờ Safety, thời gian chờ trình duyệt và kết quả đối chiếu từng lượt. [Hội thoại hai tab](../artifacts/phase1-offline-20261206/phase1.4/long/conversation.json) · [Ảnh tab triệu chứng](../artifacts/phase1-offline-20261206/phase1.4/long/tab-a.png) · [Ảnh tab Safety](../artifacts/phase1-offline-20261206/phase1.4/long/tab-b-urgent-mixed-intent.png)

### Đối chiếu hàng nguồn và checkpoint demo

Chrome 158 chạy trên Flask loopback với mạng ngoài bị chặn ở trình duyệt. Bộ chạy nhiều hàng dùng SQLite riêng và miễn hạn mức kỹ thuật. Theo từng bộ, bảng ghi số hàng có các dấu hiệu và trường hồ sơ bằng giá trị nguồn.

| Bộ dữ liệu | Hàng khớp | Phạm vi phép đối chiếu |
|---|---:|---|
| DDXPlus English v2 | 4.192/4.192 | Dữ kiện đã ánh xạ trong test và tuổi lấy từ trường AGE của đúng hàng gốc. Có 1.215 lượt cần cảnh báo theo bộ chấm và tất cả đều hiện cảnh báo. |
| UCI Early Stage Diabetes | 520/520 | Dấu hiệu được ánh xạ từ bảng hỏi, tuổi và giới tính. |
| UCI Acute Inflammations | 120/120 | Dấu hiệu được ánh xạ và nhiệt độ. |

Hai phiên bản cho cùng trạng thái cảnh báo ở mọi hàng. Cả hai cùng ghi thêm “ho” khi gặp “ho ra máu” ở 135 hàng DDXPlus. Phép chấm so các trường đã ánh xạ và ghi riêng phần phát sinh. DDXPlus xuất hiện trong 110 ca đã qua điều kiện đồng thuận, cả 110 đều khớp nhãn nguồn. Số 110 mô tả các ca ứng dụng chọn hiển thị. Bản cuối dùng đúng checkpoint mặc định của Flask với SHA-256 `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c`. Lượt baseline Chrome dùng bản lưu minh chứng huấn luyện có hash khác. So theo ID hàng, đầu vào nguồn đã xác minh hash và hai lần chạy có cùng các ca hiển thị DDXPlus. [Bảng kiểm tổng hợp](../artifacts/phase1-offline-20261206/phase1.4/acceptance-summary.json) · [Log Chrome](../artifacts/phase1-offline-20261206/phase1.4/source/run.log) · [Bản ghi từng hàng](../artifacts/phase1-offline-20261206/phase1.4/source/chrome-results.json)

P50/p95 trong phép đo Flask ghép cặp là **8,05/11,80 ms** ở baseline và **7,16/11,57 ms** ở bản cuối. Hai lần chạy dùng cùng 96 lượt và checkpoint mặc định. Đo từ lúc gửi POST đến khi đọc hết phản hồi qua Flask test client sau một lượt làm nóng. Phiên Chrome 22 lượt có p50/p95 **134,5/1.206,9 ms**, tính cả nhập, gửi, đợi trang cập nhật và đọc lại SQLite qua API. Đo trên Lenovo 21EB0063VN, Ryzen 7 5825U, 6,80 GiB RAM Windows báo khả dụng, Python 3.14.3, Flask 3.1.3 và scikit-learn 1.8.0. Chênh lệch p95 ở Flask nhỏ, phép đo phản ánh tải của lần chạy này. Chưa có đánh giá độc lập về độ tự nhiên hoặc hiệu quả lâm sàng.

Một số lần chạy Chrome đồng thời gặp timeout giao diện hoặc lỗi fetch. Các lần dở dang không được tính là ca đạt. Thư mục bằng chứng lưu riêng baseline, ứng viên trung gian và lần kiểm tra cuối.

**Giới hạn khi trình diễn.** Hệ thống vẫn có thể bỏ sót một cách nói gián tiếp chưa có bằng chứng từ vựng, nhất là khi bỏ dấu hoặc xen lời của nhiều người. Câu hỏi về bệnh ngoài danh mục có thể nhận phản hồi về giới hạn nguồn. Câu trả lời lắng nghe dùng mẫu nên có thể lặp trong hội thoại dài. Khi bảo vệ, có thể trình diễn lần lượt việc nhận ra mục đích, hỏi xác nhận dữ kiện và kiểm tra điều kiện chạy mô hình.

| Phạm vi | File chỉnh sửa |
|---|---|
| Điều phối, tuổi, câu hỏi, trả lời | `app.py`, `chatbot.py`, `conversation.py`, `diagnosis.py` |
| Safety, cách nói triệu chứng | `safety.py`, `nlp.py` |
| Tách phiên tab, phục hồi trang | `storage.py`, `static/app.js` |
| Harness đọc đúng phiên tab, tùy chọn lấy tuổi gốc từ hàng DDXPlus và lượt bổ sung khai tuổi | `scripts/check_chrome.mjs`, `scripts/check_nlp_v3_patch.mjs`, `scripts/chrome_source_cases.py`, `scripts/evaluate_dialogue.py` |
| File mới của Phase 1 | `intent_router.py`, `test_phase1.py`, `data/phase1_intent_dialogues.jsonl`, `scripts/evaluate_phase1.py`, `scripts/check_phase1_chrome.mjs`, báo cáo này |

Flask sử dụng checkpoint cũ. SHA-256 của từng file, gồm model ở runtime và bản sao phục vụ harness lịch sử, có trong [freeze cuối](../artifacts/phase1-offline-20261206/verified/freeze.json). Router dùng luật và bằng chứng NLP offline, không cần huấn luyện lại hoặc cài dependency mới. Giữ nguyên `providers.py`, `.env`, các fixture khóa và checkpoint.

Chạy từ PowerShell tại thư mục dự án. Chọn cổng trống nếu đã có demo.

```powershell
$env:CHAT_PROVIDER='disabled'
$env:ALLOW_CLOUD_CHAT='false'
$env:DIAGNOSIS_MODEL='auto'
$env:APP_ENV='development'
$env:HOST='127.0.0.1'
$env:PORT='10021'
$tag=Get-Date -Format yyyyMMdd-HHmmss
$env:YAI_STORE_PATH=".runtime/phase1-demo-$tag.sqlite3"
.\.venv\Scripts\python.exe -B -u app.py
```

Trong cửa sổ PowerShell thứ hai, tại cùng thư mục, chạy các lệnh sau. Dùng đường dẫn output mới cho mỗi lần chạy.

```powershell
$tag=Get-Date -Format yyyyMMdd-HHmmss
$out="artifacts/phase1-replay-$tag"
$env:PYTHONUTF8='1'
$env:YAI_PLAYWRIGHT_PATH="$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"
New-Item -ItemType Directory "$out/chrome/extensions" | Out-Null
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase1 --split all --baseline-ref 79c07b6 --output "$out/baseline.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase1 --split all --output "$out/phase1.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --output "$out/legacy.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --adult-age 30 --output "$out/adult.json"
$freeze='artifacts/phase1-offline-20261206/phase1.4/freeze.json'
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v3 --split locked --suite data/nlp_v3_303_locked.json --freeze $freeze --output "$out/locked.json"
node scripts/check_phase1_chrome.mjs http://127.0.0.1:10021 "$out/long"
node scripts/check_nlp_v3_patch.mjs http://127.0.0.1:10021 $freeze "$out/ui-locked/result.json" data/nlp_v3_303_locked.json
Copy-Item -LiteralPath 'artifacts/ddxplus_best.joblib','artifacts/bao-ve-20261204/experiments.json' -Destination "$out/chrome"
Copy-Item -LiteralPath 'artifacts/bao-ve-20261204/extensions/medquad_references.json' -Destination "$out/chrome/extensions"
node scripts/check_chrome.mjs "$out/chrome" --all --source-age
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --chrome-report "$out/chrome/chrome-results.json" --output "$out/chrome/scores.json"
New-Item -ItemType Directory "$out/adult-chrome/extensions" | Out-Null
Copy-Item -LiteralPath "$out/chrome/ddxplus_best.joblib","$out/chrome/experiments.json" -Destination "$out/adult-chrome"
Copy-Item -LiteralPath "$out/chrome/extensions/medquad_references.json" -Destination "$out/adult-chrome/extensions"
node scripts/check_chrome.mjs "$out/adult-chrome" --dialogues-only --adult-age=30 --headed
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --chrome-report "$out/adult-chrome/chrome-results.json" --output "$out/adult-chrome/scores.json"
```

### Phục hồi bản trước

Dừng đúng tiến trình demo Phase 1. Giữ lại SQLite và các thư mục bằng chứng. Với working tree lúc bắt đầu, các file tracked kể trên có bản gốc tại `79c07b6`. Dùng `git diff 79c07b6 -- <file>` soát từng file, sao lưu phần sửa cần giữ và chỉ phục hồi các hunk Phase 1 bằng `git restore -p --source=79c07b6 -- <file>`. Các file mới có thể chuyển sang thư mục lưu riêng. Chạy lại 52 test cũ với SQLite riêng trước khi mở demo cũ. Không thực hiện rollback, commit hoặc push trong phiên này.
