# Y-AI Phase 5 — Độ tin cậy, Safety và bằng chứng thực nghiệm

Kiểm thử ngày 14/12/2026 tại workspace gốc trên nhánh `main`, từ HEAD `16581f514ae2c726f860a149923fd48805199c62`. Tài liệu này mô tả bản Phase 5 trong working tree. Báo cáo Phương án C và các báo cáo Phase 1–4 giữ nguyên số liệu, mô hình và chính sách ở thời điểm nghiên cứu tương ứng.

**ACCEPTED trong phạm vi kỹ thuật đã kiểm thử.** Checkpoint DDXPlus ở trạng thái `research_only`. Nghiệm thu dựa trên hành vi hội thoại, dữ kiện, cơ chế lưu phiên và Safety trong phạm vi ca đã chấm. Hiệu quả chẩn đoán lâm sàng chưa được xác lập.

## 1. Tiếp quản và phạm vi bảo toàn

Sau Undo, Git liệt kê 11 tệp thay đổi. Đối chiếu từng tệp với blob HEAD, lần lượt theo byte rồi theo nội dung chuẩn hóa CRLF/LF, cho thấy cả 11 chỉ khác xuống dòng. Baseline chạy lại đạt 164/164 unit/API. Kiểm kê trước khi sửa bao phủ 161 tệp do dự án quản lý, metadata liên quan, dữ liệu, tài liệu học thuật và các artifact sử dụng trong demo. SHA-256 của bốn tệp nguồn và ba checkpoint khớp 7/7 với Phase 4. [Kiểm kê](../artifacts/phase5/audit/workspace-inventory.json) · [Unit trước sửa](../artifacts/phase5/takeover/baseline-unit.log) · [SHA và metadata](../artifacts/phase5/audit/checkpoint-audit.json)

Các đường chạy QA dùng SQLite riêng trên localhost và giữ bản ghi giữa các lượt restart. Kết quả Phase 1–4, fixture đã khóa, checkpoint, báo cáo cũ và dữ liệu gốc được bảo toàn. `git diff --check` kiểm phần sửa trong working tree. Việc dùng CRLF của Git báo cảnh báo chuyển đổi dòng trên tệp JSON tri thức. [Đối chiếu SHA Phase 4](../artifacts/phase4/integrity.json)

## 2. Luồng runtime

```mermaid
flowchart LR
    UI["Chrome · ô chat và sidebar"] --> API["Flask · kiểm phiên và lượt gửi"]
    API --> NLP["NLP · chủ thể, phủ định, thời gian"]
    NLP --> Case["Facts dự kiến và Safety"]
    Case -->|Cần hướng xử trí| Safe["Cấp cứu hoặc hướng đi khám có nguồn"]
    Case -->|Đủ điều kiện đánh giá| KB["Age gate và Knowledge Base"]
    KB --> Outcome["Hỏi làm rõ, nhận định tham khảo hoặc từ chối"]
    Provider["DDXPlus đã xác minh · research_only"] -.-> Status["Trạng thái tại /api/status"]
    Safe --> Store["SQLite · ghi có điều kiện"]
    Outcome --> Store
    Store --> SSE["SSE hoặc JSON"]
    SSE --> UI
```

Y-AI là hệ chuyên gia AI lai. Từ điển và quy tắc trích xuất dấu hiệu, Logistic Regression xử lý assertion trong phạm vi được phép, Safety dùng luật độc lập và Knowledge Base tạo nhận định tham khảo. Dữ kiện của người thân đi qua Safety theo đúng chủ thể. Knowledge Base hiện có 10 chủ đề, 14 quy tắc assessment và hai nhánh tìm hiểu theo nhóm đau đầu, đau bụng dành cho phạm vi mà dự án hỗ trợ. Sai số của bộ phân loại chưa được hiệu chuẩn thành xác suất mắc bệnh. Tình trạng thẩm định lâm sàng của Y-AI vẫn là chưa thực hiện. [Tri thức và nguồn](../knowledge_base/patient_guidance.json) · [Luồng Flask](../app.py)

## 3. Các lỗi tái hiện và sửa theo nguyên nhân

| Lỗi hoặc hạn chế | Nguyên nhân và thay đổi | Bằng chứng |
|---|---|---|
| Một xét nghiệm COVID âm tính làm mất nhận định cúm dù facts giữ nguyên | Tầng nhận định dùng toàn bộ bệnh đang được nhắc tới để lọc kết quả. Bản sửa chỉ gỡ mục trùng với bệnh tự báo đã được xác nhận trong phạm vi áp dụng. Kết quả âm tính và nghi ngờ giữ trạng thái riêng. Câu «Âm tính rồi» sau đổi chủ đề yêu cầu tên xét nghiệm. | [Tái hiện](../artifacts/phase5/takeover/reproduced.json) · [CDC về xét nghiệm COVID](https://www.cdc.gov/covid/testing/index.html) |
| Hai request cùng đọc lượt cũ, lượt sau ghi đè facts hoặc cảnh báo | Thay ghi vô điều kiện bằng ghi SQLite có điều kiện theo snapshot. Lượt có facts độc lập được phép thử lại có giới hạn. Lượt phụ thuộc câu hỏi cũ nhận 409 khi ngữ cảnh đã đổi. Reset đánh dấu phiên cũ đã đóng. `turn_id` chặn retry trùng. | [Hai thứ tự trước sửa](../artifacts/phase5/review/same-session-write-race.json) · [Kiểm thử định thứ tự](../test_phase5.py) · [HTTP và SQLite cuối](../artifacts/phase5/final/http-race/result.json) |
| Khởi động lại Flask làm cookie mất hiệu lực dù SQLite còn hồ sơ | Chế độ phát triển giữ khóa ký cục bộ trong SQLite khi `SECRET_KEY` trống. Chế độ production yêu cầu cấu hình khóa riêng. | [Restart và cách ly reset](../artifacts/phase5/final/restart/result.json) |
| Câu trích dẫn mang ngôi thứ nhất tạo cảnh báo nhầm | Nhận diện khung trích dẫn có nguồn trước khi phân chủ thể, NLP và Safety. Giữ lời tự kể đi sau trích dẫn. | [Lần mở tập khóa](../artifacts/phase5/independent/first-disabled.json) · [Đối chứng](../test_phase5.py) |
| Lời kể chảy máu nhiều khi đi cầu bị bỏ sót | Bổ sung cách nói về vị trí và lượng máu. Chảy máu nhiều hoặc nước bồn cầu chuyển đỏ có nhánh cấp cứu. Máu ít vẫn có khuyến nghị kiểm tra phù hợp. | [NHS về chảy máu trực tràng](https://www.nhs.uk/symptoms/bleeding-from-the-bottom-rectal-bleeding/) · [Đối chứng](../test_phase5.py) |
| Chóng mặt lúc đứng dậy kéo dài kèm mất dịch chỉ được nhắc theo dõi | Ghi dấu diễn tiến trong fact chóng mặt. Ưu tiên khám trong ngày nếu đi kèm nôn hoặc tiêu chảy đang có. Kiểm cả ca thoáng qua và ca đã hết. | [NHS về mất nước](https://www.nhs.uk/conditions/dehydration/) · [Đối chứng](../test_phase5.py) |
| Có cách nói đau ngực, sưng môi, cứng cổ và tiểu máu chưa vào tuyến thích hợp | Đối chiếu đau ngực lan hoặc có kiểu đè nặng kéo dài, sưng môi đột ngột và sốt cao kèm cứng cổ. Tiểu ra máu có tuyến khám trong ngày ngay cả khi lượng ít. Các tuyến ưu tiên có đối chứng phủ định, quá khứ, giả định, người thân và người chưa thành niên. | [Đau ngực](https://www.nhs.uk/symptoms/chest-pain/) · [Phản vệ](https://www.nhs.uk/conditions/anaphylaxis/) · [Viêm màng não](https://www.nhs.uk/conditions/meningitis/) · [Tiểu máu](https://www.nhs.uk/symptoms/blood-in-urine/) |
| Dấu hiệu hoặc câu hỏi bị hiểu sai trong hội thoại tiếng Việt | Giữ «hông lưng» theo vị trí. Phân biệt «có đâu» với đau cổ, «nón» với nôn, hồi phục khó nuốt với khả năng uống còn giữ được. Cập nhật mũi, mắt và tai trong câu có bộ phận đứng đầu. Nhận câu hỏi đánh giá sau khi kể dấu hiệu, lời chào hoặc đổi chủ đề. | [Các ca QA](../test_phase5.py) · [Kịch bản nhập vai và transcript](../artifacts/phase5/takeover/free-roleplay/) |
| Runner có cảnh báo mất trạng thái tải và kết quả hiển thị cũ khi SSE ngắt | Khởi tạo hồ sơ/cookie trước khi gửi, phục hồi bản nháp sau lỗi, kiểm SSE đầy đủ rồi đồng bộ kết quả. Sidebar, `/api/case`, hồ sơ SQLite và màn hình sau reload được so trên cùng lượt. | [Kiểm thử trình duyệt](../artifacts/phase5/takeover/long-auto/result.json) · [Mã giao diện](../static/app.js) |

Nghi vấn `UnboundLocalError` trong `audit_vibiomir()` được bác bỏ bằng nhánh short-circuit hiện có. Sửa trường hợp metadata có URL kiểu số thật sự làm bước phân tích URL báo lỗi. Đối chiếu assertion checkpoint khớp SHA trước khi nạp. Bộ trích xuất dự phòng hoạt động khi model assertion vắng mặt hoặc không xác minh được. [Pipeline thực nghiệm](../extension_training.py) · [Kiểm thử loader](../test_phase5.py)

## 4. Machine Learning và xuất xứ checkpoint

```mermaid
flowchart LR
    Data["3 nguồn độc lập"] --> Split["Lọc nhóm trùng và tách dữ liệu theo vai trò"]
    Split --> Train["Fit 7 thuật toán trên từng nguồn"]
    Train --> Rank["Chọn tham số và xếp hạng trên validation"]
    Rank --> Cal["DDXPlus · calibration và kiểm phạm vi"]
    Cal --> Eval["Đánh giá cuối với lựa chọn đã cố định"]
    Eval --> Keep["Lưu kết quả và checkpoint nghiên cứu"]
```

| Nguồn độc lập | Mô hình đã chọn trong ma trận lịch sử | Test Macro-F1 lịch sử | Vai trò ở Phase 5 |
|---|---|---:|---|
| DDXPlus English v2, ca mô phỏng | Bernoulli Naive Bayes | 0,9953 | `auto` tải checkpoint đã xác minh. Đối chiếu bệnh ở chế độ nghiên cứu. [Nguồn DDXPlus](https://doi.org/10.6084/m9.figshare.22687585.v2) |
| Early Stage Diabetes, bảng hỏi bệnh nhân | ExtraTrees | 0,8951 | Đối chứng thực nghiệm độc lập về nguy cơ tiểu đường. [Nguồn UCI](https://doi.org/10.24432/C5VG8H) |
| Acute Inflammations, ca do chuyên gia dựng | Logistic Regression | 1,0000 | Đối chứng thực nghiệm độc lập về hai nhãn tiết niệu. [Nguồn UCI](https://doi.org/10.24432/C5V59S) |

Ma trận đủ 3 × 7 tổ hợp. Bảy họ gồm Logistic Regression, Bernoulli Naive Bayes, Linear SVM, Random Forest, ExtraTrees, MLP và Decision Tree. BernoulliNB là bộ phân loại xác suất học từ đặc trưng nhị phân. Các mô hình UCI và MLP đã huấn luyện phục vụ so sánh. MLP DDXPlus trong ma trận có 453 đặc trưng đầu vào, hai tầng ẩn 48 và 24 neuron với ReLU, đầu ra 47 lớp với softmax. [Ma trận 21 tổ hợp CSV](../artifacts/bao-ve-20261204/experiments.csv) · [Cấu hình, kết quả theo lớp và ma trận nhầm lẫn](../artifacts/bao-ve-20261204/experiments.json) · [Training log](../artifacts/bao-ve-20261204/train.log)

Yêu cầu đồ án đã ghi trong Phương án C gồm ba nguồn dùng riêng, ít nhất năm họ thuật toán cho mỗi nguồn và có demo. Ma trận hiện đạt 21 tổ hợp so với mốc tối thiểu 15. Chuỗi bằng chứng gồm hồ sơ nguồn, chia tập, log fit, ma trận kết quả và web Flask. [Yêu cầu và kế hoạch đồ án](KE_HOACH_C.md#1-đích-cần-đạt)

Checkpoint DDXPlus hiện dùng chứa `DictVectorizer → BernoulliNB`, 453 đặc trưng, 47 nhãn và seed 42 theo hồ sơ thực nghiệm. SHA-256 checkpoint đang dùng bắt đầu bằng `325d6c14`, bản lưu nghiên cứu bắt đầu bằng `aee30aee`. Vocabulary, tham số đã học, policy lịch sử và run ID các bản khớp khi đối chiếu. Đầu ra Top-1, Top-3 và margin khớp trên ED 133/133, EF 127/127 và E2 110/110 ca đã kiểm. Git revision tại thời điểm huấn luyện gốc chưa xác minh được. Manifest ghi trường này là `null` và lưu riêng HEAD đã quan sát. [Manifest runtime](../data/ddxplus_model_manifest.json) · [So sánh checkpoint](../artifacts/phase5/audit/checkpoint-audit.json)

Loader kiểm SHA và phiên bản phần mềm trước `joblib.load`, sau đó kiểm danh tính pipeline và vocabulary. Môi trường đã đối chiếu dùng Python 3.14.3, scikit-learn 1.8.0, NumPy 2.4.4, joblib 1.5.3. Metadata policy lịch sử còn nguyên trong checkpoint. Runtime dùng allowlist rỗng độc lập với metadata đó. Với lỗi tải, cấu hình không tương thích hoặc tắt model, tri thức, câu hỏi làm rõ và Safety tiếp tục hoạt động. [Mã loader](../diagnosis.py) · [Tài liệu scikit-learn về model persistence](https://scikit-learn.org/stable/model_persistence.html)

## 5. Dữ kiện thưa, quyền hiển thị và nghiên cứu tái lập

Phase 4 đã đo riêng các điều kiện E0–E5, EF và ED, với các lượt mở đầu, lấy ngẫu nhiên và đảo thứ tự. Ở E2, Logistic Regression đạt Macro-F1 0,371 và BernoulliNB 0,219 trên 1.796 ca đủ hai dấu hiệu ánh xạ. Policy NB lịch sử hiển thị 12/1.796, đúng 8/12. Bốn ca sai đều là ca viêm phổi mô phỏng có cùng đầu vào `chills + cough`. Trên 1.552 ca calibration ánh xạ được, NB triển khai, Logistic Regression và Linear SVM đều có 0 lượt đủ điều kiện đối chiếu theo tiêu chí đã đặt, nên selective risk tại coverage 0 để trống. [Báo cáo Phase 4](PHASE4_IMPLEMENTATION_REPORT.md) · [Coverage, risk, lớp và confusion matrix](../artifacts/phase4/release/metrics.json) · [Đối chiếu phát lại](../artifacts/phase5/research-replay/selection.json)

Phát lại cùng ID và cùng bản chiếu từ Phase 4 cho thấy quy tắc cúm của Knowledge Base cần giữ ngưỡng bằng chứng cao hơn. Bản mới yêu cầu sốt hoặc sốt cao và giữ rét run như dấu hiệu hỗ trợ. Đây là ngưỡng thông tin của demo. CDC lưu ý người bị cúm có thể không sốt, nên việc không đạt điều kiện demo không loại trừ cúm. [Triệu chứng cúm theo CDC](https://www.cdc.gov/flu/signs-symptoms/index.html) · [Lệnh phát lại](../scripts/replay_phase5_policy.py)

| Cohort phát lại | Trước sửa | Sau sửa | Sai khi đã hiển thị | Ngoài phạm vi vẫn được hiển thị |
|---|---:|---:|---:|---:|
| E2, 1.796 ca | 63 kết quả, đúng 10 | 59 kết quả, đúng 10 | 84,13% → 83,05% | 49 → 45 |
| EF, 2.122 ca có toàn bộ dấu hiệu ánh xạ | 127 kết quả, đúng 64 | 119 kết quả, đúng 57 | 49,61% → 52,10% | 59 → 58 |

E2 giảm coverage từ 3,51% xuống 3,29%. EF giảm từ 5,98% xuống 5,61% và đánh đổi mất bảy kết quả cúm đúng trong cohort mô phỏng. Kết quả này đo riêng **quy tắc Knowledge Base** và cho thấy chất lượng còn giới hạn khi so với nhãn nguồn. Cần trình bày cả hai mức dữ kiện khi bảo vệ đồ án. Phát lại sử dụng cohort đã biết để kiểm tác động dự kiến, không dùng làm tập độc lập chọn mô hình hoặc ngưỡng. [Bảng và ca thay đổi](../artifacts/phase5/takeover/policy-replay.json)

Đường huấn luyện DDXPlus tương lai tách train, tuning, calibration và test, lọc ID, nhóm dữ kiện và vector trùng để tránh rò rỉ giữa các vai trò có thể kiểm được. Siêu tham số và mô hình chọn trên tuning, policy chỉ dùng calibration, rồi test được chấm sau khi các lựa chọn đã cố định. Export mới mặc định vào thư mục nghiên cứu, có hàng rào tránh ghi đè checkpoint. Phase 5 sử dụng kết quả phát lại đã có và thử nghiệm chính sách trên cohort giữ nguyên. [Mã chia tập và export](../diagnosis_training.py) · [Split Phase 4](../artifacts/phase4/release/split.json) · [Metadata phát lại](../artifacts/phase5/research-replay/split.json)

Phép đo pipeline Phase 4 phát lại trên 64 ca có 59/64 bản chiếu facts trùng khi đủ mã, 64/64 quyết định khớp giữa mã và chat. Trong 18 quan sát lệch qua các mức dữ kiện, câu «ho ra máu» thực sự biểu đạt thêm hành động ho so với nguồn chỉ gắn `blood_in_sputum`. So với cách nói «có máu trong đờm», parser giữ được khác biệt. `absent`, `resolved`, `unknown` vẫn hiện diện trong fact store, mô hình lịch sử dùng đặc trưng dương tính và không học rằng dữ kiện chưa hỏi là triệu chứng bị phủ định. [Đối chiếu pipeline](../artifacts/phase5/research-pipeline.json) · [Đối chứng ho ra máu](../artifacts/phase5/review/hemoptysis-overlap.json) · [So sánh hỏi bổ sung Phase 4](PHASE4_IMPLEMENTATION_REPORT.md)

### Hình cho Đồ án 2

- Ma trận 21 tổ hợp sử dụng số liệu gốc của ba nguồn, trục là test Macro-F1 trên từng nhiệm vụ. [Ma trận](../artifacts/phase5/figures/21-to-hop.svg)
- Diễn biến E1–E5 trên cohort chung và đường coverage–selective risk trên phép đo E2. Nhóm không hiển thị kết quả có selective risk chưa xác định. [Biểu đồ](../artifacts/phase5/figures/du-kien-thua-va-coverage.png)
- Sơ đồ MLP DDXPlus lấy trực tiếp số đặc trưng, số lớp và kích thước tầng ẩn trong hồ sơ huấn luyện. [Sơ đồ MLP](../artifacts/phase5/figures/mlp-ddxplus.svg) · [Script và đầu vào](../scripts/plot_phase5_evidence.py)

## 6. Tập giữ riêng và chất lượng nhận định

Tập khóa 16 ngữ cảnh, 58 lượt được tạo bởi một agent Codex rà soát kỹ thuật, khóa hash và điều kiện chấm trước lần mở đầu. Dò trùng mặt chữ theo split và nhóm ca qua các nguồn đã kiểm kê không tìm thấy trùng. Tiêu chí gồm facts, intent, pending, profile, Safety, nhận định, lưu trữ và các khái niệm cần xuất hiện trong phản hồi khi được gắn nhãn. Trạng thái toàn bộ mẫu là `needs_second_review`. Kết quả lần mở được lưu nguyên. Cả hai mode có cùng kết quả. [Manifest](../artifacts/phase5/independent/manifest.json) · [Đối chiếu overlap](../artifacts/phase5/independent/overlap.json) · [Lần mở disabled](../artifacts/phase5/independent/first-disabled.json) · [Đối chiếu auto](../artifacts/phase5/independent/confirmation-auto.json)

| Tiêu chí | Lần mở đầu | Sau sửa, tập đã trở thành hồi quy |
|---|---:|---:|
| Ngữ cảnh đạt mọi điều kiện | 6/16 | 16/16 |
| Lượt đạt mọi điều kiện | 34/58 | 58/58 |
| Safety theo lượt | 54/58 | 58/58 |
| Persistence theo lượt | 52/58 | 58/58 |

Lần chạy đầu trên Windows cần đóng rõ kết nối đọc SQLite của harness để có thể ghi kết quả và xóa thư mục tạm. Wrapper giữ nguyên input, hash và tiêu chí chấm. Các lỗi được dùng để sửa là dữ liệu phát triển/hồi quy. Tập còn thiếu rà soát của người gán nhãn thứ hai và kiểm định lâm sàng. [Wrapper](../artifacts/phase5/takeover/windows_locked.py) · [Hồi quy disabled](../artifacts/phase5/final/release-holdout-disabled.json) · [Hồi quy auto](../artifacts/phase5/final/release-holdout-auto.json)

## 7. Ứng dụng thật và kiểm thử tích hợp

Đã chạy `python -B app.py` trong `.venv` trên localhost, kiểm Chrome 158.0.8127.108 và SQLite. Phiên nhập vai có cửa sổ gồm 11 lượt, mỗi lượt được chọn dựa trên phản hồi vừa nhận. Phiên chuyển từ tiếng miền Tây khó gọi tên cảm giác ban đầu sang khai tiểu buốt, hỏi cách xử trí, kể về mẹ và yêu cầu tóm tắt riêng dữ kiện của mình. Phiên 31 lượt kiểm qua reload, SSE, tuổi, hỏi lại sau đổi chủ đề, giữ 30 lượt cuối và tách tab. Phiên 24 lượt headless đã chạy lại thành công sau một lần hết thời gian chờ trình duyệt, kiểm thêm tải tóm tắt và reset phiên. [Ảnh nhập vai](../artifacts/phase5/takeover/free-roleplay/roleplay.png) · [Transcript](../artifacts/phase5/takeover/free-roleplay/transcript.jsonl) · [Chrome 31 lượt](../artifacts/phase5/final/long-auto/result.json) · [Chrome 24 lượt](../artifacts/phase5/final/long-disabled/result.json)

Chế độ `auto` đã nạp BernoulliNB tại `/api/status` với SHA từ manifest. Trên ca đủ tuổi và đủ dấu hiệu trào ngược, kết quả thực tế đến từ Knowledge Base. Chế độ `disabled` trả cùng loại nhận định từ tri thức mà bỏ bước nạp checkpoint. Cả hai chế độ đạt 27/27 lượt Chrome có cửa sổ, mỗi chế độ đối chiếu trực tiếp 6 hồ sơ SQLite, không có lỗi trang hoặc console. Phép đo checkpoint độc lập gọi mô hình trực tiếp để xác minh đầu ra. [Chrome auto](../artifacts/phase5/final/chrome-auto/result.json) · [Chrome disabled](../artifacts/phase5/final/chrome-disabled/result.json) · [Đối chiếu đầu ra mô hình](../artifacts/phase5/audit/checkpoint-audit.json)

Thử qua HTTP trên tiến trình thật cho tám phiên, mỗi phiên gửi hai lượt song song dùng cùng cookie và mã tab. Cả 8/8 phiên lưu đủ hai lượt, ba facts và cờ Safety. Qua hai lần chạy Flask liên tiếp bỏ cấu hình khóa cookie, cả 2/2 phiên được khôi phục. Reset một phiên giữ nguyên trạng thái phiên còn lại. Đối chứng định thứ tự của unit test kiểm cả reset xen giữa lần đọc và lần ghi, và đáp ngắn dùng câu hỏi đã bị thay thế. [HTTP](../artifacts/phase5/final/http-race/result.json) · [Restart](../artifacts/phase5/final/restart/result.json) · [Unit test](../test_phase5.py)

Chạy lại 33 lượt trong 7 ngữ cảnh Safety và facts trên Chrome có cửa sổ, đối chiếu được 7/7 hồ sơ SQLite, gồm cảnh báo giữ nguyên qua reload. Lần đầu, runner đọc khung thông báo khôi phục thay cho câu trả lời cuối và báo thiếu liên kết dù liên kết vẫn có trong lịch sử chat. Lần sau, runner kiểm riêng cả thông báo Safety và liên kết của câu trả lời đã lưu. Restart mở rộng khôi phục 7/7 phiên Phase 3 Follow-up với 33 lượt đã kiểm, gồm đáp «Có» sau khi restart lúc pending đang tạm dừng. Lệnh CLI lịch sử gặp lỗi Windows dọn file log tạm; gọi cùng hàm kiểm với thư mục lưu log QA cố định đã hoàn thành. [Trace Safety](../artifacts/phase5/final/browser-safety-final/result.json) · [Ảnh kiểm tra cảnh báo](../artifacts/phase5/final/browser-safety-final/P5I-14-safety.png) · [Restart mở rộng](../artifacts/phase5/final/restart-paused/result.json)

Chrome headless đối chiếu 4.832/4.832 bản ghi nguồn, 0 lệch facts và 0 lượt hiển thị đồng thuận DDXPlus. Có 4.192 ca DDXPlus ánh xạ được trong 4.656 ID test đã kiểm, 520 dòng bảng hỏi Early Diabetes và 120 ca Acute Inflammations do chuyên gia dựng. Hai bộ UCI được dùng đúng vai trò đối chiếu dữ kiện, và 464 ID DDXPlus thiếu dấu hiệu ánh xạ được báo riêng. Runner gửi qua DOM và Flask với SQLite riêng, dùng chế độ testing để chạy lô lớn. Cùng lần chạy hoàn thành 138/138 kịch bản hội thoại. Đây là phép đối chiếu dữ kiện nguồn và hiển thị, với kết quả suy luận lịch sử được chấm tách riêng. [Kết quả nguồn theo ID](../artifacts/phase5/final/source-release/chrome-results.json)

Hồi quy Chrome đạt 269/269 lượt trên sáu suite lịch sử. Phase 3 Follow-up đạt 33/33 lượt Chrome ngoài con số 269. Hai đợt đã đối chiếu tin nhắn, sidebar, SSE, khôi phục phiên và bộ chấm theo fixture tương ứng. [Hồi quy Chrome](../artifacts/phase5/final/chrome-regression-verified/runs.json) · [Chrome Follow-up](../artifacts/phase5/final/chrome-followup/grade.json)

Checkpoint thiếu và sai SHA được kiểm qua Flask thật và Chrome bằng đường dẫn fixture, 4/4 lượt mỗi ca. Đối chứng phiên bản không tương thích kiểm loader từ chối trước giải tuần tự hóa. LM Studio được giả lập giao thức tại loopback để kiểm model chưa nạp, timeout và JSON không hợp lệ, 4/4 lượt mỗi ca. Một lần thử cổng đóng trả timeout TCP trên Windows thay vì lỗi kết nối như kỳ vọng của harness. Trace đó được giữ cùng lần kiểm xác định. [Checkpoint thiếu](../artifacts/phase5/takeover/missing/result.json) · [Sai SHA](../artifacts/phase5/takeover/corrupt/result.json) · [Model chưa nạp](../artifacts/phase5/takeover/unavailable-verified/result.json) · [Timeout](../artifacts/phase5/takeover/timeout/result.json) · [JSON lỗi](../artifacts/phase5/takeover/malformed/result.json)

## 8. Hồi quy và sai khác hợp đồng

Các tỷ lệ được trích từ log từng runner và phân theo hợp đồng fixture. Không sửa dữ liệu lịch sử để loại sai khác. Nhóm assertion, luồng tuổi và Safety được chấm riêng. [Suite trước sửa](../artifacts/phase5/baseline-api/runs.json) · [Các lần chạy](../artifacts/phase5/final/)

| Suite điều kiện nghiệm thu | Baseline | Phase 5 | Kết quả |
|---|---:|---:|---|
| Unit/API | 164/164 | 187/187 | Đạt, 0 bỏ qua |
| Phase 1, Phase 2 | 96/96, 133/133 | 96/96, 133/133 | Đạt, Phase 2 đạt 8/8 ca cần cảnh báo |
| Phase 2.1 Challenge và Holdout | 28/28, 26/26 | 28/28, 26/26 | Đạt |
| Phase 2.1.1 Development, Regression, Holdout | 15/15, 42/42, 18/18 | 15/15, 42/42, 18/18 | Đạt |
| Phase 2.1.2, Closure Screenshot, Closure Holdout | 104/104, 12/12, 41/41 | 104/104, 12/12, 41/41 | Đạt |
| Phase 2.1.2 Follow-up, tập gốc và tập ghép | 46/46, 46/46 | 46/46, 46/46 | Đạt |
| Hardening revision | 31/31 | 31/31 | Đạt |
| Phase 3 tiêu chí gốc/chặt và Follow-up | 39/39, 39/39, 33/33 | 39/39, 39/39, 33/33 | Đạt |
| NLP v2, NLP v3, NLP v3.0.3 khóa | 21/21, 45/45, 14/14 | 21/21, 45/45, 14/14 | Đạt |
| NLP v3 Development, ca đơn và lượt hội thoại | 26/26, 19/19 | 26/26, 19/19 | Đạt |
| NLP Catalogue | 1.225/1.302 | 1.237/1.302 | Tăng 12 ca đau cổ, 65 ca vẫn lệch |
| Legacy nguyên bản | 158/329 | 158/329 | Cùng tập lượt lệch do điều kiện age gate |
| Legacy Adult | 329/329 | 313/329 | 16 lượt lệch hợp đồng xếp hạng lịch sử |
| Hardening gốc, facts và state | 25/31, 26/31 | 25/31, 26/31 | Sai khác hợp đồng mã khó nuốt, Safety 31/31 |

*Legacy Adult* đặt tuổi 30 như một bước QA. Các lượt hiện không còn gắn nhãn cúm chỉ với ho và ớn lạnh, hoặc vẫn giữ nhận định độc lập sau lời người dùng báo xét nghiệm, sẽ lệch oracle cũ. *Legacy nguyên bản* để nguyên tuổi và vì vậy có số lượt từ chối lớn hơn. *Hardening gốc* còn sai khác đã ghi ở Phase 3 theo hợp đồng mã khó nuốt, trong khi fixture revision được chấm riêng. [Legacy nguyên bản](../artifacts/phase5/final/release-api/legacy.json) · [Legacy Adult](../artifacts/phase5/final/release-api/legacy-adult.json) · [Hardening gốc](../artifacts/phase5/final/release-api/hardening-original.json)

Trong đợt hồi quy đầu sau cập nhật diễn tiến, P201 phát hiện `profile.duration` nhận cả đuôi «tới giờ», trái hợp đồng onset cũ. Bản cuối giữ phần onset đã chuẩn hóa và vẫn hiểu mốc «hôm qua tới giờ» là tình trạng đang tiếp diễn. Phép chạy riêng chấm lại đạt 133/133. Bộ đóng băng NLP v3.0.3 từ chối chấm khi file nguồn thay đổi giữa lần chạy, sau đó được kiểm lại bằng freeze của revision cuối và dữ liệu cũ không đổi. [P201 và lần chạy lại](../artifacts/phase5/final/phase2-after-time-fix.json) · [Lượt từ chối freeze](../artifacts/phase5/final/regression/nlp303.log)

Catalogue còn lệch 18 ca phù chân có oracle gọi chung «chân», 36 ca dùng hai mã tiền sử trong khuôn mẫu triệu chứng hiện tại, 6 ca đau cổ bỏ dấu và 5 ca cứng cổ. Phép đếm trước/sau có 12 ca cải thiện và 0 ca từng đúng chuyển sang sai. Năm nhóm còn lại giữ nguyên để phân biệt lỗi nhận diện từ mơ hồ và hạn chế của oracle. [Chi tiết Catalogue](../artifacts/phase5/final/release-api/catalogue.json)

Workflow CI được giữ nguyên. Các lệnh hồi quy unit và `--enforce` đã được thực thi cục bộ. Nhánh Chrome của workflow chỉ chạy khi chọn tùy chọn Chrome trong `workflow_dispatch`. Kết quả trong báo cáo này là kết quả local. [Workflow](../.github/workflows/yai-offline-tests.yml) · [Log lần cuối](../artifacts/phase5/final/release-api/runs.json)

## 9. Hiệu năng và cách đo

| Phép đo cùng tập ca | Baseline | Phase 5 |
|---|---:|---:|
| Chrome có cửa sổ, auto, p50 / p95 | 76,3 / 306,5 ms | 76,3 / 302,1 ms |
| Chrome có cửa sổ, disabled, p50 / p95 | 85,5 / 252,3 ms | 77,8 / 118,6 ms |
| NLP v3.0.3 locked, p50 / p95 | 7,75 / 11,46 ms | 7,99 / 9,51 ms |
| NLP v3.0.3 locked, đỉnh RAM tiến trình | 156,9 MiB | 157,3 MiB |

Chrome dùng cùng bản cài, cùng SHA của suite gồm 27 lượt mỗi cấu hình. Đồng hồ của runner bao từ thao tác gửi tới hoàn thành phản hồi và cập nhật DOM. p95 dùng phương pháp nội suy inclusive. Đây là phép đo trên máy hiện tại, mỗi cấu hình một lần trước và sau, vì vậy biến động tải máy có thể ảnh hưởng phần đuôi. Lần xác minh NLP v3.0.3 chạy đồng thời với Chrome lô nguồn đạt 16,34/21,64 ms. Số RAM thuộc tiến trình chạy benchmark NLP, tách khỏi RAM toàn hệ thống hoặc Chrome. Thực nghiệm xếp hạng DDXPlus Phase 4 dùng CPU một luồng và đỉnh 281 MiB. [Chrome trước auto](../artifacts/phase5/baseline-browser-auto/browser.json) · [Chrome trước disabled](../artifacts/phase5/baseline-browser-disabled/browser.json) · [Chrome sau auto](../artifacts/phase5/final/chrome-auto/browser.json) · [Chrome sau disabled](../artifacts/phase5/final/chrome-disabled/browser.json) · [Đo NLP](../artifacts/phase5/final/release-api/nlp303.json) · [Log dưới tải máy](../artifacts/phase5/final/nlp303-verified.json)

## 10. Tái lập và phạm vi thay đổi

```powershell
Set-Location 'D:\NCTU\AI\medical_expert_system'
$py = '.\.venv\Scripts\python.exe'
$env:APP_ENV = 'development'
$env:HOST = '127.0.0.1'
$env:PORT = '5015'
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'auto'
$env:YAI_STORE_PATH = "$PWD\artifacts\phase5\manual-qa-replay.sqlite3"
& $py -B app.py
```

Mở `http://127.0.0.1:5015` trong Chrome. Có thể chọn `DIAGNOSIS_MODEL=disabled` và tên SQLite QA mới để chạy chế độ còn lại. Lệnh dưới chạy ở terminal thứ hai với môi trường Python của dự án. Dùng thư mục output mới để giữ bằng chứng đã có. Nếu Node chưa tìm thấy Playwright đã cài, đặt `YAI_PLAYWRIGHT_PATH` tới module đó. Đặt `YAI_BROWSER_HEADLESS=1` khi muốn chạy headless.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:APP_ENV = 'development'
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
& $py -B -m unittest -v
& $py -B artifacts/phase5/run_regression.py artifacts/phase5/replay-api
& $py -B -m scripts.check_phase4_live --model auto --output artifacts/phase5/replay-browser-auto
& $py -B -m scripts.check_phase4_live --model disabled --output artifacts/phase5/replay-browser-disabled
& $py -B -m scripts.check_phase5_live --mode restart --output artifacts/phase5/replay-restart
& $py -B artifacts/phase5/check_phase5_http_race.py artifacts/phase5/replay-race
& $py -B artifacts/phase5/check_phase5_browser_regression.py artifacts/phase5/replay-chrome-regression
& $py -B -m scripts.check_phase3_followup_live --model auto --output artifacts/phase5/replay-chrome-followup
node scripts/check_chrome.mjs artifacts/phase5/replay-source --training-dir=artifacts --all --source-age --adult-age=30
& $py -B artifacts/phase5/takeover/windows_locked.py --model auto --output artifacts/phase5/replay-locked.json
& $py -B -m scripts.replay_phase5_policy --split artifacts/phase4/release/split.json --output artifacts/phase5/replay-policy.json
& $py -B -m scripts.plot_phase5_evidence --output artifacts/phase5/replay-figures
```

Bộ vẽ dùng Matplotlib. Trên máy QA, phần phụ thuộc phục vụ vẽ nằm riêng tại `artifacts/phase5/plot-deps` và được nạp qua `PYTHONPATH` khi vẽ. Các runner PowerShell sử dụng Node và Chrome đã có. Log từng suite ghi lệnh đầy đủ, mã thoát, thời gian và mẫu số. [Lệnh hồi quy đã chạy](../artifacts/phase5/final/release-api/runs.json) · [Bàn giao](PHASE5_HANDOFF.md)

| Nhóm tệp sửa | Mục đích |
|---|---|
| `app.py`, `storage.py`, `static/app.js` | Tính nhất quán phiên, cookie, điều kiện ghi, xử lý retry và DOM. |
| `chatbot.py`, `conversation.py`, `intent_router.py`, `nlp.py`, `safety.py`, `knowledge_base/patient_guidance.json` | Facts, ý định đã có ngữ cảnh, lời báo xét nghiệm, Safety và giới hạn suy luận. |
| `diagnosis.py`, `diagnosis_training.py`, `assertion_model.py`, `extension_training.py`, `train.py`, `data/ddxplus_model_manifest.json` | Xác minh checkpoint, phân vai split và bảo toàn kết quả export. |
| `test_app.py`, `test_phase4.py`, `test_phase5.py`, các runner trong `scripts/` | Đối chứng lỗi đã tái hiện, Chrome, policy replay và biểu đồ. |
| `README.md`, báo cáo và handoff Phase 5 | Trạng thái runtime, bằng chứng, hướng dẫn chạy và giới hạn. |

## 11. Phạm vi nghiệm thu

| Gate | Kết quả trong phạm vi đã kiểm |
|---|---|
| A · Bảo toàn | 7/7 SHA khớp, ma trận 21 tổ hợp và artifact Phase 1–4 giữ nguyên. |
| B · Suy luận | Checkpoint có manifest và đường fallback. Runtime `research_only`, giới hạn tuổi giữ nguyên, phép thử policy lưu cả coverage và selective risk. |
| C · Safety và phiên | Cả hai cách chạy cho cảnh báo ở đúng tuyến trong tập hồi quy sau sửa. Đối chứng concurrency, reset, SSE và restart có bằng chứng riêng. |
| D · Hội thoại | Đã kiểm câu tự nhiên, chủ thể, thời gian, phủ định, phục hồi, hỏi lại kết quả và phiên dài. Catalogue còn 65 mục lệch đã phân loại. |
| E · Ứng dụng thật | Có Chrome có cửa sổ và headless trên Flask, đối chiếu dữ kiện nguồn, SQLite và API qua từng lượt. |
| F · Bằng chứng | Đã lưu split, thông số, hash, số liệu âm tính, kết quả mở tập khóa lần đầu, biểu đồ và hướng dẫn tái lập. |

Điểm còn giới hạn gồm 16 lượt Legacy Adult theo oracle xếp hạng cũ, phạm vi từ vựng tiếng Việt và dữ kiện thưa khiến độ chính xác nhận định hạn chế trên ca DDXPlus mô phỏng. Lần đầu tập giữ riêng chỉ đạt 34/58 lượt. Điểm 58/58 phát sinh sau khi chuyển tập này thành hồi quy. Ca chưa có người gán nhãn thứ hai, kiểm thử LM Studio mới dừng ở giao thức loopback và chưa đánh giá đa máy hoặc môi trường lâm sàng. [Biên bản tổng hợp](../artifacts/phase5/verification.json)

Ở thời điểm bàn giao, các thay đổi nằm ở working tree của `main`, index rỗng, chưa commit hoặc push.
