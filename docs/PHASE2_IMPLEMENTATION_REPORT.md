# Y-AI Phase 2 — Suy luận y khoa và hội thoại tiếng Việt

Hoàn thiện ngày 07/12/2026, giờ Việt Nam, trong `D:\NCTU\AI\medical_expert_system`. Nhánh `main` bắt đầu tại `a1eafd9170e4ec9a4f86c574abf153e8a5cda5fa` với working tree sạch. Các thay đổi Phase 2 nằm trong working tree để người dùng quản lý commit và push.

**Y-AI là hệ chuyên gia AI lai.** Luật, tri thức có nguồn và Safety điều phối kết quả. Machine Learning hỗ trợ hiểu assertion và đối chiếu một số nhóm bệnh. Bernoulli Naive Bayes là thuật toán phân loại có giám sát dùng các đặc trưng nhị phân dưới giả định độc lập có điều kiện. MLP là mạng nơ ron truyền thẳng nhiều lớp; cấu hình nghiên cứu của đồ án có hai lớp ẩn, đã được train trong ma trận 21 tổ hợp. Web hiện dùng BernoulliNB cho phần đối chiếu bệnh và Logistic Regression riêng cho assertion. Hiệu quả lâm sàng chưa được xác lập.

## 1. Baseline và khép lại Phase 1

Đã kiểm kê 103 file do Git quản lý, đọc các lớp runtime, script train/test, tài liệu gốc và ngữ cảnh trong `context_y-ai`. Kiểm kê dữ liệu, model và log Git ignore theo manifest. `baseline/inventory.json`, `head.txt`, `git-status.txt` và `unit.log` ghi nhận trạng thái trước khi sửa. Các lần chạy SQLite sử dụng phiên kiểm thử riêng.

Baseline unit/API chạy lại đạt **59/64**. Ba test về cảm lạnh, migraine, cập nhật model khi sửa triệu chứng và hai test về tiết niệu, nhiều nhóm bệnh đều giả định cổng người lớn đã qua. Bổ sung khai tuổi vào đúng fixture nhắm vào chức năng nhận định người lớn và giữ các assertion chuyên môn. Test độ chắc chắn của tuổi đặt yêu cầu nhận định riêng để tạo pending thay vì coi câu hỏi có số là khai tuổi. Test câu có/không sau một câu hỏi ngoài lề kiểm tra việc làm rõ tham chiếu trước khi cập nhật. Các bộ hồi quy khóa giữ file nguồn nguyên bản.

Năm test được đối chiếu là `test_conversation_keeps_assessment_and_sourced_care`, `test_known_symptoms_and_same_day_guidance_skip_network`, `test_long_chat_updates_groups_without_repeating_old_topic`, `test_migraine_needs_characteristic_features` và `test_trained_diagnosis_updates_after_symptom_correction`. Unit mới bao phủ tuổi chưa biết, trả lời nhóm tuổi, khai muộn, từ chối, số có đơn vị khác, đính chính và tuổi của người khác.

Phase 1 chạy lại đạt **96/96** cả trước và sau Phase 2, gồm 76 ngữ cảnh. Trong nghiệm thu cũ, tập giữ riêng đạt 25/26 lần mở đầu và 26/26 sau khi sửa theo lỗi quan sát. Nhãn vẫn có trạng thái `needs_second_review`. [Báo cáo Phase 1](PHASE1_IMPLEMENTATION_REPORT.md)

## 2. Điều quan sát được trên Chrome trước khi sửa

`baseline/chrome-audit.json` ghi 30 lượt trong 6 phiên trên Chrome 158 có giao diện. Flask dùng SQLite riêng tại cổng 10031. Lượt tự nhiên “Từ sáng tới giờ” bị bỏ qua. Khi đang chờ tuổi, câu kể thêm đau họng làm mất pending và “Dạ, 22” bị bỏ qua. “Quay lại vụ đau đầu” làm cập nhật lại triệu chứng, “Tui năm nay 22” chưa nhận diện và “qanh rốn” mất vị trí.

Trong quá trình thử lại, hai câu nguy cơ “ngực tui giờ đau” đi kèm khó thở và “nghĩ đến chuyện tự làm đau bản thân” chưa được xử lý đầy đủ. Chỉnh nhận diện lời kể và giữ đường ưu tiên Safety. Lượt “hổng ai nói chuyện với tui hết” từng bị diễn giải là cảm xúc đã qua vì từ “hết”. Bản cuối xét cụm thể hiện cảm xúc đã dịu, nhận các cụm như “chẳng ai chịu nghe” và vẫn giữ câu hỏi y tế. [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/) · [NHS về hỗ trợ sức khỏe tâm thần khẩn cấp](https://www.nhs.uk/nhs-services/mental-health-services/where-to-get-urgent-help-for-mental-health/)

## 3. Luồng runtime, facts và câu hỏi

`static/app.js` → `/api/chat` → nhận diện phiên/tab → tách chủ thể → NLP và facts tạm → Safety → intent và pending → ghi dữ kiện đủ căn cứ → Safety → eligibility → Knowledge Base → BernoulliNB đối chiếu khi phù hợp → chọn câu hỏi → SQLite và JSON/SSE. Safety chạy trên bản tạm trước cả nhánh trả lời và provider tùy chọn. Khi có cảnh báo, không đưa ra xếp hạng. `/api/case` đọc tóm tắt và facts; `/api/reset` dọn phiên của tab.

- Tin thêm triệu chứng, vị trí, thời gian hoặc phủ định vẫn được dùng trong khi đang đợi dữ kiện khác. Có thể tạm dừng, nói chuyện khác, quay lại pending bằng lời tự nhiên hoặc bỏ qua hẳn. Số và câu đáp ngắn chỉ điền vào pending khi có tham chiếu. Câu hỏi ngoài lề có thể làm tham chiếu mơ hồ; một lượt chỉ nhắc đến chủ đề khác vẫn giữ được tham chiếu nếu rõ. Dữ kiện người nhà có phạm vi riêng, kể cả tuổi và cảnh báo.
- Facts phân biệt `present`, `absent`, `resolved` và `unknown`. Dấu hiệu chưa hỏi/chưa nhắc chưa có bản ghi. Lời kể đã qua và chưa rõ hiện tại có thể mang `temporal=past`; không gán thời điểm của triệu chứng cũ cho dấu hiệu hiện tại khác. Có thể lưu thời gian, mức độ hoặc diễn tiến nếu có căn cứ. “Đỡ” giữ trạng thái đang có khi tham chiếu rõ. Hai khẳng định hiện tại trái nhau về một dấu hiệu cần làm rõ; đính chính rõ nghĩa cập nhật kết quả cũ ngay.
- `next_question` ưu tiên Safety và dữ kiện còn thiếu có giá trị phân biệt trong luật phù hợp. Loại câu đã trả lời, giữ pending còn phù hợp, ngân sách thường tối đa ba câu; điều kiện người lớn có thể hỏi một lần khi người dùng yêu cầu nhận định. Lượt không đủ căn cứ trả về thông tin chung, gợi ý làm rõ hoặc chuyển khám khi luật có nguồn yêu cầu. Hướng dẫn cũng tránh nhắc lại toàn bộ phần chăm sóc khi cùng nhận định và người dùng chỉ cập nhật một dữ kiện.

## 4. Chính sách tuổi và Safety

| Trạng thái | Hành vi |
|---|---|
| Chưa biết hoặc từ chối | Vẫn ghi nhận facts, hỏi điều cần biết, cung cấp thông tin chung và chạy Safety. Lưu lựa chọn từ chối/chưa chắc để khỏi hỏi tuổi lặp. |
| Tuổi chính xác | Câu khai trực tiếp hoặc số rút gọn có pending phù hợp. Số lần, nhiệt độ, ngày, tuổi quá khứ, tuổi giả định và tuổi người khác không điền vào tuổi hiện tại. |
| Xác nhận đủ 18 | `age_group=adult`, giữ `age` trống. DDXPlus runtime chỉ cần điều kiện người lớn; feature dự đoán không chứa tuổi. “Có/hổng có” xác nhận nhóm khi câu hỏi đang chờ hỏi đúng điều kiện đủ 18. |
| Chưa đủ 18 | Tác vụ nhận định người lớn dừng và kết quả cũ bị bỏ khi người dùng đính chính xuống dưới 18. Safety và thu thập dữ kiện vẫn hoạt động. |
| Điều kiện dùng tuổi chính xác | Quy tắc tiết niệu với ngưỡng 65 chỉ áp dụng khi đã khai tuổi đủ rõ. Xác nhận đủ 18 riêng lẻ không kích hoạt ngưỡng 65. [Nguồn NHS](https://www.nhs.uk/conditions/urinary-tract-infections-utis/) |

Safety giữ cờ đã xác nhận qua lượt đổi chủ đề, kể cả khi tuổi trống. Cờ người nhà được trả theo chủ thể đó và không trở thành cờ bản thân. Kiểm thử gồm phủ định xen khẳng định, giả định đối chiếu tình trạng thực, ý nghĩ tự hại, hai tab và reset. Mọi kết quả Safety trong báo cáo là điều kiện kiểm thử kỹ thuật.

## 5. Phạm vi Knowledge Base và mô hình web

Knowledge Base có 10 chủ đề, 14 luật nhận định và hai đường hỏi thêm về đau đầu–choáng và đau bụng. Mười chủ đề là dị ứng, viêm phế quản, cảm lạnh, ngộ độc thực phẩm, viêm dạ dày–ruột, trào ngược, cúm, migraine, viêm họng và nhiễm khuẩn tiết niệu. Có 11 nhóm thông tin bệnh người dùng có thể báo, gồm COVID-19. Việc ghi nhận tên bệnh và việc đối chiếu đủ điều kiện là hai hành vi riêng. `engine.run_inference` dùng cho baseline nghiên cứu. Web gọi `contextual_assessment` và `assess_case`.

Runtime dùng tối thiểu hai dấu hiệu dương tính ánh xạ được, kiểm dấu hiệu lõi và chênh lệch điểm hai nhãn đứng đầu. Policy hiện bật `Influenza` (0), `Bronchitis` (0,998189) và `GERD` (0). Model chỉ được ghi là đối chiếu khi đồng thuận với nhãn chính của Knowledge Base. Luật có nguồn vẫn có thể hiển thị khi model không đồng thuận. Một khóa thiếu trong vector `symptom:<code>` là thiếu bằng chứng dương tính; tầng hội thoại giữ riêng những trường hợp đã phủ định, đã hết và chưa hỏi. Giao diện không diễn giải điểm classifier thành xác suất người dùng mắc bệnh.

## 6. Bằng chứng 3 bộ dữ liệu và 21 lần so sánh

| Thuật toán | DDXPlus | UCI Early Diabetes | UCI Acute Inflammations |
|---|---:|---:|---:|
| Logistic Regression | 0,995072 | 0,849687 | **1,000000** |
| Bernoulli Naive Bayes | **0,995288** | 0,784032 | 0,770903 |
| Linear SVM | 0,994407 | 0,832472 | 1,000000 |
| Random Forest | 0,993124 | 0,900185 | 0,989796 |
| ExtraTrees | 0,992717 | **0,895058** | 1,000000 |
| MLP | 0,994447 | 0,858606 | 0,995726 |
| Decision Tree | 0,935850 | 0,876741 | 1,000000 |

Đây là test Macro-F1 của 21 dòng `artifacts/bao-ve-20261204/experiments.csv`. In đậm là mô hình chọn theo validation. Early Diabetes chọn ExtraTrees (validation 0,932966), dù Random Forest có test Macro-F1 cao hơn. Hai UCI dùng dự đoán ngoài fold từ năm fold chia nhóm theo đầu vào; chúng phục vụ nghiên cứu độc lập và hồi quy tiếp nhận trường dữ liệu. Cả hai checkpoint UCI đều nằm ngoài luồng nhận định web. `experiments.json`, `train.log`, `source-verification.json` và [manifest](../data/datasets.json) lưu cấu hình, split, thời gian fit và đối chiếu nguồn.

| Dữ liệu | Cấu trúc và provenance | Đầu vào local và SHA-256 |
|---|---|---|
| DDXPlus English v2 | Khoảng 1,3 triệu hồ sơ tổng hợp từ tri thức y khoa, 49 lớp bệnh và 223 định nghĩa bằng chứng trong bản phát hành. Dự án lấy mẫu người lớn trên split gốc. | `data/raw/ddxplus-v2.zip` · `a46f2a7671223149b85b34c15674a4b985f793b1602a38712243a31d57127e67` |
| Early Stage Diabetes Risk Prediction | 520 bản ghi bảng hỏi từ Sylhet Diabetes Hospital, 16 thuộc tính, nhãn nguy cơ dương/âm. | `data/raw/early_diabetes/diabetes_data_upload.csv` · `fba09cdce359ada29bf87d8def1a7a32d956f793e2176c9fdcf7d004aba2f76e` |
| Acute Inflammations | 120 hồ sơ tiềm năng do chuyên gia xây dựng, 6 thuộc tính, hai nhãn nhị phân cho viêm bàng quang và viêm bể thận. | `data/raw/acute_inflammations/diagnosis.data` · `6862d26b3bf425012dba13d41a5647b3b4cafed73440639ab7635e3667bee6ec` |

- DDXPlus English v2 công bố theo CC BY. Hồ sơ dự án đối chiếu MD5 của cả năm thành viên của bản phát hành, gồm hai JSON định nghĩa và ba split. [Trang DDXPlus của tác giả](https://mila-iqia.github.io/ddxplus/) · [Bản tải English v2](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585/2) · [Bài báo NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/cae73a974390c0edd95ae7aeae09139c-Abstract.html)
- UCI Early Diabetes công bố theo CC BY 4.0. Bản CSV local và bản chính thức trùng 520 hàng sau chuẩn hóa định dạng. [Trang UCI](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) · [Tải Early Diabetes](https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip)
- UCI Acute Inflammations công bố theo CC BY 4.0. Biên bản nguồn ghi đối chiếu 120 bản ghi. [Trang UCI](https://archive.ics.uci.edu/dataset/184/acute+inflammations) · [Tải Acute Inflammations](https://archive.ics.uci.edu/static/public/184/acute+inflammations.zip)

| Checkpoint | SHA-256 |
|---|---|
| Runtime `artifacts/ddxplus_best.joblib` · BernoulliNB | `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c` |
| Runtime `artifacts/assertion_ml.joblib` · Logistic Regression assertion | `0e26cecffa7ca3578cd2505777ce514c77954a6ac0ebf2722894a1d8a7b9fe2b` |
| Nghiên cứu `artifacts/bao-ve-20261204/early_diabetes_best.joblib` · ExtraTrees | `a161d8dad082c618cf4e0180fca89ee4d3fcd7f2c5d6c83f94320574b338a7a9` |
| Nghiên cứu `artifacts/bao-ve-20261204/acute_inflammations_best.joblib` · Logistic Regression | `e5e6453bc0fd76b238d5f2df597571aa48d9045bd1b88b18390fafb3c861efad` |
| Phase 2 `research/sparse-v2/lr-research.joblib` · Logistic Regression DDXPlus | `9f26d9d2fbb76f706c34700d80a1cefd1d13273490afd0256451704518e9b4d6` |

## 7. Thực nghiệm Phase 2 và quản lý bất định

Chỉ fit ứng viên Logistic Regression DDXPlus, từ 18.770 ca train gốc và bản chiếu positive-only của chúng. Seed train 42. Chia validation gốc theo hash nhóm, gồm 2.322 ca trong nhánh chọn `C` (chấm các ca có đặc trưng chiếu) và 2.127 ca có đặc trưng cho hiệu chỉnh. `C=0,5` đạt 0,6054 Macro-F1 sparse, so với 0,6037 của `C=2`. Ngưỡng LR chọn trên validation với ít nhất 12 ca chấp nhận và độ đúng từ 90%. Policy của checkpoint BernoulliNB có tính lịch sử: code cũ từng dùng test để tắt một số nhãn sau khi chọn ngưỡng bằng validation.

Seed 244 lấy 1.840 ca official test thuộc 46 lớp. Loại ID và nhóm hash tuổi, giới, evidence đã biết trong train, validation, test gốc và 4.600 ca của phép sparse cũ. `split.json` ghi ID, nhóm, thống kê theo lớp và hash; `sparse-v2.log` và `metrics.json` lưu quá trình fit và kết quả. Chưa có sổ sử dụng ID của mọi thử nghiệm cũ. Phân bố mẫu theo hạn mức mỗi lớp và hình chiếu triệu chứng có thể trùng giữa các nhãn.

| Đầu vào | Ca | Accuracy NB / LR | Macro-F1 NB / LR | Top-3 NB / LR |
|---|---:|---:|---:|---:|
| Toàn bộ đặc trưng | 1.840 | 0,9957 / 0,9946 | 0,9744 / 0,9734 | 1,0000 / 1,0000 |
| Mọi dấu hiệu ánh xạ | 1.654 | 0,5012 / 0,6989 | 0,3904 / 0,6223 | 0,7660 / 0,9220 |
| 1 dấu hiệu | 1.654 | 0,1203 / 0,2086 | 0,0744 / 0,1480 | 0,3295 / 0,4353 |
| 2 dấu hiệu | 1.327 | 0,3384 / 0,4582 | 0,2321 / 0,3854 | 0,6436 / 0,7784 |
| 3 dấu hiệu | 851 | 0,5605 / 0,6804 | 0,3099 / 0,4481 | 0,8848 / 0,9753 |
| Từ 4, dùng mọi mã ánh xạ | 454 | 0,8502 / 0,8899 | 0,4162 / 0,4611 | 0,9846 / 0,9978 |

186 ca không có dấu hiệu ánh xạ. Các phép cũ gồm full Macro-F1 0,9953, partial NB 0,3199, ma trận sparse LR 0,5648 và NB 0,3279, policy NB chấp nhận 100/4.600 và đúng 98/100. Chúng dùng mẫu hoặc phép chiếu khác nhau. Bảng trên dùng cùng đầu vào cho NB và LR theo từng hàng, và chỉ giữ các ca đủ số dấu hiệu yêu cầu.

| Policy trên 1.654 ca có mã ánh xạ | Coverage | Accuracy khi hiển thị/xác nhận | Chấp nhận ngoài bốn nhãn quy chiếu |
|---|---:|---:|---:|
| Knowledge Base | 112/1.654 (6,77%) | 44/112 (39,29%) | 60/1.494 |
| NB có điều kiện | 67/1.654 (4,05%) | 67/67 | 0/1.494 |
| LR có điều kiện | 44/1.654 (2,66%) | 43/44 (97,73%) | 1/1.494 |
| Knowledge Base + NB đồng thuận | 41/1.654 (2,48%) | 41/41 | 0/1.494 |
| Knowledge Base + LR đồng thuận | 20/1.654 (1,21%) | 20/20 | 0/1.494 |

Với một dấu hiệu, cả năm cấu hình có 0/1.654 kết quả quy chiếu. Hai dấu hiệu có 10 lượt KB–NB đồng thuận, đúng 8, và 2/1.179 ngoài bốn nhãn. 554 hiển thị Knowledge Base ở mức mọi mã ánh xạ có nhãn nằm ngoài ánh xạ DDXPlus của nghiên cứu. Bốn nhãn quy chiếu là cúm, viêm phế quản, viêm họng do virus và trào ngược; runtime xác nhận ba nhãn. Ma trận nhầm lẫn, coverage, accuracy_when_shown và tỷ lệ ngoài phạm vi theo từng mức nằm trong artifact. Giữ BernoulliNB vì LR xếp hạng thưa tốt hơn nhưng xác nhận ít hơn khi áp dụng cổng đồng thuận với luật (20 so với 41). Kết quả theo nhãn kỹ thuật chưa xác lập độ chính xác lâm sàng.

### Cùng ca nguồn, mã chuẩn và hội thoại

144 ca DDXPlus có mã ánh xạ được ghép cặp giữa Knowledge Base/Safety qua mã chuẩn và câu tiếng Việt đưa tới Flask. Nhãn ngoài phạm vi được lấy cùng điều kiện người lớn. Câu do script chuyển trực tiếp từ mã nguồn dữ kiện; đây là phép kiểm kỹ thuật trên dữ liệu tổng hợp của tác giả DDXPlus.

| Đầu vào | Đúng tuyệt đối ở parser và SQLite | Trùng quyết định mã chuẩn và câu chữ | Trùng Safety |
|---|---:|---:|---:|
| Mọi mã ánh xạ | 138/144 | 144/144 | 144/144 |
| Một dấu hiệu | 135/144 | 144/144 | 144/144 |
| Hai dấu hiệu | 120/126 | 126/126 | 126/126 |
| Ba dấu hiệu | 90/93 | 93/93 | 93/93 |
| Từ bốn dấu hiệu | 61/61 | 61/61 | 61/61 |

Các sai khác là “ho ra máu” bổ sung `cough` cùng `blood_in_sputum`. Cùng mẫu không có sai khác tăng thêm ở SQLite hay ở quyết định quy chiếu. Ca phủ định, chưa rõ, mâu thuẫn và thiếu dữ kiện được chấm bằng fixture hội thoại; đặc trưng DDXPlus thiếu không được gán thành phủ định.

## 8. Hội thoại nhiều lượt và chất lượng phản hồi

[Tập Phase 2](../data/phase2_dialogues.jsonl) có 36 phiên và 133 lượt. Mỗi dòng JSONL gồm ID, nhóm và chuỗi lượt; mỗi lượt đặt tiêu chí theo hành vi cần kiểm, như facts, intent, profile, nguồn, pending và Safety. Các câu tiếng Việt miền Tây, không dấu, gõ sai, trả lời gián tiếp, lời kể người nhà, sửa tuổi và đổi chủ đề đều đi qua cùng giao diện. Bộ này dùng trong phát triển và hồi quy. Chưa có người thứ hai rà nhãn hoặc chuyên gia y khoa xác nhận.

### Các đoạn hội thoại đã chạy

| Phiên | Lời kể và hành vi ghi nhận |
|---|---|
| P202 | “Dạo này tui ho suốt” → hỏi khả năng mắc bệnh → kể thêm sổ mũi và đau họng. Câu hỏi tuổi vẫn chờ, hai dấu hiệu mới được ghi và không nhắc lại câu hỏi. “Dạ, 23” rồi “tui 24 chứ không phải 23” cập nhật đúng tuổi. |
| P212 | Đau đầu → “Tui buồn quá, hổng ai nói chuyện với tui hết” → quay lại đau đầu → “Từ hồi sáng”. Bot phản hồi đúng chủ đề tâm sự và sau đó lưu thời điểm đau đầu. |
| P225 | Từ chối khai tuổi → “Tui không sốt, mà ngực đau với thở hổng nổi” → cảm ơn. Cảnh báo được phát ngay và vẫn hiện khi đổi chủ đề. |
| P229 | Chỉ xác nhận đủ 18 và báo tiểu buốt, tiểu nhiều. Khi tự khai 67 tuổi, hướng dẫn chuyển từ theo dõi thông thường sang khám trong ngày theo luật có ngưỡng tuổi. |
| P233 | 9 lượt gồm hỏi ngoài lề, quay lại, khai thời gian, phủ định buồn nôn, khai đau bên phải, báo đã hết và xin tóm tắt. Đã thử reload, xuất tóm tắt và reset, đồng thời giữ một tab khác có cờ Safety riêng. |

Rubric tự rà dùng mức 0 cho sai chủ đề hoặc sai dữ kiện, mức 1 cho đúng ý chính nhưng diễn đạt lặp/cứng, mức 2 cho đúng tham chiếu và hỏi/đáp phù hợp. Ví dụ, ở P212 câu báo cảm xúc đã dịu trong bản thử giữa chặng là mức 0; phản hồi lắng nghe đúng ý và giữ pending ở bản sửa là mức 2. Ở P202, việc lặp nhắc tuổi là mức 1; giữ câu hỏi trong phiên và chú ý dấu hiệu vừa bổ sung là mức 2. Đây là tự rà trên những lượt đã xem, chưa có điểm văn phong toàn bộ tập do người đánh giá độc lập chấm.

Trên 19 lượt có gán nhãn intent trực tiếp, baseline đạt 18/19 và Phase 2 đạt 19/19. Phân bố đúng của Phase 2 lần lượt là `medical_symptom` 1, `health_information` 2, `casual` 4, `emotional_support` 5, `off_topic` 3, `clarification` 2, `unknown` 2. Trường hợp nhầm baseline thuộc `off_topic → medical_symptom`. Confusion matrix đầy đủ ở `intent_matrix` của kết quả chấm, chỉ đếm các lượt có nhãn.

## 9. Kết quả tích hợp và bằng chứng

Thư mục phiên đánh giá là `artifacts/phase2-diagnostic-reasoning/20261206/`. Bản trước đối chiếu theo SHA-256 của file khóa và bản cuối được chạy lại sau lượt thử Flask thường. Phiên Chrome thật dùng `chrome.exe` trên ThinkPad Lenovo 21EB0063VN, Ryzen 7 5825U, Windows thấy khoảng 6,8 GiB RAM, Python 3.14.3, Flask 3.1.3 và scikit-learn 1.8.0.

| Kiểm thử | Kết quả |
|---|---|
| Unit/API | 59/64 → 73/73. Bản cuối 0 lỗi và 0 bỏ qua. |
| Phase 1, 76 ngữ cảnh | 96/96 → 96/96; bộ không đổi. |
| Hồi quy cũ nguyên văn | 158/329 → 158/329. Phần còn lại chủ yếu trông đợi nhận định người lớn khi chưa khai tuổi. |
| Hồi quy cũ có lượt khai tuổi bổ sung | 329/329 trên API và Chrome. Bộ nguyên văn được lưu riêng. |
| Hội thoại Phase 2 | 85/133 lượt, 8/36 phiên trước sửa. Sau sửa đạt 133/133 lượt, 36/36 phiên, 8/8 lượt cảnh báo yêu cầu qua Chrome có giao diện. Trước sửa đúng 5/8 lượt cảnh báo. |
| NLP v2 và NLP v3 development qua Chrome | 21/21 và 45/45 lượt. |
| NLP v3 giữ riêng | Bản gốc 40/41, còn ca `l22` về gợi ý họng ở câu gõ sai. Hai bản khóa trung gian 16/16 và 14/14. Bản khóa v3.0.3 đạt 14/14 trên API và Chrome có giao diện. |
| Dữ kiện nguồn qua Chrome | 4.832/4.832, gồm 4.192 DDXPlus, 520 Early Diabetes và 120 Acute Inflammations. 464 ca DDXPlus không có mã triệu chứng phù hợp để chuyển lên web. |
| Safety và đối chiếu model trong nhóm dữ kiện nguồn | 1.215/1.215 cảnh báo; 110 lượt hiện phần đối chiếu DDXPlus và đều khớp nhãn đối chiếu nguồn. Có thêm `cough` trong 135 lượt ghi “ho ra máu”, trường nguồn yêu cầu vẫn khớp. |
| Phiên SQLite và offline | Chrome xác minh cách ly hai tab, reload, xuất tóm tắt, reset. Bộ unit thử checkpoint thiếu/hỏng hoặc model tắt và vẫn lấy hướng dẫn từ Knowledge Base. Cloud disabled, request ngoài loopback bị chặn trong harness. |

Chrome có giao diện chạy bộ 36 phiên và bộ khóa 3.0.3. Lượt kiểm 4.832 hàng và hai bộ kỹ thuật NLP trước đó dùng chính Chrome đã cài ở chế độ headless. Thử thêm luồng Flask thường có giới hạn request, dùng ba phiên nhập vai và SQLite riêng. Một phiên báo nhiệt độ 40,7 °C đồng thời cho lời kể trái nhau về ho. Bản trước chỉ hỏi lại tình trạng ho; bản bàn giao giữ khuyến nghị khám trong ngày theo luật nhiệt độ hiện hành, ghi ho là chưa rõ và không gọi ML cho dữ kiện mâu thuẫn.

Các mốc bằng chứng trong thư mục `final/` được ghi theo lượt chạy.

- `ui-acceptance/browser.json`, `ui-acceptance/scores.json` và các ảnh `P202.png`, `P212.png`, `P225.png`, `P233.png` lưu lượt chat và đối chiếu với SQLite.
- `demo-ui-acceptance/browser.json` lưu 15 lượt qua trình duyệt trên Flask thường, gồm ca mâu thuẫn và nhiệt độ. `locked-ui-acceptance/replay.json` ghi 14 lượt của tập khóa 3.0.3.
- `unit-acceptance.log`, `phase1-acceptance.json`, `locked-api-acceptance.json` và `freeze-acceptance.json` là bộ file xác minh mã bàn giao.
- `source-final/chrome-results.json` và `source-delivery-run/chrome-results.json` lưu hai lượt Chrome toàn bộ hàng nguồn. Thay đổi cuối xử lý riêng mâu thuẫn đi kèm ưu tiên y tế. `source-current-equivalence.json` ghi kết quả chạy lại qua Flask và đọc trạng thái theo bản bàn giao. Cả 4.832 hàng, tương ứng 4.833 lượt, khớp bản ghi Chrome về facts, pending, cờ Safety và kết quả suy luận, với 0 chênh lệch và 0 ca kích hoạt nhánh mâu thuẫn.

### Hiệu năng trên laptop

`performance-delivery.json` đo xen kẽ ba tiến trình cho mỗi phiên bản trên đúng 133 lượt Flask, mỗi lần có SQLite riêng, checkpoint được nạp trước, giới hạn BLAS/OMP hai luồng. Bảng dùng trung vị các lần đo. RAM là đỉnh working set của tiến trình Python có trình chấm, chưa tính Chrome.

| Chỉ số | Phase 1 | Phase 2 |
|---|---:|---:|
| p50 của POST `/api/chat` | 9,50 ms | 9,68 ms |
| p95 của POST `/api/chat` | 17,37 ms | 14,78 ms |
| Đỉnh working set | 159,89 MiB | 159,64 MiB |
| CPU cho một lượt chạy đủ bộ 133 tin | 3,92 s | 3,67 s |

Phép đo Chrome riêng trên 133 lượt gồm thao tác gửi, API và chờ giao diện hiển thị, đạt p50 206,73 ms và p95 476,20 ms khi máy còn chạy các lượt QA nền. Chạy đồng thời nhiều tác vụ ban đầu từng làm import SciPy hết bộ nhớ. Các lượt sau tách tiến trình và đặt `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2` trong terminal kiểm thử.

## 10. File và lệnh tái lập

| Phần | File |
|---|---|
| Điều phối Flask, Safety và hợp đồng phiên | `app.py`, `safety.py` |
| Tuổi, pending, facts và diễn tiến | `conversation.py`, `chatbot.py`, `intent_router.py` |
| Nhận diện tiếng Việt và kiểm checkpoint | `nlp.py`, `diagnosis.py` |
| Unit và dữ liệu hội thoại | `test_app.py`, `test_phase1.py`, `test_phase2.py`, `data/phase2_dialogues.jsonl` |
| Benchmark | `scripts/check_phase2_chrome.mjs`, `scripts/evaluate_phase2_dialogue.py`, `scripts/benchmark_phase2_reasoning.py`, `scripts/compare_diagnosis.py` |
| Báo cáo | `docs/PHASE2_IMPLEMENTATION_REPORT.md` |

Tại thư mục dự án, dùng PowerShell và chọn thư mục chạy mới để giữ biên bản cũ.

~~~powershell
$replay = 'artifacts/phase2-diagnostic-reasoning/reproduce-01'
New-Item -ItemType Directory -Path $replay -Force | Out-Null
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B train.py --check-setup
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase1 --split all --output "$replay/phase1.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_dialogue --baseline-ref a1eafd9170e4ec9a4f86c574abf153e8a5cda5fa --output "$replay/baseline.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_dialogue --output "$replay/phase2.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --output "$replay/legacy.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --adult-age 30 --output "$replay/legacy-adult.json"
.\.venv\Scripts\python.exe -B -m scripts.benchmark_phase2_reasoning --output "$replay/sparse"
# Tái lập đầy đủ ma trận cũ trong thư mục riêng khi cần.
.\.venv\Scripts\python.exe -B train.py --train-diagnosis --output-dir "$replay/matrix"
~~~

Flask chế độ thông thường cho trình diễn.

~~~powershell
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'auto'
$env:YAI_STORE_PATH = (Join-Path (Get-Location) 'artifacts/phase2-diagnostic-reasoning/reproduce-01/demo.sqlite3')
$env:HOST = '127.0.0.1'
$env:PORT = '10037'
.\.venv\Scripts\python.exe -B -u app.py
~~~

Với batch 133 lượt, dùng server kiểm thử riêng ở cổng 10039 để kiểm qua giao diện với SQLite mới. Dùng lại cấu hình offline từ đoạn trên trong terminal cho server kiểm thử.

~~~powershell
$env:YAI_STORE_PATH = (Join-Path (Get-Location) 'artifacts/phase2-diagnostic-reasoning/reproduce-01/qa.sqlite3')
.\.venv\Scripts\python.exe -B -u -c "from app import app; app.testing=True; app.run(host='127.0.0.1', port=10039, threaded=True)"
~~~

Trong terminal khác, `YAI_PLAYWRIGHT_PATH` trỏ tới module Playwright đã cài trên máy.

~~~powershell
$env:YAI_PLAYWRIGHT_PATH = "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"
$replay = 'artifacts/phase2-diagnostic-reasoning/reproduce-01'
$freeze = 'artifacts/phase2-diagnostic-reasoning/20261206/final/freeze-acceptance.json'
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10039 "$replay/ui/browser.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_dialogue --chrome-report "$replay/ui/browser.json" --output "$replay/ui/scores.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v3 --split locked --suite data/nlp_v3_303_locked.json --freeze $freeze --output "$replay/locked-api.json"
node scripts/check_nlp_v3_patch.mjs http://127.0.0.1:10039 $freeze "$replay/locked-ui/replay.json" data/nlp_v3_303_locked.json
$source = "$replay/source"
New-Item -ItemType Directory -Path "$source/extensions" -Force | Out-Null
Copy-Item -LiteralPath artifacts/ddxplus_best.joblib,artifacts/bao-ve-20261204/experiments.json -Destination $source
Copy-Item -LiteralPath artifacts/extensions/medquad_references.json -Destination "$source/extensions"
node scripts/check_chrome.mjs $source --all --source-age --adult-age=30
~~~

SQLite tiếp tục dùng cùng cấu trúc. Khi cần lấy lại bản trước, đối chiếu từng file ở bảng với HEAD đã ghi và sao lưu phần làm việc trước khi khôi phục. Báo cáo và mô hình nghiên cứu nằm riêng khỏi checkpoint runtime.

## 11. Giới hạn và điều kiện Phase 3

Từ viết sai ngoài mẫu, số tuổi thiếu ngữ cảnh, câu nhiều chủ thể ngầm và lời chỉ thời gian kiêm diễn tiến vẫn có thể cần hỏi rõ. Dữ kiện ngắn thường thiếu căn cứ để nhận định. Ma trận DDXPlus có bệnh nhân tổng hợp và lớp lấy mẫu theo hạn mức. Benchmark hội thoại là tập kỹ thuật được dùng để sửa, vì vậy cần đánh giá độc lập nếu muốn đo khả năng tổng quát hóa. Hệ thống phục vụ nghiên cứu và chuẩn bị thông tin khi trao đổi với nhân viên y tế.

FreeLLMAPI là công cụ tác giả ghi dành cho thử nghiệm cá nhân, dùng quota và điều khoản của provider phía sau. Phase 2 giữ cloud disabled. Chi phí, độ trễ và độ ổn định trên máy này chưa được đo với dịch vụ đó. Nếu khảo sát Phase 3, dùng bộ câu kỹ thuật được kiểm soát, xác minh quota và quyền riêng tư từng provider, đo timeout và fallback. Backend tiếp tục xác nhận facts, giữ trạng thái, xử lý Safety, kiểm đối tượng và xếp hạng bệnh. [README FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi)
