# Phase 4 — Dữ kiện thưa, từ chối xác nhận và hỏi bổ sung

## Kết luận

**Giữ Bernoulli Naive Bayes làm mô hình đối chiếu sau Knowledge Base. Giữ cách hỏi theo luật trong ứng dụng.** Logistic Regression xếp hạng tốt hơn với dữ kiện thưa, nhưng chưa có chính sách đồng thuận đủ bằng chứng để thay mô hình hiện tại. Phương án hỏi thử nghiệm thu được thêm dữ kiện và cũng hỏi nhiều hơn. Đây là kết quả nghiên cứu trên DDXPlus tổng hợp và các ca kỹ thuật tiếng Việt.

## Hiện trạng và lỗi đã xác minh

- Workspace gốc `D:\NCTU\AI\medical_expert_system`, mốc Phase 3 tham chiếu `bb314fc8`. Kiểm bảy SHA-256 gồm bốn tệp nguồn và ba checkpoint, đối chiếu với biên bản Hardening. Mã chẩn đoán, dữ liệu, checkpoint và báo cáo Phase 3 được đối chiếu với baseline thực thi. [Checksum](../artifacts/phase4/integrity.json) · [Baseline](../artifacts/phase4/baseline-api/runs.json)
- Ba bộ và 21 tổ hợp vẫn tách riêng. DDXPlus dùng cho bài toán phân loại và đối chiếu ba nhóm trong web. UCI Early Stage Diabetes (ExtraTrees) và UCI Acute Inflammations (Logistic Regression) phục vụ thực nghiệm riêng. Flask đánh giá Safety và cổng tuổi, Knowledge Base mới đề xuất nhận định. ML chỉ thêm đồng thuận khi mã thuộc phạm vi và có đủ dấu hiệu ánh xạ, anchor và độ tách điểm. Checkpoint hiện hành giữ ba nhãn viêm phế quản, trào ngược và cúm. [Manifest nguồn](../data/datasets.json) · [Ma trận 21 tổ hợp](../artifacts/bao-ve-20261204/experiments.csv)
- `--enforce --split holdout` trên fixture Follow-up từng trả 0/0 và mã 0. Giờ split rỗng trả mã 2 kèm tên split và không xuất suite. Mã 1 tiếp tục dành cho đánh giá có mẫu nhưng không đạt tiêu chí.
- `run_ddx` trước đây chọn model và tham số bằng validation đầy đủ, chọn margin từ validation rồi dùng test để lọc nhãn bật. Nhãn được lọc ở bước sau nên kết quả của danh sách bật cũ cần đọc cùng quy trình đó. Mã huấn luyện về sau giữ phạm vi ba nhãn định sẵn và chốt nhãn cùng ngưỡng từ validation. Test chỉ báo kết quả. Đối chứng cố tình cho một nhãn đạt validation nhưng sai trên test để xác minh test không thể đổi policy đã chốt.
- Phase 3 và Follow-up được dùng làm hồi quy, nhãn vẫn `needs_second_review`. Catalogue giữ 1.225/1.302. Trong 77 mục lệch có 72 lượt không nhận dạng cho bốn nhóm (`neck_pain`, `swollen_legs`, `history_alcohol`, `family_history`) và năm biến thể không dấu của `stiff_neck`. Kiểm riêng Safety trong các bộ hồi quy.

## Lựa chọn và chia dữ liệu

Trong [thực nghiệm 7 thuật toán DDXPlus](../artifacts/bao-ve-20261204/experiments.json), tiêu chí chọn tham số và model là Macro-F1 validation trên đặc trưng đầy đủ. Dữ liệu huấn luyện còn được bổ sung bản positive-only ánh xạ và bản partial đến ba dấu hiệu. BernoulliNB đạt 0,9964 validation đầy đủ và 0,3203 partial validation. Logistic Regression đạt 0,9955 và 0,5590. Linear SVM đạt 0,9955 và 0,5542. Random Forest, MLP, ExtraTrees và Decision Tree lần lượt đạt partial validation 0,4813, 0,5510, 0,4984 và 0,5336. Các số này thuộc phép đo lịch sử.

Phase 4 chạy thử 303 ca trước, sau đó đánh giá 2.248 ca giữ riêng từ official test. Dùng 18.770 ca train và chia official validation thành 1.996 ca chọn model/tham số và 1.991 ca hiệu chỉnh, sau khi lọc vector trùng train và phân nhóm theo hash của đặc trưng đầy đủ. Dùng một phiên bản E2–E5 cố định theo hash cho mỗi ca hiệu chỉnh đủ dữ kiện, còn 1.552 ca. Logistic Regression và Linear SVM thử hai giá trị `C` mỗi họ. Tiêu chí chọn là trung bình Macro-F1 ở E1–E5 qua ba thứ tự. Kết quả validation chọn Logistic Regression `C=0.5` (0,3442), so với SVM `C=1.0` (0,3353) và checkpoint NB (0,2502).

Lưu lựa chọn và margin trước khi tạo danh sách ca để chấm. So ID, nhóm tuổi/giới/evidence và fingerprint vector đầy đủ với train/validation/test lịch sử, các mẫu nghiên cứu Phase 2 đã dựng lại, manifest lưu trong workspace và pilot. 2.760 ca từ bộ lấy mẫu đi qua sàng lọc còn 2.248, phủ 45 nhãn. Việc rà các artifact và mã nguồn hiện có chưa chứng minh được toàn bộ lịch sử sử dụng bộ phát hành, nên gọi đây là tập kiểm tra tách khỏi **các lần sử dụng đã đối chiếu**. Phân tầng theo nhãn nhằm kiểm tra nhiều lớp, nên coverage ở đây không biểu diễn tần suất bệnh trong dân số. [Tập và vai trò](../artifacts/phase4/release/split.json) · [Lựa chọn đã khóa](../artifacts/phase4/release/selection.json)

Metadata nguồn định nghĩa dấu hiệu B/C/M và giá trị mặc định theo quá trình sinh ca. Cột `EVIDENCES` không ghi người dùng đã được hỏi hay phủ định từng dấu hiệu. Do đó, bản thử có trạng thái giữ `unknown` khi oracle không quan sát dấu hiệu. Các luồng thực tế duy trì `present`, `absent`, `resolved`, `unknown` trong facts và dùng chúng để quyết định có hỏi lại hay không. Ma trận ML vẫn dùng dấu hiệu dương tính, không tạo vector âm tính từ dữ kiện thiếu. [Tài liệu schema DDXPlus](https://mila-iqia.github.io/ddxplus/)

## Benchmark mô hình thuần

`E0` là bản chiếu rỗng. `E1–E5` lấy đúng số dấu hiệu khả dụng. `EF` lấy toàn bộ mã ánh xạ và `ED` giữ toàn bộ đặc trưng thực nghiệm. Đo thứ tự ưu tiên dấu hiệu mở đầu chính thức nếu ánh xạ được (865 ca), thứ tự ngẫu nhiên có seed và thứ tự đảo. Sắp triệu chứng không dùng nhãn đích. Bảng dưới là thứ tự ưu tiên mở đầu. Accuracy, Weighted-F1, Top-3, precision/recall từng lớp, confusion matrix và các thứ tự còn lại có trong artifact.

| Mức | Ca | Macro-F1 NB | Macro-F1 LR | Macro-F1 SVM | Top-3 LR |
|---|---:|---:|---:|---:|---:|
| E0 | 2.248 | 0,000 | 0,001 | 0,000 | 0,057 |
| E1 | 2.122 | 0,059 | 0,141 | 0,129 | 0,403 |
| E2 | 1.796 | 0,219 | 0,371 | 0,357 | 0,761 |
| E3 | 1.207 | 0,313 | 0,440 | 0,438 | 0,954 |
| E4 | 694 | 0,376 | 0,436 | 0,435 | 0,997 |
| E5 | 318 | 0,225 | 0,239 | 0,235 | 1,000 |
| EF | 2.122 | 0,371 | 0,635 | 0,628 | 0,925 |
| ED | 2.248 | 0,955 | 0,953 | 0,954 | 1,000 |

Trên **cùng 318 ca đủ năm triệu chứng**, Macro-F1 của LR lần lượt là 0,017 → 0,079 → 0,141 → 0,199 → 0,239 từ E1 đến E5, với không gian nhãn cố định của model. Mức giảm E4 → E5 ở bảng trên đi kèm thay đổi thành phần ca và số lớp có mặt. Với E2, Macro-F1 LR qua mở đầu/ngẫu nhiên/đảo là 0,371/0,380/0,382. Top-3 là số ca có chứa nhãn nguồn trong ba vị trí xếp hạng, chỉ dùng cho mô hình thuần. [Kết quả đầy đủ](../artifacts/phase4/release/metrics.json)

## Selective inference

Ứng viên phải cùng nhãn top-1 với Knowledge Base, thuộc một trong ba nhãn đang được phép đối chiếu, có tối thiểu hai mã hợp lệ và có anchor. Lượt cảnh báo hoặc chuyển khám ưu tiên bị bỏ qua trước khi chấm đồng thuận. Biên độ điểm là tham số lọc kỹ thuật. Phép hiệu chỉnh theo từng nhãn dùng tiêu chí từ nghiên cứu trước (ít nhất 12 ca được chấp nhận, đúng tối thiểu 90% trên calibration). Cả ba model đều không có nhãn đủ điều kiện dưới quy trình này. Risk khi chấp nhận 0 ca để trống.

| Mức | KB trong phạm vi | NB với policy lịch sử | LR ở điểm đầu đường cong (margin 0) |
|---|---:|---:|---:|
| E2, 1.796 ca | 10 đúng / 63 | 8 đúng / 12 | 8 đúng / 12 |
| E3, 1.207 ca | 30 đúng / 64 | 24 đúng / 31 | xem đường cong |
| EF, 2.122 ca | 64 đúng / 127 | 55 đúng / 55 | 57 đúng / 57 |

Ở E2, NB lịch sử chấp nhận 0,67%, risk 33,3% (4/12 sai). Cả bốn ca sai đều có nhãn nguồn viêm phổi, ngoài ba nhãn đối chiếu, và cùng bản chiếu `chills + cough` được đối chiếu thành cúm. Đây là sai lệch trên dữ liệu tổng hợp cần giữ lại khi đánh giá policy thưa. Không có đồng thuận khả dụng ở E0 hoặc E1. Ở EF, tăng margin thăm dò của LR qua các mốc chọn trước trên validation làm số ca chấp nhận giảm 57 → 55 → 52 → 31 → 17, đúng trên toàn bộ nhóm tương ứng trong mẫu này. Các mốc khảo sát đó không được chọn lại từ test để đưa vào ứng dụng. [Coverage, risk, số bị từ chối, phân bố nhãn](../artifacts/phase4/release/metrics.json) · [Đối chiếu từng ca E2 được chấp nhận](../artifacts/phase4/verification.json)

## Hỏi bổ sung và pipeline

Thử nghiệm trên 2.122 ca có mã ánh xạ. Cả hai chiến lược bắt đầu từ cùng triệu chứng, kiểm Safety mỗi bước và tối đa ba câu. Phương án thử chọn dấu hiệu mà một câu trả lời dương tính có thể hoàn tất một quy tắc. Oracle trả “chưa rõ” cho dấu hiệu mà nguồn không quan sát. Không lấy nhãn bệnh để chọn câu hỏi.

| Chỉ số | Hiện tại | Thử nghiệm |
|---|---:|---:|
| Tổng câu hỏi | 1.207 | 1.586 |
| Câu hỏi nhận thêm dấu hiệu dương | 232 | 334 |
| Câu trùng hoặc hỏi fact đã có | 0 | 0 |
| Câu kế tiếp sau một đáp án chưa rõ | 647 | 790 |
| Ca đạt đối chiếu trong ba nhóm | 80 | 171 |
| Khớp nhãn nguồn trong số đạt | 18/80 | 44/171 |
| Số câu đến khi đạt, trung bình trên nhóm đạt | 1,86 | 1,83 |
| Dừng vì Safety / chuyển khám ưu tiên | 60 / 414 | 60 / 414 |

Mức tăng dấu hiệu quan sát được đi kèm thêm 379 câu hỏi. Tỷ lệ đúng trên nhóm đạt còn thấp trong mô phỏng này. Mẫu kiểm tra không đo hiệu quả phỏng vấn lâm sàng. Phương án mới giữ trong runner nghiên cứu, còn ứng dụng giữ cách hỏi hiện hành.

Đối chiếu pipeline qua Flask trên 64 ca nguồn. Ở mức mọi mã ánh xạ, parser và facts đạt 59/64, nhận định chuẩn mã và lời tiếng Việt khớp 64/64. Ở các mức một, hai, ba và từ bốn dấu hiệu, số facts chính xác lần lượt 59/64, 55/62, 43/44 và 27/27. 18 quan sát lệch qua các mức đều thêm mã `cough` khi bản chiếu nguồn có `blood_in_sputum`. Quyết định và Safety đều khớp bản mã trên các mẫu được chấm. [Pipeline và chi tiết sai lệch](../artifacts/phase4/pipeline.json)

## Runtime, tài nguyên và hồi quy

Ứng dụng `python app.py` chạy với SQLite riêng qua Google Chrome. Sáu phiên và 27 lượt mỗi cấu hình kiểm trường hợp ít dấu hiệu, khó nuốt ngoài vector, đính chính trào ngược, người chưa đủ tuổi, Safety và phiên 16 lượt. `auto` tải DDXPlus BernoulliNB và quan sát đồng thuận trên lượt đủ điều kiện. Khi tắt model, cùng lượt hiện nhận định từ Knowledge Base. Có đối chứng checkpoint thiếu và lỗi bằng đường dẫn tạm. Kiểm thêm reload, sidebar, JSON/SSE và đối chiếu trực tiếp sáu hồ sơ SQLite mỗi cấu hình. [Chrome auto](../artifacts/phase4/chrome-auto/result.json) · [Chrome disabled](../artifacts/phase4/chrome-disabled/result.json)

CPU một luồng, đỉnh RAM tiến trình benchmark 281 MiB, 41,8 giây cho lần đầy đủ. Fit từng cấu hình ứng viên tốn khoảng 1,5–4,1 giây. Ở E2 thời gian xếp hạng theo lô khoảng 0,006 ms/ca với NB và 0,005 ms/ca với LR. Đây là thời gian chia trên lô, khác độ trễ một lượt UI. Trong phiên bản nghiệm thu, Chrome p50/p95 là 80,8/317,0 ms ở `auto` và 70,3/147,0 ms khi tắt checkpoint. [Log benchmark](../artifacts/phase4/release.log) · [Trace Chrome](../artifacts/phase4/chrome-auto/browser.json)

| Hồi quy | Kết quả |
|---|---:|
| Unit/API | 164 đạt, 0 lỗi, 0 skip |
| Phase 1 / Phase 2 | 96/96 / 133/133 |
| Phase 2.1 Challenge / Holdout | 28/28 / 26/26 |
| Phase 2.1.1 Development / Regression / Holdout | 15/15 / 42/42 / 18/18 |
| Phase 2.1.2 / Closure Screenshot / Closure Holdout / Hardening revision | 104/104 / 12/12 / 41/41 / 31/31 |
| NLP v2 / NLP v3 / khóa v3.0.3 | 21/21 / 45/45 / 14/14 |
| Phase 3 / Phase 3 Follow-up | 39/39 / 33/33 |
| Chrome lịch sử / Chrome Phase 3 Follow-up | 269/269 / 33/33 |
| SQLite restart lịch sử | 66 phiên, 269 lượt đối chiếu |

Legacy nguyên bản giữ 158/329 với đúng các lượt lệch baseline, Legacy Adult đạt 329/329. Hardening nguyên bản còn sai khác hợp đồng mã khó nuốt đã biết, Safety giữ 31/31. Catalogue giữ đúng 77 mục lệch baseline. Các lượt fail lịch sử được giữ trong báo cáo, có mã thoát riêng. Kiểm thử Chrome chạy tại máy, giữ workflow đã có. [Hồi quy API](../artifacts/phase4/final-api/runs.json) · [Hồi quy Chrome](../artifacts/phase4/browser-regression/runs.json) · [SQLite restart](../artifacts/phase4/browser-regression/restart/result.json) · [Chrome Follow-up](../artifacts/phase4/browser-followup/grade.json)

## Tệp và tái lập

`scripts/evaluate_phase3.py` xử lý split rỗng. `diagnosis_training.py` tách test khỏi quyết định export. `scripts/benchmark_phase4.py`, `scripts/evaluate_phase4_pipeline.py`, `scripts/check_phase4_live.py` và `test_phase4.py` ghi phép đo và đối chứng. Kết quả cũ và checkpoint production được bảo toàn.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:APP_ENV = 'development'
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
& $py -B -m scripts.benchmark_phase4 --pilot-split artifacts/phase4/pilot/split.json --output artifacts/phase4/replay-sparse
& $py -B -m scripts.evaluate_phase4_pipeline --split artifacts/phase4/replay-sparse/split.json --output artifacts/phase4/replay-pipeline.json
& $py -B -m unittest
& $py -B -m scripts.check_phase4_live --model auto --output artifacts/phase4/replay-auto
& $py -B -m scripts.check_phase4_live --model disabled --output artifacts/phase4/replay-disabled
```

Chạy lại với tên thư mục mới để giữ các bằng chứng trước. Bộ chạy Chrome cần Node, Google Chrome và Playwright hiện có. Có thể đặt `YAI_PLAYWRIGHT_PATH` tới module hiện có và `YAI_CHROME_PATH` nếu Chrome nằm ngoài đường dẫn chuẩn. [Biên bản đối chiếu cuối](../artifacts/phase4/verification.json)
