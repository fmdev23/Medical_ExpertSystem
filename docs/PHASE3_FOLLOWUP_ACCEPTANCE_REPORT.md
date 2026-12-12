# Nghiệm thu Y-AI Phase 3 Follow-up

**ACCEPTED trong phạm vi kiểm thử kỹ thuật cục bộ, ngày 12/12/2026.** Các lỗi về câu hỏi đang chờ, diễn tiến hội thoại, đồng bộ hồ sơ và dòng ưu tiên Safety đã được kiểm lại. HEAD vẫn là `149ac4c60e8caf46438984db31036aaef7ed7092` trên `main`. Các thay đổi nằm trong working tree, Git index trống. [Biên bản đối chiếu cuối](../artifacts/phase3-followup/final/verification.json)

## Phạm vi

Rà soát và kiểm thử tại `D:\NCTU\AI\medical_expert_system`, trên `main` với baseline `149ac4c60e8caf46438984db31036aaef7ed7092`. Đọc mã Flask, quản lý hội thoại và facts, NLP, Intent Router, Safety, Knowledge Base, mô hình chẩn đoán, SQLite, frontend, các bộ test và workflow. Đối chiếu báo cáo [Phase 3](PHASE3_IMPLEMENTATION_REPORT.md), [data card](PHASE3_DATA_CARD.md), [hướng dẫn gán nhãn](PHASE3_ANNOTATION_GUIDELINE.md) và [Hardening](PHASE2_1_2_1_HARDENING_REPORT.md) với mã và artifact thực tế. Bằng chứng trước sửa nằm trong [thư mục baseline](../artifacts/phase3-followup/before/).

Luồng hiện tại đi từ Flask và SQLite → xác định câu hỏi và chủ thể của lượt → NLP, assertion và tạo bản sao trạng thái để đánh giá Safety → Intent Router → cập nhật facts có căn cứ → Safety ưu tiên hoặc chọn thông tin, câu hỏi, nhận định → lưu SQLite → JSON hoặc SSE → cập nhật chat và sidebar. Khi có nguy cơ, phản hồi an toàn có thể thay thế intent dự kiến. `dialogue.action` ghi nhánh thực thi và `dialogue.pending_paused` phản ánh trạng thái câu hỏi hiện tại.

## Phát hiện và sửa chữa

| Mã | Bằng chứng và nguyên nhân | Thay đổi |
|---|---|---|
| F1 | Phiên trào ngược giữ câu hỏi về đầy bụng. Sau khi người dùng phủ định khó nuốt hoặc kể đã hết, “Có” vẫn tạo fact `bloating`. Danh sách lý do tạm dừng ở chỗ đọc thiếu hai lý do mà luồng ghi sử dụng. | Chặn suy diễn từ câu đáp ngắn nếu câu hỏi đang tạm dừng, dựa trực tiếp vào trạng thái, kể cả khi lý do được ghi từ phiên cũ. |
| F2 | Thời gian rời như “Sáng giờ” và diễn tiến rời như “Đỡ rồi” có đường cập nhật khác, có thể bám vào triệu chứng cũ sau khi chuyển chủ đề. Bộ hồi quy Chrome lần đầu còn bắt được bốn phản hồi bị chặn quá rộng sau câu hỏi giả định về đau họng. | Chỉ ghi diễn tiến khi còn một triệu chứng tự thân có tham chiếu gần. Sau câu hỏi thông tin, lời kể diễn tiến tự thân rõ hoặc tiếp nối trực tiếp lời kể đó được ghi riêng, trong khi câu hỏi cũ tiếp tục tạm dừng. Mốc thời gian rõ vẫn điền câu hỏi khởi phát khi có đúng một triệu chứng gần đây và một lượt chuyển ngắn đủ rõ. Câu xác nhận đơn thuần vẫn cần tham chiếu. |
| F3 | Khi hỏi lại để làm rõ mâu thuẫn, câu hỏi mới có thể kế thừa cờ tạm dừng của câu cũ. Yêu cầu quay lại một triệu chứng khác có thể bật nhầm câu cũ. | Chỉ mở lại câu phù hợp với dấu hiệu tại lúc đặt câu hỏi. Câu mới thực sự được gửi có trạng thái riêng. Khi thiếu căn cứ nối với câu cũ, hệ thống hỏi lại. |
| F4 | Sidebar vẫn có nút trả lời nhanh dù backend đang giữ câu hỏi tạm dừng. Hồ sơ SQLite từ phiên bản trước còn thiếu metadata mới ngay lúc tải trang. | Đồng bộ `dialogue` giữa chat, `/api/case`, SQLite và sidebar. Khi đọc hồ sơ cũ, lấy trạng thái tạm dừng từ dữ liệu sẵn có. |
| F5 | Khi cùng lượt có dấu hiệu nuốt hiện tại và một lời kể tiền sử đứng sau, parser chọn mention cuối. Hai ca bắt buộc trong mẫu đối chứng mất cảnh báo. | Ưu tiên quan sát hiện tại có tính khai báo. Kiểm lại hồi phục, phủ định, giả định và lời kể về người khác. Giữ nguyên các điều kiện cảnh báo và age gate. [NHS về khó nuốt](https://www.nhs.uk/symptoms/swallowing-problems-dysphagia/) · [NHS về đau họng](https://www.nhs.uk/symptoms/sore-throat/) |
| F6 | “Nặng hơn rồi” chưa vào cùng đường xử lý với “Nặng hơn”. Một số biến thể câu xác nhận và diễn tiến ngắn chỉ nhận phản hồi chung. | Mở rộng chuẩn hóa hạt từ cuối và câu trả lời ngắn trong các quy tắc hiện hữu. Giữ ràng buộc về chủ thể, câu hỏi và thời điểm. |
| F7 | Trên Phase 3 cũ, `expected_action` được xuất ra nhưng điểm dựa vào cụm từ phản hồi. Tập dữ liệu chỉ ghi hash tính tại lúc chạy. | Chấm riêng hành động, nội dung và tác động lên trạng thái. Kiểm SHA-256 kỳ vọng trước khi lọc split. Bộ test đối chứng chứng minh hành động sai vẫn qua chấm cũ dù bị chấm mới phát hiện. |
| F8 | Y-AI hỏi làm rõ một lượt chưa hiểu, nhưng “Có” tiếp theo vẫn có thể trả lời câu đầy bụng cũ. Trong khi phát triển, câu “Nuốt được?” cũng từng đi vào nhánh khai báo có thể nuốt. | Câu hỏi làm rõ sau lượt chưa hiểu tạm dừng câu cũ. Lời xác nhận đang lắng nghe như “Dạ” giữ tham chiếu hiện hành. Nhánh ghi nhận có thể nuốt đòi hỏi câu khai báo. |
| F9 | Ràng buộc F8 ban đầu làm “Hôm qua cũng bị” mất tham chiếu đến cơn ho đang kể. Lượt “Nay hết rồi” sau đó không cập nhật trạng thái. | Ghi mốc của đợt trước khi đúng một triệu chứng tự thân còn trong ngữ cảnh. Vẫn hỏi lại nếu có nhiều triệu chứng hoặc lượt trước đang nói về người khác. |

Bằng chứng tái hiện gồm [API trước sửa](../artifacts/phase3-followup/before/pending.json), [hai phiên Chrome trước sửa](../artifacts/phase3-followup/before/chrome-149ac4c/browser.json), [đối chứng Safety trước sửa](../artifacts/phase3-followup/before/swallowing-safety.json) và [bốn phản hồi vướng hồi quy ở lần chạy đầu](../artifacts/phase3-followup/final/browser-regression/phase2_1_2_dialogues/grade.json). Tạm giữ pending sau lời kể người khác, lưu cảnh báo qua lượt sau và yêu cầu đối tượng đủ điều kiện trước suy luận vẫn là hành vi được thiết kế.

## Bộ chấm, holdout và kiểm toán nhãn

| Trường | Cách dùng sau Follow-up |
|---|---|
| `sample_id`, `conversation_id`, `origin_case_group`, `split`, `turn_index` | Kiểm ID, nhóm không đi qua nhiều split, thứ tự và đúng một quan sát cho mỗi lượt. |
| `text`, `intent`, `mentions`, `facts`, `fact_details` | Đối chiếu input, intent, mã triệu chứng, span, evidence, assertion, thời gian, chủ thể và facts hiện có. Chi tiết fact được đối chiếu khi có nhãn. |
| `expected_action`, `response_all` | Chấm riêng action runtime và các nhóm khái niệm. Với các hành động đặt, tạm dừng, bỏ hoặc mở lại câu hỏi, đối chiếu trạng thái trước/sau. Các lượt thuần thông tin, cảm xúc hoặc tóm tắt giữ nguyên facts và profile. |
| `pending_field`, `pending_symptom`, `pending_paused`, `expected_profile` | So sánh đúng trường, mã triệu chứng, cờ tạm dừng và các giá trị profile đã gán nhãn. |
| `safety_flags`, `safety_other_flags` | So sánh mã theo chủ thể. Khi hành động là cảnh báo, kiểm cả trạng thái khẩn và việc ẩn kết quả, câu hỏi thường. |
| `browser_reload`, `check_loading` | Trong biên bản Chrome, kiểm bằng chứng tải lại và trạng thái tải; kết quả API đơn thuần không đo các trường này. |
| `source_id`, `review_status`, `tags` | Ghi nguồn, trạng thái thẩm định và phân nhóm thống kê. Nhãn `review_status` không tự đổi sau khi chạy kiểm thử. |

`data/phase3_dialogue_turns.jsonl` giữ nguyên 39 lượt, gồm 15 development, 14 validation và 10 holdout. Manifest khóa riêng toàn bộ dữ liệu và phần holdout. Cách tính là giữ nguyên thứ tự và byte UTF-8 của dòng, nối bằng LF và thêm LF cuối. Holdout chỉ chọn dòng khai `split=holdout`. Thay một lượt holdout phải bị từ chối cả khi chạy `--split development`. [Manifest](../data/phase3_benchmark_lock.json) · [Kiểm toán dữ liệu từng lượt](../artifacts/phase3-followup/final/data-audit.json)

Đã rà cả 39 lượt và các nhóm theo hội thoại. Hai mẫu `dev-life-2` và `val-accent-1` trùng sau khi bỏ dấu, nên validation gốc có ít nhất một mẫu giao thoa development. Dò trên 1.022 lượt trong 23 fixture cũ tìm thấy hai lượt trùng sau chuẩn hóa và ba lượt gần với câu cũ ở ngưỡng tương tự 0,88. `hold-resolve-3` nằm trong nhóm gần trùng, với lời yêu cầu tóm tắt. Hai mẫu `dev-life-1` và `dev-life-3` khớp khung assertion train sau khi thay span bằng `[SYM]`. So sánh chuẩn hóa với 5.027 câu train PhoNER trong máy không tìm thấy đối sánh theo phép dò đã dùng. Mức trùng câu hoặc khung không tự xác lập trùng cả ca. Lịch sử nguồn VietMed-NER chưa có dữ liệu đầy đủ để đối chiếu trong lượt kiểm toán này. Ba bộ dữ liệu chẩn đoán là dữ liệu có cấu trúc và được kiểm theo hash nguồn riêng. [Data card NLP v3](NLP_V3_DATA_CARD.md) · [Manifest ba bộ dữ liệu](../data/datasets.json)

Nhãn `unknown/past` trên `dev-life-2`, `val-accent-1` và phần tiền sử của `hold-past-1` biểu diễn thiếu xác nhận cho tình trạng hiện tại. `dev-pause-4` gắn mention vào chủ đề quay lại, không tạo thêm fact. Các ca ưu tiên người rà thứ hai gồm `val-airway-1`, `val-breathing-1`, `hold-other-1`, `hold-avoid-1`, `hold-odynophagia-1`, `hold-ambiguity-1`, `hold-past-1`, `val-uncertainty-1`, `val-food-1` và `val-cross-subject-1`. Giữ nhãn lịch sử để so sánh. Tất cả 39 lượt gốc và 33 lượt Follow-up vẫn có trạng thái `needs_second_review`. Codex biên soạn tập Follow-up ngày 12/12/2026 để kiểm thử kỹ thuật, khóa trước khi chạy bộ chấm lượt đầu. Tập này đã dùng để phát triển và hồi quy. Holdout gốc đã được đọc và dùng trong kiểm tra, nên cũng được báo cáo như hồi quy kỹ thuật.

## Mô hình và kiểm toàn vẹn

Bảy SHA-256 khớp artifact tham chiếu, gồm bốn tệp dữ liệu gốc và ba checkpoint. Ma trận 21 tổ hợp tiếp tục lưu riêng theo bộ dữ liệu. DDXPlus dùng Bernoulli Naive Bayes để đối chiếu trong demo cho ba nhãn đủ điều kiện. ExtraTrees trên UCI Early Stage Diabetes và Logistic Regression trên UCI Acute Inflammations có checkpoint và kết quả nghiên cứu độc lập. Diff hiện tại tập trung vào hiểu lời kể, quản lý facts và phương pháp đánh giá. `difficulty_swallowing` vẫn là mã hội thoại và Safety. [Ma trận 21 tổ hợp](../artifacts/bao-ve-20261204/experiments.csv) · [Giải thích dữ liệu và thực nghiệm](PHASE2_IMPLEMENTATION_REPORT.md) · [Bằng chứng checksum](../artifacts/phase3-followup/final/data-audit.json)

## Hồi quy và benchmark

| Bộ kiểm thử | Baseline | Sau Follow-up |
|---|---:|---:|
| Unit/API | 135/135 | 160/160, gồm 25 test mới |
| Phase 1 · Phase 2 | 96/96 · 133/133 | 96/96 · 133/133 |
| Phase 2.1 Challenge · Holdout | 28/28 · 26/26 | 28/28 · 26/26 |
| Phase 2.1.1 Development · Regression · Holdout | 15/15 · 42/42 · 18/18 | 15/15 · 42/42 · 18/18 |
| Phase 2.1.2 · Closure Screenshot · Closure Holdout | 104/104 · 12/12 · 41/41 | 104/104 · 12/12 · 41/41 |
| Hardening revision Phase 3 | 31/31 | 31/31 |
| NLP v2 · NLP v3 · v3 Development · v3.0.3 Locked | 21/21 · 45/45 · 45/45 · 14/14 | 21/21 · 45/45 · 45/45 · 14/14 |
| Legacy nguyên bản · Legacy Adult | 158/329 · 329/329 | 158/329 · 329/329 |
| NLP Catalogue | 1.225/1.302 | 1.225/1.302 |
| Phase 2.1.2 Follow-up revision | 46/46 | 46/46 |

Legacy giữ nguyên 171 lượt không đạt so với baseline, trong đó fixture cũ có điều kiện về kết quả chuyên môn khác chính sách tuổi hiện tại. 77 tổ hợp Catalogue chưa đạt cũng trùng theo mã triệu chứng và biến thể. Tệp Hardening gốc vẫn cho 25/31 về facts, 26/31 về trạng thái hội thoại và 31/31 về Safety. Revision Phase 3 sử dụng hợp đồng `difficulty_swallowing` hiện tại. Fixture Phase 2.1.2 Follow-up lịch sử `holdout_final` cũng đạt 46/46 khi chạy lại cùng cấu hình đã ghi. [Lệnh và kết quả trước sửa](../artifacts/phase3-followup/before/api/runs.json) · [Lệnh và kết quả lần cuối](../artifacts/phase3-followup/final/api-release/runs.json)

| Dữ liệu | Baseline, chấm cũ | Bản hiện tại, chấm cũ | Bản hiện tại, chấm mới |
|---|---:|---:|---:|
| Phase 3 gốc | 39/39 | 39/39 | 39/39 |
| Follow-up 33 lượt, kiểm thử phát triển | 14/33 | 33/33 | 33/33 |

Phase 3 gốc có 28/28 span đúng, 39/39 intent, 3/3 cảnh báo và 36/36 đối chứng âm. Tập Follow-up có 31/31 span, 33/33 intent, 2/2 cảnh báo và 31/31 đối chứng âm. Mỗi tập có số lượng nhỏ và thuận cho hồi quy. Macro-F1 intent của Follow-up là 1,000 trên sáu lớp có quan sát, hoặc 0,857 khi lấy trung bình cố định cả bảy lớp vì không có lớp `casual`. Bộ chấm cũ và mới cùng đạt trên dữ liệu gốc, nhưng chỉ bộ mới đánh trượt bản sao phản hồi có từ đúng mà action sai, và phát hiện lượt làm rõ đã thay đổi pending hoặc chi tiết fact. Các kiểm thử đối chứng khác có thay sai chủ thể, bỏ cảnh báo và đổi cách diễn đạt tương đương. [Chấm gốc, bản hiện tại](../artifacts/phase3-followup/final/api-release/phase3-legacy.json) · [Chấm mới](../artifacts/phase3-followup/final/api-release/phase3-strict.json) · [Follow-up trên mã baseline](../artifacts/phase3-followup/final/api-release/phase3-followup-before.json) · [Follow-up trên bản sửa](../artifacts/phase3-followup/final/api-release/phase3-followup.json)

## Chrome, SQLite và CI

Google Chrome 158.0.8127.108 chạy có giao diện và nhập tin vào màn hình Flask thật. Sáu bộ hồi quy qua Chrome đạt **269/269**. Bảy phiên Follow-up gồm phiên 19 lượt, đạt **33/33** khi `DIAGNOSIS_MODEL=disabled` và **33/33** khi `auto`. Mỗi lần chạy Follow-up có 26 lượt SSE và bảy lượt JSON. Đã đối chiếu sidebar, cảnh báo, kết quả, nút trả lời nhanh, trạng thái tải, Enter và Shift+Enter, tải lại, tải bản tóm tắt, reset và cách ly hai tab. Các biên bản không ghi lỗi console, lỗi trang hoặc yêu cầu tài nguyên ngoài máy từ ứng dụng. [Chrome hồi quy](../artifacts/phase3-followup/final/browser-release/runs.json) · [Flask và Chrome khi tắt mô hình](../artifacts/phase3-followup/final/chrome-release-disabled/run.json) · [Flask và Chrome dùng checkpoint](../artifacts/phase3-followup/final/chrome-release-auto/run.json)

Trong phiên dài, Y-AI giữ ợ chua và buồn nôn, ghi phủ định khó nuốt, tạm giữ câu đầy bụng qua ba câu đáp mơ hồ, rồi bật lại câu hỏi khi người dùng chủ động nhắc trào ngược. Các lượt sau bổ sung và đính chính facts, chuyển sang tâm sự, kể dấu hiệu của người khác rồi quay lại tóm tắt. Cảnh báo khó thở kèm đau ngực được ưu tiên trong một phiên riêng, kể cả khi lượt bắt đầu bằng “Có”. [Ảnh tại lượt tải lại khi đang tạm dừng](../artifacts/phase3-followup/final/chrome-release-auto/fu-detour-restored.png) · [Transcript và state](../artifacts/phase3-followup/final/chrome-release-auto/browser.json)

Bốn phiên Chrome bổ sung đạt 11/11 lượt. Các phiên này kiểm riêng việc ghi một đợt ho trong quá khứ rồi cập nhật hết và tái phát, mốc chóng mặt sau câu thời tiết, câu “Có” sau lượt chưa hiểu và câu hỏi ngắn về nuốt. [Biên bản Chrome bổ sung](../artifacts/phase3-followup/final/chrome-edges/result.json) · [Ảnh tải lại sau lời hỏi làm rõ](../artifacts/phase3-followup/final/chrome-edges/ambiguous-restored.png)

Hai lần chạy ứng dụng thật dùng cổng loopback và SQLite riêng. Chế độ `disabled` đo được `knowledge_base`. Chế độ `auto` quan sát `local_diagnosis_model`, bộ `ddxplus`, model `bernoulli_nb` và `model_agreement=true` trên lượt đủ điều kiện. Nhà cung cấp chat ở trạng thái `disabled` trong cả hai. Sau khi dừng và mở lại Flask, 66 phiên lịch sử và bảy phiên Follow-up khôi phục đúng. Phiên `fu-stashed` nhận thêm “Có” sau lần khởi động lại và giữ nguyên facts, profile và câu hỏi tạm dừng. [SQLite hồi quy](../artifacts/phase3-followup/final/browser-release/restart/result.json) · [SQLite Follow-up](../artifacts/phase3-followup/final/followup-restart-release.json)

Workflow backend tiếp tục chạy unit, Phase 1/2, các bộ hồi quy đã tích hợp và restart SQLite. `--enforce` của evaluator mới làm CI thất bại nếu benchmark gốc hoặc Follow-up không khớp. Catalogue ghi điểm tham khảo. Job Chrome thực thi theo lựa chọn `workflow_dispatch`, mặc định tắt. Kiểm YAML cục bộ và chạy lại lệnh Chrome ở chế độ headless đạt 33/33 trên máy. Đợt này chỉ xác minh CI cục bộ. [Workflow](../.github/workflows/yai-offline-tests.yml) · [Bằng chứng headless](../artifacts/phase3-followup/final/chrome-ci-local/run.json)

## Hiệu năng

Hai lần chạy xen kẽ trên mỗi phiên bản, mỗi lần dùng 39 lượt Phase 3 gốc, cùng Flask test client, tắt checkpoint chẩn đoán và giới hạn một luồng tính toán. Với 78 lượt mỗi phiên bản, p50 thay đổi từ **8,90 ms** đến **8,27 ms**, p95 từ **15,17 ms** đến **13,44 ms**. Phép đo bao gồm POST `/api/chat` cục bộ và dùng phân vị nội suy từ các thời gian quan sát. [Nhật ký phép đo](../artifacts/phase3-followup/final/latency/summary.json)

Trên Chrome có giao diện, tập Follow-up 33 lượt có p50/p95 **64,78/126,36 ms** khi tắt checkpoint và **63,03/222,47 ms** ở chế độ `auto`. Chrome đo một vòng gửi và nhận trên giao diện. Số liệu phản ánh bài chạy máy cục bộ với dữ liệu nhỏ. [Đối chiếu thời gian Chrome](../artifacts/phase3-followup/final/verification.json)

## Tệp đã thay đổi

- Luồng hội thoại, chủ thể và UI trong `app.py`, `conversation.py`, `chatbot.py`, `intent_router.py`, `nlp.py`, `static/app.js`.
- Bộ chấm và schema trong `scripts/evaluate_phase3.py`, `data/phase3_dialogue_schema.json`.
- Kiểm thử và CI trong `test_phase3_followup.py`, `scripts/check_phase3_followup_live.py`, `scripts/check_phase2_chrome.mjs`, `scripts/check_phase2_1_1_restart.py`, `.github/workflows/yai-offline-tests.yml`.
- Fixture và khóa SHA-256 trong `data/phase3_followup_turns.jsonl`, `data/phase3_benchmark_lock.json`. Tài liệu bàn giao và nghiệm thu trong thư mục `docs/`.

## Giới hạn và bước tiếp theo

Từ địa phương ít gặp, tham chiếu chỉ bằng một từ và hội thoại đổi chủ thể dài vẫn có thể cần hỏi lại. Các lượt hỏi lại có thể lặp một cấu trúc câu. Các tập hiện tại nhỏ và chưa có người gán nhãn độc lập. Bước tiếp theo phù hợp là rà các ca Safety và các ID nghi vấn ở trên, sau đó khóa một tập riêng do người khác biên soạn trước khi dùng điểm số để kết luận về khả năng tổng quát hóa. Đánh giá lâm sàng cần một quy trình riêng.

## Vận hành và tái lập

Chạy từ thư mục dự án với Google Chrome đã cài, Node và Playwright hiện có. Có thể đặt `YAI_PLAYWRIGHT_PATH` tới module Playwright đã cài và `YAI_CHROME_PATH` tới `chrome.exe` nếu Chrome ngoài đường dẫn chuẩn. Mỗi lần dùng tên thư mục mới để giữ log cũ.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m unittest -v
& $py -B -m scripts.evaluate_phase3 --criteria legacy --enforce
& $py -B -m scripts.evaluate_phase3 --enforce
& $py -B -m scripts.evaluate_phase3 --data data/phase3_followup_turns.jsonl --enforce
& $py -B -m scripts.check_phase3_followup_live --model disabled --output artifacts/phase3-followup/replay-disabled
& $py -B -m scripts.check_phase3_followup_live --model auto --output artifacts/phase3-followup/replay-auto
& $py -B -m scripts.check_phase2_1_1_restart --phase3-data data/phase3_followup_turns.jsonl --check-paused-case fu-stashed --output artifacts/phase3-followup/replay-restart.json
```

Các lệnh tổng hợp và nhật ký đầy đủ được lưu cùng artifact để đối chiếu từng lần chạy. [Handoff](PHASE3_FOLLOWUP_HANDOFF.md)
