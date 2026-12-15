# Báo cáo thực nghiệm Y-AI Phase 5.3.3

## Thiết kế và phạm vi

Tập `5.3.3-v1` gồm 24 phiên, 57 lượt. Development gồm 11 phiên và 16 lượt. Phần cố định gồm 13 phiên và 41 lượt, trong đó có một phiên 15 lượt và một phiên 11 lượt. Khóa SHA‑256 theo nội dung dùng dấu xuống dòng LF là `9a5f562cea8eb838ad81ed0934bc01edf6c5c68469a23445906e6cd3b8a8e103`. Nội dung và kỳ vọng được soạn cho đợt phát triển này. Các dạng lỗi được quan sát ở baseline, nên phần cố định là đối chứng hồi quy, với nhãn chưa được người thứ hai rà. [Tập kiểm](../data/phase5_3_3_dialogues.jsonl) · [Bộ chấm](../scripts/evaluate_phase5_3_3.py)

Baseline `80eea0b` được chạy trước khi sửa. Bản chấm theo cặp sau đó nạp lại các module gốc từ chính Git object của workspace và dùng cùng bộ chấm cuối. Mock chạy bộ giải mã schema thật rồi đưa gói đề xuất tổng hợp vào đúng điểm nhận API. Lỗi kết nối giả lập được kiểm riêng và trạng thái cooldown được cách ly giữa các phiên mock. Phép đo live ghi thành công, timeout, cooldown và lượt Safety chặn trước khi gọi. Phép phát lại ghép cùng kết quả trực tiếp của baseline vào cả hai bản để đo riêng tác động hợp nhất. [Baseline offline](../artifacts/phase5_3_3/baseline/offline-paired/result.json) · [Baseline mock](../artifacts/phase5_3_3/baseline/mock-paired/result.json) · [Phát lại](../artifacts/phase5_3_3/replay-final/result.json)

Điểm precision, recall và F1 triệu chứng gộp theo cặp mã và trạng thái trên các snapshot từng lượt. Cùng một dữ kiện đang có có thể xuất hiện qua nhiều lượt. Chỉ số nhiều triệu chứng dùng các snapshot có hơn một mã kỳ vọng. “Đủ tiêu chí” yêu cầu đạt toàn bộ kiểm tra áp dụng cho lượt. Câu hỏi trùng được đếm theo nội dung đã chuẩn hóa trong cùng phiên. Phần phản hồi dùng khái niệm kỳ vọng và ngân sách câu hỏi, kèm đọc transcript và ảnh Chrome.

## Kết quả theo cùng oracle

| Chỉ số | Baseline offline | Phase 5.3.3 offline | Baseline mock | Phase 5.3.3 mock |
|---|---:|---:|---:|---:|
| Đủ tiêu chí | 41/57 | 54/57 | 40/57 | 57/57 |
| Tập mã và trạng thái khớp cả lượt | 50/57 | 55/57 | 50/57 | 57/57 |
| Precision | 96,97% | 100% | 96,97% | 100% |
| Recall | 94,12% | 98,53% | 94,12% | 100% |
| F1 mã và trạng thái | 95,52% | 99,26% | 95,52% | 100% |
| Đủ mã tại lượt nhiều triệu chứng | 34/38 | 36/38 | 34/38 | 38/38 |
| Dữ kiện dư hoặc sai trạng thái trên dữ kiện đã ghi | 4/132 | 0/134 | 4/132 | 0/136 |
| Chủ thể đúng với mã và assertion kỳ vọng | 6/8 | 8/8 | 6/8 | 8/8 |
| Phủ định đúng | 22/22 | 22/22 | 22/22 | 22/22 |
| Chưa chắc chắn đúng | 1/3 | 3/3 | 1/3 | 3/3 |
| Trạng thái thời gian và chủ thể đúng | 6/8 | 8/8 | 6/8 | 8/8 |
| Slot thời gian, vị trí hoặc tần suất đúng | 6/9 | 8/9 | 6/9 | 9/9 |
| Cảm xúc đúng toàn lượt | 21/26 | 24/26 | 21/26 | 26/26 |
| F1 cảm xúc | 76,19% | 90,00% | 76,19% | 100% |
| Duy trì và kết thúc ngữ cảnh cảm xúc | 3/9 | 9/9 | 3/9 | 9/9 |
| Đủ intent cần kiểm | 3/6 | 4/6 | 3/6 | 6/6 |
| Khôi phục đúng câu hỏi đang chờ | 3/3 | 3/3 | 3/3 | 3/3 |
| Đính chính đúng | 7/7 | 7/7 | 7/7 | 7/7 |
| Câu hỏi tiếp nối trùng nội dung | 0/27 | 0/27 | 0/27 | 0/27 |
| Bám đúng khái niệm cần phản hồi | 3/7 | 5/7 | 3/7 | 7/7 |
| Khớp snapshot và pending khi đọc lại | 57/57 | 57/57 | 57/57 | 57/57 |
| Ca ưu tiên hoặc đối chứng Safety | 3/3 | 3/3 | 3/3 | 3/3 |
| API p50 / p95 | 13,95 / 23,25 ms | 12,28 / 20,32 ms | 18,92 / 50,51 ms | 13,91 / 24,46 ms |

Phần cố định đạt 31/41 ở baseline mock và 41/41 ở bản mới. Chạy offline tương ứng 31/41 và 39/41. Phép đo dùng Flask test client và SQLite tách riêng, có biến động do tải máy. [Kết quả offline cuối](../artifacts/phase5_3_3/offline-final/result.json) · [Kết quả mock cuối](../artifacts/phase5_3_3/mock-final/result.json)

## Groq và độ trễ

| Lô | Lượt đạt tiêu chí | Kết quả provider | p50 / p95 đầu cuối |
|---|---:|---|---:|
| Phase 5.3.2 gọi thật | 1/9 | 8 hợp lệ, 1 Safety chặn | 916 / 2.446 ms |
| Cùng kết quả model, đổi tầng hợp nhất | 9/9 | Phát lại 8 kết quả đã ghi | Đo riêng phần xử lý cục bộ |
| Phase 5.3.3 trước khi tăng ngân sách schema | 9/9 | 7 hợp lệ, 1 HTTP 400 có fallback, 1 Safety chặn | 973 / 2.650 ms |
| Phase 5.3.3 với ngân sách đầu ra thích ứng | 7/9 | 3 hợp lệ, 2 timeout, 3 cooldown, 1 Safety chặn | 663 / 3.997 ms |
| Chrome với cấu hình thích ứng | 3/3 | 2 HTTP 200 hợp lệ, 1 Safety chặn | 939 / 1.537 ms |

Trong lô cuối, ba lượt cooldown và hai lượt timeout dùng cục bộ. Ba trong năm lượt này đạt toàn bộ oracle. F02 thiếu quan sát bất an và F08 thiếu dạng khó ngủ cần đề xuất. Độ trễ p50 thấp của lô có cooldown đi cùng tỷ lệ gọi thành công thấp hơn. Trên các lời gọi thu được thời gian provider của lô này, p50/p95 là 1.851/2.977 ms. Số token ghi nhận là 5.672 input và 683 output. Trong Chrome, hai lần gọi thành công thực sự bổ sung `restlessness`, một lượt còn lưu `anxiety` có nguồn `groq`. [Lô sống ở baseline](../artifacts/phase5_3_3/baseline/live/result.json) · [Lô trước thay đổi ngân sách](../artifacts/phase5_3_3/live-final/result.json) · [Lô ngân sách thích ứng](../artifacts/phase5_3_3/live-budget/result.json) · [Chrome trực tiếp](../artifacts/phase5_3_3/chrome-cloud-budget/result.json) · [Tài liệu Groq về giới hạn](https://console.groq.com/docs/rate-limits)

## So sánh cách diễn đạt

Hai lượt D02 và F02 được chấm bằng bốn tiêu chí mỗi lượt. Nội dung có đủ khái niệm, tối đa một câu hỏi, tránh lặp giới từ thời gian và tránh lời hỏi lại chung được kiểm theo tiêu chí tái lập. Baseline đạt 5/8 điều kiện, bộ dựng theo kế hoạch đạt 8/8. Groq ở lần gọi thứ hai đề xuất hai câu dẫn. Cả hai dùng ngôi “mình” như người đang có cảm xúc. Bộ xác minh loại 2/2 và giữ phương án cục bộ đã được duyệt. Thời gian thêm p50/p95 635/890 ms, với phần y tế giữ nguyên trong cả hai so sánh. Luồng ứng dụng giữ một lần gọi. Mức độ tự nhiên được giới hạn ở tiêu chí trên và phần đọc minh chứng nội bộ. [Lời đáp từng phương án](../artifacts/phase5_3_3/wording.json)

## Hồi quy

| Bộ | Kết quả |
|---|---:|
| Unit/API, gồm 9 test Phase 5.3.3 | 254/254 |
| Phase 1 và Phase 2 | 96/96 và 133/133 |
| Phase 2.1.1 development / regression / holdout theo facts | 15/15, 42/42, 18/18 |
| Phase 2.1.2, Closure screenshot, Closure holdout | 104/104, 12/12, 41/41 |
| Hardening revision và Follow-up | 31/31, 46/46 |
| Phase 3 và Phase 3 Follow-up | 39/39, 33/33 |
| NLP v2 / v3 dialogue | 21/21, 45/45 |
| NLP 3.0.3 locked | 8/8 ca, 6/6 lượt hội thoại |
| Phase 5.1 development / challenge | 61/61, 23/23 |
| Phase 5.2 offline, Phase 5.3.1 offline và Phase 5.3.2 offline | 16/16, 90/90, 52/52 |
| Chrome hồi quy lịch sử, Chrome offline mới, Chrome trực tiếp mới | 269/269, 28/28, 3/3 |

Legacy kết thúc 158/329, Legacy Adult 313/329 và Hardening nguyên bản 25/31 theo facts. Các sai lệch này đã có trong báo cáo Phase 5.3.2. NLP Catalogue được giữ như một phép đo chẩn đoán lỗi, với 1.237/1.302 mẫu đạt. Phase 4 chạy lại phép đối chiếu pipeline, gồm 59/64 ca nhận đúng dữ kiện ở nhóm mapped và 64/64 ca đồng thuận quyết định trong nhóm đó. Bản khóa checkpoint và fixture NLP 3.0.3 giữ SHA của dữ liệu. Manifest mã kiểm thử Phase 5.3.3 lập riêng. Chrome lịch sử chia phiên thử qua tiến trình Flask độc lập để tuân theo giới hạn tốc độ hiện hành. [Lệnh và log API](../artifacts/phase5_3_3/regression-api/runs.json) · [Unit cuối](../artifacts/phase5_3_3/unit-acceptance.log) · [NLP 3.0.3](../artifacts/phase5_3_3/nlp303-acceptance.json) · [Chrome lịch sử](../artifacts/phase5_3_3/regression-chrome-verified/runs.json) · [Đối chiếu Phase 4](../artifacts/phase5_3_3/extra/phase4.json) · [Phase 5.2](../artifacts/phase5_3_3/extra/phase52/local.json)
