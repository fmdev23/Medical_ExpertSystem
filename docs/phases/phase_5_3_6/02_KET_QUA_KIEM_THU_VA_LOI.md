# Kiểm thử, sai lệch và cách tái lập

Mốc trước sửa là `a23cdbb`. Bản chốt `candidate/freeze.json` bao gồm 64 tệp. Mọi đường dẫn bằng chứng trong bài tính từ `artifacts/phase5_3_6/a23cdbb/`.

## Điểm theo oracle khóa trước khi chạy

| Bộ | Phiên | Lượt đạt lần đầu | Lượt đạt bản chốt | Phiên đạt trọn vẹn bản chốt |
|---|---:|---:|---:|---:|
| S536 bắt buộc | 27 | 37/87 | 75/87 | 26/27 |
| Phát triển | 60 | 90/116 | 115/116 | 59/60 |
| Phiên dài 15 lượt | 12 | 113/180 | 167/180 | 9/12 |
| holdout | 15 | 38/42 | 40/42 | 13/15 |
| challenge | 15 | 42/44 | 44/44 | 15/15 |
| reserve | 15 | 43/44 | 44/44 | 15/15 |
| validation cuối | 15 | 45/45 | 45/45 | 15/15 |

Tổng 159 phiên, 558 lượt duy nhất theo ID. Không cộng lần chạy lại. Ba dòng đầu so với `baseline/`. Lần đầu của bốn dòng cuối lần lượt ở `verified/holdout.json`, `acceptance/challenge.json`, `rc/reserve.json`, `candidate/validation.json`. Sau khi dùng lỗi để sửa, ba tập đầu trong nhóm này chỉ còn giá trị hồi quy. Chưa dùng kết quả validation cuối để sửa. Hash ở `tests/fixtures/phase_5_3_6/manifest.json` tính theo UTF-8 chuẩn hóa LF. Có trùng dạng ngôn ngữ giữa các nhóm. Không phải kiểm định chuyên gia.

CLI của evaluator trả mã 1 cho mọi tập còn lỗi, kể cả 12 lượt S536-27. Không diễn giải đó là lỗi Chrome. `tests/test_stress.py` có phép đối chứng tách riêng đòi đúng 4 mã và trạng thái, đúng lịch sử giấc ngủ ở lượt 7 và không có lỗi khác ở đoạn đó. Điểm gốc vẫn là 75/87. Các tiêu chí như đích câu hỏi, thuộc tính và danh tính ứng viên chỉ chấm theo trường có nhãn. Không có oracle ngữ nghĩa đầy đủ cho mọi từ của từng câu.

## Hồi quy

| Bộ | Kết quả chốt |
|---|---|
| unittest discovery | 274 đạt, 0 lỗi, 0 bỏ qua, 39,957 giây. Baseline 271 đạt trong 32,831 giây |
| Kiểm tra mới khi thiếu assertion checkpoint | 3/3 |
| Phase 1 và 2 | 96/96 và 133/133 |
| Phase 2.1 challenge và holdout | 28/28 và 26/26 |
| 2.1.1 development, regression, holdout | 15/15, 42/42, 18/18 |
| 2.1.2, Follow-up và bản gốc Follow-up | 104/104, 46/46 và 46/46 |
| Closure screenshot và holdout | 12/12 và 41/41 |
| Hardening gốc và revision | 25/31 và 31/31 |
| NLP v2, v3 | 21/21 và 45/45 |
| NLP v3 development và 3.0.3 khóa | 26 ca + 19 lượt và 8 ca + 6 lượt đều đạt |
| Phase 3 legacy, strict, Follow-up | 39/39, 39/39 và 33/33. Hai phép chấm dùng lại 39 lượt |
| Phase 5.1 nhánh A | 61/61 và 23/23 |
| 5.3.1 và 5.3.2 | 90/90 và 52/52 |
| 5.3.3 offline và mock | 57/57 mỗi chế độ |
| 5.3.4 | 160/160 |
| 5.3.5 chính và tập đã mở | 273/273 và 23/23 |
| X01–X07 | 7 phiên, 12 lượt, không có lỗi kỳ vọng cuối phiên |
| Catalogue | 1.237/1.302, giữ nguyên 65 ID |
| Legacy auto và Adult auto thêm 30 tuổi | 158/329 và 313/329, giữ nguyên 171 và 16 ID |

Baseline và bản chốt đều có 3 lệnh exit 1 trong 29 runner lịch sử, gồm hai Legacy và Hardening gốc. Catalogue tự thoát 0 nên có thêm cổng so ID. `final/candidate-diff.json` lưu sai lệch chi tiết, không phát sinh hay bù trừ ID trên các bộ đã so. Hardening gốc có 11 điều kiện sai trên 6 lượt C1–C4, SOLID, URGENT do hợp đồng khó nuốt. Giữ đủ cả hai phiên bản.

- 6 neck_pain và 5 stiff_neck không dấu có “dau co” hoặc “cung co” nhập nhằng, có thể bỏ sót ý thật nếu không hỏi lại. 18 swollen_legs dùng mỗi “chân” thiếu bằng chứng sưng. 18 history_alcohol và 18 family_history chồng phạm vi tiền sử, quan hệ gia đình và triệu chứng hiện hành. Không bổ sung alias rộng.
- Legacy Adult có 16 lượt kỳ vọng influenza. Gồm s05 lượt 1–3, western-implicit-progress-and-evidence lượt 1–5, influenza-2-1 và 2-2 mỗi nhóm một single và followup lượt 2–3, report-past-not-current lượt 2 và report-doctor-overrides-non-specific-matches lượt 1. Quy tắc hiện hành cần ho cùng sốt hoặc sốt cao, ớn lạnh chỉ hỗ trợ. Thẻ không xuất hiện nên thiếu nguồn đi kèm ở vài ca. s05 lượt 2 còn lệch duration cần xem riêng. Danh sách từng lượt và kỳ vọng nằm ở `legacy-adult.analysis` trong tệp diff.

## Sổ lỗi và Safety

`issues.json` chứa 156 bản ghi theo lượt và đối chứng, không phải 156 nguyên nhân độc lập. Có 125 VERIFIED và 31 DEFERRED. Đã đóng AGE-001…019, NLP-001…076, TIME-001…008, CTX-001…020, UI-001 và PROVIDER-008. Còn TEST-001…028 và PROVIDER-006, 007, 017. Tiền tố đầy đủ là `YAI-536-`. Nhóm TEST cần xem lại cách chấm và nhãn. Chi tiết nguyên nhân theo nhóm trong báo cáo 03.

Trên 558 lượt, điều kiện cờ và ưu tiên có 19 TP gồm 13 bản thân và 6 người khác, 539 TN, 0 FP và 0 FN theo kỳ vọng kỹ thuật. Có lặp cờ qua lượt. Không suy ra độ nhạy lâm sàng. Đối chứng có tuổi dưới 18, chưa rõ, rút lại, đổi chủ đề và dấu hiệu mới. Mọi lượt đều khớp đối chiếu API và SQLite ở các trường do runner kiểm tra.

## Groq, đối chứng và dự phòng

- `provider/matrix/groq.json` ghi 21/21 HTTP 200. 18 hợp lệ theo schema, 3 invalid_output gồm p53-04, 13, 17. Không timeout, tỷ lệ fallback theo runner 3/21. Đủ mọi kiểm tra ngữ nghĩa 6/21. Precision 0,7727, recall 0,6800, micro-F1 0,7234. Trạng thái 17/25, slot 2/11, chủ thể 16/18, intent 16/18. Độ trễ thô p50/p95 là 782,64/973,39 ms.
- `provider/original.json` và `provider/candidate.json` phát lại cùng đề xuất tổng hợp đã giải mã qua bộ kiểm tra ngữ cảnh, không gọi lại mạng. So khớp toàn bộ trạng thái self sau lượt từ 17/21 lên 18/21. Intent bản chốt 20/21. Không so trực tiếp với tiêu chí đầy đủ của Groq. Trong 22 đề xuất có 14 trùng bằng chứng, 3 ưu tiên luật, 4 chưa xác minh, 1 cần hỏi lại, không tự thêm fact từ đề xuất mới. Năm dương tính thừa theo bộ chấm thô gồm bốn đề xuất không được xác minh và một chờ xác nhận. p53-08 đã khôi phục buồn nôn từ “mac oii”, vẫn giữ phủ định nôn. p53-17 không tái tạo được cùng pending, nên chỉ coi đây là phép thử pipeline trong ngữ cảnh khác.
- `provider/candidate-live/` chạy Chrome với Groq openai/gpt-oss-20b, 10/10 lượt đạt bộ đối chứng, 8 HTTP 200 và 2 safety_first không gọi. p50/p95 toàn lượt 906,68/1.782,43 ms. Lần này cấu hình không có checkpoint assertion, tách với `provider/live/` trước khi chốt. Không cộng hai lần thành 20 ca khác nhau. OpenRouter và TokenRouter NOT_RUN vì không có cấu hình khóa dùng được ở lần kiểm tra.
- `candidate/timeout.json` có 273/273 lượt đạt khi tiêm lỗi biên. Một lần timeout, 265 lượt cooldown, 7 lượt Safety ưu tiên. Không có 273 lần timeout thật. Unit kiểm tra cả mất kết nối, HTTP 429 và đầu ra sai định dạng.

## Chrome và hiệu năng

Runner dùng Python trong `.venv` khởi chạy `python -B app.py` trên loopback với SQLite riêng. Chrome 158.0.8127.108, bộ chính dùng auto và provider disabled. `candidate/mandatory/browser.json` có 76 SSE và 11 JSON, 87/87 lượt khớp API, kiểm tra nút gửi, Enter, loading, chip, số tin nhắn, dữ kiện, trạng thái, câu trả lời, console và HTTP. `candidate/mandatory/result.json` đối chiếu 27 phiên với SQLite. `restart/result.json` trong cùng thư mục kiểm tra hai phiên, tiếp tục trả lời sau restart và reset độc lập. `chrome/candidate/edge.json` thử hai tab, gửi lặp trong lúc chờ, reset và refresh khi trì hoãn trả kết quả. Không thấy trùng lượt hay phản hồi cũ ghi đè phiên mới. Lần đầu có lỗi tải favicon 404 lưu ở `chrome/race/`.

Chrome lịch sử đạt 269/269 trên tám nhóm chạy. Ảnh trước và sau cùng tên như `chrome/before/S536-01-t2.png` và `candidate/mandatory/S536-01-t2.png`. Xem thêm `S536-16-t2.png`, `S536-25.png`, `S536-26.png`, `S536-27.png` cùng thư mục và `chrome/candidate/reload.png`.

Đơn vị ms. Mỗi mẫu có 87 lượt. Ba số là p50 / p95 / lớn nhất.

| Phép đo | Trước sửa | Bản chốt giảm tải | Bản chốt chạy song song |
|---|---|---|---|
| API | 7,99 / 12,91 / 1528,25 | 9,74 / 17,38 / 1903,82 | 14,25 / 28,03 / 2734,54 |
| Chrome toàn lượt | 62,39 / 92,25 / 196,31 | 63,42 / 104,83 / 272,63 | 135,16 / 266,18 / 1865,83 |
| HTTP | 19,70 / 33,70 / 100,10 | 20,60 / 35,29 / 108,00 | 41,20 / 82,06 / 209,40 |
| Nhận dữ liệu | 0,60 / 1,00 / 1,30 | 0,60 / 1,20 / 1,70 | 1,20 / 2,14 / 4,50 |
| Sau phản hồi tới kiểm tra DOM | 14,40 / 32,19 / 40,09 | 15,30 / 37,31 / 43,45 | 38,58 / 86,61 / 138,07 |

`performance/candidate.json` và `performance/isolated-timing.json` tách bước xử lý theo số lần thực sự gọi. Thời gian API gồm lần tải đầu. DOM gồm chi phí của Playwright. Phép đo giảm tải chạy sau phần lớn hồi quy, còn trùng một phần với provider live. Tỷ lệ JSON/SSE khác baseline. Chưa đủ phép đo để quy toàn bộ chênh lệch cho mã mới hoặc kết luận tối ưu. Không đo riêng RAM, không công bố số RAM.

## Tái lập bằng PowerShell tại gốc dự án

Dùng thư mục mới mỗi lần. Lệnh chấm có thể trả 1 khi còn sai lệch. Không ghi đè tệp khóa.

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Get-Location).Path
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:YAI_BROWSER_HEADLESS = '1'
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path 'artifacts/phase5_2/browser-driver/node_modules/playwright').Path
$p = '.\.venv\Scripts\python.exe'
$d = 'artifacts/phase5_3_6/' + (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory $d
& $p -B -m unittest discover -v
& $p -B -m tests.evaluate_stress mandatory "$d/mandatory.json" --chrome
foreach ($s in 'development','long_dialogues','holdout','challenge','reserve','validation') {
    & $p -B -m tests.evaluate_stress $s "$d/$s.json"
    Write-Output "$s exit=$LASTEXITCODE"
}
& $p -B -m tests.evaluate_continuity "$d/535.json"
& $p -B -m tests.evaluate_continuity "$d/535H.json" --split holdout
& $p -B -m tests.evaluate_continuity "$d/timeout.json" --timeout
& $p -B -m tests.test_orchestration --output "$d/534.json"
& $p -B -m scripts.evaluate_phase5_3_3 --mode offline --output "$d/533"
& $p -B -m scripts.evaluate_phase2_1 --catalogue --output "$d/catalogue.json"
& $p -B -m tests.test_stress "$d/catalogue.json"
```

Các lệnh lịch sử và tham số gốc có trong `candidate/history/runs.json`, đổi đích và khóa phiên bản tương ứng khi chạy lại. Các script điều tra máy này nằm trong `.codex/work/phase_5_3_6/`, gồm `regress.py`, `closed_ui.py`, `latest_pairs.py`, `playback.py`, `edge.py`, `check_candidate.py`. Không chạy lại script sinh fixture hoặc ghi đè thư mục cũ. Hai lệnh phụ thuộc quota Groq chỉ dùng khi cấu hình được phép là `python -B -m scripts.benchmark_phase5_3 --providers groq --output <thư_mục_mới>` và `python -B -m tests.evaluate_continuity <thư_mục_mới> --chrome groq`. Không lưu khóa vào tài liệu. CI từ xa NOT_RUN. Cổng unit dùng pipefail, Chrome thủ công và live provider tách riêng.
