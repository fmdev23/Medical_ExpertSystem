# Bàn giao Y-AI Phase 3 offline

## Kiến trúc

HTML/JavaScript gửi tin nhắn tới Flask. Backend tách chủ thể, dùng bộ phân tích hiện có để lấy thực thể và assertion, rồi kiểm Safety trước khi quyết định phản hồi. Facts hội thoại được hợp nhất và lưu bởi SQLite. Knowledge Base chọn nhận định trong phạm vi phù hợp; DDXPlus chỉ đối chiếu những mã thuộc checkpoint sau cổng đủ điều kiện. API chat và `/api/case` lấy thẻ, tóm tắt và hồ sơ từ cùng facts. `difficulty_swallowing` dùng cùng schema, nên phiên cũ vẫn đọc được.

- `nlp.py` tạo mention khó nuốt với span nguyên văn, chặn đánh giá vị món ăn bị nhầm thành chán ăn và giữ từ điển ứng viên cũ cho các mã hiện có.
- `conversation.py`, `intent_router.py`, `chatbot.py` và `app.py` xử lý bổ sung tuổi, hỏi lại về hiện trạng, cảm xúc, câu khó diễn đạt và phản hồi khó nuốt theo ngữ cảnh.
- Hai bộ unit cũ giữ kiểm tra Safety, phủ định và chủ thể. Các assertions từng yêu cầu facts rỗng khi tự khai khó nuốt nay yêu cầu đúng mã và trạng thái mới.
- `data/phase3_dialogue_turns.jsonl`, schema và `scripts/evaluate_phase3.py` tạo phép đo được chia theo ca gốc. Chrome kiểm tra UI và workflow chấm benchmark qua API.

## Chạy và tái lập

Chạy từ workspace chính trên Windows, với `.venv` và Chrome đã cài. Tạo thư mục QA mới cho mỗi lượt chạy.

```powershell
$py = '.\.venv\Scripts\python.exe'
$qa = Join-Path $PWD ('artifacts/phase3-replay-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $qa | Out-Null
$env:APP_ENV = 'development'
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'disabled'
$env:YAI_STORE_PATH = Join-Path $qa 'qa.sqlite3'
$env:SECRET_KEY = [guid]::NewGuid().ToString('N')
& $py -B -m unittest -v
& $py -B -m scripts.evaluate_phase3 --baseline-ref 254771c --output "$qa/before.json"
& $py -B -m scripts.evaluate_phase3 --enforce --output "$qa/after.json"
& $py -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_2_1_hardening_phase3.jsonl --model disabled --enforce --output "$qa/hardening.json"
& $py -B -m scripts.check_phase2_1_1_restart --suite data/phase2_1_1_regression.jsonl --output "$qa/sqlite-restart.json"
$env:HOST = '127.0.0.1'
$env:PORT = '10109'
& $py -B app.py
```

Từ terminal thứ hai, đặt lại `DIAGNOSIS_MODEL=disabled` cho runner và dùng gói Playwright đã có trên máy này.

```powershell
$py = '.\.venv\Scripts\python.exe'
$qa = Join-Path $PWD ('artifacts/phase3-chrome-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $qa | Out-Null
$env:DIAGNOSIS_MODEL = 'disabled'
$env:YAI_PLAYWRIGHT_PATH = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'
& $py -B -m scripts.evaluate_phase3 --browser-suite "$qa/chrome-suite.jsonl"
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10109 "$qa/chrome-result.json" "$qa/chrome-suite.jsonl"
& $py -B -m scripts.evaluate_phase3 --chrome-report "$qa/chrome-result.json" --enforce --output "$qa/grade.json"
```

Để kiểm kê lần chốt, đọc `artifacts/phase3-offline/api-final/runs.json`, `browser-final/runs.json`, `browser-final/restart/result.json` và `api-final/freeze.json`. Biên bản phát hành `artifacts/phase3-offline/release.json` ghi SHA và trạng thái CI sau khi xác minh remote. [Báo cáo nghiệm thu](PHASE3_IMPLEMENTATION_REPORT.md)
