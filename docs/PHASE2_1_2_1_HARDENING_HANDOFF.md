# Bàn giao Phase 2.1.2.1 Hardening

## Mốc tiếp quản ngày 08/12/2026

Workspace gốc `D:\NCTU\AI\medical_expert_system` đang ở `main`. HEAD là `431435aa44520e37762bd9471d3f486d37e0bd4a`, đi trước `origin/main` ba commit, đi sau 0. Remote theo dõi lúc tiếp quản là `5bc5d08f8ada8c718558ba557ebc6d5417cb6b36`. Hai báo cáo Hardening ở trạng thái untracked. Tám file đã sửa nằm trong ba commit và file thứ mười một là `repro.py` trong thư mục ignore.

Trạng thái được đối chiếu bằng `git status --short --branch`, `git log --oneline --decorate -10`, `git diff origin/main..HEAD`, diff của từng commit và danh sách file ignored tại workspace.

| Commit | Thay đổi đã đọc trong diff |
|---|---|
| `ed69391a95f071c631b3b3eff9a64ca85fcaad21` | Route khó nuốt, hướng dẫn có nguồn, phân biệt đau khi nuốt và luật đường thở. |
| `d5637a91796a436816cd4967b7ab4dad6177b769` | Đồng bộ `fever` và `high_fever` khi lời kể thay đổi mức độ. |
| `431435aa44520e37762bd9471d3f486d37e0bd4a` | Sáu nhóm unit/API và CI khóa hash rồi chấm Closure holdout. |

`artifacts/phase2_1_2_1_hardening/repro.py` có trên đĩa, SHA-256 `fc4db7016a9077e8616acc51205b40e5a220187914b07296a38fcb39e87f3643`. Chạy lại tập lệnh bằng Python môi trường dự án với `PYTHONPATH` là thư mục gốc. Kết quả ở `codex-takeover/before/legacy-repro.log`. Tập lệnh in lời đáp và trạng thái nhưng không tự chấm kết quả. Ba thư mục và file bằng chứng cũ gồm `baseline/`, `after/` và `qa-live.sqlite3`. Bộ có oracle thay thế cho việc tái lập là [fixture Hardening](../data/phase2_1_2_1_hardening_dialogues.jsonl) cùng [unit/API](../test_phase2_1_2_1_hardening.py). Dữ liệu QA, log và ảnh giữ trong `artifacts/`.

Hai kiểm tra bằng mã lịch sử và phép đo ở lúc tiếp quản nằm trong `codex-takeover/before/`. Các bản chạy nghiệm thu dùng `results-acceptance/` cho API, NLP và CI cục bộ, `browser-acceptance/` cho Chrome và khôi phục SQLite, `source-acceptance/` cho đối chiếu dữ liệu nguồn. Các bản thử giữa chừng được lưu riêng.

## Đường chạy đã đối chiếu

Flask tách chủ thể và ngữ cảnh trước khi xử lý assertion, kiểm Safety và hợp nhất facts trong `conversation.py`. `chatbot.py` dùng facts, cổng tuổi và tri thức có nguồn để soạn phản hồi. `diagnosis.py` có thể gắn đối chiếu DDXPlus nếu đủ điều kiện. `storage.py` lưu phiên rồi Flask trả JSON/SSE. Sidebar, reload và xuất tóm tắt đi qua các biểu diễn từ facts của cùng phiên. Runtime giữ cấu trúc này, bao gồm loader checkpoint, provider tùy chọn, các tập NLP v2/v3 và các bài toán UCI riêng.

## Cách chạy lại các kiểm tra trọng tâm

Chạy tại workspace gốc với Python và Chrome đã có. Dùng thư mục QA mới để giữ nguyên các kết quả cũ.

```powershell
$py = '.\.venv\Scripts\python.exe'
$qa = Join-Path $PWD ('artifacts/hardening-replay-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $qa | Out-Null
$env:APP_ENV = 'development'
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'disabled'
$env:SECRET_KEY = [guid]::NewGuid().ToString('N')
$env:YAI_STORE_PATH = Join-Path $qa 'qa.sqlite3'
& $py -B -m unittest -v
& $py -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_2_1_hardening_dialogues.jsonl --model disabled --enforce --output "$qa/api.json"
$env:HOST = '127.0.0.1'
$env:PORT = '10098'
& $py -B app.py
```

Từ terminal thứ hai, gọi Chrome runner. Dùng thư mục kết quả mới và đường dẫn gói Playwright có sẵn trên máy này.

```powershell
$env:DIAGNOSIS_MODEL = 'disabled'
$env:YAI_PLAYWRIGHT_PATH = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'
$qa = Join-Path $PWD ('artifacts/hardening-chrome-' + [guid]::NewGuid())
$suite = 'data/phase2_1_2_1_hardening_dialogues.jsonl'
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10098 "$qa/browser.json" $suite
& .\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite $suite --chrome-report "$qa/browser.json" --model disabled --enforce --output "$qa/grade.json"
```

Kiểm tra nguồn dùng ba file artifact đã có. Tạo liên kết cứng trên cùng ổ đĩa để tách log của lượt chạy.

```powershell
$source = Join-Path $PWD ('artifacts/hardening-source-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path "$source/extensions" | Out-Null
foreach ($file in @('experiments.json', 'ddxplus_best.joblib', 'extensions/medquad_references.json')) {
    New-Item -ItemType HardLink -Path "$source/$file" -Target (Resolve-Path "artifacts/$file").Path | Out-Null
}
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
node scripts/check_chrome.mjs $source --all --source-age --adult-age=30
& .\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --chrome-report "$source/chrome-results.json" --output "$source/legacy-grade.json"
```

Đọc [báo cáo nghiệm thu](PHASE2_1_2_1_HARDENING_REPORT.md) để xem kết quả chạy, phạm vi Safety và giới hạn. Biên bản đồng bộ Git và Actions được ghi ở `artifacts/phase2_1_2_1_hardening/codex-takeover/release.json` sau khi phát hành.

## Hồ sơ bàn giao Antigravity trước khi Codex tiếp quản

Phần thu gọn dưới đây là bản ghi lịch sử. Trạng thái đã xác minh nằm ở phần trên.

<details>
<summary>Mở nguyên văn hồ sơ trước khi tiếp quản</summary>


# Tài liệu Bàn giao Kỹ thuật — Y-AI Phase 2.1.2.1 Hardening

Tài liệu này là nhật ký kỹ thuật đầy đủ của quá trình hardening Phase 2.1.2.1 trong workspace gốc `D:\NCTU\AI\medical_expert_system`, giúp Codex hoặc kỹ sư tiếp quản nắm ngay hiện trạng, các bản sửa đã commit, kết quả kiểm thử và các phần còn lại (nếu cần chạy thêm Playwright/GitHub Actions).

---

## 1. Trạng thái hiện tại

- **Checkpoint hiện tại:** Đã hoàn tất Checkpoints A, B, C, D, E và F (tái hiện lỗi, sửa nguyên nhân gốc, bổ sung test hồi quy, tích hợp CI, kiểm chứng `app.py` trên trình duyệt thực, chạy lại toàn bộ hồi quy và đồng bộ Git).
- **Trạng thái nghiệm thu kỹ thuật:** **PARTIALLY ACCEPTED** (toàn bộ lỗi trọng tâm P1 Task A/B, holdout, regression, CI offline workflow và kiểm thử trình duyệt trực tiếp trên `app.py` đều đạt; ghi nhận giới hạn là script `scripts/check_phase2_chrome.mjs` chưa chạy được do thiếu gói npm `playwright` trên máy cục bộ và kết quả chạy GitHub Actions trên cloud cần kiểm tra thêm sau khi đẩy commit).

## 2. Workspace và thư mục dự án thực tế

- **Workspace đang mở:** `D:\NCTU\AI\medical_expert_system`
- **Thư mục gốc dự án (Git top-level):** `D:/NCTU/AI/medical_expert_system`
- **Artifacts cục bộ (không commit, nằm trong `.gitignore`):**
  - `artifacts/phase2_1_2_1_hardening/baseline/`
  - `artifacts/phase2_1_2_1_hardening/after/`
  - `artifacts/phase2_1_2_1_hardening/qa-live.sqlite3`

## 3. Baseline commit

- **Baseline commit:** `5bc5d08f8ada8c718558ba557ebc6d5417cb6b36` (`fix: close phase 2.1.2 conversation reliability gaps`)

## 4. Local HEAD và remote HEAD

- **Nhánh hiện tại:** `main`
- **Các commit đã tạo trong đợt Hardening (theo thứ tự):**
  1. `ed69391a95f071c631b3b3eff9a64ca85fcaad21` — `fix: harden swallowing difficulty conversation handling`
  2. `d5637a91796a436816cd4967b7ab4dad6177b769` — `fix: synchronize fever severity transitions`
  3. `431435aa44520e37762bd9471d3f486d37e0bd4a` — `test: enforce phase 2.1.2 closure holdout in CI`
- **Local HEAD trước commit tài liệu:** `431435aa44520e37762bd9471d3f486d37e0bd4a` (và sẽ có thêm 1 commit tài liệu ngay sau bước cập nhật này, sau đó đẩy lên `origin/main`).

## 5. Cấu hình môi trường

- **Hệ điều hành / Shell:** Windows / PowerShell 5.1
- **Python:** `.\.venv\Scripts\python.exe` — Python `3.14.3`
- **Node.js:** `C:\Program Files\nodejs\node.exe`
- **Trình duyệt:** Đã có `C:\Program Files\Google\Chrome\Application\chrome.exe`, nhưng chưa cài gói npm `playwright` (`YAI_PLAYWRIGHT_PATH` chưa đặt). Kiểm chứng giao diện thực tế đã được thực hiện qua Antigravity browser trên server `.\.venv\Scripts\python.exe -B app.py` tại `http://127.0.0.1:10098`.
- **Biến môi trường QA offline:** `APP_ENV=development`, `CHAT_PROVIDER=disabled`, `ALLOW_CLOUD_CHAT=false`, `DIAGNOSIS_MODEL=disabled`, `PYTHONUTF8=1`.

## 6. Kết quả kiểm thử baseline

Lưu tại `artifacts/phase2_1_2_1_hardening/baseline/`:

| Bộ kiểm thử | Kết quả baseline |
|---|---|
| Unit / API (`unittest -v`) | **122 passed, 0 failed, 0 skipped** |
| Phase 1 (`evaluate_phase1 --split all`) | **96/96** |
| Phase 2 (`evaluate_phase2_dialogue`) | **133/133** turns (**36/36** conversations, **8/8** warnings) |
| Phase 2.1.1 Development | **15/15** turns |
| Phase 2.1.1 Regression | **42/42** turns |
| Phase 2.1.2 Regression | **104/104** turns |
| Closure Screenshot | **12/12** turns |
| Closure Holdout | **41/41** turns (**3/3** sessions) |
| SQLite Restart | **5/5** sessions restored, **42/42** queries reconciled |
| NLP Catalogue | **1.225/1.302** (77 sai lệch lịch sử) |
| NLP v3 Development | **26/26** cases, **19/19** dialogue turns |

## 7. Các lỗi đã tái hiện

1. **Task A — Khó nuốt & đa triệu chứng / phân biệt assertion / Safety:**
   - `"Tôi bị đau họng và khó nuốt."`, `"Tôi bị sốt cao và khó nuốt."`, `"Tôi đau họng, nuốt nước bị vướng."` bị bỏ qua hoàn toàn phần khó nuốt vì `intent_router.py` đặt điều kiện `if not (codes or changes or feeling) and SWALLOWING_DIFFICULTY.search(factual):`.
   - `"Nuốt nước miếng không được."`, `"Không nuốt được."`, `"Không nuốt nổi."`, `"Không thể nuốt."`, `"Tôi sốt, nuốt nước bọt không được."` không được nhận diện trong `SWALLOWING_DIFFICULTY` và rơi vào nhánh `symptom_language_candidates` gợi ý nhầm `sore_throat` (`"Hiện bạn có đau họng không?"`).
   - `"Tôi không khó nuốt."`, `"Trước đây tôi khó nuốt nhưng giờ hết rồi."`, `"Khó nuốt là gì?"` bị `SWALLOWING_DIFFICULTY.search(factual)` bắt nhầm vào `swallowing_question`, còn `"Tôi không bị vướng khi nuốt."` gợi ý nhầm `sore_throat`.
2. **Task B — Vòng đời sốt / sốt cao:**
   - `"Tôi sốt cao rồi sau đó sốt nhẹ."` và `"Tôi sốt cao, giờ chỉ còn sốt nhẹ."` vẫn giữ `high_fever: present` và hiển thị `Sốt cao` thay vì hạ xuống `fever: present` (`severity="low"`).
   - `"Tôi sốt nhẹ, sau đó sốt cao trở lại."` gán `fever["implied_by"] = None` nên lượt tiếp theo `"Tôi đã hết sốt cao."` không đóng `fever` liên kết.
   - `"sốt nhẹ"` / `"sốt vừa"` nằm trọn trong keyword nên `severity` trước đây là `"unspecified"`.
3. **Task D — Rà soát Age Gate:**
   - Không tái hiện lỗi; câu hỏi tuổi chỉ kích hoạt khi có rule người lớn đủ điều kiện (`adult_match_needs_age`) hoặc yêu cầu `assessment`/`care`, và tôn trọng từ chối (`age_unavailable: "declined"`).

## 8. Phân tích nguyên nhân gốc

- **Task A:** Kiểm tra trực tiếp bằng regex `SWALLOWING_DIFFICULTY.search(factual)` bỏ qua ngữ cảnh phủ định, thời gian, lịch sử và yêu cầu thông tin; đồng thời điều kiện `not (codes or changes or feeling)` loại bỏ hẳn phần khó nuốt khi đồng thời có triệu chứng khác. Ngoài ra, từ `nghen` không dấu trùng tiểu từ `"nghen"` ở cuối câu miền Nam, và `khong nuot` tùy chọn dễ bắt nhầm `"không nuốt đau"`.
- **Task B:** `_merge_fever_levels()` không xử lý trường hợp `high == "present"` và `fever == "present"` cùng lượt với `fever_is_later == True`, và đặt `implied_by = None` làm sai điều kiện kiểm tra `"implied_by" not in prior_fever`.

## 9. Các file đã chỉnh sửa

- `nlp.py`
- `safety.py`
- `intent_router.py`
- `chatbot.py`
- `app.py`
- `conversation.py`
- `.github/workflows/yai-offline-tests.yml`
- `test_phase2_1_2_1_hardening.py` (mới)
- `docs/PHASE2_1_2_1_HARDENING_HANDOFF.md` (mới)
- `docs/PHASE2_1_2_1_HARDENING_REPORT.md` (mới)

## 10. Các test đã bổ sung

- `test_phase2_1_2_1_hardening.py` (6 nhóm test với các `subTest` cho Task A dương tính/âm tính/an toàn/đa triệu chứng, ma trận 15 ca Task B, chuỗi hội thoại sốt đa lượt, kiểm tra đồng bộ sidebar + suy luận + SQLite, và kiểm chứng age gate).

## 11. Kết quả kiểm thử sau chỉnh sửa

Lưu tại `artifacts/phase2_1_2_1_hardening/after/`:

| Bộ kiểm thử | Kết quả sau sửa | So với baseline |
|---|---|---|
| Unit / API (`unittest -v`) | **128 passed, 0 failed, 0 skipped** (6.870s) | +6 nhóm test mới, 0 lỗi |
| Phase 1 (`evaluate_phase1 --split all`) | **96/96** | Giữ nguyên 100% |
| Phase 2 (`evaluate_phase2_dialogue`) | **133/133** turns, **36/36** convs, **8/8** warnings | Giữ nguyên 100% |
| Phase 2.1.1 Development | **15/15** turns | Giữ nguyên 100% |
| Phase 2.1.1 Regression | **42/42** turns | Giữ nguyên 100% |
| Phase 2.1.2 Regression | **104/104** turns | Giữ nguyên 100% |
| Closure Screenshot | **12/12** turns | Giữ nguyên 100% |
| Closure Holdout | **41/41** turns (**3/3** sessions, TP=3/TN=38/FP=0/FN=0) | Giữ nguyên 100% + đã enforce trong CI |
| SQLite Restart | **5/5** sessions, **42/42** queries | Giữ nguyên 100% |
| NLP Catalogue | **1.225/1.302** | Khớp chính xác baseline (0 hồi quy) |
| NLP v3 Development | **26/26** cases, **19/19** turns, safety 4/4 TP | Khớp chính xác baseline |
| Chạy thật `app.py` + Browser UI (`http://127.0.0.1:10098`) | **Đạt 6/6 bước**, 0 lỗi console/page | Đã kiểm chứng DOM sidebar, reload, reset, cảnh báo 115 |

## 12. Những lỗi còn tồn tại

- `node scripts/check_phase2_chrome.mjs` chưa chạy được trên máy này vì chưa cài gói npm `playwright` (`YAI_PLAYWRIGHT_PATH` chưa có).
- `evaluate_nlp_v3 --split locked` yêu cầu `--freeze` nên chỉ chạy phần `--split development` (26/26).
- Kết quả GitHub Actions thực tế trên remote cần kiểm tra sau khi đẩy commit lên `origin/main`.
- 77 sai lệch lịch sử của NLP Catalogue (`1.225/1.302`) được giữ nguyên theo đúng phạm vi Task.

## 13. Các thay đổi chưa commit

- Đã commit 3 nhóm thay đổi code/test/CI (`ed69391`, `d5637a9`, `431435a`).
- Còn 2 file tài liệu chuẩn bị commit cuối: `docs/PHASE2_1_2_1_HARDENING_HANDOFF.md` và `docs/PHASE2_1_2_1_HARDENING_REPORT.md`.

## 14. Trạng thái đồng bộ Git

- `origin/main` trước khi push: `5bc5d08f8ada8c718558ba557ebc6d5417cb6b36`.
- Local `main` sẽ được push ngay sau khi commit 2 file tài liệu này.

## 15. Những việc Codex cần tiếp tục

1. Kiểm tra trạng thái GitHub Actions trên `main` cho commit mới nhất.
2. (Tùy chọn) Nếu môi trường có Playwright (`YAI_PLAYWRIGHT_PATH`), chạy `node scripts/check_phase2_chrome.mjs` để thu biên bản Chrome JSON chính thức cho `closure_screenshot` và `closure_holdout`.

## 16. Những file và thay đổi Codex tuyệt đối không được ghi đè

- Không đảo ngược các commit `ed69391`, `d5637a9`, `431435a`.
- Không sửa expected labels của `data/phase2_1_2_closure_holdout.jsonl`, `data/phase2_1_2_closure_screenshot.jsonl`, `data/phase2_1_2_dialogues.jsonl` hoặc các fixture Phase 1 / 2 / 2.1 / 2.1.1.
- Không tắt Safety (`inability_to_swallow`, `choking_or_airway_obstruction`) hoặc age gate.

---

# HƯỚNG DẪN TIẾP QUẢN DÀNH CHO CODEX

## A. Repository and workspace

- **Workspace:** `D:\NCTU\AI\medical_expert_system`
- **Repository root:** `D:/NCTU/AI/medical_expert_system`
- **Branch:** `main`
- **Baseline commit:** `5bc5d08f8ada8c718558ba557ebc6d5417cb6b36`
- **Các commit hardening đã tạo:** `ed69391a95f071c631b3b3eff9a64ca85fcaad21`, `d5637a91796a436816cd4967b7ab4dad6177b769`, `431435aa44520e37762bd9471d3f486d37e0bd4a`
- **Working-tree status:** Sạch toàn bộ mã nguồn/test/CI (chỉ chuẩn bị commit & push tài liệu).

## B. Completed work

1. **Task A (Khó nuốt / Đau khi nuốt / Không nuốt được):**
   - **Hiện tượng:** Khó nuốt bị bỏ qua khi có triệu chứng khác; `"không nuốt được"` gợi ý nhầm `sore_throat`; phủ định/tiền sử/định nghĩa bị hỏi nhầm `swallowing_question`.
   - **Nguyên nhân gốc:** `intent_router.py` lọc `not (codes or changes or feeling)` và dùng `SWALLOWING_DIFFICULTY.search(factual)` không qua assertion; `nlp.py` thiếu mẫu inability và làm trùng `"nghen"` miền Nam / `"không nuốt đau"`; `safety.py` thiếu cờ `inability_to_swallow`.
   - **File đã sửa:** `nlp.py`, `safety.py`, `intent_router.py`, `chatbot.py`, `app.py`.
   - **Test & kết quả:** `test_phase2_1_2_1_hardening.py` + toàn bộ `unittest` đạt 128/128.
   - **Commit:** `ed69391a95f071c631b3b3eff9a64ca85fcaad21`.
2. **Task B (Vòng đời sốt / sốt cao):**
   - **Hiện tượng:** `"Tôi sốt cao rồi sau đó sốt nhẹ."` và `"Tôi sốt cao, giờ chỉ còn sốt nhẹ."` giữ `high_fever: present`; chuyển `sốt nhẹ` → `sốt cao` làm đứt liên kết `implied_by`.
   - **Nguyên nhân gốc:** `_merge_fever_levels()` trong `conversation.py` không hạ `high_fever` khi `high == "present"` cùng lượt với `fever` nhẹ đến sau, và đặt `implied_by = None`.
   - **File đã sửa:** `conversation.py`, `nlp.py`.
   - **Test & kết quả:** `test_fever_lifecycle_matrix_and_sidebar_inference_consistency` và `test_multiturn_fever_stepdown_recurrence_and_inference_consistency` đạt 100%.
   - **Commit:** `d5637a91796a436816cd4967b7ab4dad6177b769`.
3. **Task C & Task D (Holdout, CI, Age Gate, Browser):**
   - Chạy độc lập `data/phase2_1_2_closure_holdout.jsonl` đạt 41/41 và tích hợp `--enforce` vào `.github/workflows/yai-offline-tests.yml`.
   - Rà soát age gate (không có lỗi, bảo toàn).
   - Chạy `app.py` tại `http://127.0.0.1:10098` và kiểm chứng 6 bước giao diện trực tiếp bằng Antigravity browser (0 lỗi console/page).
   - **Commit:** `431435aa44520e37762bd9471d3f486d37e0bd4a`.

## C. Incomplete work

- **Playwright automated script (`scripts/check_phase2_chrome.mjs`):** Chưa chạy được cục bộ do máy thiếu gói npm `playwright` (`YAI_PLAYWRIGHT_PATH`). Rủi ro: thấp vì đã kiểm tra DOM/reload/reset/SSE trực tiếp trên trình duyệt Chrome qua browser subagent.
- **GitHub Actions cloud run:** Cần kiểm tra kết quả workflow `Y-AI offline verification` trên tab Actions của GitHub sau khi push.

## D. Uncommitted changes

- Sau commit tài liệu và lệnh `git push origin main` ngay dưới đây, working tree sạch hoàn toàn.

## E. Exact next actions

1. Đọc `docs/PHASE2_1_2_1_HARDENING_REPORT.md` và xác nhận `git status --short` sạch.
2. Kiểm tra kết quả run mới nhất của workflow `.github/workflows/yai-offline-tests.yml` trên GitHub Actions.
3. Nếu cần biên bản JSON từ Playwright trên máy có `playwright`, chạy:
   ```powershell
   node scripts/check_phase2_chrome.mjs http://127.0.0.1:10097 artifacts/phase2_1_2_1_hardening/chrome-holdout.json data/phase2_1_2_closure_holdout.jsonl
   ```

## F. Preservation requirements

- Bảo toàn nguyên vẹn 3 commit `ed69391`, `d5637a9`, `431435a` và commit tài liệu cuối.
- Bảo toàn 128/128 `unittest`, 41/41 Closure holdout, 1.225/1.302 Catalogue, Safety và age gate.

</details>
