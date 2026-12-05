# Chạy và tái lập NLP v3 trên Windows

## Cài đặt và demo offline

Chạy PowerShell từ thư mục dự án. Virtual environment đang có thể dùng lại. Các lệnh dưới đây tạo thư mục phiên demo riêng. Flask lắng nghe loopback. 

```powershell
Set-Location 'D:\NCTU\AI\medical_expert_system'
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:APP_ENV='development'
$env:HOST='127.0.0.1'
$env:PORT='10017'
$env:CHAT_PROVIDER='disabled'
$env:ALLOW_CLOUD_CHAT='false'
$env:DIAGNOSIS_MODEL='auto'
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
$env:YAI_STORE_PATH=".runtime/nlp-v3-demo-$tag.sqlite3"
.\.venv\Scripts\python.exe -B -u app.py
```

Mở [demo 10017](http://127.0.0.1:10017/). `GET /api/status` trả `nlp_version` và model đã nạp. Cổng 10017 đã có phiên 3.0.3 nếu phiên tác vụ vẫn chạy. Khi mở thêm demo, đặt cổng khác và dùng SQLite riêng.

## Hồi quy và benchmark Flask

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_app
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split nlp_v2
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split nlp_v3
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
$out="artifacts/nlp_v3/replay-$tag"
$z='artifacts/nlp_v3/phase2-release-20261205-v303'
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v3 --split development --output "$out/development.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v3 --split locked --suite data/nlp_v3_303_locked.json --freeze "$z/freeze.json" --output "$out/locked-v3.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v3 --split locked --suite data/nlp_v3_303_locked.json --freeze "$z/freeze.json" --baseline-ref b6b45451d9a87fa5c60c02c2d0f3d6e0dc952adf --output "$out/locked-v2.json"
.\.venv\Scripts\python.exe -B -m scripts.report_nlp_v3_symptoms --suite data/nlp_v3_303_locked.json --output "$out/symptoms-by-code.json" "$out/locked-v2.json" "$out/locked-v3.json"
```

Tập locked yêu cầu mã và dữ liệu đúng hash của `freeze.json`. Một thay đổi runtime cần khóa phiên mới. Mã Python baseline được nạp từ Git local vào bộ nhớ. Các phần thay đổi sau bản khóa 3.0.0 được lưu lại cùng biên bản để tra cứu. Có thể tiếp tục chạy benchmark bộ challenge NLP v2 như hồi quy đã biết. [Bản lưu đầu](../artifacts/nlp_v3/phase2-20261205-v1/release-source)

## Chrome có cửa sổ

Dùng Chrome cài đặt trên máy và Playwright local. Chỉ đường dẫn Playwright nếu cần. Các lệnh dưới đây chạy kiểm tra source 56 hàng và tập khóa 3.0.3. Tập khóa chạy qua demo thật ở cổng 10017.

```powershell
$env:YAI_PLAYWRIGHT_PATH="$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
$dir="artifacts/nlp_v3/chrome-$tag"
New-Item -ItemType Directory -Path "$dir/extensions" | Out-Null
Copy-Item -LiteralPath 'artifacts/bao-ve-20261204/ddxplus_best.joblib','artifacts/bao-ve-20261204/experiments.json' -Destination $dir
Copy-Item -LiteralPath 'artifacts/bao-ve-20261204/extensions/medquad_references.json' -Destination "$dir/extensions"
node scripts/check_chrome.mjs $dir --headed
$release='artifacts/nlp_v3/phase2-release-20261205-v303'
node scripts/check_nlp_v3_patch.mjs http://127.0.0.1:10017 "$release/freeze.json" "$dir/locked-303.json" data/nlp_v3_303_locked.json
node scripts/check_nlp_v3_provider.mjs "$dir/providers.json"
```

Với thư mục output và checkpoint bản sao mới, dùng `--dialogues-only --headed` cho 329 lượt cũ, `--nlp-v2 --headed` cho 21 lượt hoặc `--nlp-v3 --headed` cho 45 lượt development. Sau đó chấm `--chrome-report` với split tương ứng trong `scripts.evaluate_dialogue`. `--all` chạy thêm toàn bộ hàng nguồn đủ điều kiện trong bộ đối chiếu. Chế độ này dùng Chrome headless nếu bỏ `--headed`.

Để tái lập phiên 32 lượt, dùng harness đã có của dự án. Nó đối chiếu artifact theo hàng nguồn cũ. [Chi tiết chuẩn bị](NLP_V2_USAGE.md)

```powershell
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
node .run-tmp/patient_chrome.cjs http://127.0.0.1:10017 "sylhet-$tag" extended "artifacts/nlp_v3/chrome-long-$tag"
```

## Huấn luyện trong thư mục thí nghiệm mới

Các lệnh dùng PhoNER theo điều khoản nghiên cứu và giáo dục. Vui lòng giữ dữ liệu của nguồn dưới `data/raw`. File train, validation và test đều kiểm blob đúng revision.

```powershell
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
$work="artifacts/nlp_v3/research-$tag"
$data='data/raw/phoner-covid19-9af190a'
$rev='9af190aa76adcfad0a2d14fab9bcab2b252c9c2e'
$uri="https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/$rev/data/syllable"
$e5='artifacts/nlp_v2/experiments/e5'
New-Item -ItemType Directory -Path $data -Force | Out-Null
foreach ($split in @('train','dev')) {
  $name="${split}_syllable.json"
  if (-not (Test-Path -LiteralPath "$data/$name")) {
    Invoke-WebRequest -Uri "$uri/$name" -OutFile "$data/$name"
  }
}
.\.venv\Scripts\python.exe -B -m scripts.train_nlp_v2 --output "$work/classical"
.\.venv\Scripts\python.exe -B -m scripts.train_nlp_v3_ner fit --source $data --run "$work/phoner" --e5 $e5
```

E5 dùng trọng số ONNX và deps riêng trong `$e5`. Nếu các tệp chưa có, xem lệnh tải ghim model và cài gói thử nghiệm. Chấm test sau khi chốt lựa chọn chỉ từ validation. Đo lại dữ liệu hiện có là tái lập, vẫn giữ riêng biên bản của lần khóa đầu. [Cài E5](NLP_V2_USAGE.md)

```powershell
$release='artifacts/nlp_v3/phase2-release-20261205-v303'
Copy-Item -LiteralPath "$release/holdout-lock.json" -Destination "$work/holdout-lock.json"
.\.venv\Scripts\python.exe -B -m scripts.freeze_nlp_v3 freeze --run $work --extra "$e5/model_quantized.onnx" --extra "$e5/tokenizer.json"
if (-not (Test-Path -LiteralPath "$data/test_syllable.json")) {
  Invoke-WebRequest -Uri "$uri/test_syllable.json" -OutFile "$data/test_syllable.json"
}
.\.venv\Scripts\python.exe -B -m scripts.train_nlp_v3_ner test --variant v2 --source $data --run "$work/phoner" --freeze "$work/freeze.json"
.\.venv\Scripts\python.exe -B -m scripts.train_nlp_v3_ner test --variant v3 --source $data --run "$work/phoner" --e5 $e5 --freeze "$work/freeze.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v2_embedding --model-dir $e5 --phase2-split development --output "$work/retrieval.json"
```

Để tái lập ma trận ba bộ bệnh khi cần cho đồ án, dùng `train.py --train-diagnosis --output-dir "$work/diagnosis"` với Python của venv và dữ liệu gốc đã có hash. Việc nâng NLP đợt này giữ checkpoint demo đã được kiểm. [Hướng dẫn ba bộ bệnh](NLP_V2_USAGE.md)

## LM Studio tùy chọn

Hãy dùng model Qwen2.5 1.5B Instruct Q4_K_M đã tải trong LM Studio. Các lệnh dưới đây dành cho một phiên đo loopback riêng.

```powershell
lms daemon up
lms server start --bind 127.0.0.1 --port 1234
lms load qwen2.5-1.5b-instruct --gpu off --context-length 2048 --identifier yai-v3-qwen
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
node scripts/check_nlp_v3_provider.mjs "artifacts/nlp_v3/qwen-$tag/live.json" --port 1234 --model yai-v3-qwen
lms unload yai-v3-qwen
```
