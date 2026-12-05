# Vận hành và tái lập trên Windows

Chạy trong PowerShell tại thư mục gốc. Với máy đã có venv, có thể bắt đầu ở phần đặt biến môi trường.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:CHAT_PROVIDER='disabled'
$env:ALLOW_CLOUD_CHAT='false'
.\.venv\Scripts\python.exe -B app.py
```

Mặc định Flask lắng nghe ở [localhost:10000](http://localhost:10000/). Phiên demo riêng có thể đặt `PORT` và `YAI_STORE_PATH` trước khi chạy. Lượt tích hợp dùng cổng 10007 và SQLite riêng.

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_app
.\.venv\Scripts\python.exe -B train.py --evaluate-vi
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split nlp_v2
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
.\.venv\Scripts\python.exe -B -m scripts.benchmark_nlp_v2 --output "artifacts/nlp_v2/benchmarks/$tag/components.json"
.\.venv\Scripts\python.exe -B -m scripts.train_nlp_v2 --output "artifacts/nlp_v2/models/$tag"
.\.venv\Scripts\python.exe -B train.py --train-extensions --output-dir "artifacts/nlp_v2/experiments/extensions-$tag"
```

Để tái lập ma trận bệnh của đợt bảo vệ, dùng ba bộ gốc có hash khớp manifest và ghi sang thư mục mới. Lưu checkpoint demo riêng khi chỉ muốn chạy lại phép đo. [Dữ liệu gốc](NLP_V2_DATA_CARD.md)

```powershell
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
.\.venv\Scripts\python.exe -B train.py --train-diagnosis --output-dir "artifacts/nlp_v2/experiments/diagnosis-$tag"
```

Dùng thư mục mới cho từng lần chạy Chrome. Có thể dùng Playwright sẵn có của desktop hoặc đặt biến tới thư mục gói Playwright khác.

```powershell
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
$target="artifacts/nlp_v2/benchmarks/chrome-$tag"
New-Item -ItemType Directory -Path "$target/extensions" -Force | Out-Null
Copy-Item -LiteralPath 'artifacts/bao-ve-20261204/ddxplus_best.joblib','artifacts/bao-ve-20261204/experiments.json' -Destination $target
Copy-Item -LiteralPath 'artifacts/bao-ve-20261204/extensions/medquad_references.json' -Destination "$target/extensions"
$env:YAI_PLAYWRIGHT_PATH="$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"
node scripts/check_chrome.mjs $target --nlp-v2 --headed
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split nlp_v2 --chrome-report "$target/chrome-results.json" --output "$target/semantic-check.json"
```

Dùng thư mục mới và `--dialogues-only` cho bộ 329 lượt, hoặc bỏ cờ phạm vi cho 56 hàng nguồn. Bộ dữ liệu cùng model đối chiếu phải nằm đúng chỗ như bước sao chép.

Phiên 32 lượt dùng harness local có sẵn trước NLP v2. Với Flask đang chạy offline ở cổng 10007 và `YAI_PLAYWRIGHT_PATH` đã đặt, chạy khối sau. Harness đọc một artifact đối chiếu nguồn cũ để kiểm các facts trong phiên. [Biên bản nguồn được dùng](../artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome-results.json)

```powershell
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
node .run-tmp/patient_chrome.cjs http://127.0.0.1:10007 "sylhet-$tag" extended "artifacts/nlp_v2/benchmarks/long-$tag"
```

## Tái lập hai thí nghiệm tùy chọn

E5 đã có weights và tokenizer trên máy. Chỉ thực hiện khối tải dưới đây nếu thiếu các tệp. Dùng thư mục mới để cài gói dành cho thí nghiệm ONNX, sau đó dùng chính đường dẫn đó với `--model-dir`. [Bản xuất ONNX](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx)

```powershell
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
$e5="artifacts/nlp_v2/experiments/e5-$tag"
$revision='761b726dd34fb83930e26aab4e9ac3899aa1fa78'
$source="https://huggingface.co/Xenova/multilingual-e5-small/resolve/$revision"
New-Item -ItemType Directory -Path $e5 | Out-Null
Invoke-WebRequest -Uri "$source/tokenizer.json" -OutFile "$e5/tokenizer.json"
Invoke-WebRequest -Uri "$source/onnx/model_quantized.onnx" -OutFile "$e5/model_quantized.onnx"
.\.venv\Scripts\python.exe -m pip install --target "$e5/deps" onnxruntime==1.32.0 tokenizers==0.23.3
```

Nếu dùng file đang có, đặt `$e5='artifacts/nlp_v2/experiments/e5'` trước khi đo. LM Studio cần model Qwen2.5 1.5B Instruct Q4_K_M đã tải. Trên máy này `lms ls` trả key `qwen2.5-1.5b-instruct`. Khởi động ứng dụng LM Studio hoặc `lms daemon up` trước khi nạp và đo. [Benchmark và phiên bản](NLP_V2_EVALUATION.md)

```powershell
$tag=(Get-Date -Format 'yyyyMMdd-HHmmss')
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v2_embedding --model-dir $e5 --output "$e5/result-$tag.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v2_embedding --model-dir $e5 --symptom-classifier artifacts/nlp_v2/models/final-20261205/symptom-char-lr.joblib --output "$e5/ablation-$tag.json"
lms server start --bind 127.0.0.1 --port 1234
lms load qwen2.5-1.5b-instruct --gpu off --context-length 2048 --identifier yai-v2-qwen
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v2_local --model yai-v2-qwen --output "artifacts/nlp_v2/experiments/lmstudio/result-$tag.json"
lms unload yai-v2-qwen
```
