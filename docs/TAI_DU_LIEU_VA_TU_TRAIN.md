# Tài nguyên và hướng dẫn tự huấn luyện Y-AI

Cập nhật nguồn chính ngày 04/12/2026. Ma trận có **21 tổ hợp**, gồm bảy họ mô hình huấn luyện riêng trên từng bộ trong ba nguồn phân loại. Phần mở rộng gồm nhận diện cụm từ tiếng Việt với VietMed-NER, xếp hạng tài liệu MedQuAD và khảo sát truy vấn ViBioMIR. [Báo cáo và minh chứng mới](BAO_CAO_TIEN_DO_2026-12-04.md)

## 1. Tệp cần có để chạy ngay

Thư mục chứa dữ liệu gốc là `D:\NCTU\AI\medical_expert_system\data\raw\`. Cả ba bộ hiện đã có trên máy. Dùng các link dưới đây khi cần dựng lại hoặc khôi phục tệp.

| Bộ | Tải ở đâu | Vị trí tính từ thư mục dự án |
|---|---|---|
| DDXPlus English v2 | Tải toàn bộ từ [bản phát hành v2](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585/2). Gói bàn giao đã có ZIP kiểm tra được từng tệp thành phần với Figshare. | `data/raw/ddxplus-v2.zip` |
| UCI Early Stage Diabetes Risk Prediction | [ZIP chính thức](https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip) · [Nguồn và giấy phép](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction) | `data/raw/early_diabetes/diabetes_data_upload.csv` |
| UCI Acute Inflammations | [ZIP chính thức](https://archive.ics.uci.edu/static/public/184/acute+inflammations.zip) · [Nguồn và giấy phép](https://archive.ics.uci.edu/dataset/184/acute+inflammations) | `data/raw/acute_inflammations/diagnosis.data` và `data/raw/acute_inflammations/diagnosis.names` |

Giải nén các ZIP chính thức vào vị trí trong bảng. Bộ đọc chấp nhận SHA-256 của bản tải chính thức đã kiểm và bản đã dùng huấn luyện. [Gói UCI đã kiểm tra](../artifacts/uci_inputs.zip) chứa đúng byte của đầu vào lượt 04/12, đặt hai thư mục con vào đúng vị trí khi giải nén ở `data/raw/`. [Đối chiếu nội dung và hash](../artifacts/bao-ve-20261204/source-verification.json)

Dự án đã có `data/ddxplus_vi.json`, là bảng ánh xạ bằng chứng DDXPlus sang khái niệm tiếng Việt. Tệp này nằm trong `data/`. Hai ZIP DDXPlus đã đối chiếu chứa cùng năm tệp thành phần. Thư mục dữ liệu giữ `ddxplus-v2.zip` đã dùng để huấn luyện.

## 2. Gói tải một lượt để chuẩn bị mở rộng

Sáu tệp đã tải ở ngay `data/raw/` được đọc tại chỗ. Cột vị trí dưới đây là cách sắp xếp tùy chọn khi dựng lại trên máy khác. Tệp JSON 1,04 GB của mtue29 nằm ngoài các đầu vào cần thiết của lượt chạy này.

| Ưu tiên | Tệp hoặc trang tải | Vị trí dưới `data/raw/extension/` | Vai trò |
|---|---|---|---|
| 1. VietMed-NER | [Train](https://huggingface.co/datasets/leduckhai/VietMed-NER/resolve/main/data/train-00000-of-00001.parquet), [validation](https://huggingface.co/datasets/leduckhai/VietMed-NER/resolve/main/data/validation-00000-of-00001.parquet), [test](https://huggingface.co/datasets/leduckhai/VietMed-NER/resolve/main/data/test-00000-of-00001.parquet). Khoảng 894 MB gồm cả âm thanh. | `vietmed_ner/`, giữ tên ba tệp | Thí nghiệm cục bộ nhận diện cụm từ y tế tiếng Việt bằng cột văn bản và nhãn. Dataset card chưa nêu rõ giấy phép. Cần xác minh điều khoản trước khi phân phối lại dữ liệu hoặc model. [Dataset card](https://huggingface.co/datasets/leduckhai/VietMed-NER) |
| 2. MedQuAD | [Tải ZIP từ kho tác giả](https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip). | `medquad/MedQuAD-master.zip` | Thử truy xuất câu hỏi và đoạn trả lời tiếng Anh có nguồn. Tác giả công bố 47.457 cặp trong bộ sưu tập và ghi rõ ba nhóm đã lược phần trả lời. Khi đọc ZIP, giữ mục có câu trả lời và URL gốc. [Kho tác giả](https://github.com/abachaa/MedQuAD) |
| 3. ViBioMIR của AI Guru/TiniX | [query.parquet](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR/resolve/main/query.parquet) và [links_corpus_vi_en_zh.parquet](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR/resolve/main/links_corpus_vi_en_zh.parquet). Khoảng 38,8 MB. | `vibiomir/`, giữ tên hai tệp | Khảo sát truy vấn y tế tiếng Việt và danh mục URL đa ngôn ngữ. Tệp corpus gồm ID và URL. Muốn đánh giá Recall@k cần tập đánh dấu tài liệu phù hợp cho từng câu hỏi. Giấy phép công bố CC BY-NC 4.0. [Dataset card](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR) |
| Tùy chọn cho truy xuất tiếng Việt | [vietnamese-medical-dataset.json](https://huggingface.co/datasets/mtue29/vietnamese-medical-dataset/resolve/main/vietnamese-medical-dataset.json), khoảng 1,04 GB. | `mtue29/vietnamese-medical-dataset.json` | Các bộ ba câu hỏi, đoạn phù hợp và đoạn đối chiếu để học hoặc đánh giá tìm kiếm. Dataset card ghi Apache-2.0 và nguồn bài từ Long Châu. Xác minh điều khoản nội dung gốc trước khi nhập vào kho trả lời. [Dataset card](https://huggingface.co/datasets/mtue29/vietnamese-medical-dataset) |

Tên “Medical-Data của TiniX AI” chưa đối chiếu được với một dataset card cụ thể. ViBioMIR là nguồn đã xác minh được của AI Guru/TiniX. Kho [HoangHa/medical-data](https://huggingface.co/datasets/HoangHa/medical-data) ghi tên Meddies Consultant và giấy phép loại “other”. Giữ kho này ở danh sách khảo sát cho tới khi xác định được điều khoản, cách tạo hội thoại và nguồn nhãn.

Đánh giá MedQuAD cần văn bản truy vấn LiveQA 2017. Tệp XML đã được đặt ở `data/raw/liveqa2017/TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml` và được đối chiếu với blob `7badb0314a1c4cc10865e3df0c7c8e87c3acf5c7`. [Tải lại XML từ kho tác giả](https://raw.githubusercontent.com/abachaa/LiveQA_MedicalTask_TREC2017/master/TestDataset/TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml)

## 3. Mô hình và phần mềm

Bảy họ trong ma trận nằm trong scikit-learn đã cài ở `.venv`. Lệnh huấn luyện tạo các mô hình từ đầu và học tham số trên từng bộ. Đầu vào cần tải cho ma trận này là dữ liệu ở mục 1.

| Họ mô hình | Thứ mô hình học và tham số đang thử |
|---|---|
| Logistic Regression | Trọng số của đặc trưng đối với từng lớp. Hai giá trị `C` là 0,5 và 2,0. |
| Bernoulli Naive Bayes | Tần suất đặc trưng nhị phân theo lớp. Hai giá trị làm trơn `alpha` là 0,5 và 1,0. |
| Linear SVM | Ranh giới tuyến tính giữa các lớp. Hai giá trị `C` là 0,1 và 1,0. |
| Random Forest | Tập 80 cây quyết định. Thử độ sâu tối đa 14 và 26. |
| MLP | Trọng số mạng nơ-ron hai tầng ẩn. Thử kích thước 48–24 và 64–32. |
| ExtraTrees | Tập 80 cây với ngưỡng chia ngẫu nhiên. Thử độ sâu tối đa 14 và 26 trên cả ba nguồn. |
| Decision Tree | Một cây với tối thiểu ba mẫu ở mỗi lá. Thử độ sâu tối đa 12 và 24. |

Các tệp `*_best.joblib` là đầu ra do chương trình lưu sau khi chọn theo validation. Bảng kết quả gồm đủ 21 tổ hợp.

Các ứng viên mở rộng có mục đích riêng.

- **XLM-RoBERTa base VietMed-NER** là checkpoint có sẵn để đối chiếu phần nhận diện thực thể. Trong kho tác giả, chọn riêng thư mục `xlm-roberta-base-VietMed-NER`, giữ các tệp trọng số, cấu hình và tokenizer của thư mục đó tại `data/raw/extension/models/xlm-roberta-base-VietMed-NER/`. Kiểm tra điều khoản của checkpoint trước khi tích hợp. [Các checkpoint của tác giả](https://huggingface.co/leduckhai/VietMed-NER/tree/main)
- **multilingual-e5-small** là checkpoint tìm kiếm ngữ nghĩa đa ngôn ngữ, giấy phép MIT. Dùng trong thí nghiệm truy xuất sau bước đối chiếu TF-IDF. Để chạy bản Sentence Transformers tại máy, giữ `model.safetensors`, `config.json`, `modules.json`, `sentence_bert_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `sentencepiece.bpe.model` và `1_Pooling/config.json` tại `data/raw/extension/models/multilingual-e5-small/`. Trọng số safetensors khoảng 471 MB. [Danh sách tệp của model](https://huggingface.co/intfloat/multilingual-e5-small/tree/main)

Lượt chạy chính dùng Python 3.14.3 và scikit-learn 1.8.0. Nếu chuyển máy và thiếu môi trường, cài Python và các phụ thuộc trong `requirements.txt`. Các thí nghiệm Transformer cần thư viện riêng khi triển khai. [Python 3.14.3](https://www.python.org/downloads/release/python-3143/)

Trên máy hiện tại, bộ đọc Parquet dùng Node 22.12 và mã nguồn Hyparquet 1.32.0 đã xác minh ở `artifacts/deps/hyparquet/`. Trên máy mới có thể cài bộ đọc Python bằng `.\.venv\Scripts\python.exe -m pip install pyarrow==26.0.1`. [Hyparquet](https://github.com/hyparam/hyparquet/tree/a32933592707c833780f9cdacc2529c3b68a41d0) · [PyArrow 26.0.1](https://pypi.org/project/pyarrow/26.0.1/)

## 4. Ai đã chạy và chạy ở đâu

Tôi đã chạy lệnh huấn luyện trong chính thư mục dự án bằng `.venv\Scripts\python.exe` trên CPU Windows. Đầu vào đọc từ `data/raw/`, cấu hình đọc từ `data/datasets.json` và đầu ra lưu vào `artifacts/`. Trình duyệt chỉ mở giao diện chat. Khi gửi một tin nhắn, Flask nạp model đã lưu và dự đoán trên dữ kiện được nhận diện.

Bạn có thể dùng model đã lưu để trình diễn ngay. Tự chạy lại một lượt giúp bạn nắm các dòng log, cách chọn mô hình và các tệp sẽ mở khi thầy hỏi.

## 5. Tự chạy một lượt và giữ bằng chứng

Mở PowerShell trong VS Code. Thực hiện kiểm tra môi trường.

```powershell
Set-Location -LiteralPath 'D:\NCTU\AI\medical_expert_system'
.\.venv\Scripts\python.exe -V
.\.venv\Scripts\python.exe -B train.py --check-setup
```

Tìm `software_ready: true` và `ready_to_train_diagnosis: true`. Lệnh trên kiểm tra phiên bản thư viện và sự có mặt của tệp. Khi bắt đầu huấn luyện, chương trình mới đọc nội dung và xác minh mã SHA-256.

Nếu thiếu `.venv` trên một máy mới đã cài Python 3.14, tạo môi trường và cài phụ thuộc trước.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chạy lại ma trận và lưu log vào một thư mục có thời gian của lượt chạy.

```powershell
$run = Join-Path 'artifacts' ('replay-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
.\.venv\Scripts\python.exe -B -u train.py --train-all --output-dir $run 2>&1 |
    Tee-Object -FilePath (Join-Path $run 'train.log')
if ($LASTEXITCODE -ne 0) { throw 'Huấn luyện chưa hoàn thành. Xem train.log.' }
Import-Csv (Join-Path $run 'experiments.csv') |
    Format-Table dataset, model, validation_macro_f1, test_macro_f1, selected
```

Lượt thành công in `completed_combinations: 21` và đường dẫn `extensions/extensions.json`. Với `--output-dir`, kết quả và model của lượt đó nằm trong thư mục vừa tạo. Lệnh bỏ tham số này ghi vào `artifacts/` và cập nhật các model mặc định mà demo đọc.

Dùng `--train-diagnosis` cho riêng ma trận dự đoán bệnh hoặc `--train-extensions` cho riêng phần mở rộng. Lệnh `python train.py` đứng riêng phục vụ hai mô hình trạng thái triệu chứng từ giai đoạn trước.

## 6. Lần theo một tổ hợp để giải thích

| Bước | Việc chương trình thực hiện | Mở mã ở đâu |
|---|---|---|
| 1 | Đọc danh mục, nguồn và hàm xử lý tương ứng. Kiểm tra tệp và mã SHA-256. | `train.py` và hàm `load_dataset()` trong `diagnosis_data.py` |
| 2 | Biến mỗi ca thành đặc trưng và nhãn. Chia đúng theo bộ. DDXPlus giữ train, validation và test chính thức. Hai bộ UCI chia theo nhóm dòng có cùng đặc trưng để nhóm lặp nằm cùng fold. | `read_ddxplus()`, `read_diabetes()`, `read_acute()` và `grouped_folds()` |
| 3 | Mã hóa đặc trưng và học trọng số hoặc cấu trúc cây. Lệnh thực sự huấn luyện là `pipeline.fit(x, y)`. | `fit_variant()` trong `diagnosis_training.py` |
| 4 | Thử hai cấu hình mỗi họ, chọn theo Macro-F1 validation. Sau đó đánh giá trên test DDXPlus hoặc dự đoán ngoài fold của UCI. | `choose_variant()`, `run_ddx()`, `run_grouped()` |
| 5 | Lưu bảng 21 kết quả và ba model được chọn. Khi dùng chat, mô hình DDXPlus trả thứ hạng từ các dấu hiệu đã ghi nhận. | `run_study()` trong `diagnosis_training.py` và `assess_with_model()` trong `diagnosis.py` |

Có thể dùng dòng đầu của UCI Acute Inflammations làm ví dụ khi giải thích. Dòng bắt đầu với nhiệt độ `35,5`, tiếp theo là năm cột có/không và cuối cùng là hai nhãn `no, no`. Sáu cột đầu tạo đầu vào `X`. Hai cột cuối tạo nhãn `y`. Dòng này thuộc dữ liệu do chuyên gia tạo để đánh giá bài toán, còn thứ tự cột nằm trong `diagnosis.names`.

Với Early Stage Diabetes, ExtraTrees được chọn vì Macro-F1 validation trung bình 0,9330 là cao nhất. Macro-F1 ngoài fold của ExtraTrees là 0,8951 và của Random Forest là 0,9002. Cột `selected` phản ánh tiêu chí chọn theo validation.

## 7. Bằng chứng để mở khi bảo vệ

| Minh chứng | Tệp hoặc màn hình nên mở |
|---|---|
| Nguồn và đúng tệp đã dùng | `data/datasets.json`, thư mục `data/raw/` và phần `audit.input_sha256` trong JSON kết quả. |
| Huấn luyện thực tế | `train.log`. Mở đoạn xác minh ba bộ, các dòng `[result]`, `[saved]` và dòng hoàn thành 21 tổ hợp. |
| Chỉ số và chọn mô hình | `experiments.csv`. Lọc mỗi bộ để thấy đủ bảy dòng, cột validation, cột đánh giá và cột `selected`. |
| Tái lập và phân tích sai | `experiments.json`. Mục `run` lưu thời gian UTC, CPU Windows và mã băm của mã nguồn, cấu hình và phụ thuộc. Mục `datasets` lưu thông tin chia dữ liệu, tham số, điểm, ma trận nhầm lẫn và ví dụ sai. |
| Tệp model | Ba tệp `*_best.joblib` trong thư mục lượt chạy. Đối chiếu tên tệp và `selected_model` trong báo cáo. |
| Thực nghiệm mở rộng | `extensions/extensions.json`, `vietmed_ner.joblib`, `medquad_retrieval.joblib` và `medquad_references.json` trong `extensions/`. |
| Demo và tiếng Việt | Mở `start.cmd`, vào [Y-AI](http://127.0.0.1:10000) và thử bổ sung hoặc sửa triệu chứng. Xem [kịch bản bảo vệ](BAO_VE_DNC.md). |

Mở [train.log](../artifacts/train.log), [experiments.csv](../artifacts/experiments.csv) và [extensions.json](../artifacts/extensions/extensions.json) để xem lượt hiện hành. Lượt tái lập 15 tổ hợp ban đầu được lưu riêng ở `artifacts/replay-20261107-224153/`. Khi chụp bằng chứng cho lần bạn tự chạy, dùng cùng một thư mục lượt chạy cho log, bảng kết quả và tệp model.

Thử trực tiếp mô hình VietMed-NER từ terminal.

```powershell
.\.venv\Scripts\python.exe -B train.py --ner-text 'Tôi bị ho và sốt từ hôm qua.'
```

Ở ví dụ này, model tìm được “sốt” và “hôm qua”, bỏ sót “ho”. Chat dùng bộ xử lý trạng thái triệu chứng riêng. Thử câu “Cúm là gì?” trong demo để xem nguồn MedlinePlus được đối chiếu từ MedQuAD.

## 8. Tiêu chí mở rộng để chat tốt hơn

- Ưu tiên thử các đoạn hội thoại chỉ có một đến ba triệu chứng. Bernoulli Naive Bayes đạt Macro-F1 0,9953 với đầu vào đầy đủ và 0,3199 khi giữ tối đa ba triệu chứng đã ánh xạ. Trên cùng phép thử, Logistic Regression đạt 0,5536 và ExtraTrees đạt 0,4940. Một lần đổi model cho chat cần đánh giá riêng các điều kiện hiển thị và câu hội thoại độc lập.
- Đánh giá VietMed-NER ở mức cụm từ y tế. Sau bước tìm cụm từ, bộ ánh xạ xác định mã triệu chứng và lớp hội thoại xử lý phủ định, người được nhắc đến và dấu hiệu đã hết. So sánh độ đúng của mã và trạng thái trên tập câu tiếng Việt độc lập.
- Đánh giá truy xuất trên câu hỏi có tài liệu phù hợp đã đánh dấu. Dùng TF-IDF làm mốc rồi đối chiếu với embedding, kiểm tra đoạn trích và liên kết nguồn trước khi tích hợp vào chat.
- Trình bày ma trận phân loại, nhận diện tiếng Việt và truy xuất theo các bảng riêng. Khi bổ sung bộ phân loại thứ tư, xác định nhãn ca, giấy phép và phép chia trước khi huấn luyện đủ các họ trên bộ đó.

Xem thiết kế và kết quả hiện hành trong [KE_HOACH_C.md](KE_HOACH_C.md) và [báo cáo Đồ án 2](Bao_cao_Do_an_2_Y_AI.md#410-kết-quả-mở-rộng-phương-án-c).
