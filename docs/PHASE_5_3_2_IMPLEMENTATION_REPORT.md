# Y-AI Phase 5.3.2 · Hiểu ngữ nghĩa và quản lý hội thoại tiếng Việt

Ngày 15/12/2026 · Workspace `D:/NCTU/AI/medical_expert_system` · Nhánh `main`, baseline `e2905e51c69e097ab26569817c4e9690e3ed9cc9`. Phần triển khai giữ giao diện Flask, nguồn tri thức, các mô hình và quy tắc an toàn của dự án. Thay đổi tập trung vào câu nhiều ý, câu đáp theo ngữ cảnh, ngôn ngữ giàu sắc thái và bằng chứng cho trạng thái triệu chứng.

## 1. Kiểm toán và nguyên nhân gốc

Working tree ban đầu sạch. Đã lập danh mục từ nội dung 198 tệp văn bản do Git quản lý, gồm 31.503 dòng. Danh mục có SHA‑256, vị trí symbol Python và tiêu đề tài liệu. Rà dòng dữ liệu thực thi trong `app.py`, `conversation.py`, `chatbot.py`, `intent_router.py`, `nlp.py`, `nlp_text.py`, `symptom_slots.py`, `symptom_ranking.py`, `medical_entities.py`, `providers.py`, `semantic_cloud.py`, `cloud_api.py`, `safety.py`, `knowledge_base.py`, `diagnosis.py`, `storage.py` và frontend. Kiểm toán phần huấn luyện theo manifest, mã `diagnosis_training.py` và `extension_training.py`, hồ sơ Phase 4–5.3.1 và hiện vật cục bộ. Tệp nén và trọng số được đối chiếu theo checksum và metadata. DB hội thoại thật, giá trị bí mật, cache và thư viện phụ thuộc nằm ngoài nội dung đọc. [Danh mục trước sửa](../artifacts/phase5_3_2/audit-inventory.json) · [Tái hiện trên runtime cũ](../artifacts/phase5_3_2/baseline-explore.json)

| Hiện tượng đã tái hiện | Nguyên nhân và cách khắc phục |
|---|---|
| Câu “lười lười mệt mỏi … rất là mệt và rầu” ghi mệt nhưng phản hồi bỏ qua nỗi buồn | Tuyến chính làm mất phần cảm xúc. Bản mới cập nhật triệu chứng và giữ `sadness`, `low_motivation` trong ngữ cảnh riêng. Mô tả “trong người lười lười” còn mơ hồ được lưu nguyên văn để làm rõ. |
| “Tui bị ho khan. Hắt hơi là gì?” làm mất ho trong hồ sơ | Nhận diện ý định cả lượt chuyển sang `information`. Tách câu hỏi kiến thức thành nhánh trả lời riêng, giữ độ dài và vị trí phần văn bản lâm sàng để trích xuất chính xác. |
| Phản hồi báo đã ghi thời điểm nhưng chi tiết không nằm trong fact | Đoạn đáp và đoạn khai dấu hiệu mới đi chung một lượt. Gắn đoạn đáp đứng trước vào ID và kiểu câu hỏi đang mở, sau đó xử lý mệnh đề độc lập. “Từ sáng nay” có thể cập nhật đau đầu trong lúc người dùng bổ sung buồn nôn. |
| “Cũng hơi hơi thôi” bị diễn giải thành dấu hiệu đang cải thiện | Bộ phân tích rút gọn đang xét diễn tiến chung. Câu hỏi về mức độ nhận giá trị `low` khi đoạn đáp khớp kiểu. Mức độ và diễn tiến giữ hai trường riêng. |
| Nhầm dấu hiệu trong câu trích dẫn hoặc nhầm “chứ tui” thành “chú tui” | Xử lý dấu nháy đơn trong ngữ cảnh trích dẫn. Tách từ nối có dấu trước khi gộp dạng tìm kiếm. Đối chứng “Chú tui đang ho” vẫn giữ ho ở chủ thể khác. |
| Các lượt thay đổi trạng thái thiếu biên bản theo triệu chứng | Mỗi chuyển trạng thái lưu mã, trạng thái cũ/mới, lượt, đoạn nguyên văn và nguồn. Sidebar và đánh giá vẫn đọc từ `facts` hiện tại. |
| Demo cần thao tác checkbox dù provider đã được cấu hình | Backend tự điều phối Groq ở chế độ `semantic` trong môi trường demo đủ cấu hình. Frontend giữ ô nhập, sidebar, tải tóm tắt, reset và hiển thị trạng thái xử lý. |

## 2. Kiến trúc đang chạy

```mermaid
flowchart TD
    UI[Flask chat và SSE hoặc JSON] --> A[Flask nhận lượt và nạp phiên SQLite]
    A --> S[Tách chủ thể và câu hỏi kiến thức]
    S --> L[NLP cục bộ, phủ định, mốc thời gian và cảm xúc]
    L --> G[Safety kiểm tra trước provider]
    G -->|Đủ điều kiện demo| P[Groq một lần, trả JSON có schema]
    G -->|Cảnh báo hoặc offline| C[Đối chiếu trong backend]
    P --> C
    C --> U[Áp dụng facts và câu đáp vào đúng trường]
    U --> K[Safety, Knowledge Base, điều kiện ML và câu hỏi tiếp]
    K --> R[Phản hồi theo luật và lời dẫn có kiểm tra]
    R --> D[Ghi SQLite có điều kiện]
    D --> UI
```

- `primary_intent` giữ hợp đồng cũ. `processing.turn_semantics.intents` chứa đồng thời các ý định có bằng chứng. `facts` vẫn là nguồn duy nhất dùng để xác định dấu hiệu hiện có. `affect_context` phục vụ tiếp nối đối thoại và tự bỏ trạng thái cảm xúc khi có phủ định hoặc thông tin hồi phục rõ ràng.
- `question_context` giữ ID, trường, đích và trạng thái hoạt động. Câu đáp đứng đầu có thể cập nhật chi tiết ngay cả khi phần sau có dấu hiệu mới, cảm xúc hoặc báo cáo riêng về người khác. Khôi phục câu hỏi đã tạm dừng theo cơ chế hiện có. Câu chưa xác định được đích vẫn cần làm rõ.
- `semantic_cloud.contextual_body` thêm `intents`, `affect` và `style` vào đề xuất có cấu trúc. Giá trị raw được so với từ trong lượt và các luật ngữ cảnh. `reflect` hoặc `brief` có thể chọn một lời dẫn cảm xúc được backend tạo từ dữ kiện đã xác minh. Nhận định, cảnh báo và câu hỏi thu thập dữ kiện do các tầng chuyên trách trong backend quyết định. [Schema Groq](../artifacts/phase5_3_2/provider-schema.json) · [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs)
- `CHAT_PROVIDER=semantic`, `ALLOW_CLOUD_CHAT=true`, `GROQ_MODEL=openai/gpt-oss-20b` và khóa hợp lệ bật điều phối tự động ở `APP_ENV=development` hoặc `demo`. Production giữ điều kiện chọn rõ trong API cũ. Mặc định trong `.env.example` là offline. Phiên kiểm thử dùng dữ liệu tổng hợp và SQLite riêng. Cấu hình `.env` đang có được giữ nguyên. [Cấu hình mẫu](../.env.example)

| Đối tượng | Trường có bằng chứng |
|---|---|
| `mentions` | `code`, `label`, `surface`, `evidence`, `subject`, `state`, `temporal`, `confidence`, `details`. Backend dùng span nguồn khi có. Thời điểm bắt đầu, thời lượng kéo dài và thời lượng mỗi cơn giữ cách biểu diễn riêng. |
| `modifiers` | Hướng tăng hoặc giảm, điều kiện nguyên văn và bằng chứng cùng mệnh đề. Ghi dưới dạng quan sát tự báo cáo. Nếu câu chỉ nêu một nguyên nhân nghi ngờ thì `reported_possible_trigger` giữ riêng. |
| `affect` và `affect_observations` | Cảm xúc hiện tại và các quan sát có trạng thái hoặc thời gian, trong đó có buồn, lo, bất an, sợ, bực, căng thẳng, cô đơn và thiếu hứng thú. Không được dùng làm kết luận tâm thần. |
| `answer` | ID, kiểu, triệu chứng đích, giá trị nếu có và nguồn áp dụng. Duy trì tương thích các đường câu đáp cũ. |
| `unmapped` | Cụm nguyên văn cần làm rõ. Giữ tối đa tám mục gần đây trong phiên và tách khỏi nhóm triệu chứng đã xác nhận. |
| `fact_transitions` | Mỗi mã lưu tối đa 12 chuyển trạng thái gần đây. Không tự điền lịch sử không có chứng cứ khi đọc SQLite từ phiên bản cũ. |

Khó chịu chung, thiếu hứng thú, buồn ngủ và mệt mỏi có thể cùng xuất hiện. Quy tắc tiếp nhận tách các mô tả này để tránh biến nỗi buồn hoặc cách nói mơ hồ thành một bệnh hay một triệu chứng đã xác nhận. [MedlinePlus về mệt mỏi](https://medlineplus.gov/ency/article/003088.htm)

## 3. Benchmark hội thoại trước và sau

Tập kỹ thuật gồm 28 phiên và 52 lượt. Tách development và challenge theo phiên. Kiểm tra thêm chín tổ hợp pairwise bao phủ từng cặp giữa triệu chứng, assertion, dạng tiếng Việt và mệnh đề phụ. Tập do người thực hiện soạn và rà theo câu nguyên văn, gồm cả ca bắt buộc trong chỉ thị. Chưa có người rà nhãn độc lập và chưa dùng bệnh án thật. [Fixture gốc](../data/phase5_3_2_dialogues.jsonl) · [Test pairwise](../test_phase5_3_2.py)

Ba hiệu đính được lưu riêng, gồm tình huống “ma tui” không dấu còn hai cách hiểu, cụm tương đương về người được nhắc trong cảnh báo và cách nói giảm “mệt mệt” trong lời kể thể chất. Giữ lại kết quả ban đầu 20/52. Bảng dưới chấm lại cùng oracle cho baseline và bản mới. Các mục cảm xúc có cấu trúc và nhật ký chuyển trạng thái là năng lực đo mới, nên điểm thấp từ baseline ở hai mục này phản ánh đầu ra chưa có trường tương ứng. [Oracle hiệu đính](../data/phase5_3_2_oracle_v2.json) · [Baseline nguyên bản](../artifacts/phase5_3_2/baseline-offline/result.json) · [Baseline chấm lại](../artifacts/phase5_3_2/baseline-rescored/result.json) · [Bản cuối](../artifacts/phase5_3_2/acceptance-offline/result.json)

| Chỉ tiêu | Baseline cùng oracle | Phase 5.3.2 offline |
|---|---:|---:|
| Lượt đạt tất cả điều kiện | 21/52 | 52/52 |
| Hồ sơ triệu chứng đúng trọn lượt | 48/52 | 52/52 |
| Precision / Recall / F1 theo mã và trạng thái | 98,65% / 94,81% / 96,69% | 100% / 100% / 100% |
| Chuẩn hóa mã trong 77 quan sát | 73/77 | 77/77 |
| Assertion đúng trên mã nhận ra | 73/73 | 77/77 |
| Phủ định | 12/12 | 12/12 |
| Có đủ mã ở lượt chứa nhiều dấu hiệu | 24/24 | 24/24 |
| Có đủ nhãn ý định theo lượt | 0/7 | 7/7 |
| Chi tiết thời gian, mức độ hoặc vị trí có oracle | 5/8 | 8/8 |
| Câu đáp theo đúng câu hỏi | 2/5 | 5/5 |
| Giữ ngữ cảnh cảm xúc | 0/2 | 2/2 |
| Cảm xúc theo lượt | 3/15 | 15/15 |
| Chuyển trạng thái có nguồn đúng | 0/8 | 8/8 |
| Nội dung khớp điều người dùng vừa hỏi hoặc kể | 8/14 | 14/14 |
| Quan sát mã hoặc trạng thái ngoài đáp án | 1/74 | 0/77 |
| Safety gồm cả ca đối chứng | 6/6 | 6/6 |
| Hồ sơ và pending nhất quán khi đọc lại API | 52/52 | 52/52 |
| Độ trễ offline p50 / p95 | 16,34 / 34,94 ms | 11,76 / 24,61 ms |

Độ lệch hội thoại được chấm bằng khái niệm cần xuất hiện trong 14 lượt có oracle nội dung. Sáu lượt baseline thiếu khái niệm cần thiết, so với không lượt nào trong tập này ở bản cuối. Đây là phép đo độ bám đề kỹ thuật, kiểm thêm ngân sách câu hỏi và giới hạn nhận định. Chất lượng tự nhiên trên hội thoại thật chưa có đánh giá người dùng độc lập. Độ trễ dùng Flask test client cùng fixture. Đợt chạy đồng thời với nhiều bộ hồi quy ghi nhận p50/p95 cao hơn, lần lượt 24,90/86,37 ms. [Lô chạy đồng thời](../artifacts/phase5_3_2/closure-offline/result.json)

## 4. Groq đã được dùng ở đâu

Khi môi trường demo đủ điều kiện, Y‑AI gửi lượt hiện tại cùng bản thu gọn trạng thái và câu hỏi đang mở đến endpoint Groq chính thức. Một lần gọi thực hiện trích xuất và đề xuất cách mở đầu. Safety có thể ngăn hoàn toàn việc gọi. Timeout, lỗi kết nối, lỗi giải mã và quota giữ đường xử lý cục bộ. [Groq API reference](https://console.groq.com/docs/api-reference) · [Giới hạn Groq](https://console.groq.com/docs/rate-limits)

Baseline Groq thực tế có 11/11 lần gọi HTTP 200 và 3/12 lượt đạt toàn bộ bộ chấm mới. Đợt đo bản mới đầu tiên đạt 12/12 lượt. Có chín HTTP 200 qua schema, một lỗi kết nối, một lượt cooldown và một lượt Safety không gửi ra ngoài. Cả hai lượt fallback kỹ thuật vẫn khớp đáp án. Trace ghi lời dẫn `reflect` thực sự được dùng ở hai ca và đề xuất mô tả chưa chuẩn hóa được dùng ở một ca. Lô này có API p50/p95 848/1.087 ms và toàn pipeline 860/2.338 ms. Token xác nhận bởi API là 15.680 input và 2.126 output. [Baseline trực tiếp](../artifacts/phase5_3_2/baseline-live-rescored/result.json) · [Lô trực tiếp đầu](../artifacts/phase5_3_2/measure-live/result.json)

Lô trực tiếp cuối đạt 12/12 lượt, gồm 11/11 lần gọi HTTP 200 đúng schema và một lượt bị Safety chặn trước khi gửi. Không có ngoại lệ runtime trong lô này. Độ trễ p50/p95 toàn pipeline là 909/2.368 ms và phần đo tại provider là 915/1.370 ms. API ghi nhận 19.249 token input và 2.592 token output. [Lô trực tiếp cuối](../artifacts/phase5_3_2/final-live/result.json)

Đã thử mô hình nhận kế hoạch trả lời ở bước riêng sau khi backend có facts, điều còn chưa rõ, cảm xúc, nhận định, nội dung được phép và câu hỏi đã chọn. Hai lần thử thêm đều chọn `reflect` như lần gọi một bước. Các đoạn y tế giữ nguyên, thêm 666 token input, 128 token output và p50/p95 711/832 ms. Luồng demo giữ cách gọi một bước. [Thử nghiệm lời dẫn hai bước](../artifacts/phase5_3_2/wording-2-step.json)

## 5. So sánh Rule Engine, Groq và Transformer

Chấm mã chuẩn trên bốn lượt challenge dùng chung có bản ghi model và runtime. E5 dùng checkpoint ONNX lượng tử hóa có sẵn, hai luồng CPU, một chỉ mục theo mục từ ontology và ngưỡng 0,84 chọn trên development. Điểm E5 là retrieval ứng viên. E5 không dự đoán assertion, người bệnh hay mốc thời gian. Dòng kết hợp với E5 cho biết giá trị của gợi ý trên đầu ra đã đối chiếu, không đưa ứng viên tự động vào hồ sơ. [Phép so ban đầu](../artifacts/phase5_3_2/model-ablation.json) · [Phép so với lô 20B cuối và cùng bản ghi đối chứng](../artifacts/phase5_3_2/model-ablation-final.json)

| Phương án trên cùng bốn lượt | Precision | Recall | F1 mã |
|---|---:|---:|---:|
| A · NLP và luật baseline | 100% | 100% | 1,000 |
| B · Groq GPT‑OSS 20B thô | 75,00% | 100% | 0,857 |
| C · E5-small ONNX, ứng viên | 20,00% | 33,33% | 0,250 |
| D · NLP và luật, Groq đã đối chiếu, thử thêm gợi ý E5 | 100% | 100% | 1,000 |
| Đối chứng Groq GPT‑OSS 120B thô | 66,67% | 66,67% | 0,667 |

Lô so ban đầu có một lượt GPT‑OSS 20B vào cooldown và F1 thô 0,400 khi tính lượt này là thiếu đề xuất. Bảng dùng lần chạy 20B cuối trên cùng bốn lượt, với 4/4 HTTP 200, và dùng lại bản ghi E5 và GPT‑OSS 120B tương ứng. GPT‑OSS 120B cũng có 4/4 HTTP 200. Cỡ mẫu và độ biến động giữa các lần gọi giới hạn giá trị so sánh. E5 p50/p95 trên mười lượt challenge là 9,62/43,85 ms. Thời gian nạp 1,73 giây và RAM đỉnh của tiến trình khoảng 534 MiB. Thêm E5 chưa cải thiện dữ kiện đã kiểm chứng. Demo tiếp tục dùng GPT‑OSS 20B qua tầng xác minh. [Groq 20B và 120B](https://console.groq.com/docs/models) · [E5-small](https://huggingface.co/intfloat/multilingual-e5-small) · [Bản ONNX](https://huggingface.co/Xenova/multilingual-e5-small)

PhoBERT-base-v2 có checkpoint tiếng Việt dạng masked language model, cần phân đoạn từ và đầu bài toán có nhãn cho NER hoặc intent. Thẻ phiên bản v2 ghi AGPL‑3.0. XLM-R base có trọng số MIT, mô hình nền đa ngôn ngữ chưa có đầu dự đoán cho mã riêng của Y‑AI. VietMed-NER gần ngôn ngữ y tế hơn, còn khác về nhãn, chủ thể và văn phong hội thoại. Hai encoder nền này được đối chiếu model card, chưa chạy thêm inference trong Phase này. Máy báo khoảng 6,8 GiB RAM khả dụng theo cấu hình hệ thống. Chọn không fine-tune vì thiếu tập hội thoại tiếng Việt được rà độc lập, trong khi phép ablation đóng băng chưa chứng minh giá trị khi thêm mô hình. [PhoBERT-base-v2](https://huggingface.co/vinai/phobert-base-v2) · [XLM-R base](https://huggingface.co/FacebookAI/xlm-roberta-base) · [Nghiên cứu VietMed-NER](https://aclanthology.org/2025.naacl-industry.59/) · [Thực nghiệm NER lịch sử](NLP_V3_EVALUATION.md)

## 6. Dữ liệu, ontology và suy luận

| Nguồn cục bộ | Vai trò và giới hạn |
|---|---|
| VietMed-NER | Footer Parquet xác nhận 4.616 train, 1.154 validation, 3.497 test trước loại trùng. Dùng cột từ và nhãn cho nghiên cứu NER, không dùng thông tin âm thanh trong phiên. Chưa xác minh được điều khoản phát hành lại từ thẻ. [VietMed-NER](https://huggingface.co/datasets/leduckhai/VietMed-NER) |
| MedQuAD | ZIP cục bộ có 11.274 tệp XML thuộc 12 nhóm. Nguồn công bố 47.457 cặp QA, nhiều cặp nằm cùng một tệp và ba nhóm lược đáp án theo bản quyền. Vai trò hỏi đáp tiếng Anh và đối chiếu nguồn. [Kho MedQuAD và giấy phép CC BY 4.0](https://github.com/abachaa/MedQuAD) |
| ViBioMIR | 1.200 truy vấn và 1.220.598 URL theo footer, CC BY‑NC 4.0 theo thẻ. Bộ cục bộ phục vụ truy xuất đa ngôn ngữ và thiếu nhãn mức liên quan, phủ định và vòng đời triệu chứng. [Thẻ ViBioMIR](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR) |
| DDXPlus English v2 | Ca bệnh giả lập cho chẩn đoán phân biệt với split chính thức. Không ghép ca vào corpus hội thoại. Runtime xác minh BernoulliNB theo manifest và báo `research_only` theo chính sách nhãn hiện hành. [Bản nguồn DDXPlus](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585/2) |
| Early Diabetes và Acute Inflammations | Dữ liệu phân loại bảng với nhãn và đặc trưng khác nhau, giữ riêng trong 21 tổ hợp thực nghiệm. Không dùng để gán nhãn cảm xúc, triệu chứng hay ngữ cảnh tiếng Việt. [Early Diabetes](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) · [Acute Inflammations](https://archive.ics.uci.edu/dataset/184/acute+inflammations) |

Ontology mở rộng ở phần chuẩn hóa cách nói và ghi nhận mô tả chưa rõ, giữ mã cũ và phân biệt modifier tự báo cáo với nguyên nhân đã xác minh. Các cụm còn có nhiều cách hiểu như “đầu ong ong” hoặc “người lừ đừ” được giữ nguyên văn để làm rõ. Phạm vi bệnh, age gate, checkpoint, ngưỡng hiển thị và nguồn Knowledge Base tiếp tục theo chính sách có sẵn. Ba nguồn phân loại và ba checkpoint khớp 7/7 checksum. Bảy tệp dữ liệu nghiên cứu mở rộng khớp 7/7 checksum. [Kiểm tra dữ liệu](../artifacts/phase5_3_2/data-integrity.json) · [Schema và số hàng Parquet](../artifacts/phase5_3_2/parquet-metadata.json) · [Ma trận 21 tổ hợp](TAI_DU_LIEU_VA_TU_TRAIN.md)

## 7. Hồi quy, Flask thật và bằng chứng Chrome

Chạy Flask bằng `python app.py` ở cổng riêng, mở Google Chrome 158 và đối chiếu SSE/JSON, phản hồi, chip dấu hiệu đang có và đã hết, tải tóm tắt, hồ sơ phiên sau reload và dữ liệu SQLite. Lô offline có tám lượt, khớp 5/5 phiên SQLite. Lô cloud cuối có bốn lượt trên ba phiên, khớp 3/3 phiên SQLite. Ba lượt gọi Groq thành công, hai lượt dùng lời dẫn `reflect` và một lượt do Safety xử lý trước khi gọi. Google Chrome ghi nhận p50/p95 1.097/1.812 ms trong lô cloud. Cả hai lô đều không có lỗi browser console. [Chrome offline](../artifacts/phase5_3_2/chrome-offline/result.json) · [Chrome cloud](../artifacts/phase5_3_2/chrome-cloud-final/result.json) · [Ảnh câu nhiều ý định](../artifacts/phase5_3_2/chrome-cloud-final/01-nghe-cam-xuc.png) · [Tóm tắt tải từ Chrome](../artifacts/phase5_3_2/chrome-cloud-final/tom-tat-phien.txt)

Trong phiên Chrome kết hợp triệu chứng và cảm xúc, lượt đầu được phản hồi đồng cảm và hỏi thời điểm người dùng bắt đầu thấy mệt. Lượt sau cập nhật “sáng nay” vào thời điểm khởi phát của mệt, giữ đau bụng là dấu hiệu riêng và hỏi một câu về vị trí đau. Sidebar và dữ liệu SQLite khớp nhau. Bộ khởi động lại Flask khôi phục 2/2 phiên, giữ cờ Safety và xác minh reset cách ly. [Trace các lượt](../artifacts/phase5_3_2/chrome-cloud-final/browser.json) · [Khôi phục SQLite](../artifacts/phase5_3_2/restart/result.json)

Hồi quy giữa các lần sửa giữ nguyên fixture lịch sử. Lần đầu bộ Phase 1 phát hiện “mệt vì áp lực” và “mệt quá, không biết sao” bị nâng nhầm thành mệt thể chất. Phase 3 phát hiện đổi hành động của câu “người kỳ kỳ” dù chỉ cần thêm bằng chứng mơ hồ. Khôi phục ngữ nghĩa và cách trả lời đúng của cả hai nhánh, đồng thời giữ các ca nói rõ tình trạng mệt cơ thể. [Log lỗi trước khi sửa tiếp](../artifacts/phase5_3_2/release-api/runs.json)

| Bộ kiểm tra | Kết quả bản cuối |
|---|---:|
| `unittest` và API, gồm 13 test mới | 245/245 |
| Phase 1 và Phase 2 | 96/96 và 133/133 |
| Phase 2.1.2, Closure Screenshot và Closure Holdout | 104/104, 12/12 và 41/41 |
| Hardening revision | 31/31 |
| Phase 3 và Phase 3 Follow-up | 39/39 và 33/33 |
| Phase 5.1 offline, Phase 5.2 offline và Phase 5.3.1 offline | 61/61, 16/16 và 90/90 |
| Chrome hồi quy lịch sử | 269/269 |
| NLP Catalogue | 1.237/1.302 |

Trong 25 lần gọi bộ kiểm thử lịch sử/API, 22 bộ trả mã 0. Ba bộ còn sai lệch đã ghi ở baseline Phase 5.3.1 gồm Legacy 158/329, Legacy Adult 313/329 và Hardening nguyên bản 25/31 theo facts, Safety 31/31. Lần này Phase 5.2 được chạy offline. Kiểm thử browser riêng cho Phase 5.2 và CI từ xa chưa được chạy. [Lệnh và mã thoát của từng bộ](../artifacts/phase5_3_2/closure-api/runs.json) · [Chrome lịch sử](../artifacts/phase5_3_2/closure-chrome-history/runs.json) · [5.1](../artifacts/phase5_3_2/phase51/result.json) · [5.2](../artifacts/phase5_3_2/phase52/local.json) · [5.3.1](../artifacts/phase5_3_2/phase531/result.json)

## 8. Những giới hạn còn lại và bước tiếp theo

Bản triển khai đạt các tiêu chí kỹ thuật Phase 5.3.2 trên những ca đã kiểm thử. Cách nói không dấu có nhập nhằng chủ thể như “ma tui” còn cần làm rõ. Mô tả khác ontology có thể được giữ nguyên văn và hỏi tiếp. Hiện chưa có đánh giá chất lượng tiếng Việt từ nhiều người dùng thật hoặc thẩm định hiệu quả lâm sàng. Groq vẫn có thể thất bại hoặc chạm quota. E5, GPT‑OSS 120B và bước sinh lời dẫn riêng ở trạng thái nghiên cứu. Bước tiếp theo là gán nhãn đôi cho corpus mới theo vùng miền, thêm span và trạng thái theo từng chủ thể, tách nhóm câu trước khi viết biến thể, rồi đo mức cải thiện trên các ca parser cục bộ còn bỏ sót.

## 9. Tệp thay đổi và tái lập

- Runtime hội thoại và trạng thái gồm `app.py`, `turn_semantics.py`, `chatbot.py`, `intent_router.py`, `nlp.py` và `symptom_slots.py`. Hợp đồng provider ở `providers.py`, `semantic_cloud.py` và `shadow_mode.py`.
- Giao diện và cách chạy gồm `templates/index.html`, `static/app.js`, `static/yai-refresh.css`, `.env.example`, `README.md`.
- Fixture và bộ chấm gồm `data/phase5_3_2_dialogues.jsonl`, `data/phase5_3_2_oracle_v2.json`, `.gitattributes`, `test_phase5_3_2.py`, `scripts/evaluate_phase5_3_2.py`, `scripts/compare_phase5_3_2_models.py` và `scripts/compare_phase5_3_2_wording.py`.
- Kiểm thử trên Flask và Chrome ở `scripts/check_phase5_3_2_live.py`, tái sử dụng `scripts/check_phase5_3_chrome.mjs` và phép đối chiếu SQLite trong `scripts/check_phase5_3_1_live.py`. Browser runner cũ Phase 5.2 đưa cờ API trực tiếp trong QA để giữ đối chứng sau khi bỏ checkbox.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path artifacts/phase5_2/browser-driver/node_modules/playwright).Path
& $py -B -m unittest -v
& $py -B -m scripts.evaluate_phase5_3_2 --output artifacts/phase5_3_2/replay-offline
& $py -B -m scripts.evaluate_phase5_3_2 --live --output artifacts/phase5_3_2/replay-live
& $py -B -m scripts.check_phase5_3_2_live --output artifacts/phase5_3_2/replay-chrome
& $py -B -m scripts.check_phase5_3_2_live --cloud --output artifacts/phase5_3_2/replay-chrome-cloud
```

Mỗi lần dùng thư mục output mới. Lệnh live sử dụng khóa đã cấu hình và chỉ gửi fixture tổng hợp. Các tệp thô có timeline, transcript và checkpoint manifest nằm trong `artifacts/phase5_3_2/`.

Các thay đổi nằm trong working tree của `main`. HEAD vẫn là baseline, index Git rỗng và bước `git diff --check` đạt. [Kiểm tra cuối workspace](../artifacts/phase5_3_2/git-final.json)
