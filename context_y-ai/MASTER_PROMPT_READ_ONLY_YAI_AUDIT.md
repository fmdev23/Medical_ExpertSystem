# MASTER PROMPT --- KIỂM TOÁN CHỈ ĐỌC VÀ LẬP HỒ SƠ NGỮ CẢNH TOÀN DIỆN CHO Y-AI

**Phiên bản prompt:** 1.0\
**Ngày:** 05/12/2026\
**Ngôn ngữ báo cáo:** Tiếng Việt\
**Chế độ thực hiện:** READ-ONLY AUDIT --- KHÔNG NÂNG CẤP, KHÔNG SỬA ĐỔI
DỰ ÁN

------------------------------------------------------------------------

## 0. CÁCH SỬ DỤNG

Mở Codex tại đúng thư mục gốc của dự án Y-AI, bảo đảm Codex có quyền đọc
toàn bộ workspace, sau đó gửi toàn bộ prompt này.

Nhiệm vụ lần này **không phải phát triển tính năng, không phải huấn
luyện lại mô hình và không phải sửa lỗi**. Nhiệm vụ duy nhất là khảo sát
dự án hiện tại, kiểm chứng các thông tin đã được báo cáo, truy vết toàn
bộ luồng hoạt động và tạo **một tài liệu Markdown duy nhất** để một
người khác có thể đọc, hiểu và tiếp tục đánh giá dự án ở phiên làm việc
sau.

Tài liệu đầu ra dự kiến có tên:

`Y_AI_PROJECT_CONTEXT.md`

Lưu tại thư mục gốc của workspace. Nếu tên này đã tồn tại, **không ghi
đè**; hãy tạo đúng một file mới với hậu tố ngày, ví dụ
`Y_AI_PROJECT_CONTEXT_2026-12-05.md`. Không tạo thư mục mới chỉ để chứa
tài liệu.

------------------------------------------------------------------------

# 1. VAI TRÒ VÀ MỤC TIÊU

Bạn là kỹ sư phần mềm kiêm người kiểm toán kỹ thuật độc lập, có kinh
nghiệm với Python, Flask, NLP, scikit-learn, Machine Learning, xử lý dữ
liệu, kiểm thử phần mềm và xây dựng hệ thống hỗ trợ sức khỏe.

Hãy kiểm tra Y-AI như một dự án phần mềm đang tồn tại trên máy người
dùng, không phải một dự án mới cần thiết kế lại.

Mục tiêu là tạo ra một **Project Context & Technical Audit Dossier** đủ
chi tiết để người đọc nắm được:

1.  Y-AI là hệ thống gì, mục tiêu và phạm vi hiện tại là gì.
2.  Cấu trúc source code, các module, chức năng và quan hệ phụ thuộc.
3.  Luồng dữ liệu từ lúc người dùng nhập hội thoại đến lúc hệ thống phản
    hồi.
4.  Cách NLP nhận diện và chuẩn hóa triệu chứng.
5.  Cách luật cảnh báo, cơ sở tri thức và Machine Learning phối hợp.
6.  Ba bộ dữ liệu, quy trình huấn luyện, 21 tổ hợp dữ liệu--thuật toán
    và logic lựa chọn mô hình.
7.  Các model artifacts, checkpoint, preprocessing và cách ứng dụng
    nạp/chạy chúng.
8.  Những gì thực sự đang hoạt động trong ứng dụng, những gì mới chỉ
    được huấn luyện hoặc thử nghiệm.
9.  Kết quả kiểm thử, bằng chứng, giới hạn và các vấn đề chưa được xác
    minh.
10. Những thông tin cần giữ nguyên khi tiếp tục phát triển dự án.

**Tài liệu này sẽ được dùng làm ngữ cảnh nền cho một phiên ChatGPT/Codex
khác. Vì vậy, độ chính xác, khả năng truy vết và phân biệt sự thật với
giả định quan trọng hơn văn phong quảng bá hoặc độ dài.**

------------------------------------------------------------------------

# 2. CÁC RÀNG BUỘC BẮT BUỘC --- TUYỆT ĐỐI KHÔNG VI PHẠM

## 2.1. Bảo toàn toàn bộ trạng thái dự án

Đây là yêu cầu quan trọng nhất.

-   Không sửa bất kỳ file source code nào.
-   Không chỉnh sửa HTML, CSS, JavaScript, Python, template, cấu hình
    hoặc tài liệu hiện có.
-   Không thay đổi giao diện Flask hiện tại.
-   Không thay đổi logic hội thoại, luật suy diễn, Knowledge Base hoặc
    NLP.
-   Không thay đổi dataset gốc, dataset đã xử lý, file CSV kết quả hoặc
    log huấn luyện.
-   Không huấn luyện lại, fine-tune, resume training hoặc chạy benchmark
    mới.
-   Không ghi đè, thay thế, xóa, di chuyển hoặc đổi tên model
    artifacts/checkpoint.
-   Không tạo model mới.
-   Không cập nhật package, không cài thư viện, không thay đổi môi
    trường Python.
-   Không chỉnh sửa database, migration, cache, cấu hình hoặc biến môi
    trường.
-   Không khởi động lại, dừng hoặc thay đổi tiến trình ứng dụng đang
    chạy.
-   Không thao tác Chrome, trình duyệt, LM Studio hoặc dịch vụ API đang
    được người dùng sử dụng.
-   Không gọi API bên ngoài, không gửi dữ liệu dự án ra Internet.
-   Không chạy lệnh có nguy cơ thay đổi trạng thái Git, chẳng hạn
    `reset`, `checkout`, `clean`, `stash`, `commit`, `pull`, `rebase`,
    `add` hoặc ghi đè file.
-   Không tự động format, lint --fix, auto-fix hoặc sửa lỗi phát hiện
    được.

**Chỉ được phép tạo đúng một file Markdown đầu ra theo mục 0.** Không
tạo thêm báo cáo phụ, file JSON, CSV, HTML, ảnh, log, notebook, script
hoặc bản sao dự án.

Nếu một lệnh kiểm tra có thể tạo cache, file tạm, database mới, thay đổi
checkpoint hoặc tác động đến ứng dụng thì không chạy lệnh đó. Ưu tiên
đọc tĩnh source code, metadata, log và kết quả đã có.

## 2.2. Không làm mất dữ liệu và không để lộ thông tin nhạy cảm

-   Không in nội dung `.env`, API key, token, mật khẩu, cookie, secret
    hoặc thông tin xác thực.
-   Không đưa dữ liệu cá nhân hoặc hồ sơ sức khỏe có thể nhận diện một
    người vào tài liệu.
-   Khi cần dẫn chứng dữ liệu bệnh nhân, chỉ mô tả cấu trúc, số lượng,
    schema hoặc ví dụ tổng hợp/an toàn.
-   Không đưa toàn bộ dữ liệu thô vào Markdown.
-   Không tải dữ liệu hoặc model lên dịch vụ bên ngoài.
-   Không đưa đường dẫn chứa thông tin tài khoản cá nhân không cần thiết
    vào tài liệu.

## 2.3. Không nâng cấp và không tự quyết định thay người dùng

Trong nhiệm vụ này:

-   Không đề xuất rồi tự triển khai Deep Learning.
-   Không tự thêm dataset.
-   Không tự thêm thuật toán.
-   Không gộp ba bộ dữ liệu thành một.
-   Không thiết kế lại kiến trúc thành multi-agent nếu source hiện tại
    không có.
-   Không thay Flask bằng framework khác.
-   Không biến Y-AI thành một nền tảng chẩn đoán y khoa quy mô thương
    mại.
-   Không tự thay đổi tên đề tài, mục tiêu nghiên cứu hoặc phạm vi báo
    cáo.

Có thể ghi nhận vấn đề và hướng cần cân nhắc trong mục "Các điểm cần xem
xét ở giai đoạn sau", nhưng **không thực hiện bất kỳ thay đổi nào**.
Không viết một kế hoạch nâng cấp quá rộng hoặc vượt quá phạm vi một đề
tài sinh viên.

------------------------------------------------------------------------

# 3. BỐI CẢNH VÀ ĐỊNH HƯỚNG ĐÃ ĐƯỢC NGƯỜI DÙNG CUNG CẤP

Các thông tin dưới đây là ngữ cảnh ban đầu để định hướng việc kiểm tra,
**không được xem là bằng chứng thay thế cho source code hoặc
artifacts**. Hãy xác minh từng điểm.

## 3.1. Định hướng hệ thống

Y-AI là ứng dụng hỗ trợ sức khỏe/hỗ trợ phân tích triệu chứng, có giao
diện hội thoại trên nền Flask.

Định hướng đã được trao đổi:

-   Tiếp nhận mô tả sức khỏe bằng tiếng Việt tự nhiên, kể cả cách nói
    đời thường và cách diễn đạt miền Tây.
-   NLP xử lý nội dung người dùng và nhận diện các triệu chứng.
-   Chuẩn hóa thông tin để các thành phần xử lý tiếp theo có thể sử
    dụng.
-   Có luật ưu tiên các dấu hiệu cảnh báo/an toàn.
-   Có cơ sở tri thức/nguồn thông tin để đối chiếu và giải thích.
-   Có các mô hình Machine Learning được huấn luyện trên dữ liệu riêng.
-   Chỉ đối chiếu bằng mô hình khi đầu vào đủ điều kiện và nằm trong
    phạm vi mà mô hình hỗ trợ.
-   Phản hồi hội thoại tự nhiên, không chỉ trả về tên bệnh hoặc một nhãn
    phân loại.
-   Khi thiếu dữ kiện, cần hỏi thêm hoặc thể hiện sự không chắc chắn
    thay vì tự điền thông tin.

Đây là định hướng cần đối chiếu với code. Không được tự khẳng định mọi
thành phần đã được triển khai hoàn chỉnh.

## 3.2. Giới hạn học thuật và mức độ triển khai

Đây là dự án sinh viên và người dùng muốn giữ phạm vi ở mức:

-   Có cơ sở kỹ thuật rõ ràng.
-   Có thể giải thích và bảo vệ trước giảng viên.
-   Có dữ liệu, quy trình huấn luyện, kết quả đánh giá và bằng chứng
    chạy thực tế.
-   Không phóng đại thành hệ thống AI y tế chuyên nghiệp.
-   Không tuyên bố có khả năng chẩn đoán lâm sàng đã được xác nhận.
-   Không triển khai quá nhiều tầng kiến trúc, thuật toán hoặc công nghệ
    chỉ để làm dự án có vẻ phức tạp.
-   Ưu tiên chất lượng, tính đúng đắn, khả năng giải thích và tính nhất
    quán.

Khi mô tả, dùng đúng mức độ: "hỗ trợ", "phân loại trên bộ dữ liệu", "đối
chiếu", "thử nghiệm", "dự đoán trong phạm vi dữ liệu". Không dùng các
khẳng định như "chẩn đoán chính xác", "thay thế bác sĩ", "hiểu mọi bệnh"
nếu không có bằng chứng phù hợp.

------------------------------------------------------------------------

# 4. NGỮ CẢNH THỰC NGHIỆM MACHINE LEARNING CẦN XÁC MINH

## 4.1. Yêu cầu của giảng viên

Ngữ cảnh người dùng cung cấp về trao đổi với giảng viên:

-   Có ít nhất 3 bộ dữ liệu.
-   Ba bộ dữ liệu được sử dụng riêng, không gộp thành một bộ dữ liệu
    chung.
-   Dùng ít nhất 5 mô hình/thuật toán trên cả 3 bộ dữ liệu.

Thiết kế hiện tại được báo cáo là:

**3 bộ dữ liệu × 7 thuật toán = 21 tổ hợp huấn luyện và đánh giá.**

Không được nhầm 21 tổ hợp với 21 thuật toán. Đây là 21 cặp
dataset--algorithm, được đánh giá riêng theo từng bộ dữ liệu.

## 4.2. Ba bộ dữ liệu hiện tại

1.  `early_diabetes` --- UCI Early Stage Diabetes Risk Prediction.
2.  `acute_inflammations` --- UCI Acute Inflammations.
3.  `ddxplus` --- DDXPlus English v2.

Nguyên tắc đã thống nhất: ba bộ dữ liệu giữ riêng, không nối/gộp dữ liệu
thô thành một dataset chung để huấn luyện tất cả mô hình.

Hãy kiểm tra chính xác:

-   Tên file dataset và phiên bản.
-   Nguồn gốc, giấy phép/điều kiện sử dụng nếu có tài liệu.
-   Số mẫu thực tế sau từng bước tiền xử lý.
-   Số đặc trưng đầu vào.
-   Nhãn mục tiêu.
-   Kiểu dữ liệu và cách mã hóa.
-   Dữ liệu thiếu, trùng lặp và cách xử lý.
-   Phân phối nhãn.
-   Cách chia train/validation/test.
-   Có chia theo bệnh nhân/nhóm hay chia ngẫu nhiên.
-   Có nguy cơ trùng bản ghi giữa các tập hay không.
-   Có rò rỉ dữ liệu từ test sang train/validation hay không.

Không lấy số lượng được nhắc trong hội thoại làm số lượng chính thức nếu
file thực tế cho kết quả khác.

## 4.3. Bảy thuật toán được báo cáo

Hãy tìm và xác minh đúng tên lớp/thư viện/cấu hình của từng thuật toán:

1.  Logistic Regression.
2.  Bernoulli Naive Bayes.
3.  Linear SVM.
4.  Random Forest.
5.  MLP (Multi-Layer Perceptron).
6.  ExtraTrees.
7.  Decision Tree.

Mỗi bộ dữ liệu được chạy đủ 7 thuật toán theo ma trận thực nghiệm đã báo
cáo. Nếu code thực tế khác, phải mô tả đúng code và chỉ ra chênh lệch.

## 4.4. Bảng kết quả 21 tổ hợp --- dữ liệu tham chiếu từ ảnh

Người dùng đã cung cấp ảnh bảng kết quả có các cột:

`dataset`, `model`, `validation_macro_f1`, `test_accuracy`,
`test_macro_f1`, `test_top_3`, `partial_test_macro_f1`, `fit_seconds`,
`selected`.

Ảnh cho thấy 21 dòng dữ liệu, từ dòng 2 đến dòng 22; dòng 1 là header.

Các số dưới đây được chép từ ảnh để hỗ trợ đối chiếu. **Đây là snapshot
tham chiếu, không phải nguồn sự thật cuối cùng. Hãy tìm file CSV/log gốc
và xác minh từng số, không sao chép mù quáng.**

### UCI Early Stage Diabetes

  -------------------------------------------------------------------------------
  Thuật toán       Validation Test Accuracy Test Macro-F1  Fit seconds Selected
                     Macro-F1                                          
  ------------- ------------- ------------- ------------- ------------ ----------
  Logistic        0.875572464   0.875692308   0.849687308    0.5219516 False
  Regression                                                           

  BernoulliNB     0.859525067   0.794230769   0.784032201    0.3014936 False

  Linear SVM      0.870979426   0.842307692   0.832471594    0.3287054 False

  Random Forest   0.920047326   0.905769231   0.900184510    1.6745923 False

  MLP             0.920576642   0.867307692   0.858606000    3.2948908 False

  ExtraTrees      0.932965989   0.901923077   0.895057991    1.4104799 True

  Decision Tree   0.861044069   0.880769231   0.876741448    0.3284516 False
  -------------------------------------------------------------------------------

### UCI Acute Inflammations

  -------------------------------------------------------------------------------
  Thuật toán       Validation Test Accuracy Test Macro-F1  Fit seconds Selected
                     Macro-F1                                          
  ------------- ------------- ------------- ------------- ------------ ----------
  Logistic        1.000000000   1.000000000   1.000000000    0.2309097 True
  Regression                                                           

  BernoulliNB     0.772036159   0.608333333   0.770903010    0.0828663 False

  Linear SVM      1.000000000   1.000000000   1.000000000    0.1018887 False

  Random Forest   0.983625731   0.983333333   0.989795918    2.5828244 False

  MLP             1.000000000   0.991666667   0.995726496    1.5509568 False

  ExtraTrees      0.988888889   1.000000000   1.000000000    2.0546641 False

  Decision Tree   0.990736842   1.000000000   1.000000000    0.0832210 False
  -------------------------------------------------------------------------------

### DDXPlus English v2

  -----------------------------------------------------------------------------------------------------------
  Thuật toán       Validation Test Accuracy Test Macro-F1    Test Top-3  Partial Test  Fit seconds Selected
                     Macro-F1                                                Macro-F1              
  ------------- ------------- ------------- ------------- ------------- ------------- ------------ ----------
  Logistic        0.995521621   0.995060137   0.995071617   0.999785223   0.553581242    6.9003850 False
  Regression                                                                                       

  BernoulliNB     0.996375914   0.995274914   0.995287725   1.000000000   0.319913575    0.8300892 True

  Linear SVM      0.995521126   0.994415808   0.994406899   0.999570447   0.547042129    4.2206980 False

  Random Forest   0.993384537   0.993127148   0.993123574   0.999785223   0.478802855    3.0586993 False

  MLP             0.995314846   0.994415808   0.994447244   1.000000000   0.553563456   17.9006806 False

  ExtraTrees      0.993177514   0.992697595   0.992717494   0.999785223   0.493980849    3.2039497 False

  Decision Tree   0.933028055   0.929123711   0.935850056   0.958333333   0.530902604    1.1753374 False
  -----------------------------------------------------------------------------------------------------------

### Những điểm phải giải thích từ bảng

-   `selected=True` được báo cáo là đánh dấu mô hình được chọn theo
    validation của từng bộ dữ liệu.
-   Mô hình được chọn: ExtraTrees cho Early Diabetes; Logistic
    Regression cho Acute Inflammations; BernoulliNB cho DDXPlus.
-   21 dòng kết quả không có nghĩa 21 mô hình đều đang được gọi trong
    ứng dụng.
-   Các thuật toán không được chọn vẫn là ứng viên benchmark, cần giữ
    bằng chứng kết quả.
-   Không được chọn mô hình theo test score nếu quy trình đã xác định
    lựa chọn bằng validation.
-   Phải xác minh code lựa chọn mô hình có thực sự chỉ dùng validation
    hay không.
-   Với Acute Inflammations, Logistic Regression, Linear SVM và MLP có
    validation Macro-F1 bằng 1.0 trong snapshot. Hãy truy vết quy tắc
    tie-break và giải thích vì sao Logistic Regression được chọn. Không
    tự bịa tiêu chí.
-   Trong snapshot Early Diabetes, Random Forest có test Macro-F1 khoảng
    0.9002, cao hơn ExtraTrees khoảng 0.8951, nhưng ExtraTrees có
    validation Macro-F1 cao hơn. Hãy giải thích sự khác biệt giữa chọn
    theo validation và kết quả test; không đổi lựa chọn chỉ vì test
    score cao hơn.
-   Với DDXPlus, phải giải thích `test_top_3` và `partial_test_macro_f1`
    theo đúng định nghĩa trong code. Không suy luận ý nghĩa chỉ từ tên
    cột.

## 4.5. Kiểm tra riêng Bernoulli Naive Bayes

Cần mô tả:

-   BernoulliNB là thuật toán phân loại xác suất thuộc nhóm Naive Bayes.
-   Model được huấn luyện bằng dataset nào, nhãn nào và tập đặc trưng
    nào.
-   Vì sao nó được chọn cho DDXPlus.
-   Input thực tế có phải nhị phân không.
-   DDXPlus có đặc trưng nhị phân, categorical, multi-valued hay các
    kiểu khác; preprocessing chuyển chúng ra sao.
-   Có dùng OneHotEncoder, binarization, imputation hoặc custom
    transformer không.
-   Model pipeline và thứ tự preprocessing có được lưu cùng checkpoint
    không.
-   Cách ánh xạ triệu chứng người dùng sang vector đầu vào.
-   Xác minh ý nghĩa của `0`, `1`, missing, unknown và "chưa được hỏi".

**Đặc biệt quan trọng:** Không được mặc định "chưa được hỏi/chưa cung
cấp triệu chứng" đồng nghĩa với "không có triệu chứng". Phải tìm cách hệ
thống phân biệt `Yes`, `No`, `Unknown/Not asked` trong code. Nếu hiện
tại không phân biệt được, ghi rõ đó là hạn chế, không tự sửa.

------------------------------------------------------------------------

# 5. CÁC THÔNG TIN TỪ BÁO CÁO CODEX CẦN TRUY VẾT

Người dùng đã cung cấp ảnh chụp một báo cáo Codex trước đó. Các thông
tin sau phải được xem là **tuyên bố cần xác minh bằng
source/artifact/log**, không mặc nhiên coi là kết quả đã được chứng
minh.

## 5.1. Mô hình Logistic Regression + TF-IDF trong demo

Báo cáo Codex có nhắc một mô hình Logistic Regression kết hợp TF-IDF để
hỗ trợ hiểu trạng thái triệu chứng, chẳng hạn:

-   Đang có.
-   Phủ định/không có.
-   Đã hết/đã từng có.

Báo cáo nói mô hình này khác checkpoint Logistic Regression của Acute
Inflammations.

Hãy xác minh:

1.  Có thật sự tồn tại một model TF-IDF + Logistic Regression riêng
    không?
2.  File huấn luyện, vectorizer, classifier và checkpoint nằm ở đâu?
3.  Dataset huấn luyện là gì, có bao nhiêu mẫu, nhãn gì?
4.  Nó là mô hình NLP trích xuất trạng thái triệu chứng hay mô hình phân
    loại bệnh?
5.  Nó có thuộc 21 tổ hợp hay là một pipeline phụ ngoài ma trận 3×7?
6.  Nó được gọi ở bước nào trong luồng hội thoại?
7.  Có kiểm thử riêng cho phủ định, quá khứ, triệu chứng đang diễn ra,
    câu mơ hồ và cách nói miền Tây không?

Không được cộng mô hình phụ này vào con số 21 nếu nó không thuộc bảng
thực nghiệm 3×7.

## 5.2. Thử nghiệm tăng quy mô DDXPlus

Báo cáo Codex đề cập một phép so sánh huấn luyện trên khoảng 9.387 và
18.770 mẫu DDXPlus, cùng tập giữ lại để đánh giá.

Báo cáo nêu Macro-F1 trên nhóm trường hợp chỉ có 1--3 triệu chứng:

-   BernoulliNB: khoảng 0.3198 lên 0.3279.
-   Logistic Regression: khoảng 0.5654 xuống 0.5648.
-   MLP: khoảng 0.5630 xuống 0.5606.

Hãy xác minh:

-   Có script, log, CSV hoặc artifact chứng minh hai lượt train này
    không?
-   9.387 và 18.770 là số mẫu train, tổng số mẫu hay số mẫu sau lọc?
-   Hai thí nghiệm có cùng tập test, cùng cách lấy mẫu và cùng định
    nghĩa nhóm 1--3 triệu chứng không?
-   Có cùng seed, preprocessing và hyperparameters không?
-   Chỉ số được tính trên cùng một tập dữ liệu hay không?
-   Có thể tái lập từ file hiện có hay chỉ là ghi chú trong báo cáo?
-   Kết quả nào là bản chính thức và kết quả nào là thử nghiệm bổ sung?

Không được train lại để xác minh. Nếu thiếu bằng chứng, ghi "chưa xác
minh được từ artifacts hiện có".

## 5.3. Báo cáo về kiểm thử trình duyệt và ứng dụng

Ảnh Codex đề cập các thông tin:

-   Có một phiên nhập vai người bệnh và gửi khoảng 88 lượt qua Google
    Chrome.
-   Có các phiên kiểm thử khác được báo cáo là 56 lượt kiểm thử, 317/317
    kiểm tra đạt, 170/170, 329/329 lượt hội thoại Chrome và 41/41 kiểm
    thử Python.
-   Có một phiên được gọi là "Sylhet", khoảng 32 lượt.
-   Có kiểm tra các tình huống hội thoại về cúm, sốt, nhiệt độ bất
    thường, triệu chứng và việc tải lại trang/tóm tắt.
-   Có tuyên bố LM Studio và API bên ngoài đã tắt trong một số lần kiểm
    thử.

Hãy tìm bằng chứng trong test files, logs, report, commit hoặc tài liệu:

-   Những con số trên thuộc các phiên kiểm thử nào?
-   Có trùng lặp giữa các bộ đếm không?
-   317/317, 170/170, 329/329 và 41/41 là test case, assertion, lượt hội
    thoại hay thao tác UI?
-   88 lượt hội thoại là phiên thủ công hay phiên tự động?
-   Test nào chạy trên dữ liệu giả lập, test nào chạy trên người dùng
    nhập thủ công?
-   Test nào kiểm tra logic ứng dụng, test nào đánh giá mô hình?
-   Có test nào thực sự kiểm tra độ chính xác y khoa không?

Không cộng các số liệu thuộc các phiên khác nhau thành một tổng nếu
không có căn cứ. Không tuyên bố tất cả test đều chứng minh chất lượng dự
đoán bệnh.

## 5.4. Nguồn dữ liệu và giới hạn

Báo cáo Codex đề cập:

-   DDXPlus là dữ liệu tổng hợp/mô phỏng được công bố.
-   UCI Acute Inflammations có 120 mẫu do chuyên gia xây dựng.
-   Early Diabetes có khoảng 520 mẫu.
-   Có dữ liệu/bảng bệnh nhân được gọi là "Sylhet".

Hãy kiểm tra file nguồn, README, metadata và tài liệu đi kèm để xác nhận
chính xác. Không tự đưa thêm nguồn hoặc đặc điểm dataset từ trí nhớ nếu
không có bằng chứng trong dự án.

Phải phân biệt rõ:

-   Dữ liệu tổng hợp/mô phỏng.
-   Dữ liệu nghiên cứu công khai.
-   Dữ liệu chuyên gia xây dựng.
-   Dữ liệu người dùng tự nhập để kiểm thử.
-   Dữ liệu bệnh nhân thực tế (nếu có và nếu được phép sử dụng).

Nếu chưa có nghiên cứu đánh giá trên người bệnh Việt Nam, phải ghi rõ
**hiệu quả lâm sàng trên người bệnh Việt Nam chưa được xác nhận**.

------------------------------------------------------------------------

# 6. KHẢO SÁT TOÀN BỘ SOURCE CODE VÀ CẤU TRÚC DỰ ÁN

Không chỉ đọc README hoặc một vài file chính. Hãy lập inventory và lần
theo các thành phần liên quan.

## 6.1. Cấu trúc thư mục

Ghi lại:

-   Cây thư mục ở mức đủ để hiểu dự án.
-   Vai trò của từng thư mục.
-   File entry point.
-   Backend Flask.
-   Frontend/templates/static.
-   Module NLP.
-   Module symptom extraction/normalization.
-   Rule engine.
-   Knowledge Base/RAG/retrieval nếu có.
-   Module model training.
-   Module inference/model loader.
-   Dataset và preprocessing.
-   Model artifacts/checkpoints.
-   Test và test fixtures.
-   Logs/reports.
-   Cấu hình và dependency manifests.

Không liệt kê tràn lan mọi file trong `venv`, cache, thư viện đóng gói,
thư mục build hoặc dataset lớn. Tuy nhiên, phải nêu rõ các thư mục đã
loại khỏi inventory và lý do.

## 6.2. Truy vết backend và frontend

Tìm chính xác:

-   File khởi tạo Flask app.
-   Flask routes/endpoints.
-   Các request/response schema.
-   Các hàm xử lý hội thoại.
-   Các hàm gọi NLP.
-   Các hàm trích xuất triệu chứng.
-   Các hàm truy vấn Knowledge Base.
-   Các hàm kiểm tra luật cảnh báo.
-   Các hàm gọi model.
-   Các hàm tạo phản hồi.
-   Cơ chế lưu session/chat history.
-   Cơ chế sidebar, tóm tắt, tải lại trang hoặc khôi phục hội thoại nếu
    có.
-   Các thành phần UI gọi API nào.

Mỗi chức năng quan trọng phải có: - Đường dẫn file. - Tên
class/hàm/route. - Vai trò. - Đầu vào. - Đầu ra. - Thành phần gọi nó. -
Thành phần mà nó gọi tiếp.

Không chỉ mô tả dựa vào tên file. Hãy đọc code để xác nhận.

## 6.3. Truy vết NLP và chuẩn hóa triệu chứng

Phải mô tả được:

1.  Người dùng nhập câu tự nhiên.
2.  Văn bản được làm sạch/chuẩn hóa thế nào.
3.  NLP nhận diện triệu chứng bằng từ điển, rule, TF-IDF, model, LLM hay
    kết hợp phương pháp nào.
4.  Tên triệu chứng được ánh xạ sang mã/định danh nào.
5.  Cách nhận diện phủ định.
6.  Cách nhận diện triệu chứng đã hết hoặc xuất hiện trong quá khứ.
7.  Cách nhận diện thời gian, mức độ và diễn biến nếu có.
8.  Cách xử lý câu nói miền Tây, từ đồng nghĩa, viết tắt, lỗi chính tả
    và cách diễn đạt không theo thuật ngữ y khoa.
9.  Cách xử lý câu trả lời mơ hồ hoặc nhiều triệu chứng trong một câu.
10. Cách biểu diễn thông tin chưa được hỏi/chưa có dữ liệu.

Nếu có nhiều tầng xử lý, hãy mô tả thứ tự thực tế, không tự đảo thứ tự
để kiến trúc trông đẹp hơn.

## 6.4. Luật cảnh báo và cơ sở tri thức

Xác định:

-   Các luật cảnh báo hiện có.
-   Điều kiện kích hoạt.
-   Mức độ ưu tiên.
-   Cách xử lý khi có dấu hiệu nguy hiểm.
-   Nguồn tri thức và nguồn trích dẫn.
-   Cấu trúc lưu bệnh, triệu chứng, quan hệ, bằng chứng và quy tắc.
-   Cách truy xuất thông tin.
-   Cách hệ thống tạo lời giải thích.
-   Cơ chế phân biệt tri thức đã có nguồn với nội dung do mô hình tạo
    ra.

Không tự khẳng định có RAG, vector database hoặc knowledge graph nếu
code không có. Nếu có thì nêu đúng công nghệ và vị trí triển khai.

## 6.5. Luồng hội thoại và điều phối

Hãy tìm hiểu:

-   Một lượt chat được xử lý qua những bước nào?
-   Khi nào hệ thống chỉ phản hồi hội thoại?
-   Khi nào hỏi thêm triệu chứng?
-   Khi nào gọi model?
-   Khi nào đối chiếu với Knowledge Base?
-   Khi nào luật cảnh báo được ưu tiên?
-   Khi các thành phần không đồng thuận thì hệ thống xử lý ra sao?
-   Khi đầu vào thiếu dữ kiện thì có từ chối dự đoán hoặc trì hoãn kết
    luận không?
-   Có cơ chế ghi nhớ triệu chứng qua nhiều lượt chat không?
-   Có cơ chế tránh lặp câu hỏi hoặc mất thông tin trong hội thoại dài
    không?

Không gọi mọi thành phần là "agent" nếu trong code chỉ là
function/module thông thường.

------------------------------------------------------------------------

# 7. KIỂM TOÁN QUY TRÌNH HUẤN LUYỆN VÀ ĐÁNH GIÁ

## 7.1. Với từng dataset, truy vết pipeline

Mô tả theo đúng thứ tự thực tế:

`Raw dataset → Load → Cleaning → Feature engineering/encoding → Split → Train 7 algorithms → Validation → Select → Test evaluation → Save artifacts`

Nếu pipeline thực tế khác, dùng pipeline thực tế.

Ghi rõ:

-   Script hoặc notebook huấn luyện.
-   Hàm tiền xử lý.
-   Các đặc trưng.
-   Nhãn mục tiêu.
-   Chiến lược chia dữ liệu.
-   Random seed.
-   Hyperparameters.
-   Cross-validation nếu có.
-   Validation metric.
-   Quy tắc lựa chọn.
-   Test metrics.
-   Đường dẫn kết quả.
-   Đường dẫn artifacts.

## 7.2. Kiểm tra nguy cơ sai lệch

Không sửa, chỉ ghi nhận:

-   Data leakage.
-   Trùng dữ liệu giữa train/test.
-   Preprocessing được fit trên toàn bộ dữ liệu trước khi split.
-   Dùng test set để chọn mô hình hoặc tuning.
-   Chênh lệch phân phối nhãn.
-   Class imbalance.
-   Metric không phù hợp.
-   Tập test quá nhỏ.
-   Kết quả hoàn hảo 1.0 cần được diễn giải thận trọng.
-   Khác biệt giữa dữ liệu tổng hợp và dữ liệu thực tế.
-   Khả năng mô hình hoạt động kém khi người dùng chỉ cung cấp ít triệu
    chứng.

Đặc biệt, không kết luận "100% chính xác ngoài thực tế" từ kết quả 100%
trên một tập test nhỏ hoặc cùng nguồn dữ liệu.

## 7.3. Model artifacts và inference

Với từng model được chọn, ghi:

-   Tên model.
-   Dataset tương ứng.
-   Class/algorithm.
-   Artifact path.
-   File preprocessing/vectorizer/encoder đi kèm.
-   Feature schema và thứ tự feature.
-   Số lớp đầu ra và mapping nhãn.
-   Phiên bản thư viện nếu có metadata.
-   Thời điểm hoặc nguồn tạo artifact nếu xác định được.
-   Cách model được load.
-   Hàm inference thực tế.
-   File/route nào gọi inference.
-   Input thực tế của model.
-   Output thực tế.
-   Cách kết quả được chuyển thành nội dung phản hồi.

Phân biệt rõ: - Đã train. - Đã lưu checkpoint. - Đã được ứng dụng
load. - Đã được gọi trong runtime. - Đã được kiểm thử inference.

Đây là năm trạng thái khác nhau, không được đánh đồng.

Nếu một model có artifact nhưng không tìm thấy call site trong ứng dụng,
ghi "đã có artifact nhưng chưa tìm thấy bằng chứng được gọi trong
runtime".

Không tự load hoặc deserialize artifact không rõ nguồn gốc chỉ để kiểm
tra. Ưu tiên metadata và code loader. Nếu không thể xác minh an toàn,
ghi rõ.

------------------------------------------------------------------------

# 8. TRUY VẾT BA MÔ HÌNH ĐƯỢC CHỌN

Theo snapshot hiện tại, ba lựa chọn được báo cáo là:

  ------------------------------------------------------------------------
  Dataset               Model được chọn                  Chỉ số tham chiếu
  --------------------- --------------------- ----------------------------
  UCI Early Stage       ExtraTrees             Test Macro-F1 khoảng 0.8951
  Diabetes                                    

  UCI Acute             Logistic Regression    Test Macro-F1 khoảng 1.0000
  Inflammations                               

  DDXPlus English v2    BernoulliNB            Test Macro-F1 khoảng 0.9953
  ------------------------------------------------------------------------

Hãy xác minh lại bằng CSV/log và artifact gốc.

Với từng mô hình, trả lời riêng:

1.  Vì sao model này được chọn?
2.  Validation score là bao nhiêu?
3.  Test score là bao nhiêu?
4.  Có mô hình nào có test score cao hơn nhưng validation score thấp hơn
    không?
5.  Có tie-break không?
6.  Có được lưu checkpoint không?
7.  Có được Flask load không?
8.  Có được gọi khi người dùng chat không?
9.  Input có đúng schema mà model được train không?
10. Có kiểm thử riêng trên dữ liệu đầu vào do hội thoại tạo ra không?

Không coi ba mô hình được chọn là một ensemble nếu code không có cơ chế
ensemble. Không cộng xác suất hoặc trộn kết quả tùy ý.

------------------------------------------------------------------------

# 9. VẼ LẠI LUỒNG HỆ THỐNG DỰA TRÊN CODE THỰC TẾ

Trong file Markdown, dùng Mermaid để mô tả tối thiểu các sơ đồ sau:

## 9.1. Kiến trúc tổng quan

Thể hiện frontend, Flask/backend, NLP, symptom extraction, rules,
Knowledge Base, model inference, data/artifacts và phản hồi. Chỉ đưa
thành phần tồn tại trong code. Thành phần chưa xác minh phải được đánh
dấu.

## 9.2. Luồng một lượt hội thoại

Từ người dùng nhập câu đến phản hồi cuối cùng, thể hiện thứ tự gọi
hàm/module và các nhánh điều kiện quan trọng.

## 9.3. Luồng huấn luyện 3 × 7

Thể hiện ba pipeline độc lập, mỗi pipeline chạy bảy thuật toán,
validation để chọn mô hình, test để báo cáo kết quả và lưu artifact.

## 9.4. Luồng nạp model và inference

Thể hiện ứng dụng load artifact ở thời điểm nào, preprocessing nào được
dùng, model nào được gọi, và cách kết quả đi vào phản hồi.

Nếu không đủ căn cứ để vẽ một nhánh, ghi `Unknown / Not verified`, không
tự điền.

------------------------------------------------------------------------

# 10. KIỂM THỬ VÀ BẰNG CHỨNG

Tạo bảng phân loại kiểm thử:

  Nhóm                   Nội dung cần ghi
  ---------------------- ------------------------------------------
  Unit tests             File, số test, kết quả đã có
  Integration tests      Thành phần được tích hợp
  Python/backend tests   Route, service, logic
  Browser/UI tests       Chrome, thao tác, hội thoại
  Model evaluation       Accuracy, Macro-F1, Top-k, partial input
  Safety/rule tests      Dấu hiệu cảnh báo và nhánh ưu tiên
  Manual tests           Kịch bản nhập tay và kết quả quan sát
  Regression tests       Chức năng được kiểm tra sau thay đổi

Với mỗi con số kiểm thử, ghi: - Nguồn bằng chứng. - Thời điểm/phiên chạy
nếu có. - Số lượng test case/lượt chat/assertion. -
Passed/failed/skipped. - Phạm vi thực sự được kiểm tra.

Không cộng các phiên kiểm thử khác nhau. Không dùng số lượt chat để suy
ra độ chính xác mô hình. Không dùng test phần mềm để chứng minh hiệu quả
y khoa.

------------------------------------------------------------------------

# 11. CÁC GIỚI HẠN PHẢI GHI RÕ

Hãy xác minh và ghi nhận, không phóng đại:

-   DDXPlus có phải dữ liệu tổng hợp hay không.
-   Quy mô và giới hạn của UCI Early Stage Diabetes.
-   Quy mô và giới hạn của UCI Acute Inflammations.
-   Các bộ dữ liệu có đại diện cho người bệnh Việt Nam không.
-   Mô hình có được đánh giá trên dữ liệu bệnh nhân thực tế tại Việt Nam
    không.
-   Khả năng dự đoán khi chỉ có 1--3 triệu chứng.
-   Khả năng xử lý triệu chứng chưa được hỏi/unknown.
-   Khả năng tổng quát hóa sang bệnh ngoài dataset.
-   Các chỉ số test có thể bị ảnh hưởng bởi cách tạo dữ liệu hoặc cách
    chia tập không.
-   Knowledge Base có nguồn rõ ràng và cập nhật đến đâu.
-   Hệ thống có cơ chế an toàn khi không đủ dữ kiện hay không.

Nếu chưa có nghiên cứu lâm sàng hoặc đánh giá trên người bệnh Việt Nam,
phải ghi rõ rằng kết quả hiện tại chỉ phản ánh kiểm thử phần mềm và hiệu
quả phân loại trên các bộ dữ liệu được sử dụng, chưa chứng minh hiệu quả
lâm sàng.

------------------------------------------------------------------------

# 12. QUY TẮC BẰNG CHỨNG VÀ CÁCH VIẾT

Đây là yêu cầu bắt buộc để tài liệu có thể dùng làm nguồn ngữ cảnh ở
phiên sau.

## 12.1. Gắn nhãn mức độ xác minh

Mỗi kết luận quan trọng cần thuộc một trong các loại:

-   **\[VERIFIED-CODE\]** --- xác minh trực tiếp từ source code.
-   **\[VERIFIED-DATA\]** --- xác minh từ dataset/schema/metadata.
-   **\[VERIFIED-ARTIFACT\]** --- xác minh từ model artifact hoặc
    metadata.
-   **\[VERIFIED-LOG\]** --- xác minh từ log/kết quả thực nghiệm.
-   **\[VERIFIED-TEST\]** --- xác minh từ test code hoặc test report.
-   **\[USER-PROVIDED\]** --- do người dùng cung cấp, chưa xác minh độc
    lập.
-   **\[CODEX-REPORTED\]** --- được báo cáo trong ảnh/câu trả lời Codex,
    chưa tìm được bằng chứng gốc.
-   **\[INFERENCE\]** --- suy luận hợp lý từ nhiều bằng chứng, phải nêu
    căn cứ.
-   **\[NOT-FOUND\]** --- đã tìm nhưng không thấy.
-   **\[UNKNOWN\]** --- chưa đủ thông tin để kết luận.

Không chuyển một tuyên bố `[CODEX-REPORTED]` thành `[VERIFIED]` nếu
không tìm được bằng chứng.

## 12.2. Trích dẫn nội bộ

Mọi thông tin kỹ thuật quan trọng phải có vị trí truy vết, ví dụ:

-   `app.py — create_app()`
-   `routes/chat.py — POST /api/chat`
-   `ml/train.py — train_all_models()`
-   `ml/inference.py — predict_diagnosis()`
-   `models/ddxplus/bernoulli_nb.joblib`
-   `reports/model_comparison.csv — dòng 16–22`

Tên trên chỉ là ví dụ minh họa. Hãy dùng đúng đường dẫn và symbol thực
tế tìm được trong dự án.

Khi có thể, ghi thêm line range hoặc tên hàm. Không bịa đường dẫn, line
number hoặc tên hàm.

## 12.3. Khi các nguồn mâu thuẫn

Ưu tiên bằng chứng theo thứ tự:

1.  Source code hiện tại và file dữ liệu/artifact thực tế.
2.  Log huấn luyện, test report và kết quả máy sinh ra.
3.  README/tài liệu kỹ thuật trong repository.
4.  Ảnh chụp hoặc báo cáo Codex do người dùng cung cấp.
5.  Suy luận.

Nếu hai nguồn mâu thuẫn: - Nêu cả hai. - Ghi rõ nguồn và vị trí. - Giải
thích mức độ tin cậy. - Không tự chọn một con số thuận tiện. - Không sửa
file nguồn để làm cho chúng khớp nhau.

------------------------------------------------------------------------

# 13. CẤU TRÚC BẮT BUỘC CỦA FILE MARKDOWN ĐẦU RA

Tạo một tài liệu duy nhất, có mục lục và các phần sau. Có thể bổ sung
tiểu mục nếu cần, nhưng không bỏ các phần cốt lõi.

## 1. Executive Summary

-   Y-AI hiện là gì.
-   Mục tiêu và phạm vi.
-   Trạng thái tổng thể.
-   Các thành phần đã xác minh.
-   Các phần chưa xác minh.

## 2. Project Identity & Scope

-   Mục tiêu.
-   Đối tượng sử dụng.
-   Phạm vi hiện tại.
-   Ranh giới chức năng.
-   Các điều không được tuyên bố quá mức.

## 3. Environment & Technology Stack

-   Python, Flask, scikit-learn, NLP và các thư viện thực tế.
-   Phiên bản nếu tìm được.
-   Cách chạy ứng dụng được mô tả trong tài liệu hiện có.
-   Không tự chạy hoặc khởi động lại ứng dụng.

## 4. Repository Structure

-   Cây thư mục.
-   Vai trò file/thư mục.
-   Entry points.
-   Module quan trọng.

## 5. System Architecture

-   Kiến trúc tổng quan.
-   Mermaid architecture diagram.
-   Vai trò và phụ thuộc giữa các module.

## 6. End-to-End Conversation Flow

-   Luồng hội thoại.
-   API/routes.
-   NLP.
-   Symptom extraction.
-   State/negation/temporal handling.
-   Rules.
-   Knowledge Base.
-   Model inference.
-   Response generation.
-   Session/history.

## 7. NLP & Symptom Representation

-   Cách xử lý tiếng Việt.
-   Từ đồng nghĩa/cách nói đời thường/miền Tây.
-   Cách mã hóa triệu chứng.
-   Yes/No/Unknown.
-   Phủ định, đã hết, quá khứ, thời gian và mức độ.
-   Các giới hạn đã biết.

## 8. Rules & Knowledge Base

-   Cấu trúc.
-   Nguồn.
-   Cơ chế truy xuất.
-   Luật cảnh báo.
-   Mức ưu tiên.
-   Cách giải thích.

## 9. Dataset Inventory

-   Ba dataset riêng.
-   Nguồn và phiên bản.
-   Số mẫu.
-   Features/labels.
-   Preprocessing.
-   Giới hạn.

## 10. Training Pipeline

-   Quy trình train.
-   Split.
-   Seed.
-   Hyperparameters.
-   Validation.
-   Selection.
-   Test.
-   Artifacts.

## 11. Experiment Matrix --- 3 × 7 = 21

-   Bảng 21 tổ hợp.
-   Tất cả metric có trong CSV.
-   Selected flag.
-   Phân tích lựa chọn.
-   Tie-break.
-   Các bất thường/chênh lệch cần giải thích.

## 12. Selected Models & Runtime Integration

-   ExtraTrees --- Early Diabetes.
-   Logistic Regression --- Acute Inflammations.
-   BernoulliNB --- DDXPlus.
-   Artifact paths.
-   Preprocessing.
-   Model loading.
-   Inference call sites.
-   Trạng thái: trained/saved/loaded/called/tested.

## 13. Other NLP/ML Components

-   Logistic Regression + TF-IDF nếu có.
-   Các model phụ.
-   Phân biệt rõ với 21 tổ hợp.
-   Không cộng trùng số mô hình.

## 14. Model Evaluation & Partial-Symptom Evaluation

-   Accuracy.
-   Macro-F1.
-   Top-3.
-   Partial test.
-   Trường hợp 1--3 triệu chứng.
-   So sánh 9.387 và 18.770 mẫu nếu có bằng chứng.
-   Giới hạn đánh giá.

## 15. Testing & Browser Evidence

-   Unit/integration/backend/UI/browser/manual/model/safety tests.
-   Các con số 88, 56, 317/317, 170/170, 329/329, 41/41 nếu tìm được
    bằng chứng.
-   Không trộn các phiên test.

## 16. Runtime Data Flow & Deployment

-   Cách ứng dụng khởi tạo.
-   Cách nạp model.
-   Dependency và cấu hình.
-   Dữ liệu được lưu ở đâu.
-   Những thành phần cần thiết để chạy.
-   Không đưa secrets vào tài liệu.

## 17. Current Strengths

Chỉ nêu ưu điểm có bằng chứng.

## 18. Current Limitations & Risks

-   Kỹ thuật.
-   Dữ liệu.
-   Mô hình.
-   Hội thoại.
-   An toàn.
-   Khả năng tổng quát hóa.
-   Khả năng bảo vệ học thuật.

## 19. Discrepancies & Unverified Claims

Bảng gồm: - Tuyên bố. - Nguồn tuyên bố. - Bằng chứng tìm thấy. - Trạng
thái. - Điều còn thiếu.

## 20. Change History & Current Working State

-   Git branch/status nếu có.
-   Các thay đổi chưa commit.
-   Các file có dấu hiệu mới chỉnh sửa.
-   Lịch sử commit liên quan nếu có thể đọc an toàn.
-   Không reset hoặc làm sạch workspace.

## 21. Glossary

Giải thích thuật ngữ và viết tắt thực sự được dùng trong dự án.

## 22. Context Handoff for the Next Session

Đây là phần rất quan trọng. Tóm tắt đủ để một ChatGPT/Codex khác tiếp
tục làm việc mà không cần hỏi lại từ đầu: - Dự án đang ở trạng thái
nào. - Những gì đã hoàn thành. - Những gì đã được kiểm chứng. - Những gì
chưa được kiểm chứng. - Những file và module quan trọng. - Những mô
hình/dataset/checkpoint phải giữ nguyên. - Các quyết định người dùng đã
chốt. - Những điều tuyệt đối không được thay đổi nếu chưa có yêu cầu. -
Những câu hỏi còn mở cần người dùng quyết định.

## 23. Appendix --- Evidence Index

Bảng đường dẫn file, symbol, artifact, CSV, log, test và nội dung mà
chúng chứng minh.

------------------------------------------------------------------------

# 14. YÊU CẦU CHI TIẾT VỀ CHẤT LƯỢNG TÀI LIỆU

-   Viết bằng tiếng Việt rõ ràng, chính xác, có thuật ngữ tiếng Anh
    trong ngoặc khi cần.
-   Dùng văn phong kỹ thuật, trung tính, không quảng cáo.
-   Không viết kiểu "AI thông minh vượt trội", "chẩn đoán chính xác
    tuyệt đối", "hệ thống toàn diện" nếu không có căn cứ.
-   Không lặp nội dung giữa các chương.
-   Không biến tài liệu thành README hướng dẫn người dùng cuối.
-   Không chỉ liệt kê file; phải giải thích mối liên hệ và luồng gọi.
-   Không chỉ chép metric; phải giải thích metric thuộc tập nào và ý
    nghĩa gì.
-   Không nhầm validation với test.
-   Không nhầm training score với khả năng thực tế.
-   Không nhầm số lượng tổ hợp với số lượng thuật toán.
-   Không nhầm model được train với model được tích hợp runtime.
-   Không nhầm model phân loại bệnh với model NLP trích xuất trạng thái
    triệu chứng.
-   Không gọi BernoulliNB là Deep Learning.
-   Không gọi MLP là LLM.
-   Không tuyên bố mô hình tự học từ hội thoại nếu không có cơ chế
    training/feedback được xác minh.
-   Không khẳng định RAG, multi-agent, ensemble hoặc continual learning
    nếu code không triển khai.
-   Với mọi sơ đồ Mermaid, sơ đồ phải khớp source code; không vẽ kiến
    trúc mong muốn thay cho kiến trúc hiện tại.
-   Nếu không tìm thấy bằng chứng, ghi thẳng "chưa tìm thấy" thay vì tự
    lấp khoảng trống.
-   Ghi rõ ngày lập tài liệu và phạm vi workspace đã khảo sát.
-   Không đưa nội dung prompt này nguyên văn vào báo cáo đầu ra; hãy tạo
    hồ sơ kỹ thuật của dự án.

------------------------------------------------------------------------

# 15. QUY TRÌNH THỰC HIỆN

Thực hiện tuần tự, không bỏ bước:

### Bước 1 --- Xác định workspace

-   Xác định thư mục gốc.
-   Kiểm tra cấu trúc.
-   Kiểm tra trạng thái Git theo cách chỉ đọc.
-   Không thay đổi gì.

### Bước 2 --- Lập inventory

-   Xác định source, dataset, artifacts, logs, tests, config, docs.
-   Loại trừ thư mục môi trường/cache lớn nhưng ghi rõ đã loại trừ.

### Bước 3 --- Đọc source theo luồng

-   Bắt đầu từ entry point.
-   Theo routes và các hàm được gọi.
-   Truy vết đến NLP, rules, Knowledge Base, models và response.
-   Ghi file/function/line evidence.

### Bước 4 --- Đọc pipeline dữ liệu và huấn luyện

-   Đọc script train và preprocessing.
-   Đọc CSV/log đã tồn tại.
-   Kiểm tra 21 tổ hợp và lựa chọn.
-   Không chạy train.

### Bước 5 --- Truy vết model artifacts

-   Xác định model được lưu ở đâu.
-   Xác định preprocessing tương ứng.
-   Tìm call site trong runtime.
-   Không thay thế hoặc ghi đè artifacts.

### Bước 6 --- Đọc test và bằng chứng

-   Đọc test code, log, report.
-   Đối chiếu các con số từ báo cáo Codex.
-   Không chạy browser automation hoặc API.

### Bước 7 --- Đối chiếu mâu thuẫn

-   Lập danh sách khác biệt giữa ảnh/báo cáo và code/artifact.
-   Không tự sửa.

### Bước 8 --- Viết đúng một file Markdown

-   Tạo `Y_AI_PROJECT_CONTEXT.md` ở root.
-   Nếu đã tồn tại thì tạo file tên ngày như mục 0, không ghi đè.
-   Không tạo file phụ.
-   Kiểm tra lại nội dung Markdown và các đường dẫn trong tài liệu.
-   Không chỉnh sửa source code trong quá trình kiểm tra.

### Bước 9 --- Báo cáo kết thúc

Chỉ cần thông báo: - Đường dẫn file Markdown đã tạo. - Các thư mục/phạm
vi đã khảo sát. - Những phần không thể đọc/kiểm chứng. - Xác nhận không
sửa source, dataset, checkpoint, kết quả huấn luyện hoặc cấu hình. - Xác
nhận chỉ tạo một file Markdown.

------------------------------------------------------------------------

# 16. ĐIỀU KIỆN HOÀN THÀNH

Chỉ được xem là hoàn thành khi:

-   [ ] Đã khảo sát toàn bộ source code liên quan, không chỉ README.
-   [ ] Đã truy vết được luồng hội thoại thực tế.
-   [ ] Đã xác minh ba dataset và 21 tổ hợp bằng file gốc.
-   [ ] Đã giải thích logic chọn ba model.
-   [ ] Đã phân biệt model được train, lưu, load và được gọi trong
    runtime.
-   [ ] Đã kiểm tra mô hình TF-IDF phụ có thuộc 21 tổ hợp hay không.
-   [ ] Đã kiểm tra các tuyên bố về partial-symptom evaluation và thử
    nghiệm tăng dữ liệu.
-   [ ] Đã đối chiếu các kết quả test/browser được báo cáo.
-   [ ] Đã ghi rõ những gì chưa thể xác minh.
-   [ ] Có sơ đồ Mermaid khớp với code thực tế.
-   [ ] Có bảng đường dẫn và bằng chứng truy vết.
-   [ ] Có phần Context Handoff đủ dùng cho phiên làm việc sau.
-   [ ] Chỉ tạo đúng một file `.md`.
-   [ ] Không thay đổi bất kỳ file dự án hiện có nào.

------------------------------------------------------------------------

# 17. LỆNH CUỐI CÙNG

**Bắt đầu kiểm toán READ-ONLY ngay trên workspace Y-AI hiện tại.**

Không hỏi người dùng xác nhận những thông tin có thể tự tìm trong source
code, dataset, artifacts, logs và test files. Nếu có nhiều thư mục hoặc
nhiều phiên bản, hãy xác định phiên bản đang được ứng dụng hiện tại sử
dụng, đồng thời ghi nhận các bản khác để tránh nhầm lẫn.

Không sửa lỗi trong lúc đọc. Không nâng cấp. Không train. Không thay
checkpoint. Không tối ưu giao diện. Không thay đổi cấu hình.

**Đầu ra duy nhất là một file Markdown toàn diện, trung thực, có bằng
chứng, mô tả đúng trạng thái thực tế của Y-AI tại thời điểm khảo sát.**

Mục tiêu là để một người chưa từng mở dự án có thể đọc file đó và hiểu
được Y-AI đang có những thành phần nào, chúng kết nối với nhau ra sao,
dữ liệu đi qua những bước nào, 21 thí nghiệm được thực hiện thế nào, mô
hình nào thực sự đang chạy, kết quả nào đã được xác minh và những giới
hạn nào vẫn còn tồn tại.

**Bảo toàn dự án hiện tại quan trọng hơn việc làm cho báo cáo trông hoàn
hảo.**
