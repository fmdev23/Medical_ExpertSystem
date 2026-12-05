> [Báo cáo tiến độ và bộ minh chứng 04/12/2026](BAO_CAO_TIEN_DO_2026-12-04.md) có kết quả tái lập 21 tổ hợp và kiểm thử Google Chrome trên dữ liệu nguồn. Các mục 4.1–4.9 ghi những lượt thực nghiệm trước đó. Mục 4.10 trình bày lần mở rộng từ 15 lên 21 tổ hợp.

# CHƯƠNG 1
# GIỚI THIỆU

## 1.1 LÝ DO CHỌN ĐỀ TÀI

Chương trình tiếp nhận mô tả triệu chứng phải nhận diện đúng những dấu hiệu người dùng cung cấp trước khi đối chiếu với tri thức hoặc đưa dữ kiện vào mô hình học máy. Cách nói tiếng Việt có thể thay đổi theo vùng, đồng thời các từ chỉ phủ định, thời gian và chủ thể có thể làm đổi ý nghĩa của triệu chứng.

Đề tài xây dựng Y-AI, ứng dụng hội thoại tiếng Việt hỗ trợ đối chiếu triệu chứng trước khi khám. Người dùng nhập mô tả và có thể bổ sung hoặc sửa dữ kiện. Ứng dụng chuẩn hóa lời kể, kiểm tra dấu hiệu cần ưu tiên đánh giá y tế và dùng mô hình được huấn luyện để gợi ý khả năng thuộc phạm vi thực nghiệm. Nguồn tri thức hỗ trợ diễn giải và duy trì phản hồi tham khảo khi ứng dụng sử dụng bộ luật.

## 1.2 MỤC TIÊU THỰC HIỆN

### 1.2.1 Mục tiêu chung

Xây dựng và đánh giá ứng dụng hội thoại tiếng Việt kết hợp chuẩn hóa triệu chứng, mô hình học máy và tri thức y tế có nguồn.

### 1.2.2 Mục tiêu cụ thể

Tổ chức ba bộ dữ liệu độc lập và huấn luyện năm họ mô hình trên từng bộ theo yêu cầu của giảng viên. So sánh trên cùng cách chia dữ liệu trong mỗi bộ, lưu kết quả từng lớp và phân tích mức giảm khi đầu vào chỉ có một phần triệu chứng.

Xây dựng luồng hội thoại có khả năng ghi nhận triệu chứng, phủ định, dấu hiệu đã hết và thông tin chưa rõ. Kết nối mô hình đã chọn với giao diện web và kiểm tra trường hợp bổ sung hoặc sửa dữ kiện.

## 1.3 ĐỐI TƯỢNG VÀ PHẠM VI

### 1.3.1 Đối tượng nghiên cứu

Đối tượng nghiên cứu gồm biểu diễn triệu chứng từ lời kể tiếng Việt, phân loại từ dữ kiện có cấu trúc và ứng dụng kết quả vào hội thoại. Phiên bản thực nghiệm ghi nhận ngày 07 tháng 11 năm 2026. Phần kiểm kê nền và phép đo cũ trong Chương 2, Chương 3 và mục 4.1 đến 4.8 phản ánh các giai đoạn trước.

### 1.3.2 Phạm vi chức năng

Ứng dụng tiếp nhận mô tả, hiển thị các triệu chứng đã ghi nhận, giữ phiên hội thoại và hỗ trợ làm mới phiên. Mô hình học bệnh sử dụng dữ kiện tương thích với DDXPlus English v2. Demo hiện cho phép hiển thị ba nhóm đạt điều kiện đánh giá gồm cúm, viêm phế quản và trào ngược dạ dày thực quản.

### 1.3.3 Giới hạn sử dụng

Kết quả đánh giá phân loại được diễn giải theo cấu trúc, nhãn và phạm vi của từng bộ dữ liệu. DDXPlus là nguồn ca mô phỏng, UCI Acute Inflammations là bộ ca do chuyên gia xây dựng và UCI Early Stage Diabetes sử dụng dữ liệu bảng hỏi. Phép thử tiếng Việt gồm câu do người thực hiện biên soạn. Những giới hạn này xác định phạm vi kết luận và nội dung cần thẩm định trước khi sử dụng ngoài trình diễn học thuật.

## 1.4 PHƯƠNG PHÁP THỰC HIỆN

Quy trình gồm kiểm tra nguồn và phiên bản, chuẩn hóa từng bộ, chia dữ liệu theo nhóm ca, huấn luyện năm họ mô hình và đánh giá độc lập. Các tham số và mô hình được chọn dựa trên validation. DDXPlus giữ cách chia chính thức. Hai bộ UCI dùng năm fold ngoài theo nhóm đặc trưng, mỗi fold có phần validation bên trong phần học. Kết quả và kịch bản tái lập được trình bày tại mục 4.9.

## 1.5 BỐ CỤC BÁO CÁO

Báo cáo gồm năm chương về giới thiệu, cơ sở kỹ thuật, phân tích thiết kế, cài đặt kiểm tra và kết luận. Phụ lục ghi vị trí mã nguồn, tệp bằng chứng và kịch bản trình diễn.

# CHƯƠNG 2
# CƠ SỞ LÝ LUẬN VÀ PHƯƠNG PHÁP ĐÁNH GIÁ

## 2.1 HỆ CHUYÊN GIA DỰA TRÊN LUẬT

### 2.1.1 Biểu diễn tri thức

Trong đề tài, một luật gồm tập điều kiện và thông tin kết quả. Điều kiện xác định các triệu chứng cần có, các triệu chứng bổ trợ và các triệu chứng loại trừ. Thông tin kết quả gồm mã bệnh, tên hiển thị, điểm nền, mức độ, nội dung giải thích và lời khuyên. Cấu trúc này được hiện thực trong tệp rules_vie.py.

Tri thức đang hoạt động được khai báo trực tiếp trong mã nguồn. Khi chương trình khởi động và cần suy luận, bộ máy lấy danh sách luật rồi duyệt từng luật. Không có bước huấn luyện để điều chỉnh trọng số từ dữ liệu người dùng. Việc thay đổi từ điển hoặc luật là thay đổi tri thức của hệ thống, cần được kiểm tra lại bằng các ca đã có.

### 2.1.2 Sự kiện và điều kiện luật

Một sự kiện trong phiên bản hiện tại chủ yếu là một mã triệu chứng đã được xác nhận hoặc phủ định. Các tập điều kiện được lưu dưới tên if_all, if_any và if_none. Tên trường thể hiện ý định thiết kế, còn hành vi chính xác phải căn cứ vào hàm kiểm tra luật.

Bộ suy luận loại luật nếu triệu chứng thuộc tập loại trừ xuất hiện trong tập khẳng định. Luật cũng bị loại nếu một triệu chứng bắt buộc nằm trong tập phủ định. Với những triệu chứng bắt buộc chưa được nêu, chương trình tính tỷ lệ bao phủ và chỉ tiếp tục khi tỷ lệ đạt ít nhất 0,70. Nếu luật có tập bổ trợ thì phải khớp ít nhất một phần tử của tập này.

Tập phủ định có vai trò khác với tập dữ kiện chưa biết. Tuy nhiên, trạng thái hội thoại hiện chỉ lưu danh sách khẳng định và danh sách phủ định, chưa có một mô hình sự kiện riêng cho mức độ chắc chắn hoặc thời điểm. Điều này làm hạn chế khả năng xử lý câu nói về quá khứ, giả định và việc người dùng sửa thông tin.

## 2.2 NHẬN DIỆN TRIỆU CHỨNG TRONG TIẾNG VIỆT

### 2.2.1 Chuẩn hóa và đối sánh từ khóa

Bộ nhận diện chuyển câu về chữ thường, chuẩn hóa khoảng trắng và tách một số dấu câu. Danh sách từ khóa được sắp xếp theo chiều dài giảm dần. Việc tìm kiếm dùng ranh giới từ để hạn chế nhận nhầm từ ngắn nằm trong một từ dài hơn.

Sắp xếp từ khóa theo chiều dài chưa đủ để giải quyết mọi trường hợp chồng lấn. Sau khi khớp một cụm dài, chương trình vẫn có thể tiếp tục khớp một cụm ngắn nằm bên trong. Câu có cụm buồn nôn vì vậy cần được kiểm tra riêng với câu nói về hành động nôn. Hai mã biểu diễn hai dữ kiện khác nhau và không nên tự động đồng nhất.

### 2.2.2 Phủ định và mức độ

Các cụm phủ định được khai báo bằng danh sách. Từ vị trí xuất hiện phủ định, chương trình xét một đoạn tối đa 35 ký tự và dừng sớm tại các từ hoặc dấu câu được định nghĩa là ranh giới. Triệu chứng nằm trong đoạn này được đưa vào danh sách phủ định.

Cường độ được lấy từ các từ bổ nghĩa đứng trước từ khóa trong cửa sổ 18 ký tự. Chương trình ánh xạ các từ như nhẹ, rất, nặng và dữ dội thành hệ số. Cách tổ chức này dễ kiểm tra, nhưng không phải mô hình hiểu toàn bộ cấu trúc câu. Từ bổ nghĩa nằm sau triệu chứng hoặc liên quan đến một triệu chứng khác có thể chưa được xử lý đúng.

### 2.2.3 Nhắc tên bệnh và dữ kiện triệu chứng

Tệp nlp.py còn có 15 chuỗi ánh xạ tên bệnh sang nhóm triệu chứng. Khi phát hiện tên bệnh, chương trình có thể bổ sung các triệu chứng tương ứng vào dữ kiện. Cơ chế này làm cho câu hỏi tìm hiểu về một bệnh có nguy cơ bị hiểu thành lời xác nhận đang có những triệu chứng của bệnh đó.

Trong đánh giá của đề tài, việc nhắc tên bệnh và việc xác nhận triệu chứng được coi là hai loại thông tin khác nhau. Một câu hỏi về viêm phổi không đủ để xác nhận người hỏi đang sốt, ho và khó thở. Tiêu chí này được dùng để xây dựng ca rà soát ngôn ngữ ở Chương 4.

## 2.3 CƠ CHẾ TÍNH ĐIỂM VÀ XẾP HẠNG

### 2.3.1 Điểm phù hợp của luật

Gọi a là tỷ lệ triệu chứng bắt buộc đã khớp, b là tỷ lệ triệu chứng bổ trợ đã khớp và w là trọng số dành cho nhóm bắt buộc. Điểm đối sánh m được xác định theo công thức 2.1.

@equation m = w × a + [1 − w] × b | 2.1

Trọng số w bằng 0,55 nếu luật có một triệu chứng bắt buộc, bằng 0,70 nếu có hai triệu chứng và bằng 0,78 nếu có từ ba triệu chứng trở lên. Tỷ lệ được tính trên số phần tử của từng tập điều kiện, không phải trên số lần người dùng lặp lại một từ khóa.

Gọi c là điểm nền khai báo trong luật, u là thưởng cho số triệu chứng bổ trợ khớp thêm, v là thưởng khi khớp đầy đủ từ hai triệu chứng bắt buộc, i là thưởng cường độ, r là thưởng nhắc lại và p là phạt điều kiện còn thiếu. Điểm trước khi giới hạn được tính theo công thức 2.2.

@equation s = c × [0,45 + 0,55 × m] + u + v + i + r − p | 2.2

Thưởng u bằng 0,08 cho mỗi triệu chứng bổ trợ sau phần tử đầu và không vượt 0,15. Thưởng v bằng 0,06 khi đủ điều kiện. Thưởng cường độ bị chặn ở 0,08 và thưởng nhắc lại bị chặn ở 0,05. Mỗi điều kiện bắt buộc còn thiếu làm giảm 0,08 điểm. Điểm được giới hạn trong khoảng từ 0 đến 0,97 và làm tròn ba chữ số thập phân.

Các tham số trên do mã nguồn quy định. Chúng chưa được ước lượng hoặc hiệu chỉnh bằng một tập bệnh độc lập. Vì vậy, điểm chỉ dùng để so sánh mức phù hợp trong cơ chế hiện có. Việc hiển thị 0,68 thành 68% không tạo ra bằng chứng rằng xác suất mắc bệnh là 68%.

### 2.3.2 Lựa chọn kết quả

Kết quả dưới ngưỡng 0,38 bị loại ở bước kiểm tra luật. Sau đó chương trình giảm 0,04 điểm cho một kết quả nếu tập triệu chứng đã khớp của nó là tập con thực sự của một kết quả khác. Các kết quả được sắp giảm dần và giữ tối đa ba phần tử. Sau bước phạt này, mã chưa kiểm tra lại ngưỡng 0,38.

Nếu có ít nhất hai kết quả, chương trình tính chênh lệch giữa hai điểm đầu. Chênh lệch nhỏ hơn 0,12 làm kết quả được đánh dấu chưa phân biệt rõ. Đây là tiêu chí so sánh hai luật, không phải phép đo xác suất của sự không chắc chắn. Nếu không khớp luật nào thì cờ này vẫn mang giá trị sai, nên cần đọc cùng danh sách kết quả rỗng.

### 2.3.3 Giới hạn của ngưỡng bao phủ

Tập luật hiện có 16 luật với một điều kiện bắt buộc, 31 luật với hai điều kiện và 5 luật với ba điều kiện. Khi thiếu một điều kiện trong luật ba điều kiện, tỷ lệ bao phủ chỉ còn hai phần ba, thấp hơn 0,70. Với luật một hoặc hai điều kiện, thiếu một điều kiện cũng làm tỷ lệ thấp hơn ngưỡng. Do đó, ngưỡng hiện tại thực tế yêu cầu đủ toàn bộ điều kiện bắt buộc trong cả 52 luật.

Nhận xét này rút ra từ độ dài điều kiện và phép so sánh trong mã. Không nên mô tả bộ suy luận hiện tại là đã hỗ trợ đầy đủ trường hợp thiếu điều kiện chỉ vì đã có biến lưu điều kiện thiếu và công thức phạt.

## 2.4 ỨNG DỤNG WEB VÀ QUẢN LÝ PHIÊN

Ứng dụng sử dụng Flask để định tuyến, đọc yêu cầu và tạo phản hồi. Theo Pallets (không ghi năm a), một hàm được gắn với đường dẫn sẽ tạo nội dung trả cho trình duyệt. Trong dự án, trang chính được dựng từ mẫu ngôn ngữ đánh dấu siêu văn bản, viết tắt là HTML, còn hội thoại và tra cứu được cung cấp qua các đường dẫn riêng.

Phản hồi hội thoại thông thường được gửi thành luồng sự kiện. Mỗi sự kiện có loại dữ liệu, gồm thông tin nhận diện, tiến độ, văn bản và kết quả hoàn tất. Các trường hợp nhập trống, trợ giúp hoặc làm mới có thể trả về đối tượng dữ liệu thông thường. Giao diện phải xử lý cả hai kiểu phản hồi.

Theo Pallets (không ghi năm b), phần tiêu đề của phản hồi được gửi trước nội dung và không thể sửa sau khi đã phát luồng. Mã hiện tại lưu trạng thái phiên trước khi trả phản hồi theo luồng. Dữ kiện dùng cơ chế lưu phiên phía trình duyệt có chữ ký mặc định của Flask. Pallets (không ghi năm a) phân biệt chữ ký chống sửa với việc che giấu nội dung, nên dữ kiện sức khỏe không được coi là đã mã hóa chỉ vì được lưu bằng cơ chế này.

## 2.5 PHƯƠNG PHÁP ĐÁNH GIÁ

### 2.5.1 Kiểm thử phần mềm

Sáu kiểm thử hiện có kiểm tra phân tích danh mục, giới hạn vùng nội dung bài báo, tránh nhận nhầm từ ngắn, phân biệt dấu khi gắn nguồn, xử lý tệp bị thiếu và tra cứu không dấu. Khung kiểm thử unittest của Python cho phép thu thập và chạy một tập trường hợp. Theo Python Software Foundation (không ghi năm), mỗi trường hợp kiểm tra một phản hồi cụ thể với dữ liệu đầu vào xác định.

Kiểm tra chức năng máy chủ sử dụng bộ khách kiểm tra của Flask. Theo Pallets (không ghi năm c), công cụ này gửi yêu cầu vào ứng dụng mà không cần chạy một máy chủ phục vụ thật. Kết quả chứng minh hành vi ở đường dẫn tương ứng, nhưng không thay cho phép thử trình duyệt, mạng thật hoặc tải đồng thời.

### 2.5.2 Rà soát câu tiếng Việt

Mỗi câu được khai báo trước tập triệu chứng khẳng định và phủ định mong đợi. Một ca đạt khi cả hai tập đầu ra trùng với hai tập mong đợi, không xét thứ tự. Các câu bao gồm mô tả trực tiếp, phủ định, cụm chồng lấn, không dấu, nhắc tên bệnh và thay đổi theo thời gian.

Bộ 16 câu là tập rà soát nhỏ phục vụ tìm lỗi. Nó chưa đại diện cho mọi cách diễn đạt và không có thiết kế lấy mẫu để ước lượng chất lượng trên dân số. Tỷ lệ đạt được chỉ dùng để mô tả bộ câu này.

### 2.5.3 Kiểm tra tính nhất quán của luật

Với từng luật, tạo tổ hợp thứ nhất bằng toàn bộ điều kiện bắt buộc và một điều kiện bổ trợ đầu tiên. Tổ hợp thứ hai gồm toàn bộ điều kiện dương của luật. Sau đó đối chiếu xem mã bệnh mục tiêu có đứng đầu hoặc có nằm trong ba kết quả đầu hay không.

Hai tổ hợp đều được tạo từ chính tập luật. Kết quả cao có ý nghĩa kiểm tra tính nhất quán giữa điều kiện và xếp hạng, đồng thời giúp tìm các luật chồng lấn. Nó không đo độ chính xác đối với người bệnh và không thay thế tập đánh giá độc lập.

# CHƯƠNG 3
# PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG

## 3.1 KHẢO SÁT PHIÊN BẢN HIỆN TẠI

### 3.1.1 Các thành phần chính

Dự án tách phần tiếp nhận yêu cầu, nhận diện ngôn ngữ, suy luận, khai báo luật và đọc tri thức thành các tệp riêng. Cách chia này cho phép kiểm tra bộ nhận diện mà không cần mở giao diện và kiểm tra bộ suy luận trực tiếp từ các mã triệu chứng.

@table Bảng 3.1 Các thành phần mã nguồn của hệ thống
| Tệp hoặc thư mục | Trách nhiệm |
| app.py | Định tuyến, quản lý phiên, chọn câu hỏi và trả phản hồi |
| nlp.py | Chuẩn hóa câu, nhận diện từ khóa, phủ định và cường độ |
| engine.py | Kiểm tra luật, tính điểm, xếp hạng và tạo văn bản |
| rules_vie.py | Khai báo 52 luật đang tham gia suy luận |
| knowledge_base.py | Đọc dữ liệu nguồn, tra cứu và thống kê |
| templates/index.html | Giao diện và chương trình xử lý hội thoại trên trình duyệt |
| static/style.css | Định dạng giao diện trên máy tính và thiết bị nhỏ |
| tools/sync_skds.py | Thu thập danh mục và tạo bản ghi tri thức chờ duyệt |
| tests/test_knowledge_base.py | Sáu kiểm thử hiện có |

### 3.1.2 Những chức năng đã hiện thực

Máy chủ tiếp nhận mô tả triệu chứng và trả kết quả có điểm phù hợp. Phiên hội thoại lưu tập khẳng định, tập phủ định, cường độ, số lần nhắc, số lượt và danh sách câu đã hỏi. Giao diện hiển thị văn bản, nhãn triệu chứng và thẻ kết quả, đồng thời có nút làm mới và cơ chế hủy yêu cầu đang chờ.

Chức năng câu hỏi bổ sung đã có ngân hàng câu hỏi và điều kiện lựa chọn. Tuy nhiên, trạng thái chưa lưu một câu hỏi đang chờ với quy tắc giải mã câu trả lời ngắn. Vì vậy, việc có thể sinh câu hỏi chưa đồng nghĩa đã hoàn thành hội thoại hỏi đáp nhiều lượt.

### 3.1.3 Những phần mới nằm trong kế hoạch

Bản kế hoạch phát triển của dự án nêu kiến trúc mục tiêu gồm mô hình học máy, nhiều nhánh suy luận, kiểm tra chéo, kiểm soát tri thức và học có duyệt. Trong phiên bản được kiểm tra chưa có mô hình đã huấn luyện, hàng đợi duyệt trên giao diện, bộ quản lý phiên bản mô hình hoặc bộ phối hợp tác nhân.

Các chỉ số mục tiêu trong kế hoạch cũng chưa phải kết quả đo. Báo cáo chỉ sử dụng kết quả do phép chạy hiện tại tạo ra và giữ phần kiến trúc mở rộng trong Chương 5.

## 3.2 YÊU CẦU CHỨC NĂNG

### 3.2.1 Tiếp nhận và đối chiếu triệu chứng

Người dùng cần nhập được mô tả bằng tiếng Việt và nhận biết chương trình đã hiểu những triệu chứng nào. Hệ thống phải phân biệt thông tin được xác nhận với thông tin bị phủ định. Khi câu không cung cấp triệu chứng thuộc từ điển, chương trình cần yêu cầu mô tả lại thay vì tạo kết quả không có dữ kiện.

Tập triệu chứng được chuyển đến bộ suy luận cùng cường độ và số lần nhắc. Kết quả cần nêu rõ các dấu hiệu đã khớp, mức phù hợp theo luật và thông tin chưa đủ để phân biệt. Các phần trăm hiện có cần được giải thích là điểm nội bộ cho đến khi có cơ sở hiệu chỉnh.

### 3.2.2 Quản lý cuộc hội thoại

Phiên mới phải khởi tạo các tập dữ kiện rỗng. Khi có thông tin mới, dữ kiện phải được cập nhật theo một quy tắc thống nhất. Một triệu chứng không được đồng thời thuộc tập khẳng định và tập phủ định. Câu trả lời cho câu hỏi đang chờ cần được gắn với đúng triệu chứng, không chỉ đưa lại qua từ điển tổng quát.

Khi làm mới, dữ kiện máy chủ và các bảng kết quả trên trình duyệt đều phải được xóa. Yêu cầu cũ đã bị hủy không được ghi đè trạng thái mới. Đây là tiêu chí nghiệm thu cho phần tiếp tục hoàn thiện, do phiên bản hiện tại còn những trường hợp chưa đạt.

### 3.2.3 Tra cứu và mở rộng tri thức

Danh mục bệnh từ nguồn ngoài phải có định danh và liên kết nguồn. Bản ghi tự trích xuất phải giữ trạng thái chờ duyệt và không được đưa trực tiếp vào suy luận. Nếu sau này có chức năng kích hoạt luật, mỗi quyết định cần lưu nội dung đã duyệt, người duyệt và thời điểm để có thể đối chiếu lại.

## 3.3 YÊU CẦU PHI CHỨC NĂNG

Hệ thống cần phản hồi được khi thiếu dữ liệu nguồn hoặc người dùng nhập nội dung ngoài phạm vi. Yêu cầu có cấu trúc sai phải được từ chối bằng phản hồi phù hợp, không trả chi tiết lỗi bên trong. Môi trường chạy cần được ghi lại để người khác tái lập kết quả.

Về dữ liệu, chỉ nên lưu những trường cần cho mục đích hội thoại. Khóa ký phiên phải được cấu hình riêng khi triển khai. Việc sử dụng dữ liệu hội thoại để xây dựng tập huấn luyện chỉ được xem xét khi có quy trình đồng ý, loại thông tin định danh và quản lý truy cập.

Về giao diện, người dùng cần nhận ra kết quả nào thuộc lượt nhập mới nhất. Một lượt không có kết quả phải xóa hoặc thay trạng thái của bảng cũ. Các nguồn được trích trong phản hồi phải mở được bằng liên kết. Thay đổi kích thước màn hình không được làm mất vùng nhập hoặc chức năng làm mới.

## 3.4 KIẾN TRÚC XỬ LÝ

Hình 3.1 mô tả các thành phần đang tham gia vào một lượt hội thoại. Kho nguồn ngoài chỉ cung cấp liên kết và chức năng tra cứu, chưa cung cấp luật tự động cho bộ suy luận.

@figure architecture | Hình 3.1 Kiến trúc xử lý của phiên bản hiện tại

Trình duyệt gửi nội dung nhập đến máy chủ. Máy chủ gọi bộ nhận diện, cập nhật dữ kiện phiên, gọi bộ suy luận và chọn câu hỏi tiếp theo. Bộ suy luận đọc tập luật trong mã nguồn và tra liên kết tương ứng trong lớp tri thức. Phản hồi được phát thành các sự kiện để giao diện cập nhật nhãn và kết quả.

Việc tách danh mục ngoài khỏi luật hoạt động là ranh giới cần giữ khi mở rộng dự án. Một bệnh có trong danh mục tra cứu không làm phát sinh khả năng đối chiếu nếu chưa có luật được đưa vào bộ suy luận.

## 3.5 TỔ CHỨC DỮ LIỆU

### 3.5.1 Dữ liệu luật

Mỗi luật có định danh riêng và một mã bệnh. Dữ liệu hiển thị được đặt cùng điều kiện trong một cấu trúc khai báo. Khi chỉnh sửa một luật, có thể kiểm tra trực tiếp các triệu chứng của luật đó và những luật khác có điều kiện trùng nhau.

@table Bảng 3.2 Các trường chính của một luật
| Tên trường | Ý nghĩa |
| id | Định danh luật |
| disease | Mã bệnh hoặc nhóm bệnh |
| name_vi | Tên hiển thị tiếng Việt |
| if_all | Tập triệu chứng bắt buộc theo khai báo |
| if_any | Tập triệu chứng bổ trợ |
| if_none | Tập triệu chứng loại trừ khi xuất hiện |
| confidence | Điểm nền dùng trong công thức xếp hạng |
| severity | Nhãn mức độ khai báo trong luật |
| see_doctor | Cờ tạo khuyến nghị gặp bác sĩ |
| explain và advice | Văn bản giải thích và lời khuyên |

Nhãn mức độ và văn bản lời khuyên là dữ liệu tĩnh của luật, chưa được xác nhận bằng một quy trình duyệt có lưu hồ sơ trong chương trình. Liên kết đến trang cùng tên bệnh chỉ cho phép truy xuất nguồn tham khảo, chưa chứng minh mọi điều kiện và lời khuyên của luật đã được đối chiếu.

### 3.5.2 Dữ liệu phiên hội thoại

Phiên lưu danh sách triệu chứng khẳng định và phủ định, hệ số cường độ, số lần nhắc và số lượt. Danh sách câu đã hỏi giúp tránh hỏi lại cùng mã triệu chứng. Danh sách bệnh của lượt trước được lưu để theo dõi trạng thái, nhưng chưa hình thành một mô hình bệnh án có thời điểm và chủ thể.

Khi người dùng phủ định một triệu chứng đã có, chương trình xóa nó khỏi tập khẳng định. Chiều cập nhật ngược chưa xóa khỏi tập phủ định. Đây là nguyên nhân trực tiếp của trường hợp một mã cùng tồn tại trong hai tập sau khi người dùng sửa thông tin.

### 3.5.3 Dữ liệu nguồn ngoài

Thư mục tri thức chứa tệp danh mục, tệp bản ghi xử lý, tệp gắn nguồn cho luật và tệp tổng hợp lần đồng bộ. Số liệu được kiểm kê trực tiếp trong Bảng 3.3.

@table Bảng 3.3 Quy mô dữ liệu nguồn ngoài tại thời điểm kiểm tra
| Chỉ tiêu | Số lượng |
| Mục trong danh mục | 672 |
| Bản ghi trong tệp kết quả xử lý | 672 |
| Bản ghi ở trạng thái chờ duyệt | 627 |
| Bản ghi không chọn được bài | 44 |
| Bản ghi nguồn không khả dụng | 1 |
| Bản ghi có ít nhất một mã triệu chứng | 165 |
| Bản ghi có triệu chứng lấy từ mục dấu hiệu | 82 |
| Luật ngoài được kích hoạt tự động | 0 |

Trong 627 bản ghi chờ duyệt, nhiều bản ghi chưa trích được triệu chứng. Con số 165 biểu thị số bản ghi có mã triệu chứng, không phải tổng chiều dài tệp. Con số 82 biểu thị nơi trích xuất có mục triệu chứng, không phải số bệnh đã được xác minh. Lần đồng bộ được tệp tổng hợp ghi nhận vào ngày 13 tháng 8 năm 2026. Báo cáo không coi đây là dữ liệu vừa được thu thập lại ngày kiểm tra.

### 3.5.4 Quan hệ giữa các tệp dữ liệu

Phiên bản hiện tại chưa sử dụng hệ quản trị cơ sở dữ liệu quan hệ. Mỗi mục danh mục và bản ghi trích xuất có mã chủ đề để tra cứu chéo. Tệp gắn nguồn dùng mã bệnh của luật làm khóa truy cập đến danh sách liên kết. Tệp tổng hợp cung cấp thông tin của lần xử lý, không lưu các lượt hội thoại.

Khi chuyển sang cơ sở dữ liệu ở phiên bản sau, cần thiết kế thêm lịch sử thay đổi luật, quyết định duyệt và quyền truy cập. Dữ liệu phiên cũng cần có thời hạn lưu và cơ chế xóa phù hợp với phạm vi sử dụng.

## 3.6 GIAO DIỆN LẬP TRÌNH ỨNG DỤNG

Các đường dẫn thực tế được tổng hợp trong Bảng 3.4. Tên đường dẫn được giữ nguyên để có thể đối chiếu với mã và tái lập các yêu cầu kiểm tra.

@table Bảng 3.4 Các đường dẫn của ứng dụng
| Phương thức và đường dẫn | Chức năng |
| GET / | Trả trang hội thoại |
| POST /api/chat | Nhận mô tả và trả phản hồi |
| POST /api/reset | Xóa dữ kiện phiên trên máy chủ |
| GET /api/status | Trả trạng thái và quy mô kho tri thức |
| GET /api/knowledge/search | Tìm tên trong danh mục bằng tham số q |

Đường dẫn tra cứu từ chối yêu cầu thiếu từ tìm kiếm bằng mã 400. Giới hạn kết quả được đọc từ tham số và chặn trong khoảng từ một đến 50. Đường dẫn hội thoại chưa có kiểm tra kiểu dữ liệu đầy đủ cho trường nội dung, nên cần sửa trước khi chuẩn hóa hợp đồng giữa giao diện và máy chủ.

## 3.7 THIẾT KẾ GIAO DIỆN

Trang hội thoại có vùng tin nhắn ở giữa và bảng bên cho thông tin hệ thống, triệu chứng và kết quả. Bảng bên có thể thu gọn trên màn hình máy tính và mở dưới dạng ngăn trượt trên màn hình nhỏ. Nút gửi và vùng nhập được giữ ở cuối giao diện.

Chương trình phía trình duyệt có cơ chế thoát ký tự HTML trước khi đưa văn bản vào giao diện. Các định dạng đậm, nghiêng và ngắt dòng được xử lý bằng hàm hiển thị đơn giản. Hàm này chưa chuyển cú pháp liên kết nguồn thành thẻ liên kết, nên phần nguồn có thể hiện thành văn bản thay vì thao tác mở được.

Các đoạn định dạng đã khai báo ngưỡng màn hình và giảm chuyển động theo thiết lập người dùng. Những khai báo này là bằng chứng thiết kế giao diện trong mã. Chưa có phép thử trình duyệt tự động trong kết quả hiện tại để kết luận mọi kích thước màn hình đều hoạt động đúng.

Bảng 3.5 mô tả các vùng giao diện đã có và điều kiện hiển thị tương ứng. Đây là cơ sở kiểm tra thiết kế giao diện theo yêu cầu học phần.

@table Bảng 3.5 Thiết kế các vùng giao diện
| Vùng giao diện | Nội dung và hành vi |
| Vùng nhập | Nhận mô tả nhiều dòng, cho phép gửi và giãn chiều cao |
| Vùng hội thoại | Hiển thị lời người dùng, văn bản phản hồi và giờ gửi |
| Bảng triệu chứng | Hiển thị các nhãn được nhận diện từ dữ kiện phiên |
| Bảng kết quả | Hiển thị tên, điểm, mức độ và cờ khuyến nghị |
| Vùng tiến độ | Hiển thị các bước trong khi đang xử lý |
| Nút làm mới | Hủy yêu cầu cũ, xóa hội thoại và dữ kiện phiên |
| Bảng bên trên màn hình nhỏ | Mở bằng nút và đóng khi chạm vùng nền |

Bảng 3.6 tách mục đích sử dụng với điều kiện kiểm tra để tránh xem một thành phần giao diện có mặt là đủ nghiệm thu chức năng.

@table Bảng 3.6 Phân tích các ca sử dụng chính
| Ca sử dụng | Đầu vào | Kết quả cần kiểm tra |
| Đối chiếu triệu chứng | Câu có dữ kiện | Nhận đúng dấu hiệu và giải thích điều kiện khớp |
| Phủ định triệu chứng | Câu có phủ định | Dữ kiện không xuất hiện trong cả hai tập |
| Bổ sung thông tin | Câu trả lời tiếp theo | Cập nhật đúng câu hỏi đang chờ |
| Làm mới | Nút hoặc lệnh | Máy chủ và giao diện về trạng thái rỗng |
| Không có kết quả | Câu ngoài từ điển hoặc không khớp luật | Thông báo thiếu dữ kiện và không giữ kết quả cũ |
| Tra nguồn | Tên bệnh | Trả mục danh mục và liên kết có định danh |

# CHƯƠNG 4
# CÀI ĐẶT VÀ KẾT QUẢ KIỂM TRA

## 4.1 MÔI TRƯỜNG VÀ KHẢ NĂNG TÁI LẬP

Phép kiểm tra được thực hiện trên Windows bằng Python 3.14. Thông tin phiên bản đầy đủ, nền tảng và bộ xử lý được lưu cùng kết quả. Các dữ liệu nguồn ngoài được đọc từ tệp hiện có, không đồng bộ lại trong khi kiểm tra để tránh thay đổi bộ dữ liệu giữa các phép chạy.

Tệp yêu cầu phụ thuộc hiện khai báo Flask từ phiên bản 2.3.0 và gunicorn, chưa khóa phiên bản đầy đủ. Vì vậy, tệp này chưa bảo đảm hai máy sẽ cài cùng một môi trường. Trên Windows, có thể trình diễn cục bộ bằng lệnh chạy app.py. Không nên đồng nhất máy chủ phát triển dùng cho trình diễn với cấu hình vận hành một dịch vụ công khai.

Lệnh chạy kiểm thử hiện có là python -B -m unittest discover -s tests -v. Lệnh tạo bằng chứng cho báo cáo là python -B tools/audit_for_report.py. Tham số -B ngăn phát sinh tệp bộ đệm trong quá trình chạy. Tệp kết quả lưu trong docs/bao_cao/bang_chung để đối chiếu các số liệu của chương này.

## 4.2 KẾT QUẢ KIỂM KÊ MÃ VÀ TRI THỨC

### 4.2.1 Quy mô bộ suy luận

@table Bảng 4.1 Quy mô bộ luật và bộ nhận diện
| Chỉ tiêu | Số lượng |
| Luật đang hoạt động | 52 |
| Mã bệnh hoặc nhóm bệnh | 52 |
| Mã triệu chứng | 60 |
| Mục từ khóa | 559 |
| Mục ánh xạ tên triệu chứng | 146 |
| Chuỗi ánh xạ tên bệnh sang triệu chứng | 15 |
| Luật có liên kết nguồn | 33 |
| Luật chưa có liên kết nguồn | 19 |

Có 6 luật gắn nhãn mức độ thấp, 26 luật gắn nhãn trung bình và 20 luật gắn nhãn cao. Có 38 luật đặt cờ khuyến nghị gặp bác sĩ. Những số liệu này mô tả cấu hình hiện có, chưa thể hiện chất lượng phân loại mức độ trên dữ liệu lâm sàng.

Kiểm tra các mã triệu chứng trong ba tập điều kiện không phát hiện mã nằm ngoài từ điển 60 mã. Đây là điều kiện nhất quán cần có để tránh luật không thể nhận dữ kiện tương ứng. Nó chưa đánh giá được lựa chọn triệu chứng của từng luật có phù hợp về chuyên môn hay không.

### 4.2.2 Truy xuất nguồn

Tỷ lệ luật có ít nhất một liên kết nguồn là 33 trên 52, tương ứng 63,46%. Các liên kết được gắn bằng tên chủ đề phù hợp theo danh sách ánh xạ. Một số luật vẫn chưa có nguồn được gắn, trong đó có những luật thuộc nhóm đang được dùng để tạo kết quả trên giao diện.

Mã gắn nguồn chưa có bảng đối chiếu từng điều kiện, từng câu lời khuyên và phiên bản bài nguồn. Vì vậy, báo cáo không ghi rằng 33 luật đã được chuyên gia duyệt. Khi phát triển tiếp, cần phân biệt trạng thái có liên kết với trạng thái nội dung đã được thẩm định.

## 4.3 KẾT QUẢ KIỂM THỬ HIỆN CÓ

@table Bảng 4.2 Kết quả sáu kiểm thử hiện có
| Nội dung kiểm tra | Kết quả |
| Phân tích danh mục bệnh từ cấu trúc nguồn mẫu | Đạt |
| Giới hạn văn bản lấy trong phần nội dung bài | Đạt |
| Không nhận từ ngắn nằm trong từ dài của câu mẫu | Đạt |
| Gắn đúng chủ đề Nấm da thay vì Nám da | Đạt |
| Trả dữ liệu mặc định khi thiếu tệp tri thức | Đạt |
| Tra tên bệnh không phân biệt dấu | Đạt |

Cả sáu trường hợp đều đạt trong lần chạy phục vụ báo cáo. Phạm vi kiểm thử tập trung vào lớp tri thức và công cụ nhập dữ liệu. Chưa có ca sẵn có nào kiểm tra đầy đủ câu trả lời ngắn, thay đổi triệu chứng qua nhiều lượt hoặc ưu tiên xử lý dấu hiệu nguy hiểm.

Kết quả này cho thấy các hành vi đã nêu trong Bảng 4.2 hoạt động với dữ liệu kiểm tra của chúng. Nó không chứng minh toàn bộ hệ thống không còn lỗi, do những luồng khác vẫn chưa được các kiểm thử này bao phủ.

## 4.4 KẾT QUẢ RÀ SOÁT CÂU TIẾNG VIỆT

### 4.4.1 Kết quả chung

Bộ rà soát bổ sung có 16 câu, trong đó 10 câu cho đúng cả tập khẳng định và tập phủ định mong đợi. Sáu câu còn lại bộc lộ các kiểu lỗi được tổng hợp trong Bảng 4.3. Tập câu này được xây dựng để khảo sát những ranh giới xử lý của chương trình, chưa phải bộ dữ liệu đánh giá tổng quát.

@table Bảng 4.3 Các câu chưa đạt trong phép rà soát ngôn ngữ
| Câu đầu vào | Sai khác quan sát được |
| Tôi buồn nôn | Ghi thêm nôn mửa ngoài buồn nôn |
| toi bi sot va ho | Nhận ho nhưng bỏ sót sốt |
| Tôi muốn hỏi về bệnh viêm phổi | Tự thêm sốt, ho và khó thở |
| Tôi không bị cúm | Tự phủ định bốn triệu chứng của cúm |
| Tôi đã hết sốt, hiện chỉ ho | Vẫn ghi nhận đang sốt |
| Tôi không ho, sau đó ho trở lại | Chỉ ghi nhận phủ định ho |

### 4.4.2 Phân tích nguyên nhân

Trường hợp buồn nôn phát sinh do từ khóa dài và từ khóa nằm bên trong đều được xét mà chưa có cơ chế loại đoạn chồng lấn. Câu không dấu cho thấy việc tra danh mục không dấu và việc nhận diện mô tả triệu chứng không dấu là hai chức năng riêng. Chức năng thứ nhất đã có xử lý bỏ dấu, còn bộ nhận diện triệu chứng chưa áp dụng đầy đủ cách xử lý đó.

Hai câu nhắc bệnh cho thấy việc suy ra triệu chứng từ tên bệnh làm thay đổi ý nghĩa của đầu vào. Phủ định một tên bệnh cũng không đủ căn cứ để phủ định toàn bộ triệu chứng thường gắn với bệnh đó. Hai câu về thời gian cho thấy phạm vi phủ định theo ký tự chưa xử lý được sự thay đổi giữa trước đây và hiện tại.

Các lỗi này cần được giữ lại thành ca hồi quy trước khi sửa bộ nhận diện. Nếu chỉ thêm từ khóa cho từng câu, chương trình có thể đạt ở ví dụ đã biết nhưng tiếp tục sai ở những câu có cùng cấu trúc với từ khác.

## 4.5 KẾT QUẢ KIỂM TRA HỘI THOẠI VÀ MÁY CHỦ

### 4.5.1 Luồng xử lý thông thường

Với mô tả Tôi bị sốt cao và ho khan, hệ thống ghi nhận ba mã tương ứng với sốt, sốt cao và ho. Phản hồi được gửi bằng các sự kiện thông tin đầu lượt, tiến độ, văn bản và hoàn tất. Danh sách kết quả có hai phần tử trong lần chạy được ghi nhận. Báo cáo chỉ dùng ví dụ này để chứng minh đường đi của dữ liệu, không xác nhận kết quả xếp hạng là chẩn đoán đúng.

Đường dẫn trang chủ và trạng thái trả mã 200. Tra danh mục với từ cam cum trả được mục phù hợp. Yêu cầu tra cứu không có từ tìm kiếm trả mã 400. Đường dẫn làm mới và lệnh làm mới bằng văn bản đều xóa dữ kiện phiên phía máy chủ, nhưng hai đường đi chưa đồng bộ hoàn toàn cách xóa bảng bên trên giao diện.

### 4.5.2 Những lỗi còn tồn tại

@table Bảng 4.4 Những vấn đề xác nhận được khi kiểm tra hội thoại
| Trường hợp | Hành vi hiện tại |
| Gửi xin chào | Được nhận diện ý định chào nhưng trả lời theo nhánh thiếu triệu chứng |
| Nói không ho rồi nói ho | Mã ho cùng tồn tại trong tập khẳng định và phủ định |
| Trả lời có sau câu hỏi bổ sung | Không bổ sung được triệu chứng mà câu hỏi đang đề cập |
| Gửi trường nội dung là số | Trả mã 200 kèm chi tiết lỗi kiểu dữ liệu |
| Có dấu hiệu nguy hiểm trong mô tả | Vẫn xử lý qua luồng xếp hạng thông thường rồi mới tạo cảnh báo |

Lỗi trạng thái mâu thuẫn có thể làm thay đổi việc loại luật. Bộ suy luận đọc cả hai tập nên một triệu chứng vừa được người dùng xác nhận vẫn có thể làm luật bị loại bởi tập phủ định cũ. Việc sửa cần thực hiện tại bước cập nhật phiên, không chỉ chỉnh văn bản hiển thị.

Trong ca trả lời ngắn, lượt đầu đặt câu hỏi về một dấu hiệu chưa biết. Lượt sau chỉ có từ có nên từ điển tổng quát không tìm thấy triệu chứng. Dữ kiện không thay đổi và câu hỏi có thể không được đặt lại do bộ đếm các lượt chưa phân biệt rõ. Cần lưu câu hỏi đang chờ và mã dữ kiện cần cập nhật.

Ca nhập sai kiểu cho thấy khối bắt lỗi hiện trả nguyên thông báo kỹ thuật cho người dùng. Cần kiểm tra cấu trúc yêu cầu trước khi gọi các hàm xử lý chuỗi, đồng thời phân biệt mã lỗi của yêu cầu không hợp lệ với một phản hồi đối chiếu bình thường.

### 4.5.3 Những vấn đề xác định từ mã giao diện

Hàm cập nhật bảng triệu chứng và kết quả thoát sớm nếu nhận danh sách rỗng. Khi một lượt mới không có kết quả, chương trình vì vậy chưa có nhánh xóa thẻ cũ trong hai hàm này. Cần bổ sung phép thử giao diện để xác nhận trạng thái mới thay thế trạng thái cũ trong toàn bộ luồng.

Nội dung phủ định được gửi trong sự kiện đầu lượt nhưng giao diện chưa có vùng riêng để hiển thị. Hàm xử lý định dạng chưa chuyển liên kết nguồn thành liên kết có thể mở. Hai vấn đề này làm giảm khả năng người dùng kiểm tra dữ kiện và nguồn của kết quả, dù các thông tin đã có ở phía máy chủ.

## 4.6 TÍNH NHẤT QUÁN CỦA TẬP LUẬT

@table Bảng 4.5 Kết quả đối chiếu bằng tổ hợp tạo từ luật
| Cách tạo tổ hợp | Đứng đầu | Trong ba kết quả đầu |
| Đủ điều kiện bắt buộc và một điều kiện bổ trợ | 48 trên 52 | 52 trên 52 |
| Toàn bộ điều kiện dương của luật | 47 trên 52 | 51 trên 52 |

Với cách tạo thứ nhất, bốn luật không đứng đầu nhưng mã mục tiêu vẫn xuất hiện trong ba kết quả. Với cách tạo thứ hai, năm luật không đứng đầu và một luật không xuất hiện trong ba kết quả. Các kết quả này cho thấy sự chồng lấn điều kiện và ảnh hưởng của cách cộng điểm cần được khảo sát cụ thể.

Không thể sử dụng tỷ lệ 48 trên 52 hoặc 52 trên 52 để quảng bá độ chính xác chẩn đoán. Đầu vào được tạo từ chính điều kiện mà hệ thống dùng để suy luận, nên đây là phép thử thuận lợi cho bộ luật. Một đánh giá độc lập cần có trường hợp được xây dựng và gán nhãn trước khi điều chỉnh luật, kèm tiêu chí chọn ca và quyền sử dụng dữ liệu.

## 4.7 THỜI GIAN XỬ LÝ THỬ NGHIỆM

Phép đo thực hiện 200 lần trên cùng một câu sau 10 lượt làm nóng. Mỗi lần chỉ gọi bộ nhận diện và bộ suy luận, không bao gồm giao thức mạng, tạo văn bản, trình duyệt hoặc nhiều người dùng. Trung vị đo được là 27,37 mili giây và phân vị 95 là 43,51 mili giây.

Phép đo cho thấy hai thành phần cốt lõi có thể xử lý câu mẫu trong thời gian ngắn trên môi trường đã ghi lại. Chưa có căn cứ suy rộng thành thời gian đáp ứng của cả ứng dụng hoặc khả năng chịu tải. Khi bổ sung mô hình hoặc nguồn ngoài vào luồng phục vụ, cần đo lại từng thành phần và toàn bộ yêu cầu.

## 4.8 ĐÁNH GIÁ KẾT QUẢ

### 4.8.1 Kết quả đạt được

Ứng dụng đã có luồng xử lý hoàn chỉnh từ nhập mô tả đến hiển thị kết quả tham khảo. Mã được chia theo trách nhiệm, dữ liệu nguồn ngoài được tách khỏi luật hoạt động và sáu kiểm thử hiện có chạy thành công. Tập luật có định danh, có thể kiểm tra điều kiện và quan sát cách tính điểm.

Quy trình kiểm kê và kiểm tra bổ sung tạo được các tệp bằng chứng để tái lập những số liệu của báo cáo. Các lỗi ngôn ngữ và hội thoại đã được mô tả bằng câu đầu vào và hành vi cụ thể, giúp xác định thứ tự sửa tiếp theo.

### 4.8.2 Giới hạn kỹ thuật

Khả năng hiểu câu còn phụ thuộc nhiều vào từ khóa và khoảng ký tự. Trạng thái hội thoại chưa bảo đảm loại bỏ mâu thuẫn và chưa nối được câu trả lời ngắn với câu hỏi. Các điểm xếp hạng chưa có cơ sở hiệu chỉnh để diễn giải thành xác suất.

Kho nguồn chưa có quy trình duyệt từng điều kiện và lời khuyên. Cảnh báo nguy hiểm chưa được tách thành bước bắt buộc trước suy luận. Một số nội dung lời khuyên trong luật đề cập thuốc và liều lượng trong khi chương trình chưa thu thập đầy đủ điều kiện sử dụng. Nội dung này cần được rà soát chuyên môn trước bất kỳ hướng triển khai nào ngoài trình diễn học thuật.

### 4.8.3 Nội dung cần hoàn thiện

Phiên bản hiện tại đã kết nối được giao diện, bộ nhận diện và bộ suy luận. Các lỗi hội thoại đã tái hiện cần được sửa trước khi mở rộng chức năng. Tập đánh giá độc lập, bước kiểm tra dấu hiệu nguy hiểm và quy trình thẩm định tri thức còn phải được bổ sung.

Mỗi lần sửa cần chạy lại các ca ngôn ngữ và hội thoại đã ghi nhận. Kết quả phải lưu cùng phiên bản mã để xác định thay đổi nào đã khắc phục lỗi và thay đổi nào gây sai lệch ở những trường hợp khác.

## 4.9 KẾT QUẢ THỰC NGHIỆM PHƯƠNG ÁN C

Mục 4.9 ghi lại lượt đối chứng ban đầu gồm 15 tổ hợp. Mục 4.10 trình bày lượt mở rộng hiện hành.

### 4.9.1 Nguồn dữ liệu và cách chia

Giảng viên yêu cầu ba bộ dữ liệu được dùng riêng và năm mô hình được huấn luyện trên từng bộ. Nghiên cứu hoàn thành 15 tổ hợp. Bộ mã hóa và tham số của mỗi lần fit được học từ dữ liệu của đúng tổ hợp. Các tệp nguồn, đường dẫn và mã SHA-256 được ghi trong `data/datasets.json`.

| Nguồn | Phạm vi bản gốc | Dữ liệu dùng trong thực nghiệm | Phân chia |
|---|---|---|---|
| DDXPlus English v2 | 1.292.579 ca mô phỏng, 49 nhãn bệnh | 18.770 train, 4.661 validation, 4.656 test, 47 nhãn ở ca trưởng thành | Giữ ba tập chính thức. Lấy mẫu ngẫu nhiên theo nhãn với seed 42 và giới hạn lần lượt 400, 100, 100 ca mỗi nhãn. |
| UCI Early Stage Diabetes Risk Prediction | 520 dòng, 16 đặc trưng và một nhãn nhị phân | 520 dòng thuộc 251 nhóm đặc trưng. Có 269 dòng lặp đặc trưng. | Năm fold ngoài theo nhóm, validation lấy trong phần học của từng fold. |
| UCI Acute Inflammations | 120 dòng, sáu đặc trưng và hai nhãn nhị phân | 120 dòng thuộc 99 nhóm đặc trưng. Có 21 dòng lặp đặc trưng. | Năm fold ngoài theo nhóm, phân tầng theo tổ hợp hai nhãn. Validation lấy trong phần học của từng fold. |

Sử dụng ZIP DDXPlus English v2 do sinh viên tải từ bản phát hành. Hai ZIP được cung cấp có mã SHA-256 khác nhau ở cấp tệp nén. Mã SHA-256 của từng tệp thành phần trùng nhau cho cả năm tệp. Nghiên cứu sử dụng một bộ DDXPlus. Hai nhóm Bronchiolitis và Croup nằm ngoài tập nhãn được giữ khi lọc ca từ 18 tuổi và áp dụng ngưỡng tối thiểu ở phần train. Sau lấy mẫu, lần lượt loại 30, 12 và 15 dòng thuộc nhóm trùng trong tập train, validation và test. [Bản phát hành DDXPlus English v2](https://doi.org/10.6084/m9.figshare.22687585.v2).

NLICE được thay bằng UCI Early Stage Diabetes Risk Prediction vì điều kiện sử dụng dữ liệu NLICE chưa được xác minh. UCI công bố giấy phép CC BY 4.0 cho cả hai bộ được chọn. Đối chiếu hai bản sao của UCI Acute Inflammations cho kết quả trùng nội dung ở tệp dữ liệu. Hai bản sao của Early Stage Diabetes có cùng 520 dòng sau khi chuẩn hóa cách trình bày CSV. [UCI Early Stage Diabetes](https://doi.org/10.24432/C5VG8H). [UCI Acute Inflammations](https://doi.org/10.24432/C5V59S).

### 4.9.2 Đặc trưng, mô hình và chỉ số

Với DDXPlus, nhãn đích lấy từ PATHOLOGY. Đầu vào là mã bằng chứng, gồm thông tin triệu chứng và tiền sử của nguồn. Tuổi và giới tính phục vụ lọc và nhận diện nhóm ca trùng. Tập DIFFERENTIAL_DIAGNOSIS được loại khỏi đầu vào. Bảng đối chiếu 46 mã hoặc giá trị bằng chứng sang 27 khái niệm triệu chứng cho phép mô hình tiếp nhận dữ kiện tiếng Việt. Những dữ kiện chưa xuất hiện trong chat được giữ ở trạng thái chưa biết trong phiên. Mô hình DDXPlus nhận các đặc trưng dương đã ghi nhận.

Hai bộ UCI giữ nhãn gốc và đặc trưng phù hợp với từng tác vụ. Tuổi và nhiệt độ được mã hóa thành các ngưỡng thứ bậc cố định để năm mô hình dùng cùng biểu diễn. Bộ mã hóa đặc trưng của từng mô hình được fit trong phần học. Hai nhãn UCI Acute Inflammations được xử lý riêng theo từng đầu ra, kể cả khi cả hai cùng dương.

Năm họ được so sánh gồm Logistic Regression, Bernoulli Naive Bayes, Linear SVM, Random Forest và MLP. Mỗi họ có hai cấu hình ứng viên. Cấu hình có macro-F1 validation cao hơn được chọn. Mô hình DDXPlus được đánh giá trên test sau khi chọn theo validation chính thức. Điểm UCI tính từ dự đoán ngoài fold. Mô hình UCI được lưu sau khi chọn theo macro-F1 validation trung bình và fit trên toàn bộ dữ liệu tương ứng.

Accuracy đo tỷ lệ dự đoán đúng. Với UCI Acute Inflammations, một dòng chỉ được tính đúng khi khớp đồng thời hai nhãn. Macro-F1 lấy trung bình F1 theo lớp với phân loại đơn nhãn và theo hai đầu ra dương với UCI Acute Inflammations. Top-3 áp dụng cho DDXPlus. Báo cáo JSON lưu ma trận nhầm lẫn, các ví dụ sai, thời gian và tham số của từng tổ hợp.

### 4.9.3 Kết quả trên ba bộ độc lập

**DDXPlus English v2**

| Mô hình | Macro-F1 validation | Accuracy đánh giá | Macro-F1 đánh giá | Thời gian fit (giây) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0,9955 | 0,9951 | 0,9951 | 7,67 |
| **Bernoulli Naive Bayes** | 0,9964 | 0,9953 | 0,9953 | 0,92 |
| Linear SVM | 0,9955 | 0,9944 | 0,9944 | 4,47 |
| Random Forest | 0,9934 | 0,9931 | 0,9931 | 3,57 |
| MLP | 0,9953 | 0,9944 | 0,9944 | 17,93 |

Macro-F1 của mốc dự đoán lớp phổ biến đạt 0,0009.

**UCI Early Stage Diabetes Risk Prediction**

| Mô hình | Macro-F1 validation | Accuracy đánh giá | Macro-F1 đánh giá | Thời gian fit (giây) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0,8756 | 0,8577 | 0,8497 | 0,59 |
| Bernoulli Naive Bayes | 0,8595 | 0,7942 | 0,7840 | 0,31 |
| Linear SVM | 0,8710 | 0,8423 | 0,8325 | 0,33 |
| Random Forest | 0,9200 | 0,9058 | 0,9002 | 1,96 |
| **MLP** | 0,9206 | 0,8673 | 0,8586 | 4,13 |

Macro-F1 của mốc dự đoán lớp phổ biến đạt 0,3810.

**UCI Acute Inflammations**

| Mô hình | Macro-F1 validation | Accuracy đánh giá | Macro-F1 đánh giá | Thời gian fit (giây) |
|---|---:|---:|---:|---:|
| **Logistic Regression** | 1,0000 | 1,0000 | 1,0000 | 0,26 |
| Bernoulli Naive Bayes | 0,7720 | 0,6083 | 0,7709 | 0,21 |
| Linear SVM | 1,0000 | 1,0000 | 1,0000 | 0,12 |
| Random Forest | 0,9836 | 0,9833 | 0,9898 | 3,00 |
| MLP | 1,0000 | 0,9917 | 0,9957 | 1,84 |

Macro-F1 của mốc dự đoán lớp phổ biến đạt 0,1325.

DDXPlus chọn Bernoulli Naive Bayes theo macro-F1 validation. Mô hình dự đoán sai 22 trong 4.656 ca khi có đầy đủ bằng chứng được dùng, trong khi Top-3 đạt 1,0000. UCI Early Stage Diabetes chọn MLP với macro-F1 validation trung bình 0,9206. Random Forest có macro-F1 ngoài fold cao hơn, đạt 0,9002. Sự khác nhau giữa hai cột phản ánh cách chọn mô hình theo validation đã định trước. Với UCI Acute Inflammations, Logistic Regression được chọn theo thứ tự cố định khi bằng điểm validation với Linear SVM và MLP.

Kết quả UCI Acute Inflammations chịu ảnh hưởng của quy mô nhỏ và cách xây dựng ca theo tri thức chuyên gia. Đánh giá của DDXPlus phản ánh mô hình trên ca mô phỏng cùng nguồn. Các con số cần được đọc theo bộ và theo lượng thông tin đầu vào.

### 4.9.4 Dữ kiện ít và phạm vi hội thoại

Phép thử dữ kiện ít giới hạn mỗi ca ở tối đa ba triệu chứng đã đối chiếu, ưu tiên dấu hiệu mở đầu chính thức khi có ánh xạ. Có 4.192 trong 4.656 ca test mang ít nhất một triệu chứng như vậy. Bernoulli Naive Bayes đạt macro-F1 0,3199 trên phần này, so với 0,9953 khi có đầy đủ bằng chứng được dùng. Khi chỉ dùng toàn bộ triệu chứng có ánh xạ sang chat, macro-F1 đạt 0,3888. Kết quả cho thấy việc mất dữ kiện làm thay đổi đáng kể chất lượng dự đoán.

Demo sử dụng model đã lưu của DDXPlus. Điều kiện hiển thị được chọn trên validation theo nhãn, khoảng cách điểm và số ca đạt. Bước kiểm tra trên test xác nhận ba nhãn được phép hiển thị trong phạm vi trình diễn.

| Nhóm hiển thị | Số ca hiển thị trên test | Tỷ lệ đúng trong các ca hiển thị |
|---|---:|---:|
| Cúm | 69 | 100,00% |
| Viêm phế quản | 30 | 96,67% |
| Trào ngược dạ dày thực quản | 76 | 100,00% |
| Tổng | 175 | 99,43% |

Độ bao phủ hiển thị đạt 175 trên 4.656 ca, tương ứng 3,76% của toàn bộ tập test có 47 nhãn. Tỷ lệ đúng 99,43% tính trên 175 ca được hiển thị. Cách giới hạn phạm vi ưu tiên giữ lại các nhận định có đủ bằng chứng theo quy tắc thực nghiệm. Phần còn lại tiếp tục đi qua luồng ghi nhận triệu chứng và hỏi bổ sung phù hợp.

Bộ luật cũ được đối chiếu trên 400 ca thuộc các nhãn có thể ánh xạ sang phạm vi so sánh. Bộ luật hiển thị nhận định cho 64,50% số ca và đạt 48,00% khi tính cả ca bỏ ngỏ là sai. Tập con này có mẫu số khác với đánh giá toàn bộ DDXPlus.

### 4.9.5 Kiểm thử tiếng Việt và tích hợp

Bộ câu tiếng Việt gồm 160 câu thuộc 40 nhóm diễn đạt có ngữ nghĩa tương đương, bao gồm câu không dấu, câu dùng “tui”, “bữa nay”, phủ định, dữ kiện đã hết và câu hỏi về người khác. Lần rà soát phát hiện lỗi ở các cụm sở hữu và phủ định, trong đó “ợ chua với ho” có thể làm trạng thái ho bị đảo. Sau khi sửa logic và làm rõ một câu có thời điểm mơ hồ, bộ kiểm thử hồi quy đạt 160 trên 160 câu. Phép đo phản ánh bộ câu dùng để rà sửa, còn đánh giá ngôn ngữ độc lập cần một tập câu khác.

Bộ kiểm thử Flask đạt 22 trên 22 ca. Thử nghiệm dùng model đã lưu ghi nhận nhận định cúm từ câu có sốt, ho, đau cơ và ớn lạnh. Lượt “Tui hết ho rồi” cập nhật trạng thái ho và bỏ nhận định cũ. Ca có đau ngực và khó thở chuyển sang luồng cảnh báo. Ca người dùng 12 tuổi đi qua giới hạn phạm vi người trưởng thành. Cơ chế phục vụ web đã được kiểm tra qua Flask test client. Kết nối HTTP loopback từ môi trường kiểm tra gặp lỗi WinError 10013.

### 4.9.6 Tái lập

Chuẩn bị dữ liệu tại các đường dẫn trong `data/datasets.json` và cài phụ thuộc trong `requirements.txt`. Thực nghiệm đã chạy với Python 3.14.3, scikit-learn 1.8.0, numpy 2.4.4 và joblib 1.5.3.

```powershell
.\.venv\Scripts\python.exe -B train.py --check-setup
.\.venv\Scripts\python.exe -B train.py --train-diagnosis
.\.venv\Scripts\python.exe -B train.py --evaluate-vi
.\.venv\Scripts\python.exe -B -m unittest test_app
```

Kết quả tái lập 15 tổ hợp, thông tin phiên bản và dấu kiểm tra dữ liệu nằm ở `artifacts/replay-20261107-224153/`. Ba model được lưu theo tên bộ dữ liệu. Demo nạp `artifacts/ddxplus_best.joblib` từ lượt hiện hành. [Kịch bản trình diễn](BAO_VE_DNC.md)

## 4.10 KẾT QUẢ MỞ RỘNG PHƯƠNG ÁN C

### 4.10.1 Ma trận bảy họ mô hình trên ba nguồn

ExtraTrees được huấn luyện từ đầu trên từng bộ riêng với 80 cây và hai giá trị độ sâu tối đa là 14 và 26. Lượt chạy 10/11/2026 thêm Decision Tree, thử độ sâu 12 và 24. Các họ dùng chung cách chia và tiêu chí Macro-F1 validation trên từng nguồn. Ma trận hoàn thành 21 tổ hợp.

| Nguồn phân loại | Macro-F1 ExtraTrees | Macro-F1 Decision Tree | Họ được chọn theo validation | Macro-F1 của họ được chọn |
|---|---:|---:|---|---:|
| DDXPlus English v2 | 0,9927 | 0,9359 | Bernoulli Naive Bayes | 0,9953 |
| UCI Early Stage Diabetes | 0,8951 | 0,8767 | ExtraTrees | 0,8951 |
| UCI Acute Inflammations | 1,0000 | 1,0000 | Logistic Regression | 1,0000 |

Trên DDXPlus test, khi giữ tối đa ba triệu chứng đã ánh xạ, Logistic Regression đạt Macro-F1 0,5536, ExtraTrees đạt 0,4940 và Bernoulli Naive Bayes đạt 0,3199. Trên validation cùng phép rút gọn, các điểm lần lượt là 0,5590, 0,4984 và 0,3203. Đây là bằng chứng độ khó khi đầu vào ít và là cơ sở chọn ứng viên cho một phép đánh giá hội thoại riêng. Demo dùng Bernoulli Naive Bayes và điều kiện hiển thị cho ba nhãn đã kiểm tra trong mục 4.9.4. [Bảng 21 tổ hợp](../artifacts/experiments.csv) · [Báo cáo chi tiết](../artifacts/experiments.json)

### 4.10.2 Nhận diện thực thể tiếng Việt và truy xuất nguồn

| Nguồn | Phương pháp và kết quả |
|---|---|
| VietMed-NER | Đọc từ và nhãn BIO, giữ cách chia nguồn và loại ba câu lặp giữa các tập. Còn 4.616 câu train, 1.152 câu validation và 3.496 câu test. Chọn LinearSVC theo F1 ở mức cụm từ trên validation. Test F1 micro là 0,4917, so với 0,2351 của mốc gán nhãn thường gặp theo từng từ. Cụm bệnh và triệu chứng đạt F1 0,4072. |
| MedQuAD và LiveQA 2017 | Fit hai chỉ mục TF-IDF trên văn bản câu trả lời. 2.479 dòng CSV tương ứng 1.935 ID câu trả lời duy nhất. Xếp hạng trong nhóm ứng viên được chấm cho từng truy vấn, điểm 3 hoặc 4 là phù hợp. Có 78 truy vấn đủ điều kiện chấm trên 103 truy vấn có phán xét. |
| ViBioMIR | Kiểm kê 1.200 truy vấn và 1.220.598 URL. Có 93 truy vấn khớp từ khóa của các chủ đề chat hiện có, tương đương 7,75%. Hai tệp cung cấp truy vấn và danh mục URL. Tỷ lệ 7,75% đo độ phủ từ khóa. |

| Chỉ mục MedQuAD | nDCG@5 | MRR | Recall@5 |
|---|---:|---:|---:|
| TF-IDF theo từ | 0,6005 | 0,6462 | 0,4738 |
| TF-IDF theo cụm ký tự | 0,6056 | 0,6571 | 0,5117 |

nDCG@5 ưu tiên đưa câu trả lời được chấm phù hợp cao lên đầu. MRR dựa trên thứ hạng câu trả lời phù hợp đầu tiên. Recall@5 đo tỷ lệ câu trả lời phù hợp xuất hiện trong năm vị trí đầu. Các chỉ số áp dụng trong tập ứng viên đã chấm bằng tiếng Anh. VietMed-NER được dùng trong thí nghiệm văn bản cục bộ. Chênh lệch giữa F1 validation 0,7492 và test 0,4917 cần được xem xét khi suy rộng sang lời kể đời thường. [Số liệu và dấu vết nguồn](../artifacts/extensions/extensions.json) · [VietMed-NER](https://huggingface.co/datasets/leduckhai/VietMed-NER) · [MedQuAD](https://github.com/abachaa/MedQuAD) · [ViBioMIR](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR)

Ứng dụng tra cứu bốn chủ đề cảm lạnh, cúm, viêm phế quản cấp và trào ngược với liên kết MedlinePlus đối chiếu từ XML MedQuAD. Hai chỉ mục TF-IDF được lưu để so sánh thực nghiệm. Các điểm nhận diện và xếp hạng được báo cáo riêng với ma trận phân loại.

### 4.10.3 Kiểm thử hội thoại và bối cảnh bệnh do người dùng báo

Hệ thống ghi riêng thông tin bệnh do người dùng cung cấp và các khả năng suy ra từ triệu chứng. Tự báo, nghi ngờ, kết quả xét nghiệm, chẩn đoán được thuật lại, tiền sử và đính chính có trạng thái riêng. Kết quả đánh giá mức độ ưu tiên vẫn dựa trên các dấu hiệu người dùng đã nêu. COVID-19 được hỗ trợ dưới dạng ghi nhận và tra cứu vì bộ nhãn DDXPlus đang dùng không có COVID-19.

Qua Flask test client, hai chế độ có và tắt mô hình phân loại cùng đạt 329/329 lượt trên 138 kịch bản tiếng Việt do nhóm biên soạn, gồm 177 lượt cách nói miền Tây. Số liệu đo hành vi hội thoại và không cung cấp độ chính xác lâm sàng. [Có mô hình](../artifacts/dialogue-context-auto.json) · [Tắt mô hình](../artifacts/dialogue-context-local.json)

Ở phép đối chứng bổ sung, bảy họ mô hình DDXPlus được fit lại với cấu hình đã chọn trong ma trận. Trên 4.146 ca có tối đa ba dấu hiệu ánh xạ, Logistic Regression đạt Macro-F1 xếp hạng 0,5648. Khi tính trên toàn bộ mẫu 4.600 ca, chính sách Bernoulli Naive Bayes đang dùng cho phép đối chiếu 100 ca, trong đó 98 ca đúng nhãn mô phỏng. Các số liệu tách riêng chất lượng xếp hạng, số ca được hiển thị và tỷ lệ đúng trong nhóm đó. [Kết quả đối chứng](../artifacts/diagnosis_sparse_matrix.json)

### 4.10.4 Tái lập trên CPU

Chạy `train.py --train-all` trong môi trường `.venv` từ thư mục dự án. File `artifacts/train.log` ghi các bước xác minh nguồn, huấn luyện, chọn mô hình và đánh giá. Báo cáo JSON ghi phiên bản phần mềm, thời gian và mã SHA-256. [Log lượt chạy](../artifacts/train.log) · [Hướng dẫn tự huấn luyện](TAI_DU_LIEU_VA_TU_TRAIN.md)

# CHƯƠNG 5
# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 5.1 KẾT LUẬN

Đề tài hoàn thành 21 tổ hợp huấn luyện và đánh giá độc lập, với bảy họ mô hình trên từng bộ DDXPlus English v2, UCI Early Stage Diabetes Risk Prediction và UCI Acute Inflammations. Ứng dụng hội thoại tích hợp Bernoulli Naive Bayes học từ DDXPlus để đối chứng kết quả tiếng Việt theo tri thức có nguồn. Lượt tái lập ngày 04/12/2026 lưu chỉ số theo mô hình, cách chọn tham số, hash dữ liệu và kết quả thử Google Chrome trên 56 bản ghi nguồn. [Báo cáo cập nhật](BAO_CAO_TIEN_DO_2026-12-04.md)

Phép thử DDXPlus cho thấy macro-F1 giảm từ 0,9953 với bằng chứng đầy đủ xuống 0,3199 khi chỉ dùng tối đa ba triệu chứng đã đối chiếu. Kết quả này giải thích việc giới hạn phạm vi demo và giữ luồng hỏi bổ sung khi dữ kiện chưa đạt điều kiện hiển thị.

## 5.2 HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

Cần bổ sung tập ngôn ngữ độc lập do nhiều người biên soạn, ghi rõ cách chọn câu và tiêu chí rà nhãn. Trong phần phân loại, có thể thiết kế tiếp phép thử mô phỏng nhiều lượt và đánh giá tác động của thông tin phủ định một cách riêng biệt. Bước tiếp theo cần đo trên bộ đánh giá giữ lại trước khi sửa phương pháp.

Phạm vi demo hiện gồm ba nhóm có kết quả đánh giá phù hợp trên DDXPlus. Việc mở rộng sang nhóm bệnh khác hoặc sử dụng trong môi trường y tế cần bộ dữ liệu và thẩm định tương ứng. Kịch bản bảo vệ ưu tiên trình bày đầy đủ số liệu theo từng bộ và một cuộc hội thoại có sửa dữ kiện.

# TÀI LIỆU THAM KHẢO

## Tài liệu tiếng Việt

Trường Công nghệ số và Trí tuệ nhân tạo (2026), Kế hoạch thực hiện môn học Đồ án 2 chuyên ngành Công nghệ thông tin học kỳ 1 năm học 2026-2027. Số 112/KH-CNS&TTNT ngày 19 tháng 10 năm 2026, Trường Đại học Nam Cần Thơ. Tài liệu học phần được cung cấp kèm dự án.

Trường Đại học Nam Cần Thơ (2016), Quy định về cách trình bày chuyên đề, tiểu luận, khóa luận tốt nghiệp, đồ án tốt nghiệp. Ban hành kèm Quyết định số 309/QĐ-ĐHNCT ngày 08 tháng 12 năm 2016. Văn bản được sử dụng làm căn cứ dàn trang.

## Tài liệu tiếng Anh

Pallets (không ghi năm a), Quickstart. Flask Documentation. https://flask.palletsprojects.com/en/stable/quickstart/. Truy cập ngày 22 tháng 10 năm 2026.

Pallets (không ghi năm b), Streaming Contents. Flask Documentation. https://flask.palletsprojects.com/en/stable/patterns/streaming/. Truy cập ngày 22 tháng 10 năm 2026.

Pallets (không ghi năm c), Testing Flask Applications. Flask Documentation. https://flask.palletsprojects.com/en/stable/testing/. Truy cập ngày 22 tháng 10 năm 2026.

Python Software Foundation (không ghi năm), unittest — Unit testing framework. Python 3.14 Documentation. https://docs.python.org/3.14/library/unittest.html. Truy cập ngày 22 tháng 10 năm 2026.

World Health Organization (2021), Ethics and governance of artificial intelligence for health. Geneva, World Health Organization. https://www.who.int/publications/i/item/9789240029200. Truy cập ngày 22 tháng 10 năm 2026.

# PHỤ LỤC

## Phụ lục A Đối chiếu báo cáo với mã nguồn

@table Bảng A.1 Vị trí kiểm tra các nội dung chính
| Nội dung báo cáo | Tệp và hàm đối chiếu |
| Khởi tạo và cập nhật phiên | app.py, get_session_data và _merge_nlp_into_session |
| Tiếp nhận mô tả | app.py, chat |
| Chọn câu hỏi | app.py, pick_followup_question |
| Nhận diện triệu chứng | nlp.py, extract_symptoms_with_context |
| Phủ định | nlp.py, _find_negation_spans |
| Đối chiếu và tính điểm | engine.py, _check_rule |
| Xếp hạng | engine.py, run_inference |
| Khai báo luật | rules_vie.py, RULES |
| Tra danh mục | knowledge_base.py, search_catalogue |
| Trích xuất nguồn | tools/sync_skds.py, _extract_candidate |
| Bằng chứng của báo cáo | tools/audit_for_report.py |

## Phụ lục B Các tệp bằng chứng

Tệp ket_qua_ra_soat.json lưu số liệu kiểm kê, danh sách đầu vào, đầu ra thực tế, kỳ vọng của các câu tiếng Việt, phản hồi máy chủ, thống kê thời gian và thông tin môi trường. Tệp kiem_thu_hien_co.txt lưu kết quả sáu kiểm thử gốc. Hai tệp nằm trong thư mục docs/bao_cao/bang_chung.

Mỗi tệp nguồn được kiểm kê kèm kích thước và mã băm để đối chiếu phiên bản. Những thay đổi mã nguồn sau ngày kiểm tra có thể làm kết quả khác đi. Trước khi sử dụng số liệu cho bản nộp cuối, cần chạy lại công cụ và cập nhật những phần báo cáo có liên quan.

## Phụ lục C Kịch bản trình diễn đề xuất

Trước hết mở trang chính và nhập một câu mô tả có triệu chứng trực tiếp. Kiểm tra nhãn triệu chứng và nguồn trong phản hồi. Sau đó mô tả một triệu chứng phủ định và sửa lại thông tin ở lượt tiếp theo để kiểm tra cập nhật phiên.

Tiếp tục dùng một ca tạo câu hỏi bổ sung và trả lời bằng có hoặc không. Dùng thêm câu không dấu, câu hỏi nhắc tên bệnh và câu không thuộc phạm vi. Cuối cùng làm mới trong khi yêu cầu đang xử lý và kiểm tra không còn kết quả của phiên cũ. Những trường hợp đang lỗi phải được trình bày như giới hạn hiện có cho đến khi đã sửa và chạy kiểm tra lại.
