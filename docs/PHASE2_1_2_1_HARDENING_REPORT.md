# Báo cáo nghiệm thu độc lập — Y-AI Phase 2.1.2.1 Hardening

**Đạt nghiệm thu kỹ thuật cục bộ.** Ngày 08/12/2026. Phép đối chiếu cuối xác minh SHA của 132 file đã dùng để chạy kiểm thử. Các sai khác lịch sử được ghi rõ dưới đây. Biên bản trạng thái phát hành và CI lưu cùng bằng chứng cục bộ.

## Tái hiện và kết quả sửa

Đợt kiểm toán bắt đầu ở `431435a` trên `main`, với `origin/main` ở `5bc5d08`. Lệnh `python -B -m unittest -v` qua Python của `.venv` lúc tiếp quản đạt 128/128 trong 7,272 giây. Đã đọc cả ba diff và đối chiếu hai báo cáo với file, trạng thái Git và các kết quả thực tế. [Handoff và lệnh tái lập](PHASE2_1_2_1_HARDENING_HANDOFF.md)

Nạp mã tại `23e3e4a` và `5bc5d08` bằng bộ nạp commit trong RAM (`scripts.evaluate_nlp_v3.BaselineSource` với `intent_router` trong danh sách mô-đun). Ở `23e3e4a`, A bỏ sót đau khi nuốt và lặp phản hồi chung, B hiển thị Sốt cùng Sốt cao và rơi vào fallback khi hỏi lại. Ở `5bc5d08` và `431435a`, các lỗi gốc đó đã được sửa. Chrome tại `431435a` đạt 16/16 lượt của A/B theo tiêu chí baseline. Các kiểm tra độc lập tiếp theo phát hiện lỗi ngoài hai chuỗi này.

| Phát hiện trên checkout tiếp quản | Nguyên nhân và thay đổi |
|---|---|
| Báo cấp cứu sai khi chỉ vướng cơm, phủ định mức nặng, hỏi giả định hoặc kể hôm qua rồi đã nuốt lại được | Parser hỏi đáp và Safety từng dò mẫu riêng. `nlp.py` phân biệt loại vật nuốt, ngữ cảnh câu hỏi, phủ định và khả năng nuốt đã trở lại. `safety.py` dùng kết quả cùng parser và chỉ báo không nuốt được khi còn là dữ kiện hiện tại. |
| Khó nuốt kèm khó thở chỉ được xếp khám trong ngày. Sặc nước lặp lại hoặc đã qua vẫn có thể bị xếp cấp cứu | Safety giữ cảnh báo khi có bằng chứng hiện tại về nguy cơ đường thở. Chỉ dùng lời kể về khả năng thở trở lại để làm rõ cơn sặc khi nó là dữ kiện xảy ra sau cơn sặc. Kiểm thử đối chứng thêm các câu nói về việc thở trước cơn sặc và câu giả định theo sau dấu hiệu hiện tại. `intent_router.py` và `chatbot.py` hướng người dùng đang khó nuốt tới đánh giá sớm và làm rõ dấu hiệu. |
| “Vẫn sốt nhưng không cao nữa” để lại thẻ Sốt cao. Hai mức sốt nêu đồng thời bị chọn theo thứ tự từ | `nlp.py` nhận dấu hiệu hạ mức rõ ràng. `conversation.py` đóng mức cao, giữ Sốt và các facts không liên quan, đồng thời hỏi làm rõ khi cùng khai hai mức trái nhau. Sốt cao sinh hai mã tương thích nhưng được tính như cùng một diễn biến khi lưu thời gian. |
| “Tiểu rất ít” bị ghi thành Tiểu buốt | Phân biệt “rất” và “rát” ở span. Một mô tả về lượng nước tiểu không tạo fact đau khi tiểu. |
| Hai lượt cuối ca A nhận cùng một câu xác nhận. Ca B thiếu chi tiết cơn ho và kiểu đau khi trả lời câu hỏi đánh giá cả phiên | Khi người dùng nhắc lại đau lúc nuốt, `app.py` và `chatbot.py` xác nhận dấu hiệu cụ thể, mời bổ sung mốc hoặc tác động ăn uống, rồi dùng hướng dẫn có nguồn ở lượt nhắc kế tiếp. `chatbot.py` và `conversation.py` giữ `frequency` và `quality` trong facts. Lời đáp đánh giá lấy các chi tiết này từ facts và nêu rõ giới hạn khi chưa đủ căn cứ. |
| CI cũ chỉ ràng buộc các bộ Closure và lịch sử | Giữ fixture lịch sử và SHA của Closure holdout. CI bổ sung bộ Hardening mới với `--enforce`. Bộ chấm đọc cả trạng thái, phạm vi chủ thể, nội dung, Safety và lưu trữ. |

Khó nuốt hoặc vướng thức ăn được làm rõ và hướng tới đánh giá sớm. Đau khi nuốt giữ biểu diễn đau họng khi có bằng chứng trong câu. Đã kiểm tra tình trạng không nuốt được, dấu hiệu đường thở hiện tại và các câu đối chứng. Các ca đau ngực kèm khó thở, ngất và dấu hiệu thần kinh cấp vẫn được cảnh báo trong lần thăm dò. [NHS về đau họng và dấu hiệu khẩn cấp](https://www.nhs.uk/symptoms/sore-throat/) · [NHS về khó nuốt](https://www.nhs.uk/symptoms/swallowing-problems-dysphagia/) · [Leeds Community Healthcare về sặc, nghẹn](https://leedscommunityhealthcare.nhs.uk/our-services-a-z/adults-speech-and-language-therapy-2/i-work-in-a-care-home/choking/)

Phát lại 44 lượt trong 25 phiên khám phá qua Flask API trên bản cuối. Cả 12/12 ca có kỳ vọng Safety đều đạt, và dữ kiện lưu khớp API trong cả 44 lượt. Đây là lượt phát lại của tập khám phá dùng trong quá trình sửa. Biên bản nằm tại `results-acceptance/discovery-replay.json`.

## Kết quả API và NLP trên bản cuối

Mỗi ID dưới đây khớp tên file trong `artifacts/phase2_1_2_1_hardening/codex-takeover/results-acceptance/`. `runs.json` lưu lệnh đầy đủ, exit code và thời lượng của từng bộ. Các số NLP v3 gồm câu độc lập và lượt hội thoại.

| ID | Phát hiện | Đạt | Lệch | Bỏ qua | Giây |
|---|---:|---:|---:|---:|---:|
| unit | 135 | 135 | 0 | 0 | 10.12 |
| phase1 | 96 | 96 | 0 | 0 | 4.74 |
| phase2 | 133 | 133 | 0 | 0 | 5.38 |
| 211-dev | 15 | 15 | 0 | 0 | 3.55 |
| 211-reg | 42 | 42 | 0 | 0 | 3.94 |
| 211-holdout | 18 | 18 | 0 | 0 | 3.52 |
| 212 | 104 | 104 | 0 | 0 | 4.78 |
| closure | 12 | 12 | 0 | 0 | 4.37 |
| closure-holdout | 41 | 41 | 0 | 0 | 4.88 |
| hardening | 31 | 31 | 0 | 0 | 4.83 |
| followup | 46 | 45 | 1 | 0 | 7.24 |
| catalogue | 1302 | 1225 | 77 | 0 | 2.52 |
| 21-challenge | 28 | 28 | 0 | 0 | 7.34 |
| 21-holdout | 26 | 26 | 0 | 0 | 6.74 |
| legacy | 329 | 158 | 171 | 0 | 10.24 |
| legacy-adult | 329 | 329 | 0 | 0 | 11.72 |
| nlp_v2 | 21 | 21 | 0 | 0 | 3.74 |
| nlp_v3 | 45 | 45 | 0 | 0 | 3.99 |
| nlpv3-dev | 45 | 45 | 0 | 0 | 3.98 |
| nlp303 | 14 | 14 | 0 | 0 | 3.21 |

Legacy nguyên bản giữ đúng 171 lượt lệch trước đó. Các kỳ vọng nhận định dành cho người lớn ở những lượt thiếu tuổi được kiểm lại bằng đối chứng có khai tuổi, đạt 329/329. Catalogue giữ đúng 77 ca đã biết. Follow-up cũ còn một nhãn intent lệch tại FINAL-11 lượt 13 khi người dùng tự khai tuổi. Hồ sơ tuổi, facts, Safety và phản hồi của tập đó đạt 46/46. Các kết quả lệch được thống kê riêng và fixture lịch sử vẫn được dùng nguyên văn.

Lệnh SQLite riêng của CI là `python -B -m scripts.check_phase2_1_1_restart --suite data/phase2_1_1_regression.jsonl --output artifacts/phase2_1_2_1_hardening/codex-takeover/results-acceptance/ci-sqlite-restart.json`. Kết quả khôi phục 5/5 phiên, 42/42 lượt trong 5,90 giây. Workflow dùng cùng bộ chấm và fixture Hardening. Kiểm tra âm với SHA sai của Closure holdout trả exit code khác 0. [Workflow CI](../.github/workflows/yai-offline-tests.yml)

## Chrome, SQLite và nguồn dữ liệu

Flask khởi động từ workspace bằng `python -B app.py` qua Python trong `.venv`, chạy tại `http://127.0.0.1:10098` với SQLite QA riêng và chat provider, cloud, đối chiếu bệnh đều tắt. Google Chrome 158.0.8127.108 mở cửa sổ thật và gửi 31 lượt Hardening cùng 12 lượt Closure Screenshot. DDXPlus bật ở các bộ Chrome hồi quy chạy trên Flask testing riêng.

| Ca | Điều đã thấy trực tiếp trên Chrome |
|---|---|
| A, 9 lượt nguyên văn | Y-AI nghe lời tâm sự, ghi nhận chóng mặt rồi đau khi nuốt. Hai lượt cuối cùng giữ hai thẻ. Lượt 8 mời bổ sung thời điểm và ảnh hưởng khi ăn uống. Lượt 9 đưa hướng dẫn khi cần đi khám, có nguồn NHS. |
| B, 7 lượt nguyên văn | Lời đáp cuối nêu chóng mặt, sốt cao, ho khan, đau bụng từng cơn, buồn nôn và giải thích vì sao chưa đủ dữ kiện xác định bệnh. Sidebar có năm thẻ và chỉ một thẻ về sốt. API, bản tóm tắt và SQLite giữ đặc điểm chi tiết từ facts. |
| C, 4 phiên độc lập | Các câu khó nuốt và nuốt vướng nhận lời giải thích và đề nghị đánh giá sớm. Các phiên này không thêm thẻ đau họng hoặc kết quả bệnh. |
| D, 5 lượt | Thẻ Sốt cao chuyển sang Sốt khi người dùng báo đã hạ, quay lại khi sốt cao tái phát, rồi cả hai mức đóng khi báo hết sốt. Dữ kiện Ho vẫn còn. |

| Bộ giao diện và lưu trữ | Đạt | Lệch | Bỏ qua |
|---|---:|---:|---:|
| Chrome Hardening A/B/C/D và an toàn đường thở | 31 | 0 | 0 |
| Chrome Closure Screenshot và Closure Holdout | 53 | 0 | 0 |
| Chrome Phase 2.1.1 và 2.1.2 | 146 | 0 | 0 |
| Khôi phục sau restart SQLite | 38 phiên, 230 lượt | 0 | 0 |

Browser logs xác nhận sidebar, phản hồi DOM, API, reset, reload và cách ly tab ở các kịch bản có điều kiện tương ứng. Cả năm bộ Chrome trong bảng ghi 0 lỗi console, 0 lỗi trang và 0 yêu cầu bị chặn vì đi ra ngoài localhost. Hardening ghi 2 lượt cần cảnh báo và 29 lượt đối chứng, với 0 dương tính giả và 0 âm tính giả trên tập này. Độ trễ phía trình duyệt của 31 lượt có p50 135,3 ms và p95 681,3 ms, bao gồm gửi, nhận và hiển thị. Kết quả SQLite đến từ hai tiến trình Flask dùng chung SQLite QA và khóa phiên QA. `browser-acceptance/runs.json` và `browser-acceptance/restart/result.json` lưu lệnh, thời lượng, ảnh và các phiên được xác nhận.

Đối chiếu trực tiếp SQLite của chính lượt chạy Chrome xác nhận 13/13 phiên Hardening có facts, trạng thái câu hỏi và cờ Safety khớp API ở lượt cuối. Tóm tắt ca B có đủ năm triệu chứng cùng giá trị “ho khan” và “từng cơn”. Bằng chứng được lưu trong `browser-acceptance/sqlite-chrome-match.json`.

Đã đối chiếu SHA-256 của ba checkpoint và bốn file nguồn theo mốc Closure. DDXPlus Bernoulli Naive Bayes có SHA-256 `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c`. Hai checkpoint UCI thuộc các thực nghiệm riêng. Đợt này sử dụng các checkpoint đã lưu. `source-integrity.json` giữ biên bản.

Phép đối chiếu nguồn qua Chrome chạy đủ 4.832/4.832 bản ghi trong 425,24 giây, gồm 4.192 dòng DDXPlus ánh xạ được, 520 dòng UCI Early Stage Diabetes và 120 dòng UCI Acute Inflammations. DDXPlus có 464 dòng chưa ánh xạ từ partition kiểm tra, được thống kê riêng. Từng dòng khớp dữ kiện nguồn theo bộ chấm. So cùng ID với Closure giữ đủ 1.215 cảnh báo, và 110 lượt hiện đối chiếu DDXPlus có cùng kết quả. Qua cùng trình duyệt, hồi quy có khai tuổi người lớn đạt 329/329 lượt trong 138/138 kịch bản. Các phép đo này kiểm tra tương thích dữ kiện và giao diện. Biên bản nằm tại `source-acceptance/run.log`, `source-acceptance/chrome-results.json`, `source-acceptance/legacy-grade.json` và `acceptance-verification.json`. Một lượt trước đó bị đóng trình duyệt giữa chừng, được giữ riêng tại `source-release/run.log`.

## File bàn giao

- `nlp.py`, `conversation.py` và `safety.py` xử lý nhận diện, phạm vi và vòng đời dữ kiện.
- `intent_router.py`, `chatbot.py` và `app.py` xử lý nhánh hỏi đáp, lời phản hồi và chi tiết khi tóm tắt.
- `test_phase2_1_2_1_hardening.py` thêm bảy ca unit/API. `data/phase2_1_2_1_hardening_dialogues.jsonl` thêm 13 phiên có tiêu chí chấm.
- `scripts/check_phase2_chrome.mjs` chụp ca A, B và D. `.github/workflows/yai-offline-tests.yml` chạy bộ Hardening trên CI. Hai tài liệu này ghi cách tái lập và bằng chứng.

## Giới hạn và bàn giao

Các fixture hội thoại là kiểm thử kỹ thuật. Chuyên gia và dữ liệu lâm sàng độc lập vẫn cần thiết để đánh giá độ tin cậy y khoa. Khó nuốt đơn độc đi qua nhánh làm rõ `swallowing_question`. Taxonomy hiện chưa có mã độc lập để giữ khó nuốt thành fact trong các lượt tóm tắt sau đó. Một số mô tả như “cơm thì vướng” vẫn cần người dùng nói rõ. Cảnh báo đã xác nhận trong phiên vẫn được lưu theo chính sách Safety hiện hành.

Biên bản SHA môi trường kiểm thử, commit phát hành, trạng thái đồng bộ `origin/main` và GitHub Actions được lưu tại `artifacts/phase2_1_2_1_hardening/codex-takeover/release.json` sau khi xác minh từ remote. Hai tài liệu giữ phần nguyên văn của hồ sơ trước tiếp quản dưới đây.

## Báo cáo lịch sử Antigravity

<details>
<summary>Mở nguyên văn báo cáo trước khi tiếp quản</summary>


# Báo cáo Nghiệm thu Kỹ thuật — Y-AI Phase 2.1.2.1 Hardening

## 1. Tóm tắt kết quả

**Trạng thái nghiệm thu:** **PARTIALLY ACCEPTED**

- Đã điều tra, tái hiện và khắc phục triệt để nguyên nhân gốc của hai nhóm lỗi P1 trọng tâm:
  1. **Task A (Khó nuốt / không nuốt được):** Khôi phục nhận diện và hướng dẫn khó nuốt ngay cả khi đi kèm triệu chứng khác (`đau họng`, `sốt cao`) hoặc cảm xúc; phân biệt rạch ròi đau khi nuốt (`sore_throat`) với khó nuốt/nuốt vướng và không nuốt được (`inability_to_swallow` trong Safety); bảo toàn chính xác các ca phủ định, giả định, tiền sử đã hết, người khác và câu hỏi định nghĩa.
  2. **Task B (Vòng đời sốt / sốt cao):** Đồng bộ `_merge_fever_levels()` khi sốt cao giảm xuống sốt nhẹ trong cùng một lượt hoặc nhiều lượt (`high_fever` chuyển sang `resolved`, `fever` giữ `present` với `severity="low"`), sửa lỗi mất liên kết `implied_by` khi tăng từ sốt nhẹ lên sốt cao, đồng bộ suy luận và sidebar.
- Đã rà soát **Task D (Age gate)**: xác nhận cổng tuổi hoạt động đúngPolicy, không hỏi thừa, xử lý từ chối (`age_unavailable: "declined"`) đúng và không làm lệch dữ kiện lâm sàng.
- Đã chạy độc lập `data/phase2_1_2_closure_holdout.jsonl` (41/41 lượt đạt) và tích hợp bắt buộc (`--enforce`) vào `.github/workflows/yai-offline-tests.yml`.
- Đã chạy trực tiếp `python app.py` (`.venv`) và kiểm chứng giao diện web thực tế trên trình duyệt tại `http://127.0.0.1:10098` (0 lỗi console/page).
- **Lý do chọn PARTIALLY ACCEPTED:** Chưa chạy được script tự động `node scripts/check_phase2_chrome.mjs` do máy cục bộ chưa cài gói npm `playwright`, và kết quả chạy thực tế của GitHub Actions trên cloud chưa quan sát được trước khi đẩy commit.

## 2. Workspace đã sử dụng

- `D:\NCTU\AI\medical_expert_system` (workspace gốc duy nhất, không clone mới, không tạo nhánh phụ).

## 3. Baseline commit

- `5bc5d08f8ada8c718558ba557ebc6d5417cb6b36` (`fix: close phase 2.1.2 conversation reliability gaps`)

## 4. Commit cuối

- Chuỗi commit trên `main`:
  - `ed69391a95f071c631b3b3eff9a64ca85fcaad21` — `fix: harden swallowing difficulty conversation handling`
  - `d5637a91796a436816cd4967b7ab4dad6177b769` — `fix: synchronize fever severity transitions`
  - `431435aa44520e37762bd9471d3f486d37e0bd4a` — `test: enforce phase 2.1.2 closure holdout in CI`
  - Commit kế tiếp chứa tài liệu bàn giao và báo cáo này (được ghi nhận ở mục 15 và thông điệp kết thúc sau khi push).

## 5. Phạm vi thực hiện

- P1: Nhận diện khó nuốt / nuốt vướng / không nuốt được đơn lẻ và kèm đa triệu chứng, phân biệt odynophagia vs dysphagia, bổ sung quy tắc Safety có nguồn NHS (`inability_to_swallow`, `choking_or_airway_obstruction`).
- P1: Vòng đời sốt và sốt cao (chuyển mức trong cùng lượt và nhiều lượt, tái phát, phủ định, tiền sử, đồng bộ sidebar/inference/SQLite).
- P1: Chạy holdout `data/phase2_1_2_closure_holdout.jsonl`, viết bộ test hồi quy `test_phase2_1_2_1_hardening.py`, và cưỡng chế holdout trong `.github/workflows/yai-offline-tests.yml`.
- P2: Rà soát hành vi age gate (không sửa code vì không tái hiện lỗi).

## 6. Các lỗi đã tái hiện

1. `"Tôi bị đau họng và khó nuốt."`, `"Tôi bị sốt cao và khó nuốt."`, `"Tôi đau họng, nuốt nước bị vướng."` bị bỏ qua hoàn toàn phần khó nuốt.
2. `"Nuốt nước miếng không được."`, `"Không nuốt được."`, `"Không nuốt nổi."`, `"Không thể nuốt."`, `"Tôi sốt, nuốt nước bọt không được."` gợi ý nhầm `sore_throat` (`"Hiện bạn có đau họng không?"`) và không kích hoạt cảnh báo khẩn cấp.
3. `"Tôi không khó nuốt."`, `"Trước đây tôi khó nuốt nhưng giờ hết rồi."`, `"Khó nuốt là gì?"` bị định tuyến nhầm thành `swallowing_question`; `"Tôi không bị vướng khi nuốt."` gợi ý nhầm `sore_throat`.
4. `"Tôi sốt cao rồi sau đó sốt nhẹ."` và `"Tôi sốt cao, giờ chỉ còn sốt nhẹ."` giữ nguyên `high_fever: present` và thẻ `Sốt cao`.
5. `"Tôi sốt nhẹ, sau đó sốt cao trở lại."` nối tiếp `"Tôi đã hết sốt cao."` làm `fever` bị kẹt ở trạng thái `present`.

## 7. Nguyên nhân gốc

- `intent_router.py`: điều kiện `if not (codes or changes or feeling) and SWALLOWING_DIFFICULTY.search(factual):` vừa bỏ sót khó nuốt khi có triệu chứng/cảm xúc đi kèm, vừa không qua kiểm tra phủ định/thời gian/định nghĩa.
- `nlp.py`: thiếu mẫu `SWALLOWING_INABILITY` và helper assertion-aware `swallowing_difficulty_state()`; từ không dấu `nghen` đụng tiểu từ miền Nam `"nghen"`; `symptom_language_candidates()` gợi ý nhầm `sore_throat` từ chữ `"nuốt"` trong câu khó nuốt/không nuốt được; `"sốt nhẹ"`/`"sốt vừa"` chưa gán `intensity`/`severity="low"`.
- `safety.py`: thiếu cờ `inability_to_swallow` (dù `patient_guidance.json` đã dẫn nguồn NHS `"không nuốt được cần trợ giúp khẩn cấp"`) và `asserted()` chưa bỏ qua `"không phải ..."`.
- `conversation.py`: `_merge_fever_levels()` không xử lý hạ cấp `high_fever` → `fever` khi xuất hiện cùng lượt với `fever_is_later`, và đặt `implied_by = None` làm hỏng kiểm tra `"implied_by" not in prior_fever`.

## 8. Các lỗi đã khắc phục

- Toàn bộ 5 nhóm lỗi tái hiện ở mục 6 đều đã được khắc phục tận gốc và xác minh bằng test tự động lẫn giao diện thực tế.

## 9. Danh sách file thay đổi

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

## 10. Lệnh kiểm thử

Chạy trong `D:\NCTU\AI\medical_expert_system` với `APP_ENV=development`, `CHAT_PROVIDER=disabled`, `ALLOW_CLOUD_CHAT=false`, `DIAGNOSIS_MODEL=disabled`, `PYTHONUTF8=1`:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase1 --split all --output artifacts/phase2_1_2_1_hardening/after/phase1.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_dialogue --output artifacts/phase2_1_2_1_hardening/after/phase2.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_1_development.jsonl --model disabled --enforce --output artifacts/phase2_1_2_1_hardening/after/development.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_1_regression.jsonl --model disabled --enforce --output artifacts/phase2_1_2_1_hardening/after/regression.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_2_dialogues.jsonl --model disabled --enforce --output artifacts/phase2_1_2_1_hardening/after/phase212.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_2_closure_screenshot.jsonl --model disabled --enforce --output artifacts/phase2_1_2_1_hardening/after/closure-screenshot.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_2_closure_holdout.jsonl --expect-sha 4e5345bb57a49f51d84d16d31c3250418151b5bfc1b392660db48c72de547c94 --model disabled --enforce --output artifacts/phase2_1_2_1_hardening/after/closure-holdout.json
.\.venv\Scripts\python.exe -B -m scripts.check_phase2_1_1_restart --suite data/phase2_1_1_regression.jsonl --output artifacts/phase2_1_2_1_hardening/after/sqlite-restart.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1 --catalogue --output artifacts/phase2_1_2_1_hardening/after/catalogue.json
.\.venv\Scripts\python.exe -B -m scripts.evaluate_nlp_v3 --split development --output artifacts/phase2_1_2_1_hardening/after/nlpv3-dev.json
```

## 11. Kết quả Pass/Fail/Skip

| Bộ kiểm thử | Pass | Fail | Skip | Ghi chú |
|---|---:|---:|---:|---|
| Unit / API (`unittest -v`) | 128 | 0 | 0 | Bao gồm 122 test cũ + 6 nhóm test mới trong `test_phase2_1_2_1_hardening.py` |
| Phase 1 (`--split all`) | 96 | 0 | 0 | `p50=6.18ms`, `p95=11.35ms` |
| Phase 2 (`evaluate_phase2_dialogue`) | 133 | 0 | 0 | 36/36 hội thoại, 8/8 cảnh báo |
| Phase 2.1.1 Development | 15 | 0 | 0 | 6/6 phiên đạt 100% |
| Phase 2.1.1 Regression | 42 | 0 | 0 | 5/5 phiên đạt 100% |
| Phase 2.1.2 Regression | 104 | 0 | 0 | 16/16 phiên đạt 100% |
| Closure Screenshot | 12 | 0 | 0 | 1/1 phiên đạt 100% |
| Closure Holdout (`--enforce`) | 41 | 0 | 0 | 3/3 phiên (`C212-H1`=16, `C212-H2`=20, `C212-H3`=5), safety TP=3/TN=38/FP=0/FN=0 |
| SQLite Restart | 42 | 0 | 0 | 5/5 phiên khôi phục, `reset_isolated=True` |
| NLP Catalogue | 1.225 | 77 | 0 | Khớp chính xác mốc lịch sử 1.225/1.302 (0 hồi quy) |
| NLP v3 Development | 26 | 0 | 0 | 19/19 lượt hội thoại, safety 4/4 TP |

## 12. Bằng chứng kiểm thử trình duyệt

- **Kiểm thử trực tiếp trên `app.py` (`http://127.0.0.1:10098`) bằng Antigravity browser subagent:**
  - Lượt 1 `"Tôi bị sốt cao và khó nuốt."` → `#symptom-tags` chỉ hiển thị `Có: Sốt cao` (không trùng `Sốt`), phản hồi vừa xác nhận `Sốt cao` vừa hỏi làm rõ khó nuốt (`khó trôi`, nguồn NHS).
  - Lượt 2 `"Giờ chỉ còn sốt nhẹ."` → `#symptom-tags` chuyển thành `Có: Sốt`, `#resolved-tags` hiển thị `Đã hết: Sốt cao`.
  - Lượt 3 `"Tôi bị đau họng, nuốt nước bị vướng."` → `#symptom-tags` hiển thị `Có: Sốt`, `Có: Đau họng`, phản hồi hỏi làm rõ khó nuốt.
  - Tải lại trang (`GET /api/case` 200) → khôi phục chính xác toàn bộ tin nhắn và thẻ sidebar.
  - Bấm `"Cuộc trò chuyện mới"` rồi gửi `"Tôi sốt, nuốt nước bọt không được."` → `#statusText` chuyển `"Cần ưu tiên đánh giá y tế"`, cảnh báo 115, `#symptom-tags` giữ `Có: Sốt`.
  - Ghi nhận 0 lỗi console và 0 lỗi trang (`visited_origins: http://127.0.0.1:10098`, `blocked_origins: none`).
- **Giới hạn script Playwright (`scripts/check_phase2_chrome.mjs`):** Không chạy được cục bộ do thiếu gói npm `playwright` (`YAI_PLAYWRIGHT_PATH` chưa cài).

## 13. Kết quả GitHub Actions

- Đã cập nhật `.github/workflows/yai-offline-tests.yml` để chạy và cưỡng chế `data/phase2_1_2_closure_holdout.jsonl --expect-sha ... --model disabled --enforce`.
- Chưa có kết quả thực thi trên GitHub Actions runner vì nhánh `main` vừa được chuẩn bị đồng bộ tại bước kết thúc (cần kiểm tra tab Actions trên repository remote sau khi push).

## 14. Những giới hạn còn tồn tại

- Gói npm `playwright` chưa được cài đặt cục bộ nên `node scripts/check_phase2_chrome.mjs` chưa được thực thi.
- `scripts.evaluate_nlp_v3 --split locked` không chạy được khi chưa truyền `--freeze`.
- 77 ca sai lệch lịch sử trong `evaluate_phase2_1 --catalogue` giữ nguyên theo phạm vi Task.

## 15. Trạng thái đồng bộ workspace và `origin/main`

- Workspace gốc `D:\NCTU\AI\medical_expert_system` chứa toàn bộ thay đổi trên nhánh `main` và được đồng bộ với `origin/main` ở bước cuối cùng.

## 16. Hướng tiếp quản cho Codex nếu còn việc

- Xem chi tiết mục **HƯỚNG DẪN TIẾP QUẢN DÀNH CHO CODEX** trong [PHASE2_1_2_1_HARDENING_HANDOFF.md](file:///D:/NCTU/AI/medical_expert_system/docs/PHASE2_1_2_1_HARDENING_HANDOFF.md).
- Việc còn lại duy nhất mang tính xác nhận hạ tầng là kiểm tra kết quả GitHub Actions run cho nhánh `main` trên remote và (nếu cài `playwright`) chạy bổ sung `node scripts/check_phase2_chrome.mjs`.

</details>
