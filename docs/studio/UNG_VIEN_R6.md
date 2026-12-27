# Bản ứng viên R6 của LiveWall Studio

**Đây không phải bản phát hành.** Chưa có tag, chưa có release, chưa đóng băng chính thức. Trang này nói bản nào đã được kiểm, bằng chứng nằm ở đâu, còn thiếu gì, và quay lại bản cũ thế nào.

## 1. Bản nào

| | |
|---|---|
| Commit trên `main` (chương trình) | `3ea8f77ba6a21138471bc5666637b802b0c750fe01c72a202d5233de29667a63` |
| Số của chương trình, ở dòng "Bản Studio" của `--doctor` | `8b48b290307e` |
| Bắt đầu từ (bản Studio đã kiểm gần nhất) | `853c0ad8` (PR #70) |
| Bản đo của R4, trước khi có Studio | `0ce45fb3` |
| Gói Python của Studio | `scripts/studio.lock`, SHA-256 `3f44ec655af9e0e6137729a4fd4a13129ce56d941241f7e22f42d31edde65764` |
| Model (chỉ khi dùng camera) | `livewall/studio/models.py`: `hand_landmarker.task` `fbc2a300…3607cde1`, `pose_landmarker_lite.task` `59929e1d…690d574a` |
| Hồ sơ dạy đầu tiên | 3 Ánh sáng, 1 Lực hút, 2 Sóng nước. Bốn cảnh kia chạy được nhưng ghi là thử nghiệm |

Trang này và phiếu thử được thêm vào sau commit đó, không sửa gì trong chương trình. Số ở dòng "Bản Studio" được tính từ mọi tệp của Studio, nên nó đứng yên khi chỉ sửa tài liệu và đổi khi sửa một chữ trong chương trình. **Phiếu thử nào ghi số khác thì không nói về bản này.**

## 2. Trạng thái

| Hồ sơ | Phần mềm | Thiết bị thật |
|---|---|---|
| Chuột và bàn phím | Kiểm tự động: **PASS**. Riêng tốc độ, trên máy ảo không có card đồ họa, với tường 1920 × 1080: **FAIL** (vẽ bằng CPU: 4 trên 9 lượt đạt; OpenGL: 0 trên 9) | **NOT RUN**: chưa có Windows, card đồ họa hay máy chiếu nào |
| Bàn tay | Kiểm tự động với tay viết sẵn và ảnh tĩnh: **PASS**. Riêng độ trễ từ camera, trên máy ảo đó: **FAIL** (không có tường 114 đến 154 ms, có tường 143 đến 171 ms ở ba bài đầu; mốc 80 ms), và khi có tường thì không bài nào giữ được 30 hình/giây. Mất tín hiệu tay: đạt mốc 250 ms ở 60 hình/giây khi không vẽ hình, **FAIL** 2 trên 12 lần khi CPU phải vẽ từng hình | **NOT RUN**: chưa có webcam nào |
| Dáng người (cảnh 6), Penumbra, buổi đo R4 | OUT OF SCOPE | hồ sơ riêng, không nằm trong lần này |

Theo cách gọi trong yêu cầu của anh: phần mềm của R6 đã **xong, đang chờ thiết bị** (AWAITING HARDWARE). Không có lỗi phần mềm nào đang chặn việc thử. Những mục FAIL ở phần 4 là về tốc độ trên một máy ảo không có card đồ họa; laptop thật có đạt không thì **chưa biết**. Những chỗ còn yếu đã biết: `docs/HANDOFF.md`, mục A5.

## 3. Từ lỗi tới sửa

| Lỗi tìm thấy ở 853c0ad8 | Cách làm nó hiện ra | PR | Test giữ nó | Kết quả |
|---|---|---|---|---|
| Hình camera trả lời trễ 590 ms vẫn điều khiển ánh sáng tới giây 0,79 | mẫu thử thứ nhất trong yêu cầu của anh | #71 | `tests/test_studio_timing.py` | dùng tối đa 250 ms từ lúc hình camera tới máy |
| Báo "95 % là 662 ms" dù không bàn tay nào được dùng | mẫu thử thứ hai | #71 | như trên | không có số thì ghi trống và lý do |
| **O** trong trang giải thích làm chương trình tắt | `crash.py` của người viết, hai mẫu của qc | #71 | `tests/test_studio_camera.py` | sáu cảnh có tay đều đi tiếp |
| **B** cùng lúc với **E** phải chờ tới 434 ms | `tools/studio_report.py keys` | #72 | `tests/test_studio_keys.py` | hình tối ở ngay hình kế tiếp |
| Bàn tay của cảnh trước đi vào cảnh sau; mất tay giữa lúc chụm vẫn phóng hành tinh | dãy open, pinch, pinch, gone, gone, open trong yêu cầu | #73 | `tests/test_studio_hands.py` | mẫu viết sẵn, 1080 lần: 228 lần tạo ra vật không ai thả, nay 2. Đổi lại, máy hay lạc bàn tay, tay kéo quá nhanh hoặc run nhiều thì cú chụm thật cũng khó thành |
| Đáp án đúng luôn cùng một chỗ | hạt giống 1 đến 12, ba câu mỗi lượt | #74 | `tests/test_studio_lessons.py` | cảnh 1, 2, 3, 7: không lần nào trùng câu ngay trước |
| `Studio.cmd` mở cả một bản cài thiếu tệp, sai bản gói, hoặc cài theo danh sách gói cũ | `tools/check_setup.py`, 25 bước thật trên một Windows của GitHub | #75 | `tests/test_studio_setup.py` | `--check` nói thiếu gì, cài lại không cần mạng khi đủ gói |
| Số đo không ghi đã chạy bản mã nào | đọc tệp trong `studio-report` | #75 | `tests/test_studio_record.py` | mỗi lần chạy một tệp có mã, máy, màn hình, camera |
| Không lệnh nào đo ba lượt 120 giây và tự kết luận cho một hồ sơ | đọc danh sách lệnh của `tools/studio_report.py` | #75 | `tests/test_studio_report_tool.py` | lệnh `pilot`: PASS, FAIL hay INCONCLUSIVE. Reviewer và qc tìm ra năm nhịp chậm mà bản đầu của nó vẫn cho đạt; nay cả năm đều FAIL |
| Máy không có OpenGL 3.3: ba bài đầu chỉ 14 đến 21 hình mỗi giây, ở mức nhẹ nhất cũng vậy | `tools/studio_report.py profile --renderer cpu` | #77 | `tests/test_studio_render.py`, `tests/test_studio_window.py` | 35 đến 55 ở mức nhẹ nhất khi chưa có cửa sổ tường; chữ và mũi tên như cũ, ánh sáng và viền đèn thô hơn |
| Lời cho giáo viên ở cảnh 1 nói sai chỗ đặt lại nguồn; lời dặn về người lớn chỉ hiện sau khi tải model | các lượt kiểm độc lập | #78 | `tests/test_studio_field.py`, `tests/test_studio_setup.py` | lời đúng với hình; dặn trước khi tải |
| Mọi số tốc độ trước đó đo khi chưa có cửa sổ tường. Có tường 1920 × 1080 thì máy ảo này chậm đi 20 đến 30 % | lệnh `pilot --display 1` trên hai màn hình ảo, nhìn cửa sổ từ bên ngoài | #79 | `tests/test_studio_window.py` | không có card đồ họa thì mỗi hình bớt 2 đến 5 ms, hình trên tường giống hệt. Máy ảo này **vẫn không giữ được** 30 hình mỗi giây với tường 1920 × 1080 |
| Lệnh `pilot` coi một cửa sổ tường 400 × 225 là lượt đo sạch | hai lượt kiểm độc lập của #79 | #79 | `tests/test_studio_report_tool.py` | cửa sổ tường không phủ kín màn hình thì lượt đó là INCONCLUSIVE. Lệnh không thấy cửa sổ bị che hay bị thu nhỏ: người thử phải nhìn tường |
| AC-6.1: giới hạn chưa có test ở đúng mốc | đọc `tests/test_dotcheck.py` | #76 | `tests/test_dotcheck.py` | công thức vốn đã đúng |

Số ở cột cuối đo lúc sửa từng lỗi, ở bản mã của PR đó. Số của chính bản ứng viên ở phần 4.

## 4. Bằng chứng

Mục lục bằng chứng. Trừ dòng về Windows, mọi số của Studio đo ở `3ea8f77b` trên một máy ảo Linux 4 nhân **không có card đồ họa**, không có gì khác chạy cùng. Chúng không nói gì về laptop thật. Số cũ (853c0ad8; riêng dòng **B** và **Q** là `2c7e724`, bản #71, ngay trước khi sửa phím) và số mới đo xen kẽ trong cùng buổi thì mới đặt cạnh nhau.

| Kiểm | Kết quả | Tình trạng |
|---|---|---|
| Năm lệnh Core của đề bài, ở `4572af0` (cùng cây tệp) | 67 đạt, 0 hỏng, 0 thiếu, 3 không tính vì không phải máy chuẩn, 8 chờ thiết bị, ở seed 0, 2000, 1000; trước vòng: y như vậy. Bốn số khác đi, đều là thời gian: bảng dưới | PASS |
| Tệp được bảo vệ, `MILESTONE`, `acceptance.yaml` | không đổi | PASS |
| `--self-test --headless`, bảy cảnh | 7 trên 7 | PASS |
| Test của Studio, chạy bằng Python của Studio trên màn hình ảo (phiên qc, cùng chương trình) | 1194 đạt, 1 bỏ qua. Cả kho bằng Python của Core: 3371 đạt, 9 bỏ qua | PASS |
| Hình đổi khi có tay (`response`) | ngay hình thứ 1, cả bảy cảnh, ba hạt giống | PASS |
| **B** và **Q** trong lúc máy chuẩn bị câu hỏi, có tường 1920 × 1080 (`keys`) | lâu nhất, cũ → mới: **B** cùng lúc với **E** 407 → 30 ms; **B** sau **E** 342 → 101 ms; **Q** sau **E** 365 → 135 ms | PASS |
| **B**, **Q** gõ thật vào cửa sổ, 18 lần ở ba bài đầu, không có tường | tối sau 34 đến 65 ms, thoát sau 167 đến 274 ms | PASS |
| Tay mất tín hiệu (`silence`), mốc 250 ms | 217 ms ở 60 hình/giây, không vẽ hình; 2 trên 12 lần quá mốc (259 và 267 ms) khi CPU phải vẽ từng hình | PASS khi không vẽ, FAIL khi CPU phải vẽ |
| Mỗi cảnh 20 lần (`cycles`) | bộ nhớ sau lần 20 hơn sau lần 4 nhiều nhất 1,6 MB (cảnh 1), các cảnh khác dưới 0,4 MB | PASS |
| 30 phút liền, bảy cảnh, có tường 1920 × 1080 (`soak`) | cả hai cách vẽ đều không lỗi, bộ nhớ không tăng dần: CPU 242 MB sau phút thứ 5, 238 MB lúc cuối; OpenGL 402 và 402 MB. 325 và 326 lần làm việc của một phím, 25 lần đổi cảnh, 26 lần làm lại. Lần đứng hình lâu nhất 0,3 giây | PASS về độ bền; chuyển động viết sẵn, không có camera |
| `pilot` chuột, tường 1920 × 1080, vẽ bằng CPU | 4 trên 9 lượt đạt: cảnh 3 cả ba, cảnh 1 một, cảnh 2 không | **FAIL** trên máy ảo này |
| `pilot` chuột, tường 1920 × 1080, OpenGL không có card đồ họa | 0 trên 9 lượt | **FAIL** trên máy ảo này |
| 30 hình/giây và 40 ms, không có tường, mức nhẹ nhất, hai lượt 15 giây mỗi cảnh (`pace`) | OpenGL: mọi cảnh trừ cảnh 7. CPU: cảnh 1, 3, 4 ở cả hai lượt; cảnh 2 và 6 một trong hai; cảnh 5 và 7 không | PASS hoặc **FAIL** theo từng cảnh như bên cạnh |
| 60 hình/giây ở mức cao nhất, OpenGL (`pace`) | 10 đến 24, không có tường | **FAIL** trên máy ảo này |
| Từ camera tới hình, mốc 80 ms (`camera`, ảnh tĩnh, OpenGL) | ở 95 % số hình: không có tường 114 đến 154 ms, cả bảy cảnh, 20 đến 33 hình/giây (chỉ cảnh 3 giữ được 30); có tường 1920 × 1080, ba bài đầu, phiên qc đo một lượt: 143 đến 171 ms, 15 đến 21 hình/giây | **FAIL** trên máy ảo này |
| Cài trên Windows (máy của GitHub, #75 tới #79) | 25 trên 25 bước, một cửa sổ phủ kín màn hình | PASS; laptop thật: NOT RUN |
| `pilot` với card đồ họa, máy chiếu, webcam, người chơi thật | | NOT RUN: không có thiết bị |

Bốn giá trị của Core khác đi giữa đầu vòng (853c0ad8) và cuối vòng, mỗi seed một lần chạy; 66 giá trị kia giống hệt. Không lệnh Core nào nạp mã của Studio, nên đây là dao động của máy:

| AC | Giới hạn | Seed 0 | Seed 2000 | Seed 1000 | Tình trạng |
|---|---|---|---|---|---|
| AC-3.1 (ms) | ≤ 25 | 11,51 → 13,01 | 11,38 → 10,60 | 11,57 → 10,10 | SKIP_MACHINE (PASS) |
| AC-3.2 (ms) | ≤ 5 | 2,61 → 3,14 | 2,55 → 2,39 | 2,57 → 2,18 | SKIP_MACHINE (PASS) |
| AC-4.5 (s) | ≤ 3 | 0,0055 → 0,0047 | 0,0024 → 0,0039 | 0,0038 → 0,0033 | PASS |
| AC-5.7 (ms) | ≤ 33 | 7,88 → 6,54 | 5,73 → 5,95 | 7,76 → 5,58 | SKIP_MACHINE (PASS) |

Số đầy đủ và cách đo: `docs/studio/REPORT.md`, phần "The candidate of round 6". Tệp số gốc (JSON, mỗi tệp ghi bản mã và máy; riêng bốn tệp cũ về phím không ghi được bản mã) không nằm trong kho công khai này: tôi gửi anh riêng, và lệnh nào cũng chạy lại được.

## 5. Việc còn trước khi được phép phát hành

- [ ] `docs/studio/PHIEU_THU_MAY_CHIEU.md` điền trên đúng bản này, trên laptop Windows sẽ dùng, hồ sơ chuột
- [ ] Người lớn thứ hai chạy trọn một bài chỉ với thẻ, và đọc được chữ từ chỗ xa nhất của phòng
- [ ] Hồ sơ bàn tay: phần 4 của phiếu, chỉ khi muốn xin công nhận bàn tay
- [ ] qc độc lập đọc phiếu đã điền và các tệp số đi kèm
- [ ] Anh duyệt. Chỉ khi đó mới có tag và tên "LiveWall Studio 0.9 Pilot"
- [ ] Trước khi có học sinh đứng trước camera: quy định của trường và cách lấy sự đồng ý (Q-30). Chơi bằng chuột không cần bước này

Hỏng một mục về tắt sáng khẩn cấp, quyền riêng tư, hay dữ liệu bị sửa thì **mọi** hồ sơ dừng.

## 6. Quay lại bản Studio trước

Bản đã kiểm gần nhất là `853c0ad8`. Lấy nó ra **thư mục riêng**, không sửa thư mục đang dùng:
```powershell
git clone https://github.com/vansyson1308/live-wall.git live-wall-studio-r5
```
```powershell
git -C live-wall-studio-r5 checkout 853c0ad8
```
Rồi cài trong thư mục đó. Bước này cần mạng (khoảng 140 MB), nên làm **trước** ngày dạy, không đợi tới lúc bản mới hỏng:
```powershell
cd live-wall-studio-r5
```
```powershell
py -3.11 scripts\setup_studio.py
```
Nếu bản vòng 5 anh đã cài đúng là `853c0ad8` thì dùng luôn, khỏi làm các bước trên. Mỗi thư mục có `.venv-studio` riêng, nên hai bản không đụng nhau. Bản cũ còn đủ các lỗi ở mục 3: chỉ dùng khi bản mới không chạy được.

## 7. Quay lại buổi đo R4

Việc riêng, không liên quan tới mục 6. Bản `0ce45fb3`, `.venv-desktop`, tệp phòng và các buổi đo cũ không bị Studio đụng tới. Các bước: `docs/STUDIO.md`, mục 6. Webcam hoặc máy chiếu đã dời, hoặc độ phân giải hay chế độ hình của máy chiếu đã đổi, thì hiệu chuẩn lại và kiểm tỉ lệ lại.
