# HANDOFF: vòng 6, Studio sẵn sàng thử với máy chiếu (26 và 27/12/2026)

Đọc tệp này trước. **Phần A** là Studio: vòng 5 dựng bảy cảnh, vòng 6 sửa cho chắc để thử trên máy thật. **Phần B** là buổi đo của vòng 4, vẫn nguyên giá trị. Đi đo thì mở `docs/BUOI_DO.md`. Đã thử gì, còn gì: `docs/PROGRESS.md`.

## A0. Nói ngắn
Chưa có tag, chưa có release, chưa đóng băng chính thức: việc đó đợi anh và qc duyệt kết quả trên máy thật.

| Hồ sơ | Phần mềm | Trên máy thật | Đề nghị của tôi |
|---|---|---|---|
| **Chuột và bàn phím**, ba bài đầu: 3 Ánh sáng, 1 Lực hút, 2 Sóng nước | Kiểm tự động: **PASS**. Riêng tốc độ, trên máy ảo không có card đồ họa, với tường 1920 × 1080: **FAIL** (vẽ bằng CPU: 4 trên 9 lượt đạt; OpenGL: 0 trên 9) | NOT RUN: chưa có Windows, card đồ họa, máy chiếu | Thử ngay bằng phiếu. **Chưa** đề nghị dạy thử hay phát hành |
| **Bàn tay** | Kiểm tự động với tay viết sẵn và ảnh tĩnh: **PASS**. Riêng độ trễ từ camera, trên máy ảo đó: **FAIL** (không có tường 114 đến 154 ms, có tường 143 đến 171 ms; mốc 80 ms). Mất tín hiệu tay, mốc 250 ms: đạt ở 60 hình/giây khi không vẽ hình, **FAIL** 2 trên 12 lần khi CPU phải vẽ từng hình | NOT RUN: chưa có webcam | Thử sau khi hồ sơ chuột đạt. Chỉ người lớn đã đồng ý |
| Cảnh 4, 5, 6, 7 | chạy được, ghi là "thử nghiệm" trên laptop | NOT RUN | OUT OF SCOPE lần này: đừng dùng để dạy bài đầu |
| Penumbra | tùy chọn, như vòng 5 | NOT RUN | OUT OF SCOPE lần này |
| Buổi đo R4 | không đổi | NOT RUN: chưa có `reports/HW_<ngày>.md` nào | Việc riêng, phần B |

**Vướng nhất lúc này: chưa ai chạy Studio trên một laptop Windows có card đồ họa và máy chiếu.** Mọi con số tốc độ ở đây là của một máy ảo không có card đồ họa.

**Ba việc đầu tiên, theo thứ tự** (buổi đo đang chạy thì khoan, đợi nó xong):
1. Trên laptop sẽ dùng để dạy, cắm máy chiếu rồi làm mục 0 và 1 của [phiếu thử](studio/PHIEU_THU_MAY_CHIEU.md): cài ở thư mục mới `live-wall-studio-r6`, rồi mở lại khi đã tắt mạng.
2. Làm mục 2 của phiếu với màn hình laptop ở tỉ lệ 100 % rồi 150 %: tường đúng màn hình, **B** tắt sáng ngay, rút và cắm lại dây HDMI.
3. Chạy lệnh `pilot` ở mục 3 của phiếu (khoảng 20 phút, không cần ai chơi) và gửi lại dòng KẾT LUẬN.

Bản nào đã được kiểm, từng lỗi đã sửa bằng gì, cách quay lại bản cũ: [UNG_VIEN_R6.md](studio/UNG_VIEN_R6.md).

# Phần A. Studio: bảy bài học bằng ánh sáng

**Chưa có webcam, máy chiếu, card đồ họa, máy Windows hay lớp học thật nào.** Mọi điều dưới đây chạy trên một máy ảo Linux không có card đồ họa; riêng việc cài đặt đã chạy thêm trên một máy Windows của GitHub (A5).

## A1. Thấy ánh sáng đi theo tay nhanh nhất
**Đang chạy một lệnh đo thì khoan cài và khoan mở Studio, kể cả chỉ chơi bằng chuột:** nó dùng hết sức máy để vẽ, có thể làm sai số đo độ trễ.

Để nguyên thư mục đang đo. Máy cần Python 3.11 bản 64 bit. Đặt bản mới ở một thư mục khác (tải tệp ZIP từ GitHub rồi giải nén, hoặc lệnh dưới), rồi bấm đúp `Studio.cmd`, chọn `1`:
```powershell
git clone https://github.com/vansyson1308/live-wall.git live-wall-studio-r6
```
Hoặc gõ lệnh, ở thư mục mới:
```powershell
py -3.11 scripts\setup_studio.py
```
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --scene field --input mouse
```
Lần cài đầu cần mạng (khoảng 140 MB). Studio dùng môi trường riêng `.venv-studio`, không đụng `.venv-desktop`. Hướng dẫn đầy đủ cho người điều khiển: `docs/STUDIO.md`. Phòng không có mạng: mục 7 ở đó. Bảy cảnh trông thế nào: `docs/studio/seven.jpg`.

Bản đã kiểm: `main` ở `3ea8f77b`, "Bản Studio `8b48b290307e`" ở lệnh `--doctor`. Bản anh đã cài ở vòng 5 (`853c0ad8`) thì cứ để nguyên ở thư mục của nó, để còn quay lại được.

**Bằng bàn tay thật** (lúc này chỉ người lớn đã đồng ý đứng trước webcam, xem A8), sau khi đã đóng hết lệnh đo: bấm đúp `Studio.cmd`, chọn `3`. Lần đầu nó hỏi rồi tải thêm 14 MB từ Google: làm việc này ở nơi có mạng. Webcam nhìn về phía người chơi, không nhìn vào tường. Đừng dùng webcam đang đo.

Lúc đầu chưa có ánh sáng theo tay: hình hiện mũi tên và một vòng nhỏ, mời vươn tay ra bốn phía để máy biết tầm với. Đủ bốn phía thì hình **tự chuyển**, chậm nhất là sau 20 giây, rồi hai vòng sáng đi theo hai tay. Không cần bấm gì. **S** là bỏ qua bước này. Phím **E** chỉ kết thúc sớm khi mũi tên còn trên hình; mũi tên đã mất mà bấm **E** thì hình đứng yên và hiện câu hỏi: bấm **R** để chơi lại.

## A2. Bảy cảnh
| Phím | Cảnh | Học gì | Thẻ giáo viên |
|---|---|---|---|
| 1 | Vũ điệu lực hút | hai lực cộng lại như thế nào | `docs/studio/field.md` |
| 2 | Mặt hồ biết hát | hai sóng cộng lại có tính dấu | `docs/studio/waves.md` |
| 3 | Xưởng pha ánh sáng | ánh sáng màu cộng lại, khác với màu vẽ | `docs/studio/light.md` |
| 4 | Vườn quỹ đạo | tốc độ quyết định rơi vào, quay vòng hay bay đi | `docs/studio/orbits.md` |
| 5 | Đàn cá dưới trăng | cả đàn đổi hướng mà không có con nào chỉ huy | `docs/studio/shoal.md` |
| 6 | Gương đối xứng | đối xứng qua một trục nghiêng (nhìn cả thân người) | `docs/studio/symmetry.md` |
| 7 | Khu rừng từ nét vẽ | ngọn cây cong dần về phía sáng, gỗ cũ đứng yên | `docs/studio/garden.md` |

Thứ tự dạy lần đầu: **3, 1, 2** (Ánh sáng, Lực hút, Sóng nước). Phím số vẫn như cũ. Bốn cảnh kia có chữ "thử nghiệm" trên laptop.

Mỗi cảnh đi qua ba bước trên cùng một bức tường: Khám phá, Dự đoán, Giải thích. Chọn xong, tường hỏi "Vì sao?" rồi mới giải thích. Ở cảnh 1, 2, 3 và 7, đáp án đúng đổi từ câu này sang câu sau vì **hình** đã đổi. Máy phải dời hoặc đặt thêm gì để hỏi thì ghi "Ví dụ dựng lại" ngay dưới hình. Câu hỏi, mũi tên và đáp án lấy từ đúng khoảnh khắc lớp vừa đóng băng, rồi chỉ đổi **một** điều. Chưa ai nghiên cứu xem các bài này có giúp học tốt hơn không: đừng giới thiệu như vậy.

## A3. Đã thử tới đâu
| Cảnh | Chuột | Kiểm tra tự động | Model thật trên ảnh tĩnh | Webcam | Máy chiếu | Kiểm tra kiến thức | Đã xem hình thật |
|---|---|---|---|---|---|---|---|
| 1 Vũ điệu lực hút | PASS | PASS | PASS (tay mở) | NOT RUN | NOT RUN | PASS | PASS |
| 2 Mặt hồ biết hát | PASS | PASS | PASS (tay mở) | NOT RUN | NOT RUN | PASS | PASS |
| 3 Xưởng pha ánh sáng | PASS | PASS | PASS (tay mở) | NOT RUN | NOT RUN | PASS | PASS |
| 4 Vườn quỹ đạo | PASS | PASS | PASS (chụm rồi thả, số ở dưới) | NOT RUN | NOT RUN | PASS | PASS |
| 5 Đàn cá dưới trăng | PASS | PASS | PASS (tay mở) | NOT RUN | NOT RUN | PASS | PASS |
| 6 Gương đối xứng | PASS | PASS | PASS (thân người) | NOT RUN | NOT RUN | PASS | PASS |
| 7 Khu rừng từ nét vẽ | PASS | PASS | PASS (chụm rồi thả, số ở dưới) | NOT RUN | NOT RUN | PASS | PASS |

- *Chuột*: các phiên kiểm định tự động điều khiển con trỏ qua chương trình thật trên Linux: chơi, đặt câu hỏi, bấm đáp án, xem hết các trang. Chưa có người nào cầm chuột.
- *Kiểm tra tự động*: `--self-test` chạy hết một lượt bài học bằng chuyển động viết sẵn, so với lần chạy cùng hạt giống mà không có tay: hình đổi ngay ở khung đầu tiên. Chỗ đổi nằm ngay tay ở cảnh 1 đến 5, cách tay một phần mười chiều cao hình ở cảnh 7. Cảnh 6 thì không đo chỗ.
- *Model thật trên ảnh tĩnh*: ảnh chụp tay người thật có giấy phép dùng, phát như một webcam vào đúng chương trình và đúng cảnh. **Không phải** một bàn tay đang cử động trước camera. Cảnh 1, 2, 3, 5: hai tay mở được thấy ở mọi hình. Cảnh 4 và 7, đo ở **vòng 5**: 24 đoạn phim ghép từ ảnh tay mở và tay chụm, thả tay ra thì hành tinh bay đi 24 trên 24 lần, cây mọc 21 trên 24 lần. Từ PR #73 của vòng 6, một cú chụm bị mất dấu giữa chừng thì bị bỏ: 33 trên 48 cặp ảnh thành công (đếm một lần, trong lúc làm #73); 12 trong 15 lần hỏng là mất dấu đúng chỗ ảnh này đổi sang ảnh kia, điều tay thật không có. Tay thật thì phải đếm trước tường. Cảnh 6: một ảnh thấy cả người, đủ 13 trên 13 khớp.
- *Cảnh 6 bằng chuột* chỉ có nét vẽ và ảnh của nó, không có hình người: thân người cần camera.
- *Kiểm tra kiến thức*: so với công thức hoặc cách tính độc lập với cảnh. Không phải là kiểm tra việc học.
- *Đã xem hình*: các phiên làm việc tự động đã mở và xem từng hình mà chương trình vẽ ra, đủ mọi trang. Vẽ lại đúng các hình đó: `tools\studio_pictures.py`.

Chạy lại ở máy của anh (không cần cửa sổ, không cần camera):
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --self-test --headless --out studio-check
```
Chạy lần nữa thì đặt tên thư mục khác: chương trình không ghi đè.

Số đo của **bản ứng viên** `3ea8f77b` trên máy ảo 4 nhân, **không có card đồ họa**, không có gì khác chạy cùng. Số của các bản trước, và cách đo: `docs/studio/REPORT.md`. Đây là mục tiêu kỹ thuật của Studio, không phải AC.

| Mục tiêu | Đo được | Kết quả |
|---|---|---|
| Hình đổi trong 2 khung kể từ khi có tay | khung thứ 1, cả bảy cảnh | đạt |
| 60 hình/giây ở 1280 × 720 | mức cao nhất, OpenGL: 10 đến 24 | **không đạt** trên máy này |
| 30 hình/giây, 95 % khoảng cách ≤ 40 ms, **ba bài đầu, tường 1920 × 1080**, ba lượt 120 giây mỗi bài | vẽ bằng CPU: 27 đến 40 hình/giây; OpenGL: 26 đến 33 | **không đạt** trên máy này: CPU 4 trên 9 lượt, OpenGL 0 trên 9 |
| Như trên, không có tường, mức nhẹ nhất, hai lượt 15 giây mỗi cảnh | OpenGL: 27 đến 53 hình/giây. Chỉ dùng CPU: 25 đến 51 (đầu vòng 6: 14 đến 21) | Đạt ở cả hai lượt: OpenGL 6 cảnh (cảnh 7 không); CPU 3 cảnh (1, 3, 4). Cảnh 2 và 6 bằng CPU đạt một trong hai lượt |
| Từ camera tới hình ≤ 80 ms (95 % số hình), ảnh tĩnh | hai bàn tay (cảnh 6: thân người), **không có tường**: 114 đến 154 ms; khi đó 20 đến 33 hình/giây, chỉ cảnh 3 giữ được 30. Có tường 1920 × 1080, ba bài đầu: 143 đến 171 ms, 15 đến 21 hình/giây | **không đạt** |
| Mất tay thì vòng sáng tắt trong 250 ms | 217 ms ở 60 hình/giây khi **không vẽ hình**; khi CPU phải vẽ từng hình thì 127 đến 267 ms. Với card đồ họa: chưa đo | đạt khi không vẽ; quá mốc 2 trên 12 lần khi CPU phải vẽ |
| Mỗi cảnh chạy 20 lần | bộ nhớ sau lần 20 hơn sau lần 4 nhiều nhất 1,6 MB (cảnh 1), các cảnh khác dưới 0,4 MB | đạt (chạy nhanh hơn thời gian thật) |
| Chạy 30 phút liền, bảy cảnh, có tường | cả hai cách vẽ đều không lỗi, bộ nhớ không tăng dần: CPU 242 MB sau phút thứ 5, 238 MB lúc cuối; OpenGL 402 và 402 MB. 325 và 326 lần làm việc của một phím, 25 lần đổi cảnh, 26 lần làm lại. Lần đứng hình lâu nhất 0,3 giây | đạt (chuyển động viết sẵn, không có camera) |

## A4. Thử với thiết bị thật, sau khi đã đóng buổi đo (R4)
Hai người lớn làm trước, chưa có học sinh: một người chơi, một người ngồi ở laptop bấm phím. Làm theo thứ tự, dừng ở bước hỏng. Xong một lệnh thì bấm **Q** rồi mới gõ lệnh sau, vì lệnh trước còn giữ camera. Webcam thứ hai thì thay `--webcam 0` bằng `--webcam 1`. Nếu đó là webcam của buổi đo thì sau khi thử phải hiệu chuẩn lại, vì bước 6 và 7 rút và dời nó (A6). Các lệnh, gõ ở thư mục của Studio:

Bước 1 và 2, bằng chuột:
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --scene field --input mouse
```
Bước 3 đến 6, bằng tay, trên laptop:
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --scene field --input hands --webcam 0
```

**Trước bước 7**, dọn chỗ rồi mới cắm máy chiếu (hình vẽ: `docs/STUDIO.md`, mục 3):
- webcam đặt thấp, sát tường, dưới hình, nhìn ra người chơi;
- máy chiếu treo cao hoặc lệch một bên, để người chơi đứng ngoài luồng sáng. Không ai nhìn vào ống kính, kể cả khi quay người;
- không có dây cáp ở chỗ bước chân, sau lưng người chơi trống: bước 9 phải lùi;
- tìm nút Blank hoặc AV mute của máy chiếu và bấm thử;
- cắm máy chiếu, bấm Windows + P, chọn Mở rộng (Extend). Xem số của màn hình bằng lệnh này, số đó đứng sau `--display`:
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --doctor
```

Bước 7 đến 9, bằng tay, ra máy chiếu:
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --scene field --input hands --webcam 0 --display 1
```

| # | Làm gì | Phải thấy | Nếu không |
|---|---|---|---|
| 1 | Lệnh của bước 1, di chuột | Ánh sáng theo chuột, không giật. Dòng cuối bảng điều khiển ghi số hình/giây | Dưới 30: cắm sạc, đóng chương trình khác, thêm `--quality 4` vào cuối lệnh |
| 2 | Bấm **E**, chọn một đáp án, bấm **E** tới hết | Câu hỏi, đáp án, bốn trang giải thích | Chụp màn hình bằng điện thoại, ghi cảnh số mấy |
| 3 | Lệnh của bước 3, đứng cách webcam 2 m, vươn tay ra bốn phía, chờ hình tự chuyển | Mũi tên và một vòng nhỏ, chậm nhất 20 giây sau là hai vòng sáng theo hai tay. Tay sang phải thì vòng sang phải | Ngược: **M**. Hiện câu hỏi: đã bấm **E** muộn, bấm **R**. Laptop ghi "chưa thấy tay": thêm đèn, tránh ngược sáng |
| 4 | Bấm phím **4**. Chụm ngón cái và ngón trỏ, kéo ra, thả | Mũi tên theo tay khi chụm, hành tinh bay đi khi thả | Chụm rõ hơn: hai đầu ngón chạm nhau, ba ngón kia xòe, bàn tay hướng về webcam. Vẫn không được: **G**, **F**, **X** phóng thay cho tay |
| 5 | Bấm phím **1**, bước ra khỏi hình | Vòng sáng biến mất ngay, ánh sáng trôi tự do | Bấm **R**, ghi lại |
| 6 | Rút dây webcam khi đang chơi (webcam gắn sẵn trong laptop: bỏ qua bước này) | Laptop báo sau khoảng 2 giây, phím vẫn chạy; **U** để dùng chuột, cắm lại rồi **O** | Bấm **Q** |
| 7 | Lệnh của bước 7, trả lời `c`, vươn tay ra bốn phía như ở bước 3 | Hình lên máy chiếu (máy chiếu không phải 16:9 thì có viền đen), laptop giữ bảng điều khiển. **B**: tường đen ngay | Hiện nhầm màn hình: **B**, **Q**, chạy lại lệnh `--doctor` ở trên, sửa số sau `--display` |
| 8 | Rút dây HDMI rồi cắm lại, bấm **W** | Hình **không** nhảy sang laptop; **W** mở lại tường | Dùng nút Blank của máy chiếu |
| 9 | Phím **6**, chờ vài giây cho camera đổi cách nhìn, lùi ra cho webcam thấy cả vai và hai cổ tay | Bóng sáng theo thân người, cổ tay để lại nét, bên kia trục là hình đối xứng | Laptop ghi khớp nào bị khuất. Bóng một tay nhảy sang tay kia: lỗi đã biết, xem A5 |
| 10 | Quay 240 hình/giây tay và tường cùng lúc (`docs/STUDIO.md`, mục 8) | Độ trễ từ tay tới ánh sáng: chưa ai biết số này | |

Tốc độ trên laptop của anh: các lệnh `pilot` và `soak` trong [phiếu thử](studio/PHIEU_THU_MAY_CHIEU.md), mục 3 (chuột) và mục 4 (bàn tay). Phiếu đó chép lại các bước trên, trừ bước 9 (cảnh 6, ngoài phạm vi lần này), có ô để điền và giới hạn của từng mục.

## A5. Còn rủi ro gì
- **Windows: mới chạy trên một máy của GitHub** (Windows Server 2025, không webcam, không card đồ họa, một màn hình): cài sạch, cài lại, gói hỏng, mất mạng, 25 trên 25 bước đạt; một cửa sổ phủ kín màn hình của máy đó. Laptop Windows 10 hay 11, hai màn hình, tỉ lệ 150 %, máy chiếu: chưa ai thử.
- **Cửa sổ laptop có thể nằm vắt sang tường** khi chỉ vẽ bằng CPU: trên màn hình ảo, 357 trên 1240 cột của nó nằm bên phía tường, và khi có người bấm vào nó thì phần đó che mép trái của câu hỏi. Kéo nó về màn hình laptop trước khi dạy (phiếu thử, mục 2.1a). Trên Windows có như vậy không: chưa ai biết.
- **Lệnh chạy 30 phút (`soak`) không tự báo** khi mất màn hình tường hay mất camera giữa chừng: chỗ đó chỉ nằm trong tệp số. Phiếu thử, mục 3, có lệnh để hỏi tệp. Tôi chưa sửa trong chương trình, để bản ứng viên đứng yên.
- **Động tác chụm ngón** (cần cho cảnh 4 và 7, có tác dụng ở các cảnh khác): mới thử trên ảnh. Bản đầu bỏ sót hơn một nửa số ảnh chụm, bản cuối vòng 5 thấy 93 đến 100 % (đo ở vòng 5; vòng 6 bỏ thêm những cú chụm mất dấu giữa chừng, số ở A3). **Nắm tay** có thể bị nhận là chụm (khoảng 1 trong 3 ảnh): dặn người chơi xòe tay khi không muốn chụm.
- **Đứng xa webcam**: bản đầu gần như không thấy tay ở cách 2 m, đúng chỗ hướng dẫn bảo đứng. Bản này thấy trên ảnh thu nhỏ tới cỡ của 2,7 m với tay người lớn; tay trẻ em nhỏ hơn, tương đương khoảng 2 m. Tay thứ hai có khi hiện chậm hơn tay thứ nhất tới gần 1 giây. Đổi lại, thỉnh thoảng nó nhận nhầm một vật màu da là tay (1 trong 164 ảnh). Tay của người ngồi phía sau, cách webcam dưới khoảng 4 m (ước tính), cũng có thể được nhận: người xem ngồi xa hơn hoặc lệch khỏi tầm nhìn của webcam. (Lúc này không để học sinh nào trong tầm nhìn của webcam đang mở.)
- **Cảnh 6**: khi một cổ tay bị khuất sau cổ tay kia, bóng của nó có thể vẽ nhầm vào chỗ tay kia. Chưa sửa.
- **Cảnh 5**: khoảng 1 trong 25 lần hỏi, sau 2 giây cả đàn chưa kịp đổi hướng, nên câu trả lời đúng là "chỉ một phần". Ngay trước câu hỏi, hình đứng yên thường dưới 1 giây, lâu nhất 1,5 giây (60 lần trên máy ảo), máy bận thì tới gần 3 giây, từng thấy gần 4 giây: không phải treo. Hình và lời khớp nhau, nhưng thầy cô nên biết trước.
- **Cảnh 4, 5, 6** vẫn chỉ có một câu hỏi, đáp án đúng luôn như nhau: lớp đã chơi một lần thì lần sau không còn là đoán. Vì vậy chúng được ghi là "thử nghiệm".
- **Mỗi lần mở Studio, và sau phím R, câu đầu tiên luôn giống nhau.** Lớp quay lại hôm sau sẽ gặp lại câu 1 rồi mới tới các câu khác.
- **Chụm ngón bị bỏ** khi camera mất dấu tay dù chỉ một hình giữa chừng: đó là cố ý, để không phóng hay gieo gì ngoài ý muốn. Cái giá: khi 5 % số hình thiếu tay (mô phỏng), chỉ 26 trên 60 lần chụm thành công. Ba bài đầu không cần chụm.
- **Cảnh 2, bước 6 trong thẻ (đỉnh gặp đáy) bằng bàn tay thật**: chỉ thành khi hai tay giơ gần như bất động (run dưới 1/200 chiều cao tường). Bằng chuột thì làm được. Đó là chỗ nên thử đầu tiên khi thử hồ sơ bàn tay.
- **Máy không có OpenGL 3.3** (cửa sổ lệnh ghi "Vẽ bằng CPU"): chưa chắc đủ nhanh khi có máy chiếu. Trên máy ảo này, với tường 1920 × 1080, ba lượt 120 giây mỗi bài: cảnh 3 đạt cả ba (37 đến 40 hình/giây), cảnh 1 đạt một trên ba (32 đến 36), cảnh 2 không lượt nào (27 đến 29). Tường 1280 × 720 thì cảnh 1 và 3 đạt, cảnh 2 vẫn chưa (hai lượt 20 giây mỗi bài). Viền giúp phân biệt ba đèn ở cảnh 3 thô hơn: kiểm từ cuối phòng.
- **Lời cho giáo viên trên laptop có hai chỗ có thể sai, hiếm:** ở cảnh 1 nó có thể ghi "có tay đang chụm mạnh hơn" khi thật ra là một nguồn đã ghim (3 trong 1.844 câu thử); bấm **E** hai lần trong cùng một hình ở trang cuối thì ghi chú về chỗ đặt nguồn có thể sai, và ở cảnh 1 dòng "Ví dụ dựng lại" có thể thiếu trên tường. Hình, câu hỏi và đáp án vẫn đúng. Bấm **E** từng lần một.
- **Tay bị camera mất dấu liên tục** (hơn khoảng một phần ba số hình): ở trang cuối của cảnh 3, một vật sáng có thể tự về chỗ cũ.
- **Tốc độ**: trên máy ảo không đạt mục tiêu 60 hình/giây và 80 ms (số ở A3). Laptop thật thế nào thì phải đo.
- **Nhận dạng tay** trong phòng tối có máy chiếu: mới thử trên ảnh làm tối bằng máy. Còn 1/4 ánh sáng thì thấy được phần lớn tay, còn 1/8 thì sót hơn một nửa. Tay vung nhanh trong phòng tối bị nhòe và mất. Nên có một đèn chiếu vào người chơi, không chiếu vào tường. Người chơi đứng chắn luồng sáng, da và áo sẫm màu, nhiều người trong hình đều chưa thử.
- **Một chương trình bị treo không thể tự làm đen tường.** Biết trước nút Blank hoặc AV mute của máy chiếu.
- **Penumbra** (tùy chọn, chỉ cảnh 1): đã chạy với Penumbra 0.12.0 thật trên Linux. Chương trình gửi bị tắt ngang thì hình đen sau 0,4 giây (đo riêng phần nhận tin, không phải cả hình). Windows, card đồ họa và máy chiếu chưa thử. Không cần nó để dạy. Hướng dẫn: `docs/STUDIO.md`, mục 9.
- Khoảng cách và chu kỳ các hành tinh ở cảnh 4 ghi theo NASA Planetary Fact Sheet. Từ đây không mở được trang đó; bản yêu cầu của anh ngày 26/12/2026 ghi rằng chúng đã được đối chiếu độc lập, đủ tám số khớp.

## A6. Quay lại R4
Studio không đổi lệnh đo, `.venv-desktop`, `runs\` hay hiệu chuẩn nào. Bấm **Q**, mở lại thư mục đo cũ là xong. Webcam hoặc máy chiếu đã bị dời, hoặc độ phân giải hay chế độ hình của máy chiếu đã bị đổi, thì trả lại như cũ, hiệu chuẩn lại và kiểm tỉ lệ lại.

Chỉ khi mất thư mục đo cũ: bản cuối trước Studio là `0ce45fb3`, lấy lại như dưới, rồi cài và hiệu chuẩn lại từ đầu theo `docs/BUOI_DO.md`:
```powershell
git clone https://github.com/vansyson1308/live-wall.git live-wall-r4
```
```powershell
git -C live-wall-r4 checkout 0ce45fb3
```
Gỡ Studio: xóa thư mục của nó và `%LOCALAPPDATA%\livewall\studio`. Một thư viện đi kèm (matplotlib) còn để lại tệp nhớ tên phông chữ trong thư mục người dùng: để đó không sao.

## A7. Vòng 6 đã làm gì
| PR | Kết quả |
|---|---|
| #71 | Số đo độ trễ chỉ đếm hình camera có bàn tay được dùng; hình cũ hơn 250 ms không điều khiển gì nữa |
| #72 | **B** và **Q** được trả lời ở hình kế tiếp, kể cả khi máy đang chuẩn bị câu hỏi |
| #73 | Tay mất, mờ hoặc lẫn với tay khác thì không phóng, không gieo gì |
| #74 | Ba bài đầu và cảnh 7: lặp lại đáp án câu trước thì không bao giờ đúng, vì hình đã đổi. Em nào thuộc chữ trên tường vẫn trả lời được mà không cần nhìn hình, nên có thêm câu "Vì sao?". Nhãn "Ví dụ dựng lại"; bốn cảnh ghi "thử nghiệm" |
| #75 | Cài lại lần nào cũng như nhau, tự biết khi cài dở; mỗi số đo ghi rõ bản mã, máy, màn hình; chạy thử cài đặt trên Windows ở GitHub |
| #76 | AC-6.1: thêm test ở đúng mốc; ghi câu trả lời của anh cho Q-26, Q-30; nguồn số của bốn hành tinh |
| #77 | Máy không có OpenGL 3.3: mức nhẹ nhất tính ít ánh sáng hơn, từ 14 đến 21 lên 35 đến 55 hình/giây ở ba bài đầu khi chưa có cửa sổ tường |
| #78 | Lời cho giáo viên ở cảnh 1 đúng với hình; dặn về người lớn trước khi tải model; vài test còn thiếu |
| #79 | Máy không có card đồ họa: cửa sổ tường tốn ít hơn, hình trên tường giống hệt. Lệnh `pilot` nhận ra cửa sổ tường không phủ kín màn hình. **Đây là bản ứng viên** |
| #80 | Tài liệu, và một tên tệp trong bài kiểm tra lệnh: tệp này, trang ứng viên, phiếu thử, số đo của bản ứng viên |

Mỗi PR từ #71 tới #79 có một phiên duyệt mã và một phiên kiểm định độc lập, và CI xanh ở đúng bản được gộp. Đó là các phiên làm việc tự động khác, **không phải người**. Vòng 5 (#65 đến #70): bảng trong `docs/PROGRESS.md`.

Không chỉ tiêu nào (AC) bị đổi, thêm hay tính theo Studio. Năm lệnh của đề bài, chạy ở `4572af0` (cùng cây tệp với `3ea8f77b`): **67 đạt, 0 hỏng, 0 thiếu**, 3 không tính vì không phải máy chuẩn, 8 chờ thiết bị thật, ở seed 0, 2000 và 1000, đúng như lúc bắt đầu vòng. 66 trên 70 giá trị giống hệt; bốn giá trị kia đều là thời gian (AC-3.1, 3.2, 4.5, 5.7) và vẫn trong giới hạn. 3.371 test đạt, 9 bỏ qua vì môi trường đó không có `moderngl` hoặc không được chiếm màn hình.

## A8. Đang chờ anh
1. **Trước khi cho học sinh dùng tay** (Q-30): xem quy định của trường, cách lấy sự đồng ý của phụ huynh, điều khoản và trang quyền riêng tư của MediaPipe (`docs/STUDIO.md`, mục 10). Google mô tả model nhìn tay là để giải trí và nghiên cứu, model nhìn người là để giải trí, cấm dùng cả hai để theo dõi hay nhận ra ai, và không viết gì về trẻ em. Studio không làm hai việc bị cấm và không lưu hình nào. Cho tới khi anh quyết định: học sinh dùng chuột, chỉ người lớn đã đồng ý đứng trước camera. Bảy cảnh đều chạy bằng chuột, không cần model; riêng cảnh 6 khi đó không có hình người.

Đã xong nhờ câu trả lời của anh ngày 26/12/2026: AC-6.1 tính theo ảnh rộng 1280 (Q-26), và số của bốn hành tinh khớp với NASA (Q-30, nguồn ở thẻ cảnh 4).

Không câu nào chặn việc thử ở A4.

# Phần B. Buổi đo (bàn giao của vòng 4, 24 và 25/12/2026)

**Mọi số trong phần này là mô phỏng.** Chưa có webcam, điện thoại, máy chiếu, bóng, máy Windows hay lớp học thật nào. Các mục giữ số cũ, vì `HARDWARE_RUNBOOK.md` và mã nguồn nhắc tới chúng. Bản tiếng Anh của vòng 1 đến 3 nằm trong lịch sử git của tệp này.

**Đừng chuyển buổi đo sang bản có Studio giữa chừng.** Bản anh đã cài để đo cứ dùng tiếp.

## 1. Quyết định phát hành

| Việc | Quyết định | Vì sao | Còn thiếu |
|---|---|---|---|
| Buổi thử với máy chiếu | **Làm được** | Một phiên làm việc tự động (không phải người) chưa từng thấy hướng dẫn đã làm theo từng dòng từ bước 0 đến 7, với thiết bị giả lập (phần dán dấu và chỉnh máy chiếu không mô phỏng được). Sau đó hướng dẫn được viết lại theo 14 điều tìm thấy, và hai lệnh được sửa (#61, #62). Một phiên khác làm theo bản viết lại đó: `doctor`, hiệu chuẩn và ba phép kiểm tra, ghi nhật ký khi lăn bóng và khi ném, so phim của hai cú lăn (lăn đi rồi về: ra số; lăn một chiều: bị từ chối, đúng như hướng dẫn nói), `lesson --example` và `replay`. Phiên này không làm: cài đặt, đo độ trễ, con lắc, so phim cú ném, sao lưu và điền báo cáo, bài học với cú ném. Các chỗ sửa sau phiên đó chỉ được đọc lại, chưa ai làm theo. Không lệnh nào ghi đè dữ liệu cũ. Lệnh bị tắt giữa chừng vẫn để lại phần đã ghi (nhật ký vị trí khi đó mang tên bình thường, trông không khác nhật ký trọn vẹn) | Windows, webcam và máy chiếu thật |
| Phân tích AC-6.4 (`compare`) | **Làm được, thử một phim ngắn trước** | Sai lệch đặt sẵn 3 cm được giữ nguyên. Chỗ mất bóng tính là xa vô hạn. Không tìm được giờ chung thì từ chối. Trong tổng duyệt: 1 trên 3 phim ra số (đúng), 2 phim bị từ chối, chủ yếu vì máy giả lập quá tải | Phim điện thoại thật |
| Phát lại bằng Penumbra | **Chưa phát hành, chỉ để thử** | Chạy thật với Penumbra 0.12.0 trên Linux, vẽ bằng phần mềm | Windows, card đồ họa, máy chiếu. Có lỗi thì dùng `--renderer native` |
| Dùng trong lớp | **Chưa. Người lớn tập trọn một lượt trước** | Hai bài học chạy từ đầu đến cuối bằng camera giả lập | Cú ném thật, chữ trên tường thật. Trẻ em chưa tham gia ở M6 |

Bản đã kiểm: main `3b22e2c`. Bench: 67 PASS, 0 FAIL, 0 MISSING, 3 SKIP(PASS), 8 chờ phần cứng ở seed 0, 2000 và 1000 (bảng ở mục 8). Ba chỉ tiêu SKIP vẫn phải đo trên đúng laptop chuẩn. Không mốc nào được tự nâng lên M6.

**Mức bằng chứng.** Bốn mức khác nhau: dữ liệu mẫu, đọc được tệp, gói tin đi trong cùng một máy, chạy thật trước máy chiếu. Chưa phần nào ở mức cuối.

| Phần | Đã thử tới đâu | Còn chờ |
|---|---|---|
| Hiệu chuẩn, `dot-check`, `scale-check`, `app`, `g2g` | chạy trọn lệnh, cửa sổ mở trên màn hình ảo (Linux), camera và máy chiếu giả lập | Windows, màn hình thật, webcam, máy chiếu, đèn LED, phim 240 khung/giây |
| Cài đặt (`setup_desktop.py`) | cài thật trên Linux | Windows |
| `compare` | phim vẽ bằng máy, độ lệch biết trước | phim điện thoại, ống kính thật |
| `replay`, `lesson` | dữ liệu mẫu và camera giả lập, cửa sổ mở trên màn hình ảo (Linux) | màn hình thật, cú ném thật, chữ trên tường thật, người dạy |
| `replay --renderer penumbra` | Penumbra 0.12.0 thật nhận gói tin trong cùng máy, vẽ bằng phần mềm | Windows, card đồ họa, máy chiếu |
| AC-6.1 đến 6.8 | chưa có số nào | thiết bị thật; AC-6.6 cần ba phòng |

## 2. Chạy được gì khi không cài Penumbra
Tất cả, trừ đúng hai tùy chọn `replay --renderer penumbra` và `studio --renderer penumbra` (chỉ gửi số trong cùng máy). Ngoài hai tùy chọn đó, bước cài đặt và lệnh tải model nhìn tay (`studio --prepare-models`, chỉ khi anh đồng ý), không lệnh nào mở kết nối mạng.

| Lệnh | Làm gì | Cần thiết bị |
|---|---|---|
| `doctor` | máy này sẵn sàng chưa, thiếu thì sửa thế nào | không |
| `calibrate` | máy chiếu và webcam khớp với 4 dấu trên tường | webcam, máy chiếu |
| `dot-check` | 24 chấm chưa dùng khi hiệu chuẩn lệch bao nhiêu | webcam, máy chiếu |
| `scale-check` | mét trên tường có đúng không, bằng 4 tờ A4 | webcam, máy chiếu |
| `app --g2g` rồi `g2g` | độ trễ từ đèn LED đến tường, bằng phim 240 khung/giây | tất cả |
| `app --projector` | vòng xanh quanh bóng, ghi nhật ký vị trí | webcam, máy chiếu |
| `compare` | nhật ký lệch phim bao nhiêu (AC-6.4) | không |
| `replay` | xem lại một nhật ký, chậm bốn lần; `--on-wall` vẽ đúng chỗ trên tường | không; máy chiếu nếu muốn |
| `lesson` | bài "Đoán đỉnh quỹ đạo"; `--preset pendulum`: "Con lắc nhanh nhất ở đâu?" | webcam, máy chiếu; `--example` không cần gì |

Thử ngay bây giờ, không cần thiết bị:
```powershell
python -m livewall lesson --example
```

## 3. Cài trên Windows
```powershell
py -3.11 scripts\setup_desktop.py
```
```powershell
$env:Path = "$PWD\.venv-desktop\Scripts;$env:Path"
```
```powershell
python -m livewall doctor
```
Lệnh đầu tạo môi trường riêng `.venv-desktop` với đúng một bản OpenCV mở được cửa sổ. Dòng thứ hai phải gõ lại trong mỗi cửa sổ PowerShell mới.

Trên máy sẽ đo AC-3.1, 3.2 và 5.7: gõ một lần `setx LIVEWALL_MACHINE_ID reference-laptop` rồi mở cửa sổ mới. Chỉ làm trên đúng laptop chuẩn.

## 4. Buổi đo tới
Theo `docs/BUOI_DO.md`, chép `reports/HW_TEMPLATE.md` để ghi kết quả. Bốn điều quan trọng nhất:
1. **Thử một phim ngắn từ đầu đến cuối trước** (hiệu chuẩn, một cú ném, quay phim, `compare`). Quy trình có vướng thì biết ngay, trước khi bấm 200 khung hình cho cả loạt.
2. **Sau khi hiệu chuẩn, giữ bóng ở hai dấu phụ và đọc tọa độ.** Cả bàn bị đẩy ngang thì `dot-check` vẫn báo tốt. `scale-check` hỏi bốn chữ thập vàng có nằm đúng trên dấu không (#61): trả lời ẩu bằng `y` thì vẫn ra OK.
3. **Nhìn lên tường, đừng chỉ nhìn laptop.**
4. **Đo quá 60 ms vẫn là kết quả.** Vị trí (AC-6.4), mét trên tường (AC-6.6) và bài học dùng được dù độ trễ không đạt.

## 5. So nhật ký với phim (AC-6.4)
Nhật ký có một dòng cho mỗi khung hình của webcam: thời gian, vị trí đo được, trạng thái, vị trí vòng xanh. Phim có đồng hồ khác, nên mỗi phim cần **một** độ lệch giờ. Tìm nó thế nào quyết định kết quả có trung thực không: chọn độ lệch cho khoảng cách nhỏ nhất thì một nhật ký sai hẳn 3 cm có thể ra gần 0 khi bóng chỉ lăn một chiều.

Cách làm, và `compare` làm đúng từng bước:
1. **Điện thoại** sát webcam (không quá 10 cm), trên chân máy, 240 khung/giây, thấy đủ 4 dấu. Cách 50 cm là lệch thêm 1,7 cm với bóng ở trước tường 10 cm.
2. **Một lần mở `app`, một nhật ký, một phim** (dưới một phút) cho mỗi chuyển động. Trong phim bóng phải đổi chiều hoặc bay. Trước cú ném hoặc cú lăn, vẫy bóng qua lại 3 đến 4 giây.
3. **Trong mỗi nhật ký** làm máy thật bận một giây, một lần, trước khi quay, khi bóng ở ngoài hình. Cột `waited_for_picture_ms` phải có giá trị nhỏ hơn một phần tư trung vị. Không có thì nhật ký không dùng được. `app --projector` nói điều này ở dòng cuối `for compare: …` ngay khi nhấn `q` (#62), cùng với những đoạn xấu và mỗi đoạn cách lúc nhấn `q` bao nhiêu giây. Nếu lúc đó không quay phim thì thời gian trong nhật ký vẫn tốt. Đọc nó khi còn ở phòng. Có thì `compare` bỏ các dòng trống hoặc dưới nửa trung vị, và báo cáo ghi rõ bỏ bao nhiêu.
4. **Hai dấu phụ** là phép so riêng bằng thước, không cần phim: trung vị `measured_x_m`, `measured_y_m` trong ít nhất một giây so với thước.
5. **Chọn khung hình trước, xem nhật ký sau.** Lệnh chọn 200 khung hình cách đều trong các đoạn thấy bóng, người bấm tâm bóng, rồi niêm phong. Chỉ sau đó nhật ký mới được mở.
6. **Độ lệch giờ** là chỗ khoảng cách giữa hai đường ít thay đổi nhất. Phần sai lệch không đổi còn lại là sai số của hệ thống và **được giữ nguyên**.
7. **AC-6.4** là trung vị khoảng cách. Lần bấm mà nhật ký không có vị trí đo tính là xa vô hạn. Không nội suy qua khoảng trống quá 25 ms.
8. Nếu bấm cả tâm vòng xanh trong cùng khung hình thì có thêm một số để chẩn đoán, không phải AC-6.4.

```powershell
python -m livewall compare --video runs\<buổi>\roll3.mp4 --log runs\<buổi>\positions3.csv --calib runs\<buổi>\room1.json
```
Phim đi với đúng nhật ký của lần quay đó. `positions1.csv` thường là lần giữ bóng ở hai dấu, không có phim. Một phim cho một báo cáo. Không lấy trung bình nhiều phim, không xóa kết quả cũ: phim bấm lại sẽ nêu tên kết quả cũ. Nhật ký mở bằng Excel tiếng Việt phải nhập với định dạng số kiểu Anh, nếu không 1.2345 thành 12345.

## 6. Đề nghị sửa `HARDWARE_RUNBOOK.md` (tệp của anh, tôi không sửa)
Tệp này có thể thay trọn bằng `docs/BUOI_DO.md`. Nếu giữ, các chỗ cần sửa:
- **Mục 0, cài đặt:** thay các dòng `pip` bằng `py -3.11 scripts\setup_desktop.py` và dòng `$env:Path` ở mục 3 trên đây.
- **Mục 1:** đặt 2 dấu phụ ở (0; 0,75) và (3; 0,75). Chúng dùng được cho cả kiểm tra vị trí lẫn `replay --on-wall`.
- **Mục 2, bước 1.** Hiện ghi "AC-6.1: reprojection error ≤ 3 px". Số mà `calibrate` in ra là độ khớp của chính các đường nó vừa dùng, nên không phải AC-6.1. Câu thay thế: "`calibrate` refuses a bad fit by itself. Then `python -m livewall dot-check --calib room.json --display 1` says how far light lands from where the calibration expects it. The number for AC-6.1 is in its line `FOR AC-6.1` (mean over the dots that were seen, camera px of a picture 1280 px wide, at most 3.0 before rounding; at least 20 of 24 dots, at least 4 of 6 in every quarter, else there is no number), for this calibration only: calibrate and check again in every room, and after the camera or the projector was moved, zoomed or cropped. MOVED or NOT IN PLACE: calibrate again, also when that line says within the limit. Dots 'unlike the others': clear the place, run it again and do not use that number; the same dots again: that is the result. It does not check the metres; step 2 does."
- **Mục 2, bước 2** (`scale-check`): thêm trước "click the corners": "It first shows the four marks, enlarged. Look, then press y only if every yellow cross is on the middle of its mark; n: calibrate again. The sheets must leave the marks free."
- **Mục 2 đến 4:** dùng `--run new` rồi `--run last` để mọi tệp của một buổi vào cùng thư mục. Không dùng thì thêm `--out latency1.json` cho `g2g`.
- **Mục 3:** thêm "Only one LiveWall command at a time can use the projector" và "Write the logs to the laptop's own disk, not to a stick or a network folder".
- **Mục 4, bước 5:** thêm vẫy bóng 3 đến 4 giây; "Evaluation" là lệnh `compare`, mục 5 trên đây.
- **Phần gửi cho QC:** cả thư mục `runs/<buổi>/`, vì các tệp `.manifest.json` nối nhật ký với hiệu chuẩn.
- **Mục 5:** "Delete a film only after the result says COMPLETE, is saved, and somebody has reviewed it."

## 7. Giới hạn đã biết

**Kiểm tra hiệu chuẩn**
- `dot-check` không kiểm được mét và không thấy cả bàn bị đẩy. Chấm nằm vắt qua mép tờ giấy và bị cháy sáng: lệch tới 2,9 pixel.
- `scale-check` (vòng 3): ống kính làm cong đường thẳng 3 % thì 30 % phòng sai 2 % vẫn được báo OK. Ảnh quá cháy sáng, giấy trong túi nhựa, giấy gần như cùng màu tường cũng có thể qua được.
- Chữ thập của `--on-wall` không thấy máy chiếu đã bị dời rồi ngắm lại cho khớp: dời 10 cm thì đường bay lệch tới 4 cm, 30 cm thì 8 cm.

**Đo độ trễ**
- `app --g2g` không chạy bộ theo dõi bóng, nên AC-6.2 chưa gồm thời gian theo dõi. `app --projector` in thời gian đó riêng, có ghi rõ không phải độ trễ.
- Webcam chậm hơn 60 khung/giây làm trung vị dài thêm (tới 8 ms ở 30 khung/giây). Máy chiếu DLP có bánh màu có thể ra ngắn hơn thật 2 đến 3 ms: p95 từ 56 đến 60 ms coi là chưa rõ.

**Vòng xanh và theo dõi bóng**
- Không hiện trước tường vàng, cam, đỏ, gỗ hoặc lòng bàn tay. Giữ bóng cách tường 20 đến 40 cm thì ánh sáng rơi cạnh bóng.
- Trong phòng chỉ được có một vật màu cam. Hình tròn lớn màu cam (trên áp phích, áo) mà bóng đi qua, hoặc vật tròn ở gần tay, có thể bị nhận là bóng. Áp phích hình chữ nhật thì không gây hại trong mô phỏng.
- Bóng ló ra chậm từ sau cánh tay vẫn bị nhận trễ vài khung hình (#57 đã thử, không gộp).
- Khi đo và khi chạy vòng xanh, không lệnh nào cảnh báo đặt sai độ trễ. Riêng bài học không chịu nói vận tốc nếu số đo không khớp với cả đường bay (#56). Bóng nảy không đoán trước được: vòng lệch tới 37 cm trong chốc lát.
- Tay trong ánh sáng ấm hoặc da sẫm màu có thể bị nhận là bóng khi còn trong hình. Hãy xem kỹ với tay thật ở buổi đầu.
- Tường gỗ, gạch, vàng, cam hoặc đỏ phủ **cả hình**: chương trình không tìm bóng và nói rõ lý do ở màn hình, ở bản tóm tắt và trong file vị trí (#52). Trên 9 trong 13 bức tường bị từ chối, máy vẫn tìm được bóng nếu cho phép: đó là cái giá. Phòng còn một mảng tường trơn, từ khoảng một phần ba hình, thì vẫn đo, nhưng nhiều gỗ làm chậm: hình vẽ ở cỡ 960 × 540 mất khoảng 0,1 giây mỗi khung khi thấy bóng. Khi bóng vừa ra khỏi hình, tường gạch đỏ cạnh mảng trơn có thể mất 1 đến 3 giây mỗi khung trong chốc lát. Chưa thử với tường gỗ thật.

**Nhật ký và `compare`**
- Chưa thử với phim điện thoại thật (HEVC 1920×1080, 240 khung/giây).
- Trong mô phỏng, phim chỉ có cú ném: 25 trên 73 phim đo được. Vẫy bóng trước rồi ném: 38 trên 49. Phim bị từ chối thì có lý do, không có số sai.
- Nhật ký của một lần khác có chuyển động gần giống thì không phân biệt được. Kết quả cũ đã xóa thì không để lại dấu vết.

**Bài học**
- Ném về phía camera 0,5 m/s vẫn lọt qua trong 5, 23 và 44 % trường hợp khi camera cách tường 3, 4 và 5 m. Khi đó đỉnh lệch 4 đến 7 cm (trung vị), có khi 20 đến 27 cm.
- Bóng bay cách tường 5 đến 30 cm: đỉnh lệch khoảng 5 cm, có khi 14 cm. Dấu ± không tính phần này.
- "Nếu trọng lực yếu hơn?": bóng bị chạm nhẹ (0,3 m/s) vẫn có đường mô phỏng trong khoảng 30 % trường hợp.
- Con lắc: tay đưa bóng theo hình cung bị nhận là con lắc trong 14 đến 44 % lần thử, tùy cách đưa tay. Người điều khiển phải nhìn.
- Phép kiểm vận tốc không thấy lỗi làm cong cả đường bay, như hiệu chuẩn sai hoặc bóng ở xa tường. Camera 30 khung/giây: bóng tới đỉnh sớm hơn 0,25 giây sau khi rời tay thì tường báo không đo được vận tốc.
- Bóng rất nhẹ (8 đến 12 g) thường bị từ chối vì sức cản không khí. Bóng 20 đến 60 g thì được. Nhờ anh cân thử quả bóng 66 mm.

**Penumbra**
- Chưa thử trên Windows, card đồ họa hay máy chiếu. Máy chậm có thể làm mất nét vẽ trong chốc lát.
- Mũi tên vận tốc trong Penumbra là số đo thô, chưa qua phép kiểm của bài học.
- Sau khi phát lại xong, Penumbra vẫn vẽ "Chờ dữ liệu": che tường, hoặc nằm khuất sau hình của LiveWall. Tắt `active` hoặc thoát Penumbra trước khi ghi lần tiếp theo.

## 8. Vòng này đã làm gì
| PR | Kết quả |
|---|---|
| #44, #50 | Mỗi phép đo ra một kết luận rõ (`g2g`), có `dot-check` cho hiệu chuẩn, thời gian xử lý của chương trình được in riêng với độ trễ |
| #45, #54 | Không ghi đè dữ liệu, tắt ngang vẫn giữ phần đã ghi, mỗi buổi một thư mục, mỗi lúc một lệnh dùng máy chiếu |
| #48, #59, #60 | `doctor`, cài đặt cho Windows, cửa sổ không bị đen, bàn phím tiếng Việt, lời báo lỗi rõ hơn |
| #46, #62 | `compare`: so nhật ký với phim điện thoại (AC-6.4); `app --projector` báo sớm khi thời gian trong nhật ký không dùng được |
| #43, #51 | `replay`: xem lại trên laptop hoặc đúng chỗ trên tường |
| #49, #55, #56 | Hai bài học, và "Nếu trọng lực yếu hơn?" |
| #47, #58 | Phát lại bằng Penumbra (tùy chọn) |
| #61 | `scale-check` hỏi bốn chữ thập có nằm đúng trên dấu không |
| #53, #52 | Theo dõi bóng: lần đầu chỉ thấy một phần bóng; tường cùng màu với bóng |
| #57 | Không gộp: thử cho bóng ló ra từ sau tay nhanh hơn, nhưng sinh ra bóng ma |

**Tệp đã đổi** (so với `eef5a9b`): các lệnh trong `livewall/` (`doctor.py`, `dotcheck.py`, `scalecheck.py`, `hardware.py`, `evidence.py`, `poslog.py`, `projector_lock.py`, `app.py`), `livewall/compare/`, `livewall/replay/`, bộ theo dõi `livewall/track/ball.py` và `outline.py`, `integrations/penumbra/`, `scripts/setup_desktop.py`, `tools/`, `tests/`, `livewall/__main__.py`, `pyproject.toml`, `NOTICE`, `.gitignore`, tài liệu. Danh sách đủ: `git diff --stat eef5a9b HEAD`. Không tệp được bảo vệ nào đổi.

Mỗi PR có một người duyệt và một người kiểm định độc lập, và CI xanh ở đúng bản được gộp. Họ là các phiên làm việc tự động khác, không phải người. Phần kiểm định của anh (D-022) vẫn là của anh.

### Bảng chỉ tiêu
Đầu vòng: main `eef5a9b`. Cuối vòng: main `3b22e2c`. Hai PR gộp sau đó (#61 `f075ba4`, #62 `396a64a`) chỉ sửa lệnh dùng khi đo, bench không nạp chúng.

| Seed | Đầu vòng | Cuối vòng |
|---|---|---|
| 0, 1 | 67 PASS, 0 FAIL, 0 MISSING, 3 SKIP_MACHINE(PASS), 8 PENDING_HW | như cũ |
| 2000, 2001 | 67 PASS, 0 FAIL, 0 MISSING, 2 SKIP_MACHINE(PASS), 1 SKIP_MACHINE(FAIL), 8 PENDING_HW | 67 PASS, 0 FAIL, 0 MISSING, 3 SKIP_MACHINE(PASS), 8 PENDING_HW |
| 1000, 1001 | 67 PASS, 0 FAIL, 0 MISSING, 3 SKIP_MACHINE(PASS), 8 PENDING_HW | như cũ |

66 trên 70 chỉ tiêu có số đo cho đúng giá trị cũ ở cả ba lần chạy; 8 chỉ tiêu phần cứng chưa có số. Bốn chỉ tiêu đo thời gian đổi theo tải của máy, không phải tiến bộ:

| Chỉ tiêu | Ngưỡng | Seed 0 | Seed 2000 | Seed 1000 |
|---|---|---|---|---|
| AC-3.1 thời gian xử lý p95 (ms) | 25 | 13.61 → 13.4 | 13.92 → 13.37 | 15.77 → 14 |
| AC-3.2 độ dao động (ms) | 5 | 3.52 → 3.237 | 9.455 → 2.96 | 3.809 → 3.335 |
| AC-4.5 bản vẽ p95 (s) | 3 | 0.0062 → 0.0048 | 0.0038 → 0.0054 | 0.0045 → 0.0033 |
| AC-5.7 một khung của app p95 (ms) | 33 | 18.01 → 6.117 | 19.16 → 7.661 | 9.373 → 9.149 |

AC-3.1, AC-3.2 và AC-5.7 là ba chỉ tiêu SKIP: số trên máy này không tính, chỉ laptop chuẩn mới kết luận được. AC-3.2 từng vượt ngưỡng một lần ở đây (9.455), nên hãy tắt các chương trình khác khi chạy bench trên laptop.

Dòng máy: `machine: Linux x86_64 x86_64 | machine_id: unknown` (4 nhân). Lệnh:
```powershell
python -m livewall bench
python -m livewall bench --seeds 2 --seed-start 2000
python -m livewall bench --seeds 2 --seed-start 1000
```

## 9. Anh đã quyết định (25/12/2026)
Anh đồng ý cả bốn đề nghị. Chi tiết và số liệu trong `docs/QUESTIONS.md`. Theo Q-26, `dot-check` nay in dòng `FOR AC-6.1`.

| | Câu hỏi | Đã chọn |
|---|---|---|
| Q-26 | AC-6.1 ghi "≤ 3 px" nhưng chưa nói pixel của camera hay máy chiếu, tính trên điểm nào, gộp ra sao | Pixel camera (quy về ảnh rộng 1280), 24 chấm của `dot-check`, trung bình khoảng cách của từng chấm |
| Q-27 | "Nếu trọng lực yếu hơn?" bắt đầu mô phỏng từ đỉnh đo được (hiện nay) hay từ lúc ném? | Từ đỉnh: cuối đường lệch 1,2 cm thay vì 5,6 cm (trung vị). Phím `t` đổi sang từ lúc ném |
| Q-28 | `pip install -e .` luôn kéo theo OpenCV không có cửa sổ. Có sửa `pyproject.toml` không? | Chưa cần: `setup_desktop.py` tránh được |
| Q-29 | Penumbra có chạy mượt trên laptop của anh không? | Chạy bộ thử trong `integrations/penumbra/README.md` một lần, khi buổi đo đã xong |

**Đề nghị ghi vào `docs/DECISIONS.md`** (tệp của anh, tôi không sửa): "Q-26: AC-6.1 is the mean Euclidean error of the dots of `dot-check`, which the calibration did not use (the fit of `calibrate` is another number and never this one), in camera px times 1280 / the width of the camera's picture, not rounded, <= 3.0. 24 dots, at least 20 seen and at least 4 of 6 in every quarter; a dot that was not seen has no distance; too few give null and a reason, never a pass. One calibration per room and setup, and a new one after the camera or the projector was moved or its zoom, crop or field of view was changed. Rooms are never pooled, neither here nor for the three rooms of AC-6.6, and no convenient retry is chosen: every visit is kept. Q-27: weaker gravity begins at the highest measured point. Q-28: `pyproject.toml` is not changed for now. Q-29: the test of `integrations/penumbra/README.md`, step 2, is run once on the laptop after the measurements." (Mấy chữ "every visit is kept" là tôi thêm, không có trong yêu cầu của anh: bỏ nếu anh không muốn.)

**Cỡ 1280 và hai điểm nhỏ của Q-26: anh đã trả lời ngày 26/12/2026.** Quy về ảnh rộng 1280, so số chưa làm tròn với 3,0. Vì vậy ở ảnh rộng 960 giới hạn là 2,25 pixel của ảnh đó, ở ảnh rộng 1920 là 4,5. Mỗi phòng và mỗi cách đặt máy một lần hiệu chuẩn. Chấm không thấy thì ghi lý do, không có khoảng cách; ít hơn 20 trên 24 chấm, hoặc ít hơn 4 trên 6 ở một góc, thì không có số và không được tính là đạt.

Các nhánh đã xong (`ws*/…`, `qc/…`) vẫn còn trên GitHub vì từ đây không xóa được. Xóa được hết, trừ khi anh muốn giữ ba nhánh chưa gộp: `wsA/half-free` (#57), `wsA/first-view-size` (#19) và `wsE/marker-own-light` (vòng 2). Nhánh cuối không có PR: xóa là mất hẳn.

## 10. Quay về bản chỉ có phần đo
Bản `1db01e71` có đủ hiệu chuẩn, `scale-check`, đo độ trễ, nhật ký vị trí, `doctor` và phần chống ghi đè. Nó chưa có bài học, `compare`, `dot-check` và Penumbra.
```powershell
git worktree add ..\live-wall-do 1db01e71
```
Vào thư mục `..\live-wall-do` và cài lại như mục 3. Làm ở nhà trước, vì cài đặt cần mạng. Số "AC-6.1" mà `calibrate` của bản này in ra không phải là AC-6.1. Kết quả cũ trong `runs\` không bị động tới. Nhật ký ghi bằng bản này vẫn dùng được với `compare` của bản mới.

Ở bản này `scale-check` **không hỏi** về chữ thập và vẫn in OK khi webcam hoặc bàn đã xê dịch: tự nhìn bốn chữ thập vàng, và luôn làm bước c. Không lệnh nào của bản này báo máy chiếu bị dịch, và hai lệnh đo có thể chạy cùng lúc. Kết quả mới nằm trong `..\live-wall-do\runs`: chép ra trước khi bỏ thư mục đó.
