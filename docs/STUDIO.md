# LiveWall Studio: đưa tay lên, ánh sáng đi theo

Bài học khoa học chơi bằng tay trên một bức tường chiếu. Không cần bóng, không cần hiệu chuẩn phòng, không cần mạng khi chạy. **Đây là phần riêng, không phải phép đo:** Studio không đọc và không ghi hiệu chuẩn, nhật ký hay kết quả nào của các buổi đo.

**Đã thử tới đâu:** chuột, chuyển động mẫu, hai màn hình ảo, và phần nhận dạng bàn tay thật trên ảnh tĩnh, tất cả trên Linux; việc cài đặt đã thử thêm trên một máy Windows của GitHub. **Chưa thử:** laptop Windows có người ngồi trước, webcam thật, card đồ họa thật, máy chiếu thật, lớp học thật. Chi tiết ở mục 8.

**Đưa cho người khác thử:** có bộ cài Windows, không cần Python, Git hay mạng. Người thử chỉ đọc [studio/HUONG_DAN.md](studio/HUONG_DAN.md). Bản nào, lấy ở đâu, đã thử gì: [studio/UNG_VIEN_R7.md](studio/UNG_VIEN_R7.md). Trang này dành cho người chạy từ kho mã.

![Bảy cảnh, mỗi cảnh năm hình: chưa có ai, có tay, câu hỏi, trả lời, chỉ đổi một điều](studio/seven.jpg)

*Hình thật do chương trình vẽ từ chuyển động mẫu, không phải ảnh chụp trong phòng. Vẽ lại ở máy khác: `& $py tools/studio_pictures.py --renderer gl`.*

## 1. Bắt đầu trong 5 phút, chỉ với laptop

Cần: Windows 64 bit, [Python 3.11 bản 64 bit](https://www.python.org/downloads/), thư mục dự án này. Lần cài đầu cần mạng (tải khoảng 140 MB).

**Cách dễ nhất:** bấm đúp `Studio.cmd` trong thư mục dự án. Lần đầu nó hỏi rồi cài. Những lần sau nó xem bản cài còn đúng và còn đủ không (vài giây, không cần mạng) rồi mở. Chọn `1` để chơi bằng chuột: không camera nào được mở, không model nào được tải.

**Hoặc trong PowerShell**, tại thư mục dự án:
```powershell
py -3.11 scripts\setup_studio.py
$py = ".\.venv-studio\Scripts\python.exe"
& $py -m livewall studio --scene field --input mouse
```
Di chuột: đó là bàn tay. Giữ nút trái: chụm tay. Nút phải: ghim tay lại một chỗ, để chuột làm tay thứ hai. Bấm **E** để đặt câu hỏi cho lớp.

Xem máy tự chơi mẫu (góc hình ghi rõ "Chuyển động mẫu"):
```powershell
& $py -m livewall studio --scene all --input script --tour
```

**Đang giữ một bản LiveWall để đo?** Đừng cập nhật thư mục đó. Đặt Studio ở một thư mục khác, ví dụ tải tệp ZIP từ GitHub và giải nén ở chỗ mới, hoặc:
```powershell
git clone https://github.com/vansyson1308/live-wall.git live-wall-studio-moi
```
Lệnh báo "already exists" thì đổi tên cuối dòng: đừng cài đè lên một bản Studio cũ, để còn quay lại được.

Studio dùng môi trường riêng `.venv-studio`, không đụng tới `.venv-desktop`.

**Kiểm tra bản cài bất cứ lúc nào** (chỉ đọc, không sửa gì, không cần mạng):
```powershell
.\.venv-studio\Scripts\python.exe scripts\setup_studio.py --check
```
"đúng bản, còn nguyên" là dùng được. Không thì dòng cuối nói thiếu gì. Lệnh `py -3.11 scripts\setup_studio.py` sửa đúng chỗ đó.

## 2. Chơi bằng bàn tay thật

**Lúc này chỉ người lớn đã đồng ý đứng trước camera. Học sinh chơi bằng chuột**, cho tới khi trường đã xem xét việc dùng camera (mục 10).

Bấm đúp `Studio.cmd`, chọn `3`: lần đầu nó hỏi rồi tải model (14 MB; từ đó về sau không cần mạng).

**Hoặc trong PowerShell**, ở thư mục dự án. Mỗi lần mở cửa sổ mới, gõ dòng `$py` trước. Tải model một lần:
```powershell
$py = ".\.venv-studio\Scripts\python.exe"
& $py -m livewall studio --prepare-models
```
Rồi:
```powershell
& $py -m livewall studio --scene field --input hands --webcam 0
```
1. Webcam nhìn **về phía người chơi**, không nhìn vào tường.
2. Lúc đầu hình hiện mũi tên: vươn tay thoải mái ra bốn phía. Đứng, ngồi hay chỉ dùng một tay đều được. Đủ bốn phía thì hình tự chuyển, chậm nhất là sau 20 giây. Khi mũi tên còn trên hình: **E** xong sớm, **S** bỏ qua, **R** làm lại. Mũi tên đã mất thì **E** là đặt câu hỏi: lỡ bấm thì **R**.
3. Đưa tay sang phải. Vòng sáng phải đi sang phải. Nếu đi ngược thì bấm **M** một lần.

Hình của webcam chỉ hiện nhỏ trên laptop để căn chỗ đứng. Nó không lên tường, không được lưu, không được gửi đi đâu.

## 3. Thêm máy chiếu

1. **Đóng mọi lệnh đo của LiveWall trước.** Cắm máy chiếu, bấm Windows + P, chọn **Extend (Mở rộng)**.
2. Chạy `& $py -m livewall studio --doctor` để xem số của màn hình.
3. Bấm đúp `Studio.cmd` rồi chọn màn hình, hoặc thêm `--display 1` vào lệnh. Bằng chuột, không mở camera:
```powershell
$py = ".\.venv-studio\Scripts\python.exe"
& $py -m livewall studio --scene light --input mouse --display 1
```
Bằng bàn tay, **chỉ người lớn đã đồng ý** (mục 10):
```powershell
& $py -m livewall studio --scene light --input hands --webcam 0 --display 1
```
4. Đọc câu hỏi trong cửa sổ lệnh. Đúng là máy chiếu thì gõ `c` rồi Enter.

Tường chỉ có hình và câu ngắn. Nút bấm, trạng thái camera và cảnh báo ở trên laptop. **B** tắt sáng tường ở hình kế tiếp, kể cả khi máy đang chuẩn bị câu hỏi, và giữ tắt cho tới khi bấm lại, kể cả khi đổi cảnh, mất camera hay cắm lại máy chiếu. Giữ **B** lâu thì tường vẫn tối; muốn mở lại thì bấm ngắn một lần. (Nếu lúc mở có dòng "Vẽ bằng CPU", bàn phím phải lặp phím từ 4 lần mỗi giây trở lên, như cài đặt thường của Windows; an toàn nhất là bấm **B** một cái rồi thả.) Trong lúc máy chuẩn bị câu hỏi, các phím của bài (**E**, **S**, **P** và phím riêng của cảnh) bấm vào bị bỏ qua, laptop ghi "Đang chuẩn bị câu hỏi"; bấm lại khi câu hỏi đã hiện. Thoát hẳn rồi mở lại Studio thì tường sáng bình thường. **Trước khi có lớp, tìm nút Blank hoặc AV mute trên điều khiển của máy chiếu và bấm thử:** đó là đường lui khi chương trình bị treo.

### Hai cách đặt camera: đừng nhầm
```
STUDIO (chơi)                                 BUỔI ĐO (R4)
Camera nhìn NGƯỜI                             Camera nhìn TƯỜNG

=========== tường chiếu ===========           =========== tường chiếu ===========
                                                  +                        +
        [webcam trên giá thấp,                          bốn dấu băng dính
         sát tường, dưới hình,                    +                        +
         nhìn ra người chơi]
                 |                                             ^
                 v                                             |
           NGƯỜI CHƠI                                    [webcam trên chân,
     khoảng 2 m từ webcam,                           phía sau, nhìn vào tường]
     mặt quay về tường
                                                        người và quả bóng
  máy chiếu treo cao hoặc đặt lệch                      ở trước mặt tường
  một bên, để người chơi không
  đứng trong luồng sáng
     [laptop và giáo viên: một bên]              cần hiệu chuẩn, không được xê dịch
```
- Không để dây cáp cắt ngang chỗ người chơi bước. Không để ai nhìn thẳng vào ống kính máy chiếu.
- Laptop đặt trước mặt, dùng webcam có sẵn: vẫn chơi được khi ngồi.
- Webcam nhìn ra người chơi nên cũng nhìn thấy người ngồi sau. **Lúc này không để học sinh nào trong tầm nhìn của webcam đang mở, kể cả ngồi xa** (mục 10): lớp chơi bằng chuột. Tay ai giơ lên cách webcam dưới khoảng 4 m đều có thể được nhận là tay thứ hai. Người xem ngồi xa hơn, hoặc lệch sang bên. Ngược lại, tay trẻ nhỏ thì nhỏ hơn: đứng xa hơn khoảng 2,5 m là không được tính.
- **Đang dùng một webcam để đo thì đừng dời nó.** Dùng webcam thứ hai (`--webcam 1`), hoặc chơi bằng chuột. Webcam hay máy chiếu đã bị dời thì phải hiệu chuẩn lại từ đầu trước khi đo tiếp (`docs/BUOI_DO.md`, bước 2).
- Camera nhìn vào tường để chơi Studio: **không hỗ trợ**. Ánh sáng do chính chương trình chiếu lên có thể bị nhận nhầm là tay, và việc này chưa được chứng minh là tránh được.

## 4. Một lượt chơi với lớp

**Ba bài để bắt đầu, theo thứ tự này:** Xưởng pha ánh sáng (phím **3**), Vũ điệu lực hút (phím **1**), Mặt hồ biết hát (phím **2**). Trên bảng điều khiển chúng ghi "bài 1", "bài 2", "bài 3". Bốn cảnh còn lại ghi "**thử nghiệm**": chơi được, nhưng chưa nằm trong phần được kiểm tra để dạy.

**Học sinh cầm chuột** (mục 10): di chuột là đưa tay, giữ nút trái là chụm ngón. Dưới đây "bàn tay", "giơ tay" cũng là nói về chuột.

| Bước | Trên tường | Giáo viên |
|---|---|---|
| Khám phá | Hình đáp lại bàn tay, một câu mời ngắn | Để học sinh chơi 1 phút |
| Dự đoán | Hình đứng yên, một câu hỏi, các lựa chọn có hình tam giác, tròn, vuông. Nếu Studio phải đặt thêm, dời hoặc đổi gì để hỏi, dưới cùng ghi "Ví dụ dựng lại: …" và nói đã đổi gì (ở phần giải thích chỉ còn "Ví dụ dựng lại"); ở cảnh 1, ánh sáng đi theo trước, chừng 1,5 giây, rồi mới đứng yên | Bấm **E**. Học sinh giơ tay vào lựa chọn, hoặc giáo viên chọn hộ trên laptop. Tay đã nằm sẵn trên một lựa chọn từ trước thì chưa tính là chọn nó: đưa ra ngoài rồi đưa lại |
| Nói lý do | Chọn xong, câu hỏi vẫn còn đó và thêm "Vì sao? Nói với bạn bên cạnh." Chưa có gì cho biết đúng hay sai | Dừng ở đây nửa phút. Mời hai em nói lý do. Muốn đổi lựa chọn thì chọn lại |
| Giải thích | Quy luật vẽ ngay trên khoảnh khắc vừa đóng băng, rồi đổi **đúng một** điều | Bấm **E** để sang từng bước |
| Hỏi lại | Câu hỏi khác, câu đúng khác | Về Khám phá, bấm **E** lần nữa. Ở ba bài đầu và cảnh 7, câu đúng của lần sau khác lần trước, vì cách đặt hình đã đổi: nhắc lại câu cũ thì không trúng. Các trường hợp đi luân phiên và lời câu hỏi có nêu trường hợp, nên lớp vẫn có thể đúng nhờ thuộc thứ tự hay khớp chữ: phần "Vì sao?" mới cho biết các em hiểu |

Mỗi cảnh có một thẻ một trang cho giáo viên:

| Phím | Cảnh | Thẻ | Bằng tay | Phím riêng của cảnh |
|---|---|---|---|---|
| 1 | Vũ điệu lực hút (bài 2) | [docs/studio/field.md](studio/field.md) | một hoặc hai bàn tay | V: đổi nguồn mạnh gấp đôi |
| 2 | Mặt hồ biết hát (bài 3) | [docs/studio/waves.md](studio/waves.md) | đầu ngón trỏ, một hoặc hai tay | N: đặt tường, mở khe, bỏ. D: dời tường. V: nguồn 2 lệch nửa nhịp |
| 3 | Xưởng pha ánh sáng (bài 1) | [docs/studio/light.md](studio/light.md) | một hoặc hai bàn tay | A, D, F: độ sáng đèn đỏ, xanh lá, xanh dương. N: hiện tên màu |
| 4 | Vườn quỹ đạo (thử nghiệm) | [docs/studio/orbits.md](studio/orbits.md) | chụm, kéo rồi thả | G, F, X: phóng gần tròn, nhanh hơn, cho thoát. V: cùng chỗ cũ, đổi tốc độ. N: Hệ Mặt Trời |
| 5 | Đàn cá dưới trăng (thử nghiệm) | [docs/studio/shoal.md](studio/shoal.md) | bàn tay lướt qua, hoặc giữ yên | A: cá né tay hay theo tay. F: rắc mồi. V: tắt một luật rồi xem lại |
| 6 | Gương đối xứng (thử nghiệm) | [docs/studio/symmetry.md](studio/symmetry.md) | **cả thân người**: vai, khuỷu, cổ tay. Ngồi cũng được | A: xoay trục. N: dời trục. F: gấp hai nửa. V: soi gương hoặc quay nửa vòng |
| 7 | Khu rừng từ nét vẽ (thử nghiệm) | [docs/studio/garden.md](studio/garden.md) | xòe tay làm nắng, chụm ngón vẽ thân cây | G: gieo hạt. N: tưới nước |

Cảnh 6 cần thấy ít nhất vai và tay: đứng cách webcam chừng 1,5 đến 2 m. Đổi sang cảnh này hoặc rời nó, camera đổi phần nhận dạng, mất vài giây. Khớp nào không thấy thì hình hở ở đó và laptop nói tên khớp.

**Phím dùng cho mọi cảnh** (mỗi phím đều có nút trên laptop, dùng khi bộ gõ tiếng Việt chặn phím):

| Phím | Việc |
|---|---|
| số | đổi cảnh |
| E | đặt câu hỏi, giải thích, bước tiếp, về Khám phá |
| S | bỏ qua phần đoán |
| Space | tạm dừng, chạy tiếp |
| R | làm lại cảnh này |
| **B** | **tắt sáng tường ngay, bấm lại để mở** (bấm lại sau hơn 1 giây) |
| P, C | ghim tay; chụm tay (chỉ khi dùng chuột) |
| M, K | đổi gương trái phải của camera; chỉnh lại tầm tay |
| O, U | thử lại camera; chuyển sang chuột |
| W | mở lại cửa sổ tường sau khi cáp bị rút |
| L, -, + | chuyển động nhẹ (chậm và êm hơn, bài học không đổi); tối hơn; sáng hơn |
| T | đang xem chuyển động mẫu: tự chơi bằng chuột |
| H | trợ giúp (chỉ trên laptop) |
| Q, Esc | thoát, trả lại camera và máy chiếu |

## 5. Khi có trục trặc

| Thấy gì | Làm gì |
|---|---|
| Hình hiện nhầm màn hình | **B**, rồi **Q**. Chạy `--doctor`, xem lại số màn hình, chạy lại với số đúng. Studio không bao giờ phủ kín màn hình chính |
| Tường đen | Bấm **B** một lần: có thể đang tắt sáng. Nút trên laptop ghi "ĐANG TẮT" nếu đúng là vậy. Không phải thì xem dây HDMI, nguồn và nút Blank của máy chiếu |
| Cửa sổ tường biến mất | Cáp bị rút. Hình **không** tự nhảy sang laptop. Cắm lại, đợi vài giây, bấm **W** |
| Tay sang phải, vòng sáng sang trái | **M** một lần |
| "Một lệnh LiveWall khác đang giữ máy chiếu" | Đóng cửa sổ lệnh đó. Nếu nó đã tắt hẳn thì khóa tự hết, chỉ cần chạy lại. Không cần xóa tệp nào |
| Giật, dưới 30 hình/giây | Chương trình tự giảm số hạt sáng, bài học không đổi. Cắm sạc, đóng chương trình khác. Vẫn giật: thêm `--quality 4` (mức nhẹ nhất, giữ cố định). Laptop có hai card: Settings, System, Display, Graphics, thêm `python.exe` của `.venv-studio`, chọn High performance |
| "Model bàn tay: chưa tải" | Có mạng, chạy `--prepare-models` một lần. Trong lúc chờ: chơi bằng chuột |
| Không thấy tay | Thêm một đèn chiếu vào người chơi (không chiếu vào tường), đứng gần hơn, tránh cửa sổ sáng sau lưng. Phòng tối thì vung tay chậm lại: tay nhanh bị nhòe. Ống tay cùng màu với nền thì xắn lên |
| "Không mở được camera", "Camera … không cho hình nào", "Camera không trả lời" | Đóng Zoom, Teams, Camera, rút dây cắm lại. Xem quyền: Settings, Privacy & security, Camera, bật cả "Camera access" lẫn "Let desktop apps access your camera". Máy của trường có thể khóa mục này: hỏi người quản trị, đừng tự đổi chính sách. Rồi **O** để thử lại, hoặc **U** để chơi tiếp bằng chuột (sau đó **O** để về lại camera) |
| "Máy chỉ kịp nhìn … lần mỗi giây, quá chậm cho bàn tay" | Hình camera cũ hơn 0,25 giây không được dùng nữa, nên máy chậm thì tay lúc có lúc mất. Cắm sạc, đóng bớt chương trình, hoặc **U** để dùng chuột |
| Chụm ngón mà không ăn | Hai đầu ngón cái và trỏ chạm nhau, ba ngón kia xòe ra, bàn tay hướng về webcam. Cảnh 4 có phím **G**, **F**, **X**, cảnh 7 có **G** làm thay |
| Đang chụm kéo thì mất, thả ra không có gì | Camera phải thấy trọn một lần: **xòe, chụm, xòe lại**. Giữa chừng tay bị che, ra khỏi hình, hoặc sát hay chéo qua tay kia, dù chỉ một hình, thì lần chụm đó bị bỏ và không gieo, không phóng gì. Xòe tay rồi chụm lại. Kéo chậm: tay đang chụm mà lướt hết chiều cao tường trong chưa tới một giây thì máy có thể coi là tay khác. Để tay kia xuống hoặc cách ra ít nhất một phần năm chiều cao tường, và mỗi lúc một người chơi: máy chậm có thể nhầm tay người đứng sát bên |
| Vừa đổi cảnh, làm lại hoặc mở lại tường mà tay chưa ăn | Tay được tính lại từ hình camera kế tiếp. Đang chụm sẵn thì xòe ra rồi chụm lại |
| Chưa chụm mà máy tưởng là chụm | Xòe bàn tay. Nắm tay lại trông giống chụm |
| Tay với không tới mép tường, hoặc đổi người chơi | **K** để chỉnh lại tầm tay trong 20 giây |
| Chương trình đứng hình, tường vẫn sáng | Dùng nút Blank hoặc AV mute của máy chiếu, rồi đóng cửa sổ lệnh. Một chương trình đã treo không thể tự tắt sáng tường |
| "Phải cài lại hoặc sửa .venv-studio" | Bản cài thiếu tệp, đang cài dở, hoặc là của phiên bản khác. Bấm một phím: nó chỉ tải phần thiếu. Không có mạng: mục 7. Các bản cài của phần đo không bị động tới |
| Không cài được, hoặc đang cài thì mất mạng | Đọc dòng cuối trong cửa sổ lệnh, rồi bấm đúp `Studio.cmd` lần nữa: nó cài tiếp. Vẫn không được: làm lại từ đầu: xóa thư mục `.venv-studio` rồi chạy lại `setup_studio.py` |
| Bản mới chạy không tốt bằng bản cũ | Giữ bản cũ ở thư mục riêng với `.venv-studio` của nó, và mở `Studio.cmd` ở thư mục đó. Mỗi thư mục có bản cài riêng, không cái nào sửa cái nào |

Không phải đổi chính sách bảo mật của PowerShell, không phải sửa tệp cấu hình nào.

## 6. Quay lại buổi đo (R4)

1. **Q** để thoát. Nếu đang dùng máy chiếu, cửa sổ lệnh phải ghi "Đã trả lại màn hình tường".
2. Mở PowerShell **ở thư mục cũ** của buổi đo, dùng `.venv-desktop` như trước. Studio chưa đổi gì ở đó.
3. Webcam hoặc máy chiếu có bị dời, dù chỉ một chút, hoặc độ phân giải hay chế độ hình của máy chiếu có bị đổi? Có: trả lại như cũ, hiệu chuẩn lại và kiểm tra lại từ bước 2 của `docs/BUOI_DO.md`. Không: chạy `dot-check` một lần cho chắc.
4. Muốn gỡ Studio: xóa thư mục `.venv-studio`, và `%LOCALAPPDATA%\livewall\studio` (hai model). Các lệnh đo không cần chúng.

Bản trước khi có Studio, đã qua đủ các kiểm tra của vòng 4, là `0ce45fb3`. Lấy nó ra một thư mục riêng, không đụng thư mục đang dùng:
```powershell
git clone https://github.com/vansyson1308/live-wall.git live-wall-r4
git -C live-wall-r4 checkout 0ce45fb3
```

## 7. Máy không có mạng

Trên một máy có mạng, **cùng Windows 64 bit và Python 3.11**:
```powershell
py -3.11 scripts\setup_studio.py --pack studio-offline
```
Chép cả thư mục dự án và thư mục `studio-offline` (khoảng 190 MB) sang máy kia, rồi ở đó:
```powershell
py -3.11 scripts\setup_studio.py --from studio-offline
```
Mọi gói đều được so mã kiểm tra với `scripts/studio.lock`; khác một byte là bị từ chối.

## 8. Đã kiểm chứng tới đâu

**Thử với máy chiếu thật để xin duyệt:** làm theo [phiếu thử](studio/PHIEU_THU_MAY_CHIEU.md), từ cài sạch tới kết luận, có ô để điền. Bản nào đã được kiểm và còn thiếu gì: [UNG_VIEN_R6.md](studio/UNG_VIEN_R6.md). Phần dưới đây giải thích các con số.

| Phần | Mức | Bằng chứng |
|---|---|---|
| Chuột, bài học, câu trả lời | đã chạy trên Linux | `python -m livewall studio --self-test --headless`, `tests/test_studio_*.py` |
| Hai màn hình, tắt sáng, rút cáp | đã chạy trên Linux với hai màn hình **ảo** | rút màn hình thứ hai: cửa sổ tường đóng, không nhảy sang laptop, bấm W để mở lại |
| **B** và **Q** trong lúc máy chuẩn bị câu hỏi | đã đo trên máy ảo, phím do chương trình tự gõ | có cửa sổ tường 1920 × 1080: hình tối được gửi đi chậm nhất 92 ms sau phím **B** với OpenGL, 101 ms khi vẽ bằng CPU; sau **Q** mọi cửa sổ đóng chậm nhất 78 và 135 ms ([studio/REPORT.md](studio/REPORT.md)). Từ phím thật và tới ánh sáng thật trên tường: **CHƯA ĐO** |
| Nhận dạng bàn tay và dáng người | model thật, trên **ảnh tĩnh** có giấy phép | tay mở, tay chụm, tay nhỏ như ở cách 2 đến 3 m; 13 trên 13 khớp của một ảnh cả người; khớp ngoài hình được báo là thiếu. Số và nguồn ảnh: [studio/REPORT.md](studio/REPORT.md). `tools/check_landmarks.py` thử với ảnh của anh. **Chưa phải** tay đang cử động trước camera |
| Camera tới hình | model thật, camera **giả** 30 hình/giây, máy ảo không có card đồ họa | xem "Tốc độ" bên dưới |
| Chạy lâu, mở và đóng mỗi cảnh 20 lần, mất nguồn | 30 phút liền, cửa sổ thật trên màn hình **ảo**, tay viết sẵn, không camera | [studio/REPORT.md](studio/REPORT.md): không lỗi, bộ nhớ không tăng mãi |
| Hình từng cảnh, từng trang | đã xem tận mắt từng hình máy vẽ ra | `& $py tools/studio_pictures.py --renderer gl` vẽ lại đúng các hình đó vào thư mục `studio-pictures` |
| Penumbra 0.12.0 thật (tùy chọn) | đã chạy trên Linux, vẽ bằng CPU | `integrations/penumbra/studio/README.md`: chương trình gửi bị tắt ngang thì hình đen sau 0,4 giây (đo riêng phần nhận tin, vì vẽ cả hình bằng CPU quá chậm để đo) |
| Windows | chỉ một máy của GitHub, **không** có webcam, card đồ họa, máy chiếu, không ai ngồi trước | cài mới, mở `Studio.cmd`, cài hỏng rồi sửa, chạy khi `pip` và phần tải model không tới được mạng, tải và kiểm model, mở một cửa sổ: 25 trên 25 bước đạt, trong thư mục có dấu cách và chữ có dấu. Đó là Windows Server 2025, không phải Windows 10 hay 11 của laptop. Hai màn hình, tỉ lệ 150 %, tốc độ: **CHƯA THỬ** |
| Bộ cài Windows, hai màn hình, rút dây | đã chạy trên máy của GitHub với màn hình thứ hai **ảo** | cài, mở, đi hết mục "Kiểm tra với máy chiếu" bằng chuột và phím thật, rút và cắm lại màn hình, gỡ: [studio/UNG_VIEN_R7.md](studio/UNG_VIEN_R7.md) |
| Webcam thật, card đồ họa thật, máy chiếu, lớp học | **CHƯA THỬ** | |

**Tốc độ.** Mục tiêu trên laptop thật: 60 hình/giây ở 1280 × 720, ít nhất 30 ở mức thấp (95 % khoảng cách hai hình không quá 40 ms), và 95 % hình đi từ camera tới lúc gửi ra màn hình trong 80 ms. Trên máy ảo dùng để phát triển, không có card đồ họa, bản ứng viên của vòng 6 **không đạt đủ**:
- Ba bài đầu với cửa sổ phủ kín tường 1920 × 1080, mỗi bài ba lượt 120 giây: vẽ bằng CPU 27 đến 40 hình/giây, đạt 4 trên 9 lượt (cảnh 3 đạt cả ba, cảnh 2 không lượt nào); OpenGL do CPU tính 26 đến 33 hình/giây, không lượt nào đạt.
- Bảy cảnh, không có tường, mức thấp nhất: 27 đến 53 hình/giây với OpenGL (cảnh 7 không giữ được 30), 25 đến 51 khi vẽ bằng CPU (chỉ cảnh 1, 3, 4 giữ được cả hai mức ở cả hai lượt). Mức cao nhất với OpenGL: 10 đến 24.
- Từ camera tới hình: 114 đến 154 ms khi không có tường, 143 đến 171 ms khi có tường 1920 × 1080 (ba bài đầu); 95 % số hình camera được dùng, ảnh tĩnh.

Vì vậy phải đo trên đúng laptop và máy chiếu sẽ dùng. Khi cửa sổ lệnh ghi "Vẽ bằng CPU" (máy không có OpenGL 3.3), chương trình tự chọn mức thấp nhất: ánh sáng mềm và thô hơn, chữ và mũi tên vẫn sắc nét. Máy bận việc khác thì chậm hơn nhiều. Số của laptop thật hiện ở dòng cuối bảng điều khiển và trong cửa sổ lệnh khi thoát.

Đo trên máy của anh (tắt các chương trình khác trước; `$py` như ở mục 1). Mỗi cảnh trong ba bài đầu ba lượt, mỗi lượt 10 giây làm nóng và 120 giây tính, khoảng 20 phút; cuối cùng lệnh ghi PASS, FAIL hay INCONCLUSIVE cho đúng cấu hình đã đo (chuột, hay mấy bàn tay). Mỗi lượt cần trung bình ít nhất 30 hình/giây và 95 % khoảng cách giữa hai hình không quá 40 ms. Hai số đó không thấy những lúc chậm xen giữa lúc nhanh, nên còn các giới hạn do Studio tự đặt: 10 giây chậm nhất phải có 30 hình/giây, 2 giây chậm nhất phải có 20; thời gian nằm trong những hình đứng quá 0,06 giây không hơn 5 %, quá 0,1 giây không hơn 1 % (1,2 giây trong 120); không hình nào đứng quá nửa giây. Màn hình hay máy chiếu 24 hoặc 30 Hz không đạt được mức này dù máy nhanh tới đâu: chọn 60 Hz trong Windows trước khi đo. **Trong lúc đo đừng bấm phím hay nút nào**: có phím, tường tối, tạm dừng, đổi cảnh, mất màn hình tường hoặc cửa sổ tường không phủ kín màn hình thì lượt đó không thể là PASS. Lệnh không biết tường có bị cửa sổ khác che hay bị thu nhỏ không, nên có người phải nhìn lên tường suốt lượt đo. Mục tiêu 60 hình/giây được ghi riêng và không tính vào kết luận:
```powershell
& $py tools/studio_report.py pilot --display 1
```
Với bàn tay (chỉ người lớn đã đồng ý; một người giơ hai tay và **dời qua lại suốt mỗi lượt**, mỗi lần khoảng một phần tư chiều cao của tường, 2 đến 4 giây một lần: tay giơ yên, hoặc vẫy nhỏ mà nhanh, thì lượt đó không thể là PASS):
```powershell
& $py tools/studio_report.py pilot --display 1 --webcam 0 --hands 2
```
Mức cao nhất và thấp nhất của cả bảy cảnh: `pace --renderer gl`. Mỗi lần chạy ghi một tệp mới trong `studio-report`: đã chạy đúng bản mã nào, máy, card đồ họa, màn hình, camera. Lần hỏng hoặc bị dừng giữa chừng (Ctrl+C) cũng có tệp, kèm số của các lượt đã xong. Không hình nào được lưu, chỉ có số. Bảng của máy ảo: [studio/REPORT.md](studio/REPORT.md).

**Đo độ trễ thật từ tay tới ánh sáng** (tùy chọn): không phần mềm nào tự biết được số này.
1. Điện thoại quay 240 hình/giây, đặt sao cho **bàn tay thật và vòng sáng trên tường cùng ở trong hình**.
2. Giữ tay yên 2 giây, rồi giật nhanh sang ngang. Làm 10 lần.
3. Mở phim, xem từng hình. Mốc 1: hình đầu tiên tay rời chỗ đứng yên. Mốc 2: hình đầu tiên vòng sáng rời chỗ đứng yên.
4. Độ trễ = số hình giữa hai mốc chia 240. Ghi trung vị, nhỏ nhất, lớn nhất của 10 lần. Mỗi lần có sai số khoảng ± 8 ms do phim, thêm tới 17 ms do máy chiếu 60 Hz.

Số này không liên quan tới độ trễ đo bằng đèn LED của buổi đo, và không thay cho nó. Có người khác trong phim thì xóa phim sau khi đếm xong.

## 9. Tùy chọn: để Penumbra vẽ cảnh Vũ điệu lực hút

Không cần phần này để dạy: Studio tự vẽ mọi cảnh. [Penumbra](https://github.com/alexanderalber/penumbra) là một chương trình vẽ ánh sáng khác. Studio vẫn nhìn tay và giữ bài học; nó chỉ gửi các con số (hai nguồn ở đâu, mạnh bao nhiêu, đang ở câu hỏi nào) tới Penumbra **trên cùng máy này**. Không gửi hình, không gửi tên.

**CHƯA THỬ trên Windows, trên card đồ họa thật và trên máy chiếu.** Đã thử trên Linux với Penumbra 0.12.0 thật.

1. Tải và thử Penumbra theo `integrations/penumbra/studio/README.md` (tiếng Anh, có từng lệnh). Chỉ dùng bản 0.12.0.
2. Mở Penumbra với một **bản sao mới** của dự án. Bản sao cũ nhớ máy chiếu đã chọn và sẽ chiếm lấy nó mà không hỏi:
```powershell
$copy = "$HOME\livewall-studio-$(Get-Date -Format yyyyMMdd-HHmmss)"
Copy-Item -Recurse integrations\penumbra\studio\project $copy
C:\penumbra\penumbra-0.12.0-windows-x64\penumbra.exe --project $copy
```
3. Trong một PowerShell khác:
```powershell
$py = ".\.venv-studio\Scripts\python.exe"
& $py -m livewall studio --scene field --input mouse --renderer penumbra --port 7015
```
Cửa sổ Penumbra đang ghi "Chưa nhận được Studio" phải đổi thành ánh sáng, và ánh sáng phải đi theo chuột. Với bàn tay (lúc này chỉ người lớn đã đồng ý, mục 10): đổi `--input mouse` thành `--input hands --webcam 0`. Khi đó bước vươn tay lúc đầu chỉ hiện trên laptop, Penumbra không vẽ nó: đọc cho người chơi nghe rồi bấm **E**, hoặc bỏ qua bằng **S**.

4. **Tập đường lui trước khi có lớp.** Bấm **B**: Penumbra phải đen. Bấm **B** lần nữa, rồi đóng hẳn cửa sổ lệnh của Studio: Penumbra phải đen trong nửa giây.
5. Lên máy chiếu: trong Penumbra chọn ô `projector`, chọn máy chiếu **theo tên** ở `display`, rồi bật `active`. Studio từ chối `--display` khi đi cùng Penumbra: chỉ một chương trình phủ kín tường.
6. **Quay về Studio tự chiếu, hoặc trước khi đo:** tắt `active` trong Penumbra, nhìn tường xem đã hiện màn hình Windows chưa, bấm **Q** ở Studio, đóng Penumbra. LiveWall không thấy được Penumbra còn phủ tường hay không.

Penumbra bị treo thì không phần mềm nào làm đen tường được: dùng nút Blank hoặc AV mute của máy chiếu.

## 10. Phần mềm bên trong và quyền riêng tư

- **MediaPipe 0.10.32** (Google, Apache 2.0) nhận dạng bàn tay ngay trên máy. Bản được khóa ở 0.10.32 vì trong tệp cài đặt của các bản mới hơn (từ 0.10.33 trên Windows) có mã gửi thống kê sử dụng. Khi chạy bản này trên Linux với lời gọi hệ thống được theo dõi, không có kết nối mạng nào. Trên Windows chưa kiểm tra điều này.
- **Model** (Google, Apache 2.0, tải từ `storage.googleapis.com/mediapipe-models`): `hand_landmarker.task` 7,8 MB, SHA-256 `fbc2a300…3607cde1`; `pose_landmarker_lite.task` 5,8 MB, SHA-256 `59929e1d…690d574a`. Mã đầy đủ nằm trong `livewall/studio/models.py`. Chúng không nằm trong kho mã.
- **Bảng mô tả model của Google** ([bàn tay](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf), [dáng người](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf), đọc ngày 26/12/2026) viết:
  - dùng để làm gì: bàn tay cho nghiên cứu và giải trí, "experimental usage"; dáng người cho giải trí. Không dùng cho quyết định liên quan tới tính mạng.
  - **không dùng để giám sát hay nhận ra ai là ai.**
  - bàn tay: không hợp khi đeo găng, tay bị che, đang cầm đồ, đeo trang sức hoặc có hình vẽ trên tay. Chưa được thử khi thiếu sáng, tay nhòe vì cử động nhanh, hay máy yếu.
  - dáng người: một người trong hình, thấy cả đầu, không xa quá 4 m.
  - **không có chữ nào về trẻ em hay độ tuổi.** Hai bảng này không trả lời được là model chạy tốt với tay trẻ em, cũng không cho phép hay cấm.
- **Điều khoản và quyền riêng tư của MediaPipe:** [điều khoản](https://developers.google.com/edge/mediapipe/legal/tos), [quyền riêng tư](https://developers.google.com/edge/mediapipe/solutions/privacy). Máy viết tài liệu này không mở được hai trang đó, nên ở đây không tóm tắt. **Người phụ trách ở trường đọc trước khi dùng camera.** Giấy phép Apache 2.0 là cho mã và model, không phải là sự cho phép quay một lớp học.
- **Camera và học sinh.** Mặc định là chuột: chương trình không mở camera và không tải model nào. Camera chỉ chạy khi người vận hành tự chọn nó. Trong đợt thử này chỉ **người lớn đã đồng ý** đứng trước camera. Trước khi có học sinh đứng trước camera: xem quy định của trường và cách trường lấy sự đồng ý của phụ huynh. Câu hỏi này (Q-30) còn mở.
- Studio không ghi hình, không lưu hình, không nhận diện khuôn mặt, không có tài khoản hay hồ sơ người chơi.
- OpenCV, NumPy, SciPy, ModernGL, GLFW: xem `scripts/studio.lock`. Phông chữ Be Vietnam Pro (OFL 1.1).
- Studio chưa được nghiên cứu xem có giúp học tốt hơn hay không. Đừng giới thiệu nó như vậy.
