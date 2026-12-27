# Phiếu thử Studio với máy chiếu thật (R6.1)

Phiếu trống, dùng lại được. **Chép tệp này ra ngoài thư mục dự án rồi mới điền.** Đừng gửi bản đã điền lên GitHub: kho mã này công khai.

- Đây là bảng kiểm của riêng Studio. Nó không thay và không đổi chỉ tiêu nào trong `acceptance.yaml`.
- Kết quả của mỗi mục là một trong bốn: **ĐẠT**, **HỎNG**, **CHƯA THỬ**, **CHƯA RÕ** (đã thử nhưng thiếu số). Ô để trống tính là CHƯA THỬ.
- Mục nào bắt buộc cho hồ sơ nào: xem mục 7. Mục 4 để trống khi chỉ xin công nhận hồ sơ chuột.
- Hỏng thì ghi lại và giữ tệp số, đừng chạy lại cho tới khi đẹp. Chạy lại sau khi sửa máy là một lượt mới, ghi cả hai.
- Thử **chuột** trước. Chuột đạt không nói gì về bàn tay.

**Dừng ngay:** bất cứ lúc nào thấy không an toàn, có người bước vào luồng sáng, chương trình đứng hình, hoặc bấm **B** mà tường không tối: bấm nút **Blank** của máy chiếu, rồi mới xem tới laptop. Ghi HỎNG và không thử tiếp cho tới khi biết vì sao.

## 0. Chuẩn bị

| Điều kiện | Có / Không |
|---|---|
| Không có buổi đo R4 nào đang chạy trên máy này. Đang đo thì dừng ở đây | |
| Hai người lớn đã đồng ý, chưa có học sinh | |
| Laptop có Git, Python 3.11 bản 64 bit và đang có mạng (chỉ cần mạng cho mục 1) | |
| Đã cắm và bật máy chiếu, bấm Windows + P, chọn **Mở rộng (Extend)** | |
| Đã tìm thấy nút Blank hoặc AV mute của máy chiếu và bấm thử, hình tắt | |
| Không ai đứng trong luồng sáng, không ai nhìn vào ống kính máy chiếu | |
| Dây điện, dây HDMI, dây webcam không nằm chỗ bước chân | |
| Laptop cắm sạc, đã đóng Zoom, Teams và các chương trình nặng | |

**Ghi cài đặt đang có, để trả lại ở mục 7** (Settings, System, Display): tỉ lệ hiển thị của laptop `____` và của máy chiếu `____`, độ phân giải máy chiếu `____`, tần số `____`, chế độ hình của máy chiếu `____`. Máy chiếu này còn dùng cho buổi đo R4 thì dời nó, đổi độ phân giải hay chế độ hình của nó đều buộc phải hiệu chuẩn lại trước lần đo sau. Tỉ lệ hiển thị của màn hình laptop thì không, miễn là trả lại.

**Ghi trước khi đo, không sửa sau:**

| Mục | Điền |
|---|---|
| Ngày, giờ bắt đầu | |
| Hồ sơ: chuột, hay chuột và bàn tay | |
| Cảnh: 3 Ánh sáng, 1 Lực hút, 2 Sóng nước (theo thứ tự dạy) | |
| Laptop, card đồ họa, bản Windows | |
| Máy chiếu, độ phân giải, tần số (chọn **60 Hz** trong Settings, System, Display, Advanced display: ở 24 hoặc 30 Hz mục 3 không thể đạt) | |
| Số webcam, tên webcam, số bàn tay (1 hoặc 2) | |
| Đèn trong phòng: bật, tắt, đèn nào chiếu vào người chơi | |
| Tỉ lệ hiển thị của Windows (100 % hay 150 %) | |

## 1. Cài sạch, rồi mở lại khi không có mạng

Trong PowerShell, ở chỗ không nằm trong thư mục đang đo. Thư mục mới, tên mới: bản Studio vòng 5 (`live-wall-studio`) để nguyên.
```powershell
git clone https://github.com/vansyson1308/live-wall.git live-wall-studio-r6
```
**Lệnh trên báo lỗi (ví dụ "already exists") thì dừng**, đặt một tên khác ở cuối dòng và dùng tên đó ở lệnh sau: vào nhầm thư mục cũ là thử nhầm bản.
```powershell
cd live-wall-studio-r6
```
```powershell
py -3.11 scripts\setup_studio.py
```
```powershell
.\.venv-studio\Scripts\python.exe scripts\setup_studio.py --check
```
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --doctor
```
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --self-test --headless --out studio-check-1
```

| # | Kiểm | Phải thấy | Kết quả, ghi chú |
|---|---|---|---|
| 1.1 | Cài đặt | có dòng bắt đầu bằng "Xong.", không có dòng lỗi | |
| 1.2 | `--check` | "đúng bản, còn nguyên" | |
| 1.3 | `--doctor` | dòng "Bản Studio" ghi `8b48b290307e`; không có dòng HỎNG; thấy màn hình máy chiếu và số của nó: `____` | |
| 1.4 | tự kiểm tra | 7 trên 7 cảnh PASS | |
| 1.5 | **Tắt Wi-Fi, rút dây mạng**, bấm đúp `Studio.cmd`, trả lời `1` cho cả ba câu hỏi (chuột, cảnh đầu, chỉ trên laptop). Xem xong bấm **Q** | mở được, không đòi tải gì, không hỏi camera | |

Số ở 1.3 khác `8b48b290307e` thì đây không phải bản đã kiểm: kết quả không nói gì về ứng viên R6. Vẫn ở thư mục mới đó, lấy đúng bản bằng lệnh này:
```powershell
git checkout 3ea8f77ba6a21138471bc5666637b802b0c750fe01c72a202d5233de29667a63
```
Rồi làm lại từ lệnh `setup_studio.py` (không làm lại hai lệnh đầu), và ở lệnh tự kiểm tra đổi `studio-check-1` thành `studio-check-2`: chương trình không ghi đè.

Bật mạng lại. Từ đây thay số `1` sau `--display` bằng số ở mục 1.3.

## 2. Màn hình, phím khẩn cấp (cả hai hồ sơ)

Máy chiếu vẫn ở chế độ **Mở rộng (Extend)**. Làm trọn bảng này hai lần: tỉ lệ hiển thị của **màn hình laptop** 100 %, rồi 150 % (Settings, System, Display, chọn màn hình laptop, Scale); máy chiếu đặt 100 % cả hai lần. Đổi tỉ lệ khi Studio đã đóng.
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --scene light --input mouse --display 1
```

| # | Làm | Phải thấy | 100 % | 150 % |
|---|---|---|---|---|
| 2.1 | Trả lời `c` | hình đủ bốn góc trên **tường** (máy chiếu không phải 16:9 thì có viền đen: vẫn đạt), bảng điều khiển trên **laptop** | | |
| 2.1a | Cửa sổ laptop nằm lấn sang tường thì kéo nó về màn hình laptop, rồi bấm vào nó | không phần nào của nó còn trên tường. Phải kéo thì ghi lại (có thể xảy ra, xem HANDOFF A5) | | |
| 2.1b | Di chuột chậm rồi nhanh trên hình ở laptop, 20 giây | ánh sáng trên tường đi theo chuột, sang phải là sang phải, không giật | | |
| 2.2 | Nhìn tường trong khi bấm **E**, **H** | lời nhắc cho giáo viên và trợ giúp chỉ có trên laptop | | |
| 2.3 | **B** | tường đen ngay. Chờ 10 giây: vẫn đen | | |
| 2.4 | **B** lần nữa | sáng lại, chỉ khi bấm | | |
| 2.5 | Phím **2** (Sóng nước), chơi 20 giây, bấm **E** rồi bấm **B** ngay | tường đen ngay, không chờ câu hỏi; câu hỏi tới thì tường **vẫn đen** | | |
| 2.6 | **B**, về Khám phá (**R**), bấm **E** rồi bấm **Q** ngay | thoát ngay, tường trả lại Windows | | |
| 2.7 | Mở lại lệnh trên. Rút dây HDMI | hình không nhảy sang laptop, bảng điều khiển vẫn chạy | | |
| 2.8 | Cắm lại, chờ 10 giây | **bài học không tự hiện lại** trên tường. Thấy nền Windows là đúng | | |
| 2.9 | **W** | tường mở lại, đúng màn hình | | |
| 2.10 | Đổi cảnh **3**, **1**, **2** và **R** xen kẽ, đủ 20 lần. Xong bấm **Q** | không lần nào đứng, đen hay lỗi. Số lần đã làm: `____` | | |

Một mục trong 2.1 đến 2.9 (kể cả 2.1a, 2.1b) hỏng thì **cả hai hồ sơ** dừng ở đây.

## 3. Tốc độ, hồ sơ chuột

Khoảng 20 phút, không cần ai chơi. **Không đụng vào máy, không bấm phím nào**: có phím, tường tối, tạm dừng hoặc mất màn hình tường thì lệnh không cho lượt đó là PASS. Lỡ bấm thì cứ để chạy hết, rồi chạy lại cả lệnh và giữ cả hai tệp. Cửa sổ tường không phủ kín màn hình thì lệnh cũng không cho PASS, nhưng nó **không thấy** được cửa sổ khác che lên hay tường bị thu nhỏ: một người ngồi nhìn tường. Ba cảnh, mỗi cảnh ba lượt riêng, mỗi lượt 10 giây làm nóng và 120 giây tính:
```powershell
.\.venv-studio\Scripts\python.exe tools\studio_report.py pilot --display 1
```
Rồi 30 phút liền, chương trình tự đổi cảnh, tự làm những việc các phím làm, và ghi bộ nhớ. Ở phút cuối, một người bấm **B** thật trên bàn phím hai lần (mục 3.8b); ngoài ra đừng đụng vào máy. Bấm khi cửa sổ lệnh đang được chọn thì phím vào cửa sổ lệnh, không vào Studio:
```powershell
.\.venv-studio\Scripts\python.exe tools\studio_report.py soak --minutes 30 --display 1
```
Lệnh báo không mở được OpenGL 3.3, hoặc lúc mở Studio cửa sổ lệnh ghi "Vẽ bằng CPU": thêm ` --renderer cpu` vào cuối cả hai lệnh, và ghi điều đó ở mục 7.

Cái gì đã thật sự vẽ hình (`--doctor` không biết: nó chỉ xem đã cài đủ gói chưa):
```powershell
Select-String -Path studio-report\pilot-*.json -Pattern '"card"|"vendor"|"drawn by the processor"'
```
Lệnh chạy 30 phút **không tự báo** khi mất màn hình tường hoặc mất camera. Phải hỏi tệp số; không in ra dòng nào là tệp không ghi lần mất nào. Webcam bị treo mà không báo lỗi thì tệp cũng không ghi: người ngồi ở laptop để ý dòng "Camera không trả lời" hay "Camera cũ chưa nhả ra":
```powershell
Select-String -Path studio-report\soak-*.json -Pattern '^\s+"[^"]*(wall|input camera) lost[^"]*"\s*$'
```

| # | Kiểm | Giới hạn | Số đo được | Kết quả |
|---|---|---|---|---|
| 3.0 | Mắt người nhìn tường suốt cả lượt đo: hình phủ kín (hoặc có viền đen khi máy chiếu không phải 16:9), không có cửa sổ hay thông báo nào che | đúng suốt cả lượt | | |
| 3.0b | Card đã vẽ (dòng `"card"`), và `"drawn by the processor"` | ghi tên card. `true` nghĩa là không có card nào làm việc: số vẫn dùng được cho máy này, nhưng phải ghi rõ | | |
| 3.1 | Ánh sáng, lượt 1 / 2 / 3: hình mỗi giây | ≥ 30 mỗi lượt | | |
| 3.2 | Ánh sáng: 95 % khoảng cách hai hình | ≤ 40 ms mỗi lượt | | |
| 3.3 | Lực hút: hình mỗi giây; 95 % | như trên | | |
| 3.4 | Sóng nước: hình mỗi giây; 95 % | như trên | | |
| 3.5 | Không giật, không đứng hình, năm dòng của mỗi lượt: 10 giây chậm nhất; 2 giây chậm nhất; thời gian trong hình đứng quá 60 ms; quá 100 ms; lần đứng lâu nhất | ≥ 30 hình/giây; ≥ 20; ≤ 5 %; ≤ 1 %; ≤ 500 ms (do Studio đặt) | | |
| 3.6 | Dòng KẾT LUẬN của lệnh `pilot` | "cho cấu hình chuột và bàn phím, không có bàn tay: PASS" | | |
| 3.7 | 60 hình mỗi giây ở cảnh nào (mục tiêu chất lượng cao, ghi riêng, không quyết định đạt hay hỏng) | | | |
| 3.8 | 30 phút: chạy hết, phần tóm tắt cuối ghi `"faults": []`; lệnh tìm chữ "lost" ở trên không in ra gì. Hình **có lúc** tự dừng hoặc tối tới 3 giây vì lệnh tự làm việc đó: không phải lỗi | không lỗi, không tự thoát, không mất tường | | |
| 3.8b | Phút cuối: bấm chuột vào **phần hình** của cửa sổ Studio trên laptop (không vào nút nào), bấm **B** trên bàn phím, đợi 2 giây, bấm **B** lần nữa (trong 1,1 giây sau khi tắt, máy cố ý không mở lại) | tường đổi ngay mỗi lần: phím vẫn tới chương trình sau 30 phút. Trùng đúng lúc máy tự tắt hay mở thì bấm lại | | |
| 3.9 | 30 phút: bộ nhớ, phần `"MB"` của tóm tắt: `after warm-up`, `end`, `most`, `trend per hour` | không có giới hạn trong yêu cầu; ghi cả bốn số. `end` hơn `after warm-up` quá 20 MB thì ghi CHƯA RÕ và chạy thêm một lần | | |

Hỏng ở 3.1 đến 3.5 khi máy chiếu đang ở 1920 × 1080: giữ tệp số, đổi máy chiếu sang 1280 × 720 (Settings, System, Display, Display resolution) rồi đo lại thành **một lượt mới**, ghi cả hai. Hình của Studio vốn là 1280 × 720 nên không mất chi tiết nào. Độ phân giải nào đạt thì buổi dạy dùng đúng độ phân giải đó: `____` (trả lại độ phân giải cũ ở mục 7)

Dừng giữa chừng bằng Ctrl+C cũng để lại một tệp, ghi rõ là chưa xong. Tên các tệp số trong `studio-report` (giữ hết, kể cả lượt hỏng): `________________`

## 4. Bàn tay (chỉ khi xin công nhận hồ sơ bàn tay)

Chuẩn bị webcam như `docs/STUDIO.md`, mục 3. Tải model một lần, sau khi đã đọc mục 10 của tệp đó:
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --prepare-models
```
Xem trước bàn tay có đúng chiều không:
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --scene light --input hands --webcam 0 --display 1
```

| # | Làm | Phải thấy | Kết quả |
|---|---|---|---|
| 4.0 | Trả lời `c`, đứng cách webcam 2 m, vươn tay ra bốn phía theo mũi tên | chậm nhất 20 giây hình tự chuyển, vòng sáng theo tay; tay sang phải thì vòng sang phải (ngược thì bấm **M**, ghi lại) | |

Bấm **Q**, rồi đo tốc độ. Một người lớn giơ **đúng số tay đã ghi ở mục 0** trong tầm webcam và **dời chậm qua lại** suốt mỗi lượt, mỗi lần khoảng một phần tư chiều cao của tường (vẫy nhỏ mà nhanh bị tính là giơ yên). Tay nào đứng yên hơn một phần tư thời gian của lượt thì lệnh ghi INCONCLUSIVE: yêu cầu là tay thật đang cử động. Lệnh hỏi trước từng lượt. Một bàn tay thì thay `--hands 2` bằng `--hands 1`. Dòng đầu của lệnh phải ghi đúng số bàn tay; thiếu `--webcam` thì lệnh không chạy.
```powershell
.\.venv-studio\Scripts\python.exe tools\studio_report.py pilot --display 1 --webcam 0 --hands 2
```
```powershell
.\.venv-studio\Scripts\python.exe tools\studio_report.py soak --minutes 30 --display 1 --webcam 0
```

| # | Kiểm | Giới hạn | Số đo được | Kết quả |
|---|---|---|---|---|
| 4.1 | Hình mỗi giây; 95 % khoảng cách; năm dòng của mục 3.5, từng lượt | ≥ 30; ≤ 40 ms; như 3.5 | | |
| 4.2 | Từ hình camera tới hình đầu tiên dùng nó, 95 % | ≤ 80 ms mỗi lượt | | |
| 4.3 | Hình cũ nhất từng được dùng | ≤ 250 ms | | |
| 4.4 | Phần số hình, và phần thời gian, thấy đủ số tay; lâu nhất không thấy đủ (ghi lại, không có giới hạn) | ≥ 90 % cả hai | | |
| 4.4b | Phần thời gian mà mọi bàn tay đã hứa đều đang cử động | ≥ 75 % (do Studio đặt; dưới thì INCONCLUSIVE) | | |
| 4.5 | Số lần mỗi bàn tay được cập nhật trong một giây | ≥ 10 | | |
| 4.6 | 30 phút có camera: như 3.8 và 3.9, thêm mất camera | như 3.8 và 3.9. Lệnh tìm chữ "lost" in ra dòng nào, hoặc laptop từng ghi một trong hai dòng về camera ở mục 3, thì mục này HỎNG, dù `faults` trống | | |
| 4.6b | Khi máy bận: phát một phim 4K trên laptop (tải sẵn từ trước), chạy lại lệnh `pilot` ở trên, ghi thành lượt riêng | 4.3 vẫn phải đạt. Các số khác ghi lại: yêu cầu bảo phải thử nhưng không nêu giới hạn riêng | | |

Số tham khảo: một bàn tay mất tín hiệu còn đứng lại bao lâu. Lệnh in bốn dòng `most`. Hai dòng `60 pictures per second` **không vẽ hình nào**, hai dòng kia vẽ bằng CPU; không dòng nào dùng card đồ họa. Vì vậy số này không quyết định đạt hay hỏng; mục 4.3 và 4.7 mới nhìn đúng máy này:
```powershell
.\.venv-studio\Scripts\python.exe tools\studio_report.py silence
```

Rút dây và tay rời hình, bằng lệnh này:
```powershell
.\.venv-studio\Scripts\python.exe -m livewall studio --scene light --input hands --webcam 0 --display 1
```

| # | Làm | Phải thấy | Kết quả |
|---|---|---|---|
| 4.7 | Đưa tay ra khỏi hình, 10 lần | mắt thấy vòng sáng tắt gần như ngay, không chỗ nào còn "bàn tay" đứng lại | `__ / 10` |
| 4.7b | Cả bốn số `most` của lệnh `silence` (tham khảo, không quyết định) | mốc 250 ms; quá thì ghi lại. Mắt không đo được 1/4 giây: muốn chắc thì quay 240 hình mỗi giây lúc tay rời hình rồi đếm (60 hình là 250 ms; phim còn gồm cả độ trễ của camera và máy chiếu) | |
| 4.8 | Rút dây webcam (webcam gắn sẵn không rút được: ghi "gắn sẵn", chỉ thử bấm **U** rồi **O**) | vòng sáng tắt; laptop báo sau khoảng 2 giây; phím vẫn chạy; **U** dùng chuột được | |
| 4.9 | Cắm lại, **O** | bàn tay trở lại | |

**Chọn đáp án bằng tay** (việc duy nhất ba bài đầu làm theo bàn tay mà không lấy lại được bằng cách dời tay). Bấm **E** trước mỗi lần, **R** sau mỗi lần:

| # | 20 lần cố ý, 20 lần không cố ý | Giới hạn | Đếm được |
|---|---|---|---|
| 4.10 | Đưa tay vào một lựa chọn và giữ yên khoảng 1,5 giây (máy cần thấy tay nghỉ 0,9 giây) | ≥ 18 / 20 | |
| 4.11 | Không chọn: 5 lần tay nắm lướt qua, 5 lần tay bị che giữa chừng, 5 lần hai tay bắt chéo, 5 lần đứng yên ngoài các ô | 0 / 20 bị tính là chọn | |

Cảnh 4 và 7 còn có động tác chụm rồi thả. Chúng là cảnh thử nghiệm: muốn dùng thì đếm thêm 20 và 20 như trên cho phóng hành tinh và trồng cây. Máy cố ý bỏ một cú chụm khi có một hình không thấy tay, khi tay kéo quá nhanh hoặc run nhiều: dưới 18 trên 20 thì ghi lại số đếm, đừng kéo chậm dần cho tới khi đủ.

**Độ trễ thật từ tay tới ánh sáng**: quay 240 hình mỗi giây, 10 lần, cách đếm ở `docs/STUDIO.md`, mục 8. Không có điện thoại quay được thì ghi CHƯA THỬ, và kết luận ở mục 7 phải ghi "độ trễ từ tay tới ánh sáng: chưa kiểm".

| Lần | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Trung vị |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ms | | | | | | | | | | | |

Số này **không** so với mốc 80 ms ở 4.2: hai số đo hai thứ khác nhau. Có người khác trong phim thì xóa phim sau khi đếm. Xong mục 4 thì bấm **Q**.

## 5. Người lớn thứ hai, chỉ cầm thẻ bài

Người này chưa từng dùng Studio. Người vận hành mở Studio bằng lệnh ở mục 2, rồi đưa thẻ của cảnh 3 (`docs/studio/light.md`), không giải thích gì thêm. Xong mục 5 thì bấm **Q**.

| # | Kiểm | Kết quả |
|---|---|---|
| 5.1 | Tự chạy hết Khám phá, Dự đoán, Giải thích, Làm lại | |
| 5.2 | Đặt được một câu hỏi mới lần thứ hai và nói được đáp án từ quy luật | |
| 5.3 | Đứng ở chỗ xa nhất của phòng, đọc to: câu hỏi, ba lựa chọn, dòng "Ví dụ dựng lại", các số trong bảng cộng màu; rồi tả viền của từng đèn: tia (đỏ), hạt tròn (xanh lá), hai sóng đan nhau (xanh dương). Viền là chỗ dựa của em không phân biệt được màu | |
| 5.4 | Như 5.3 với cảnh 2: chữ A, B, dấu + và −, chữ "tổng"; và với cảnh 1: câu hỏi, ba lựa chọn, các câu giải thích, đâu là mũi tên tổng | |
| 5.5 | Người vận hành bấm phím lạ hoặc rút chuột; người đó đưa bài học trở lại bằng bàn phím | |

Chỗ nào không đọc được: `________________`

## 6. Mười bước của HANDOFF, phần A4

| Bước ở A4 | Mục của phiếu này | Hồ sơ chuột | Hồ sơ bàn tay |
|---|---|---|---|
| 1 chuột, tốc độ | 2.1b; tốc độ: 3.0 đến 3.6 (chuyển động viết sẵn, không phải chuột) | bắt buộc | bắt buộc |
| 2 một bài học trọn | 5.1, 5.2 | bắt buộc | bắt buộc |
| 3 tay thật, vươn bốn phía | 4.0 | CHƯA THỬ, đang chờ | bắt buộc |
| 4 chụm ngón ở cảnh 4 | đoạn sau mục 4.11 | CHƯA THỬ, đang chờ | chỉ khi dùng cảnh 4 hoặc 7 |
| 5 tay rời hình | 4.7 | CHƯA THỬ, đang chờ | bắt buộc |
| 6 rút webcam | 4.8, 4.9 | CHƯA THỬ, đang chờ | bắt buộc, trừ webcam gắn sẵn |
| 7 máy chiếu, **B** | 2.1 đến 2.6 | bắt buộc | bắt buộc |
| 8 rút HDMI | 2.7 đến 2.9 | bắt buộc | bắt buộc |
| 9 cảnh 6, cả thân người | không chép vào phiếu này: cảnh 6 là cảnh thử nghiệm | ngoài phạm vi | ngoài phạm vi |
| 10 quay 240 hình mỗi giây | bảng 10 lần ở mục 4 | CHƯA THỬ, đang chờ | bắt buộc nếu có máy quay được |

Bảng này chỉ đối chiếu với A4. Những mục bắt buộc thì nhiều hơn, ở ngay dưới.

## 7. Kết luận

| Hồ sơ | Các mục bắt buộc |
|---|---|
| Chuột | mọi mục ở 0, 1, 2, 3 và 5, trừ 3.7 |
| Bàn tay | mọi mục của hồ sơ chuột, thêm mọi mục ở 4. Ngoại lệ: 4.6b chỉ bắt buộc phần 4.3; 4.7b không quyết định; webcam gắn sẵn trong laptop thì 4.8 và 4.9 chỉ thử **U** và **O**, và kết luận chỉ nói về webcam đó; phim 240 hình mỗi giây nếu có máy quay được; đếm chụm và thả chỉ khi dùng cảnh 4 hoặc 7 |

| Hồ sơ | Kết quả | Vì sao, mục nào còn thiếu |
|---|---|---|
| Chuột | | |
| Bàn tay | | |

Một hồ sơ chỉ ĐẠT khi mọi mục bắt buộc của nó ĐẠT. Còn một mục bắt buộc CHƯA THỬ hay để trống thì hồ sơ đó vẫn đang chờ. Hỏng một mục về tắt sáng, về màn hình (mục 2) hay về quyền riêng tư (ví dụ đèn webcam sáng khi đang chơi bằng chuột, chương trình lưu lại hình hay phim nào) thì cả hai hồ sơ dừng.

Người thử (vai trò, không cần tên): `________`  Người vận hành: `________`  Giờ kết thúc: `________`

**Trả lại cài đặt đã ghi ở mục 0**: tỉ lệ hiển thị, độ phân giải, tần số, chế độ hình: đã trả lại chưa? `____`

Quay lại buổi đo R4: `docs/STUDIO.md`, mục 6. Webcam hoặc máy chiếu đã bị dời, hoặc độ phân giải hay chế độ hình của máy chiếu đã bị đổi (kể cả đã trả lại): hiệu chuẩn lại và kiểm tỉ lệ lại trước khi đo.

## Cho buổi dạy thử sau này (chưa làm ở đây)

Đếm theo cả lớp, không ghi tên, không ghi hình:

| Quan sát | Số học sinh / tổng số |
|---|---|
| Tự đoán trước khi nghe bạn hoặc thầy cô | |
| Nói được lý do bằng quy luật, không chỉ nói đáp án | |
| Đoán đúng ở câu thứ hai, có điều kiện đã đổi | |
| Áp dụng được vào ví dụ ngoài màn hình | |
| Số lần thầy cô phải gợi ý, trung bình một nhóm | |

Bảng này chỉ mô tả một buổi học. Nó không chứng minh học sinh học tốt hơn.
