# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

Mình sử dụng weight khởi tạo `yolo26n.pt` COCO cho baseline và cả ba vòng huấn luyện. Các lượt đo và train hoàn chỉnh chạy trên GPU Tesla T4 của Kaggle với Ultralytics 8.4.215 và PyTorch 2.11.0+cu130. Notebook sử dụng nằm trong `notebooks/Day19_Kaggle.ipynb`.

Bộ test có 30 ảnh từ R04, R05, R06, mỗi đoạn 10 ảnh, gồm 86 box car, 6 box truck và 9 box pedestrian. Mình chốt test trong commit `8bd4099` trước mọi kết quả, giữ nguyên SHA-256 `6e1468e144de428603b856e8871486a5850a41f7ff560c9aec92bb215b1e742e` suốt các vòng.

Mình chọn 20 ảnh vòng 0 bằng `al.py init --seed 19`. Danh sách phân bố R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 có 2 ảnh. Cách chọn luân phiên các đoạn giúp tập đầu có nhiều bối cảnh, gồm giao lộ, khu dân cư, ngược sáng và xe đỗ. Mọi cặp cùng đoạn đáp ứng khoảng cách ít nhất 3 giây. Vòng 0 có 33 box car, 4 truck và 1 pedestrian.

Mình áp dụng cùng guideline cho test và train, chỉ gán box cao ít nhất 16 px trên ảnh gốc 480 × 300. Pickup thùng tiêu chuẩn được gán car. Pickup có thùng chuyên dụng và van chở hàng kín được gán truck. Phản chiếu, xe buýt và rơ-moóc bị loại. Ở d19_253, người ngồi trên xe đạp được loại khỏi pedestrian. Ở d19_007, d19_029, d19_047, d19_053, phần rơ-moóc chiếm giữa ảnh bị loại, xe nhìn rõ phía trước vẫn được gán riêng. Không bổ sung quy tắc ngoài guideline.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.708 | 0.776 | 0.752 | 0.764 | 0.788 | 0.425 | 0.910 |
| round0 | 20 | 0.767 | 0.895 | 0.673 | 0.768 | 0.877 | 0.619 | 0.806 |
| round1 | 35 | 0.870 | 0.921 | 0.812 | 0.863 | 0.898 | 0.861 | 0.851 |
| round2 | 50 | 0.903 | 0.884 | 0.832 | 0.857 | 0.911 | 0.931 | 0.868 |

Các vòng đều train 50 epoch, imgsz 640, batch 8, freeze 23, AdamW với lr0 0.001 và seed 19. Mỗi vòng bắt đầu lại từ cùng weight COCO trên nhãn tích lũy. Kết quả test dùng checkpoint last.pt. Model cuối có 50 ảnh train và 146 box, gồm 123 car, 10 truck, 13 pedestrian.

AP50 dùng IoU 0,50 và các dự đoán lấy từ confidence 0,001. Precision, recall, F1, FP và FN dùng confidence từ 0,25. mAP50 là trung bình AP50 của ba lớp có nhãn test. Các số trong bảng được làm tròn ba chữ số.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và nhận xét |
|---|---:|---|---|
| round1 | 15 / 15 | 60 / 1 / 0 / 2 / 2 | d19_064, uncertainty 0,9386 với 6 box ở conf 0,05. Xe đỗ chồng nhau và bóng râm có thể làm confidence thiếu ổn định. |
| round2 | 15 / 15 | 41 / 0 / 1 / 3 / 1 | d19_085, uncertainty 0,8248 với 8 box ở conf 0,05. Có xe chồng lấp cùng người đi bộ sát giao lộ. |

Mình duyệt đủ toàn bộ danh sách model chọn của hai vòng. Ở round1, mình bỏ dự đoán trùng lớp trên xe ở d19_029, bỏ box truck thừa ở d19_093 và tách hai người ở d19_249. Ở round2, mình đổi xe giao hàng d19_043 sang truck, tách hai người đi bộ d19_044 và thêm xe bị che một phần ở d19_085.

Thống kê trên lấy nguyên từ các tệp edits.json. Công cụ ghép box bằng IoU nên một lần tách box có thể được ghi thành thêm và xóa, khác với số lần kéo chuột thực tế. Danh sách và pre-label round3 do round2 sinh ra được giữ lại.

## 4. Phân tích

mAP50 tăng từ 0,707649 của baseline lên 0,903110 ở round2, tương ứng khoảng 19,55 điểm phần trăm. Theo lớp, car tăng từ 0,788171 lên 0,910808, truck tăng từ 0,425124 lên 0,930556, còn pedestrian giảm từ 0,909652 xuống 0,867965. Truck có mức tăng lớn nhất, khoảng 50,54 điểm phần trăm. Đây là kết quả trên 6 box test truck nên độ nhạy với từng vật rất cao.

Pedestrian là lớp có AP50 thấp nhất ở round2 và chưa vượt baseline. Tập vòng 0 chỉ có một box pedestrian, có thể giải thích việc AP50 giảm xuống 0,805556 sau vòng đầu. Khi bổ sung nhãn, AP50 lớp này tăng lại nhưng recall ở conf 0,25 vẫn chỉ đạt 5/9, tương đương 0,555556. Đây là giả thuyết về ảnh hưởng của số lượng và độ đa dạng nhãn, chưa có thí nghiệm đối chứng để khẳng định nguyên nhân.

Round2 có 84 TP, 11 FP và 17 FN ở conf 0,25. Precision giảm từ 0,921348 của round1 xuống 0,884211, trong khi recall tăng từ 0,811881 lên 0,831683. F1 vì vậy giảm nhẹ từ 0,863158 xuống 0,857143 dù mAP50 tăng. Mình nộp model round2 theo quy tắc lấy vòng cuối đã train và nhập kết quả.

Một ví dụ bỏ sót là người đi bộ ở d19_084, box test khoảng (388,136)-(401,168). Round2 không có dự đoán pedestrian đạt ngưỡng 0,25 khớp box này. Người nhỏ và bị che giữa xe buýt cùng xe ở bên phải có thể làm model bỏ sót. Đây là một trong bốn FN pedestrian của round2.

Một ví dụ nhận nhầm là d19_253. Round2 dự đoán pedestrian với confidence 0,3015 và tọa độ khoảng (438,126)-(467,182) ở người đang ngồi trên xe đạp sát mép phải. Guideline loại người đang đạp xe hoặc ngồi trên yên. Model có thể vẫn nhận diện dáng người theo kiến thức COCO mà chưa học đủ sự phân biệt trong taxonomy của bài. Ví dụ này đối chiếu được trong test_predictions.csv, ảnh gốc và labels/test.xml.

Ảnh model chọn có nhiều tình huống xe chồng lấp, xe nhỏ, bóng râm và người ở mép ảnh. Danh sách vòng 0 thiên về trải đều đoạn ghi, còn active learning ưu tiên điểm bất định của dự đoán rồi lọc khoảng cách thời gian và độ giống hình. Không thể kết luận chiến lược này tốt hơn chọn ngẫu nhiên với cùng ngân sách vì bài chưa có nhánh train ngẫu nhiên để so sánh.

## 5. Giới hạn

Bộ test chỉ có 30 ảnh từ ba đoạn ghi, cùng miền ảnh lái xe. Ảnh trong một đoạn có thể tương quan và các lớp không cân bằng. Sáu box truck và chín box pedestrian khiến AP thay đổi đáng kể khi một vài dự đoán đổi thứ tự confidence hoặc vượt ngưỡng IoU. Chất lượng nhãn, phần bị che, ngưỡng 16 px và chênh lệch taxonomy với COCO đều ảnh hưởng phép đo.

Mình giữ nguyên test sau khi chốt và giữ cấu hình qua mọi vòng. Việc quan sát test nhiều lần vẫn giới hạn cách diễn giải kết quả. Các chỉ số là kết quả trên bộ test này, chưa đủ để suy rộng sang mọi điều kiện giao thông. CSV chỉ lưu dự đoán từ conf 0,25 và preview chỉ hiện sáu ảnh nên cần đọc metrics.json cùng ảnh gốc khi phân tích.

Mình dừng sau round2 vì đã hoàn thành hai vòng active learning bắt buộc. Nếu có thêm hai giờ, mình sẽ ưu tiên rà chất lượng các nhãn train nhỏ và bị che, bổ sung ví dụ pedestrian từ pool theo quy trình, chạy đối chứng chọn ngẫu nhiên cùng số ảnh và đánh giá trên một bộ giữ riêng từ các đoạn ghi mới. Mình sẽ giữ bản test đã chốt khi thực hiện các thử nghiệm đó.
