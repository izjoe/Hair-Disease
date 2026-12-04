# Hair Disease

Demo Gradio phân loại ảnh da đầu từ bộ Hair Diseases. Tải ảnh lên, chọn mô hình và bấm **Phân tích ảnh** để xem ba lớp dự đoán cao nhất và vùng nổi bật của Grad-CAM. Khung nét vàng bao quanh vùng Grad-CAM mạnh nhất và biểu thị đóng góp vào dự đoán cấp ảnh.

## Cấu trúc

- `train-model/` chứa notebook Kaggle huấn luyện và đánh giá ba mô hình.
- `demo/` chứa ứng dụng Gradio và các thư viện để chạy inference.

## Chạy demo tương tác

1. Tải thư mục output `hair-diseases-comparison` từ [notebook Kaggle](https://www.kaggle.com/code/bchaunguyn/hair-diseases/edit). Demo đọc các tệp `resnet50/checkpoint.pt`, `densenet169/checkpoint.pt` và `inception_v3/checkpoint.pt`. Có thể chỉ tải ResNet50 để thử trước.
2. Trong thư mục repo, chạy:

```sh
python -m pip install -r demo/requirements.txt
python demo/app.py --checkpoints /duong/dan/hair-diseases-comparison
```

3. Mở URL Gradio được in ra và tải một ảnh từ tập test lên. Ảnh tự được chuẩn hóa, resize và crop theo cấu hình huấn luyện.

## Mở demo trực tuyến từ Kaggle

Trong phiên Kaggle vừa huấn luyện xong, chạy ô sau. Đường dẫn HTTPS Gradio xuất hiện khi ứng dụng khởi động và hoạt động trong thời gian phiên Kaggle còn chạy.

```python
%pip install -q "gradio>=5,<7"

from pathlib import Path
from urllib.request import urlretrieve
import runpy

demo_path = Path("/tmp/hair_disease_demo.py")
urlretrieve(
    "https://raw.githubusercontent.com/izjoe/Hair-Disease/main/demo/app.py",
    demo_path,
)
app = runpy.run_path(str(demo_path))
checkpoints = Path("/kaggle/working/hair-diseases-comparison")
assert (checkpoints / "resnet50" / "checkpoint.pt").is_file(), "Hãy chạy ô huấn luyện ResNet50 trước."
app["build_demo"](checkpoints).launch(share=True, inline=False)
```

## Huấn luyện

[Notebook huấn luyện](train-model/hair-diseases.ipynb) dùng [Hair Diseases phiên bản 1](https://www.kaggle.com/datasets/ngcnguynlnh/hair-diseases/data) với 378 ảnh train, 48 validation và 48 test. Chạy các ô theo thứ tự xử lý dữ liệu, Inception V3, DenseNet169, ResNet50 và bảng so sánh. Checkpoint được chọn bằng macro-F1 validation.

| Mô hình | Macro-F1 validation | Accuracy test | Macro-F1 test |
| --- | ---: | ---: | ---: |
| Inception V3 | 0.597857 | 0.666667 | 0.514034 |
| DenseNet169 | 0.571282 | 0.708333 | 0.584778 |
| ResNet50 | 0.644050 | 0.687500 | 0.597525 |
| EfficientNet-B2 | 0.606303 | 0.708333 | 0.605093 |
| ResNet152 | 0.684779 | 0.770833 | 0.651895 |

Tham khảo Scalp Checker của [Ha, Go và Choi](https://doi.org/10.3390/app14051734). Tập dữ liệu hiện tại có nhãn cấp ảnh. Độ chính xác của khung Grad-CAM cần được đánh giá riêng trên ảnh gán nhãn vị trí tổn thương.

## Thử nghiệm bổ sung

EfficientNet-B2 là ứng viên gọn hơn trong họ EfficientNet đã được nghiên cứu cho phân loại bệnh tóc và da đầu. ResNet152 đối chiếu với ResNet50 trên cùng tập dữ liệu. Hai ứng viên dùng cùng manifest, số epoch và quy tắc chọn checkpoint. Gradio chỉ liệt kê mô hình có checkpoint và ưu tiên macro-F1 validation trong bảng kết quả.

- [Nghiên cứu CNN, ResNet và EfficientNet cho bệnh tóc](https://ieeexplore.ieee.org/abstract/document/11241293)
- [Nghiên cứu ResNet152 cho bệnh tóc và da đầu](https://doi.org/10.6025/jdim/2025/23/2/99-111)

Đánh giá ngoài cần ảnh da đầu có nhãn đối chiếu và loại trừ ảnh hoặc ca đã xuất hiện trong bộ 474 ảnh. SCIN có thể dùng để sàng lọc ca phù hợp, sau khi đối chiếu vị trí da đầu và nhãn từng ca.

Metadata SCIN có 737 ca đánh dấu đầu/cổ. Theo nhãn có trọng số cao nhất, có 23 ca Folliculitis, 22 ca Psoriasis và 8 ca Seborrheic Dermatitis trong nhóm này. Đây là số ca sàng lọc, chưa xác nhận vị trí da đầu hoặc nhãn chuẩn của từng ảnh.
