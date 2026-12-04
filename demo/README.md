---
title: Hair Disease
sdk: gradio
app_file: app.py
python_version: "3.10.13"
suggested_hardware: cpu-basic
---

# Hair Disease

Demo nghiên cứu dự đoán nhãn bệnh từ ảnh da đầu và hiển thị vùng chú ý Grad-CAM.

Khi triển khai, đưa nội dung thư mục này vào thư mục gốc của Gradio Space miễn phí. Đặt checkpoint ResNet152 đã huấn luyện từ Kaggle tại `checkpoints/resnet152/checkpoint.pt`. Ứng dụng chạy trực tiếp bằng `app.py`. Trên ZeroGPU, ứng dụng yêu cầu GPU khi phân loại ảnh. Các môi trường khác dùng CPU. Có thể thêm các checkpoint khác vào thư mục tương ứng và thêm `checkpoints/comparison.csv` để chọn mô hình mặc định theo macro-F1 validation.

Mã nguồn và notebook huấn luyện nằm trong [Hair-Disease](https://github.com/izjoe/Hair-Disease).
