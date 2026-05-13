import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# 1. TẢI DỮ LIỆU
# Đảm bảo file TRAIN2.xlsx nằm cùng thư mục với script này
df = pd.read_excel("TRAIN2.xlsx")
X = torch.tensor(df["midterm"].values, dtype=torch.float32).reshape(-1, 1)
Y = torch.tensor(df["final"].values, dtype=torch.float32).reshape(-1, 1)

# 2. KHỞI TẠO THAM SỐ
W = torch.tensor([[0.0]], requires_grad=True)
b = torch.tensor([[0.0]], requires_grad=True)

learning_rate = 0.01
epochs = 1000
loss_history = []

# 3. HUẤN LUYỆN MÔ HÌNH (TRAINING)
for epoch in range(epochs):
    # Forward pass: Tính giá trị dự đoán
    Y_pred = torch.matmul(X, W) + b
    
    # Tính hàm mất mát (MSE)
    MSE = ((Y - Y_pred) ** 2).mean()
    loss_history.append(MSE.item())
    
    # Backward pass: Tự động tính đạo hàm
    MSE.backward()
    
    # Cập nhật trọng số (Gradient Descent)
    with torch.no_grad():
        W -= learning_rate * W.grad
        b -= learning_rate * b.grad
        
    # Xóa gradient chuẩn bị cho vòng lặp tiếp theo
    W.grad.zero_()
    b.grad.zero_()
    
    # In tiến trình mỗi 100 epoch
    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1:4d} | MSE = {MSE.item():.4f} | W = {W.item():.4f} | b = {b.item():.4f}")

# 4. IN KẾT QUẢ
print("\n" + "-"*40)
print("KẾT QUẢ SAU HUẤN LUYỆN")
print(f"Trọng số W : {W.item():.4f}")
print(f"Sai số b   : {b.item():.4f}")
print(f"Phương trình: final = {W.item():.4f} * midterm + {b.item():.4f}")
print("-"*40)

# 5. VẼ VÀ LƯU ĐỒ THỊ (Dành cho file báo cáo)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Đồ thị 1: Sự sụt giảm của Loss (MSE)
axes[0].plot(loss_history, color='blue', linewidth=2)
axes[0].set_title('Training Loss (MSE)', fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].grid(True, linestyle='--', alpha=0.7)

# Đồ thị 2: Đường thẳng hồi quy
x_vals = df["midterm"].values
y_actual = df["final"].values
x_sorted = np.sort(x_vals)
y_line = W.item() * x_sorted + b.item()

axes[1].scatter(x_vals, y_actual, alpha=0.6, color='gray', label='Dữ liệu thực tế')
axes[1].plot(x_sorted, y_line, color='red', linewidth=2, label=f'Hồi quy: Y = {W.item():.2f}X + {b.item():.2f}')
axes[1].set_title('Dự báo Điểm Cuối Kỳ', fontweight='bold')
axes[1].set_xlabel('Điểm Giữa Kỳ (midterm)')
axes[1].set_ylabel('Điểm Cuối Kỳ (final)')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
# Lưu ảnh trực tiếp với tên hinh2.png để chèn vào LaTeX
plt.savefig("hinh2.png", dpi=300, bbox_inches='tight') 
plt.show()
print("\nĐã lưu biểu đồ thành file 'hinh2.png'.")