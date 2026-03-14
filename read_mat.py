import h5py
import numpy as np
import matplotlib.pyplot as plt
import time
from MYFCM import *

# from FCM import FCM
from utility import round_float
from validity import (
    davies_bouldin,
    partition_coefficient,
    partition_entropy,
    Xie_Benie,
    classification_entropy,
    hypervolume
)

from sklearn.metrics import accuracy_score, f1_score

from scipy.ndimage import (
    gaussian_filter,
    label,
    binary_closing,
    binary_fill_holes
)

# ==============================
# THAM SỐ
# ==============================

ROUND_FLOAT = 4
SPLIT = '\t'
file_path = '2387.mat'
cluster_num = 6


def wdvl(val: float, n: int = ROUND_FLOAT) -> str:
    return str(round_float(val, n=n))


# =======================================
# 1. ĐỌC DỮ LIỆU
# =======================================

print("-" * 100)
print("Đang đọc dữ liệu ...")

#mở file
with h5py.File(file_path, 'r') as f:
    cjdata = f['cjdata'] #lấy dữ liệu thô từ file
    img_raw = np.array(cjdata['image']).astype(np.float32) #đọc ảnh MRI
    true_mask = np.array(cjdata['tumorMask']).flatten().astype(int)#Lấy dữ liệu mặt nạ (vùng chứa khối u, thường là các điểm ảnh 0 và 1)

H, W = img_raw.shape#lấy kích thước ảnh


# =======================================
# 2. TIỀN XỬ LÝ
# =======================================

# ----- Chuẩn hoá -----
data_min = img_raw.min() # Tìm giá trị nhỏ nhất trong ảnh
data_max = img_raw.max() # Tìm giá trị lớn nhất trong ảnh

if data_max - data_min > 0:
    # Công thức Min-Max Normalization: (x - min) / (max - min)
    img_norm = (img_raw - data_min) / (data_max - data_min)
else:
    # Trường hợp ảnh chỉ có một màu duy nhất (max = min), giữ nguyên để tránh lỗi chia cho 0
    img_norm = img_raw.copy()

# ----- Smooth -----
img_smooth = gaussian_filter(img_norm, sigma=1)


# =======================================
# 3. OTSU (TỰ CODE)
# =======================================

def otsu_threshold(image, bins=256):
    hist, bin_edges = np.histogram(image.ravel(), bins=bins)
    hist = hist.astype(float)

    total = image.size
    sum_total = np.dot(hist, bin_edges[:-1])

    sum_bg = 0
    weight_bg = 0
    max_var = 0
    threshold = 0

    for i in range(bins):
        weight_bg += hist[i]
        if weight_bg == 0:
            continue

        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += hist[i] * bin_edges[i]

        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg

        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

        if var_between > max_var:
            max_var = var_between
            threshold = bin_edges[i]

    return threshold


# ---- Otsu ----
t = otsu_threshold(img_smooth)#triển khai otsu

upper_thresh = np.percentile(img_smooth, 97)#loại hộp sọ

binary = (img_smooth > t) & (img_smooth < upper_thresh)#Tạo mặt nạ nhị phân (Binary Mask)


# =======================================
# 4. LẤY NÃO (CONNECTED COMPONENT)
# =======================================

labeled_array, num_features = label(binary)#Phân loại các vùng độc lập (Labeling)

component_sizes = np.bincount(labeled_array.ravel())# Đếm xem mỗi nhóm có bao nhiêu pixel
component_sizes[0] = 0# Gán giá trị 0 cho nhóm "nền đen" để không chọn nhầm nền

largest_component = np.argmax(component_sizes)# Tìm số báo danh của nhóm to nhất
brain_mask = labeled_array == largest_component# Chỉ giữ lại nhóm to nhất đó

# ---- Morphology ----
brain_mask = binary_closing(brain_mask, structure=np.ones((5, 5)))#Phép đóng (Binary Closing)
brain_mask = binary_fill_holes(brain_mask)#Lấp đầy lỗ thủng (Fill Holes)


# =======================================
# 5. CHUẨN BỊ DỮ LIỆU FCM
# =======================================

flat_img = img_smooth.flatten()#biến ma trận 2D (hình ảnh hình vuông) thành một mảng 1D (một hàng dài dằng dặc các con số)
valid_mask = brain_mask.flatten()

cluster_data = flat_img[valid_mask].reshape(-1, 1)#Chuyển mảng một hàng ngang thành một cột dọc (ma trận có 1 cột và N hàng)

print(f"Kích thước ảnh: {img_raw.shape}")
print(f"Số pixel đưa vào FCM: {cluster_data.shape[0]}")


# =======================================
# 6. CHẠY FCM
# =======================================

fcm_model = FCM(c  = cluster_num, m = 2, eps = 1e-5,max_iter=1000)#khởi tạo thuật toán

centers, U, labels, loop_count = fcm_model.fit(cluster_data) # lưu kết quả chạy
process_time = fcm_model.process_time#thời gian chạy của thuật toán


# =======================================
# 7. TÁI TẠO ẢNH LABEL
# =======================================

full_labels = np.zeros(flat_img.shape, dtype=int)#Khởi tạo một "khung hình" trống

pred_subset = np.argmax(U, axis=1)
full_labels[valid_mask] = pred_subset + 1#Đưa dữ liệu về đúng vị trí


# =======================================
# 8. CHỌN CỤM TUMOR
# =======================================

best_f1 = 0
best_label = 0

for i in range(cluster_num):
    # Tạo một mặt nạ thử nghiệm cho cụm thứ i
    temp_pred = (full_labels == (i + 1)).astype(int)
    # Tính điểm F1-score giữa mặt nạ thử nghiệm và đáp án thật
    temp_f1 = f1_score(true_mask, temp_pred)

    if temp_f1 > best_f1:#Nếu cụm hiện tại có điểm F1 cao hơn kỷ lục cũ, 
        #nó sẽ trở thành "ứng viên sáng giá nhất" đại diện cho khối u.
        best_f1 = temp_f1
        best_label = i + 1

target_label = best_label
y_pred_binary = (full_labels == target_label).astype(int)


# =======================================
# 9. BÁO CÁO
# =======================================

labels_subset = np.argmax(U, axis=1)

db = davies_bouldin(cluster_data, labels_subset)
pc = partition_coefficient(U)
pe = partition_entropy(U)
xb = Xie_Benie(cluster_data, centers, U)
ce = classification_entropy(U)
fhv = hypervolume(U)

f1 = f1_score(true_mask, y_pred_binary)
ac = accuracy_score(true_mask, y_pred_binary)

titles = ['Alg', 'Time', 'Step', 'DB-', 'PC+', 'PE-', 'XB-', 'CE-', 'FHV+', 'F1+', 'AC+']
values = [
    'FCM',
    wdvl(process_time, 2),
    str(loop_count),
    wdvl(db),
    wdvl(pc),
    wdvl(pe),
    wdvl(xb),
    wdvl(ce),
    wdvl(fhv),
    wdvl(f1),
    wdvl(ac)
]

print("\n" + "=" * 100)
print(SPLIT.join(titles))
print("-" * 100)
print(SPLIT.join(values))
print("=" * 100)


# =======================================
# 10. HIỂN THỊ
# =======================================

plt.figure(figsize=(15, 5))

plt.subplot(1, 5, 1)
plt.imshow(img_raw, cmap='gray')
plt.title("1. Original MRI")
plt.axis('off')

plt.subplot(1, 5, 2)
plt.imshow(brain_mask, cmap='gray')
plt.title("2. Skull Removed")
plt.axis('off')

plt.subplot(1, 5, 3)
plt.imshow(true_mask.reshape(H, W), cmap='gray')
plt.title("3. Ground Truth")
plt.axis('off')

plt.subplot(1, 5, 4)
plt.imshow(y_pred_binary.reshape(H, W), cmap='gray')
plt.title(f"4. Tumor (F1={wdvl(f1)})")
plt.axis('off')

plt.subplot(1, 5, 5)
plt.imshow(full_labels.reshape(H, W), cmap='nipy_spectral')
plt.title("5. Full Segmentation")
plt.axis('off')

plt.tight_layout()
plt.show()