import h5py
import numpy as np
import matplotlib.pyplot as plt
import time
from MYFCM import *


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

with h5py.File(file_path, 'r') as f:
    cjdata = f['cjdata']
    img_raw = np.array(cjdata['image']).astype(np.float32)
    true_mask = np.array(cjdata['tumorMask']).flatten().astype(int)

H, W = img_raw.shape


# =======================================
# 2. TIỀN XỬ LÝ
# =======================================

# ----- Normalize -----
data_min = img_raw.min()
data_max = img_raw.max()

if data_max - data_min > 0:
    img_norm = (img_raw - data_min) / (data_max - data_min)
else:
    img_norm = img_raw.copy()

# ----- Smooth -----
img_smooth = gaussian_filter(img_norm, sigma=1)


# =======================================
# 3. OTSU + LOẠI SỌ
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


t = otsu_threshold(img_smooth)

upper_thresh = np.percentile(img_smooth, 97)
binary = (img_smooth > t) & (img_smooth < upper_thresh)


# =======================================
# 4. LẤY NÃO (CONNECTED COMPONENT)
# =======================================

labeled_array, num_features = label(binary)

component_sizes = np.bincount(labeled_array.ravel())
component_sizes[0] = 0

largest_component = np.argmax(component_sizes)
brain_mask = labeled_array == largest_component

brain_mask = binary_closing(brain_mask, structure=np.ones((5, 5)))
brain_mask = binary_fill_holes(brain_mask)


# =======================================
# 5. CHUẨN BỊ DỮ LIỆU FCM
# =======================================

flat_img = img_smooth.flatten()
valid_mask = brain_mask.flatten()

cluster_data = flat_img[valid_mask].reshape(-1, 1)

print(f"Kích thước ảnh: {img_raw.shape}")
print(f"Số pixel đưa vào FCM: {cluster_data.shape[0]}")


# =======================================
# 6. CHẠY FCM
# =======================================

fcm_model = FCM(c  = cluster_num, m = 2, eps = 1e-5,max_iter=1000)#khởi tạo thuật toán

centers, U, labels, loop_count = fcm_model.fit(cluster_data) # lưu kết quả chạy
process_time = fcm_model.process_time#thời gian chạy của thuật toán

pred_subset = np.argmax(U, axis=1)


# =======================================
# 7. CHUẨN HÓA THỨ TỰ CỤM (GIẢI QUYẾT HOÁN VỊ)
# =======================================

sorted_indices = np.argsort(centers.flatten())
new_labels = np.zeros_like(pred_subset)

for new_idx, old_idx in enumerate(sorted_indices):
    new_labels[pred_subset == old_idx] = new_idx + 1

pred_subset = new_labels


# =======================================
# 8. TÁI TẠO ẢNH LABEL
# =======================================

full_labels = np.zeros(flat_img.shape, dtype=int)# khởi tạo khung hình trống
full_labels[valid_mask] = pred_subset#đưa về đúng vị trí

label_image_2d = full_labels.reshape(H, W)



# =======================================
# 9. CHỌN CỤM TUMOR + CỐ ĐỊNH MÀU
# =======================================

best_f1 = 0
best_label = 0

for i in range(cluster_num):
    temp_pred = (label_image_2d.flatten() == (i + 1)).astype(int)
    temp_f1 = f1_score(true_mask, temp_pred)

    if temp_f1 > best_f1:
        best_f1 = temp_f1
        best_label = i + 1

# ---- ÉP tumor thành cụm cao nhất ----
if best_label != cluster_num:
    temp = label_image_2d.copy()

    label_image_2d[label_image_2d == best_label] = cluster_num
    label_image_2d[temp == cluster_num] = best_label

target_label = cluster_num
y_pred_binary = (label_image_2d == target_label).astype(int)


# =======================================
# 10. TÔ MÀU CỐ ĐỊNH
# =======================================

color_map = {
    1: [40, 80, 180],     # Deep blue (CSF)
    2: [180, 180, 180],   # Light gray (GM)
    3: [220, 220, 220],   # Near white (WM)
    4: [150, 200, 150],   # Soft green (tissue)
    5: [200, 200, 120],   # Pale yellow
    6: [220, 30, 30],     # Strong red (Tumor)
}

seg_image = np.zeros((H, W, 3), dtype=np.uint8)

for lbl, color in color_map.items():
    seg_image[label_image_2d == lbl] = color#gán màu cho mỗi pixel


# =======================================
# 11. ĐÁNH GIÁ
# =======================================

labels_subset = pred_subset

db = davies_bouldin(cluster_data, labels_subset)
pc = partition_coefficient(U)
pe = partition_entropy(U)
xb = Xie_Benie(cluster_data, centers, U)
ce = classification_entropy(U)
fhv = hypervolume(U)

f1 = f1_score(true_mask, y_pred_binary.flatten())
ac = accuracy_score(true_mask, y_pred_binary.flatten())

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
# 12. HIỂN THỊ
# =======================================

plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.imshow(img_raw, cmap='gray')
plt.title("Original MRI")
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(true_mask.reshape(H, W), cmap='gray')
plt.title("Ground Truth")
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(y_pred_binary, cmap='gray')
plt.title(f"Tumor (F1={wdvl(f1)})")
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(seg_image)
plt.title("Stable Colored Segmentation")
plt.axis('off')

plt.tight_layout()
plt.show()



