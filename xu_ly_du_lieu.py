import numpy as np
import matplotlib.pyplot as plt
import rasterio
from FCM import *

# images=['100/z20_B2_scl.tif' ,'100/z20_B3_scl.tif','100/z20_B4_scl.tif', '100/z20_B5_scl.tif']

images=['100/z20_B2_dn.tif' ,'100/z20_B3_dn.tif','100/z20_B4_dn.tif', '100/z20_B5_dn.tif']

# def read_img(img):
#     #tạo danh sách để lưu trữ ảnh
#     bands=[]
#     #đọc từng ảnh và thêm vào danh sách
#     for path in img :
#         print(path)
#         with rasterio.open(path) as src:
#             band=src.read() #đọc kênh 
#             print(band.shape)
#             bands.append(band)    #(bands x W x H)
#     bands = [np.array(band) for band in bands]
#     return bands

def read_img(img):
    bands = []
    target_shape = None
    for path in img:
        print("Đang đọc:", path)
        with rasterio.open(path) as src:
            band = src.read(1)  # đọc band đầu tiên (2D: W x H)
            print("Kích thước:", band.shape)
            if target_shape is None:
                target_shape = band.shape  # lấy shape của ảnh đầu tiên làm chuẩn
            else:
                # Nếu khác kích thước thì resize (ở đây cắt cho đơn giản)
                if band.shape != target_shape:
                    minW = min(target_shape[0], band.shape[0])
                    minH = min(target_shape[1], band.shape[1])
                    band = band[:minW, :minH]
                    if target_shape != (minW, minH):
                        target_shape = (minW, minH)
            bands.append(band)
    # Stack thành (W, H, bands)
    data = np.stack(bands, axis=-1)
    print("Dữ liệu stack:", data.shape)
    return data

def show_img(bands):
    # Tạo lưới 2x2 để hiển thị 4 ảnh
    fig, axs = plt.subplots(2, 2, figsize=(8,8))
    plt.subplots_adjust(wspace=0.05, hspace=0.05)
# Hiển thị từng ảnh lên subplot tương ứng
    for i, ax in enumerate(axs.flatten()):
        ax.imshow(bands[i].squeeze(), cmap='grey')  # Hiển thị ảnh xám
        ax.set_title(f'Band {i+2} landsat8')
        ax.axis('off')  # Tắt các trục 
# Hiển thị lưới các ảnh
    plt.tight_layout()
    plt.show()
    
# def calculate_data(bands):
#     # Gộp mảng 4 chiều thành mảng 3 chiều
#     data = np.concatenate(bands)  # [img, band, W, H] -> [band, W, H]
#     # Chuyển vị ma trận dữ liệu
#     data = np.transpose(data, (1, 2, 0))  # (W, H, bands)
#     W, H, bands = data.shape
#     print("Kích thước ảnh ban đầu : ", W, H, bands)
#     data = data.reshape(W * H, bands)  # (WxH, bands)
#     print("Kích thước dữ liệu cần phân cụm là : ", data.shape)
#     return data,W,H  # Đảm bảo trả về dữ liệu đã được chuyển đổi

def calculate_data(bands):
    # bands hiện tại có dạng (W, H, nBands)
    W, H, Bands = bands.shape
    print("Kích thước ảnh ban đầu:", W, H, Bands)
    data = bands.reshape(W * H, Bands)
    print("Kích thước dữ liệu cần phân cụm là:", data.shape)
    return data, W, H
    
# Visualize hình ảnh

# def visualize_img(labels,W, H):
#     # Tạo hình ảnh phân cụm (reshape lại label về (W,H))
#     labels=labels.reshape(W,H)
#     colored_segmented_image = np.zeros((W, H, 3), dtype=np.uint8)
#     color_map = np.array([
#     [0, 0, 255],        # Class 1: Rivers, lakes, ponds
#     [128, 128, 128],    # Class 2: Vacant land, roads
#     [0, 255, 0],        # Class 3: Field, grass
#     [1, 192, 255],      # Class 4: Sparse forest, low trees
#     [0, 128, 0],        # Class 5: Perennial Plants
#     [0, 64, 0],         # Class 6: Dense forest, jungle
# ], dtype=np.uint8)
#     # Giả sử labels là mảng chứa nhãn cụm cho từng pixel
#     for i in range(len(color_map)):
#         colored_segmented_image[labels == i] = color_map[i]  # Gán màu cho từng cụm
#     # Hiển thị hình ảnh phân cụm
#     plt.imshow(colored_segmented_image)
#     plt.title("Hình ảnh phân cụm")
#     plt.axis('off')  # Tắt các trục
#     plt.show()
    

def visualize_img(labels, W, H):
    # Tính tổng số pixel của ảnh gốc
    num_pixels = W * H
    
    # --- PHẦN SỬA LỖI RESHAPE ---
    # Kiểm tra nếu số lượng nhãn khớp với số pixel (Trường hợp ảnh 1 band hoặc thuật toán n chiều)
    if labels.size == num_pixels:
        labels_reshaped = labels.reshape(W, H)
        
    # Kiểm tra nếu số lượng nhãn gấp N lần số pixel (Trường hợp BFCM chạy trên ảnh đa kênh)
    elif labels.size > num_pixels and labels.size % num_pixels == 0:
        n_bands = labels.size // num_pixels
        print(f"⚠️ Cảnh báo: Kích thước nhãn ({labels.size}) gấp {n_bands} lần số pixel ({num_pixels}).")
        print("-> Đang xử lý: Lấy nhãn tương ứng của kênh (band) đầu tiên để hiển thị.")
        
        # Dữ liệu gốc trước khi vào BFCM có dạng (W*H, Bands)
        # Nên labels cũng sẽ có thứ tự tương ứng.
        # Ta reshape về (W*H, Bands)
        labels_temp = labels.reshape(num_pixels, n_bands)
        
        # Cách đơn giản nhất: Lấy kết quả phân cụm của kênh đầu tiên
        # (Hoặc bạn có thể code thêm logic lấy mode - nhãn xuất hiện nhiều nhất trong các kênh)
        labels_reshaped = labels_temp[:, 0]
        
        # Cuối cùng reshape về dạng ảnh 2D
        labels_reshaped = labels_reshaped.reshape(W, H)
        
    else:
        # Trường hợp lỗi không xác định
        raise ValueError(f"Lỗi kích thước: Labels có {labels.size} phần tử, nhưng ảnh {W}x{H} chỉ có {num_pixels} pixels.")
    # ----------------------------

    colored_segmented_image = np.zeros((W, H, 3), dtype=np.uint8)
    color_map = np.array([
        [0, 0, 255],        # Class 1: Rivers, lakes, ponds
        [128, 128, 128],    # Class 2: Vacant land, roads
        [0, 255, 0],        # Class 3: Field, grass
        [1, 192, 255],      # Class 4: Sparse forest, low trees
        [0, 128, 0],        # Class 5: Perennial Plants
        [0, 64, 0],         # Class 6: Dense forest, jungle
    ], dtype=np.uint8)

    # Đảm bảo labels_reshaped nằm trong phạm vi của color_map
    # (Nếu thuật toán ra nhãn > 5 thì sẽ bị lỗi index, nên cần cẩn thận số cụm c=6)
    for i in range(len(color_map)):
        colored_segmented_image[labels_reshaped == i] = color_map[i]

    plt.figure(figsize=(10, 10))
    plt.imshow(colored_segmented_image)
    plt.title("Hình ảnh phân cụm")
    plt.axis('off')
    plt.show()
    
    
    
    

