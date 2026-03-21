import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix


def align_labels(y_true, y_pred):
    """
    Map nhãn dự đoán từ thuật toán phân cụm về đúng nhãn thực tế
    dựa trên độ phủ lớn nhất (Hungarian algorithm).
    """
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64).flatten()
    
    # Tạo ma trận nhầm lẫn
    cm = confusion_matrix(y_true, y_pred)
    
    # Tìm cách ghép cặp (row, col) sao cho tổng các phần tử trên đường chéo là lớn nhất
    row_ind, col_ind = linear_sum_assignment(-cm)
    
    # Tạo mảng nhãn mới đã được map
    aligned_labels = np.zeros_like(y_pred)
    for i, j in zip(row_ind, col_ind):
        aligned_labels[y_pred == j] = i
        
    return aligned_labels