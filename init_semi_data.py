import numpy as np 

def n_init_semi_data(labels, ratio):
    """
    Chuyển labels thật thành labels bán giám sát (-1 = unlabeled)
    labels: nhãn dạng string hoặc int
    ratio: tỉ lệ % nhãn được giữ lại (ví dụ: 0.3 nghĩa là 30% sẽ được gán nhãn)
    """
    # Chuyển nhãn text -> nhãn số
    unique_labels = np.unique(labels)
    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    numeric_labels = np.array([label_to_id[l] for l in labels])

    # Số lượng mẫu được gán nhãn bán giám sát
    n_labeled = int(len(labels) * ratio)

    # Lấy ngẫu nhiên index để giữ lại nhãn
    np.random.seed(42)
    labeled_indices = np.random.choice(len(labels), size=n_labeled, replace=False)

    # Tạo label bán giám sát với -1
    semi_labels = np.full(len(labels), fill_value=-1, dtype=int)
    semi_labels[labeled_indices] = numeric_labels[labeled_indices]

    return semi_labels
