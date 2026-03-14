import pandas as pd
import numpy as np
import rasterio
import os

def docDuLieu():
#    Đường dẫn đến folder chứa ảnh
    folder_path = "100"
    images = []

    # Lặp qua tất cả các file trong folder
    for filename in os.listdir(folder_path):
        if filename.endswith('.tifF'):  # Chỉ đọc các file .tif
            file_path = os.path.join(folder_path, filename)
            with rasterio.open(file_path) as src:
                band = src.read()  # Đọc kênh đầu tiên
                images.append(band)  # Thêm vào danh sách
    return images  


# Đọc dữ liệu UCI từ file CSV
    # data = pd.read_csv(r"./dataset/Iris/data.csv")
    # # data.columns = data.columns.str.strip().str.lower() 
    # class_data=data['class']  
    # data = data.drop(columns='class')
    # data=data.values
    # return data,class_data


#  Đọc bộ dữ liệu sinh viên từ file CSV
    # data = pd.read_csv("scores.csv")

    # #Lấy các cột Toán, Văn, Anh của 100 sinh viên đầu tiên
    # selected_data = data[['Mathematics', 'Literature', 'Foreign language','Physics','Chemistry','Biology','History','Geography','Civic education']]

    # #chuyển sinh viên có điểm null thành 0
    # selected_data = selected_data.fillna(0)
    
    # return np.array(selected_data)
    
 

   
   
   

