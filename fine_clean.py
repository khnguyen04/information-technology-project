import pandas as pd
import os

def clean_duplicate_images(csv_path, output_path):
    """
    Làm sạch duplicate images và tạo CSV mới
    """
    print("🔄 Đang làm sạch dữ liệu...")
    
    # Đọc CSV gốc
    df = pd.read_csv(csv_path)
    print(f"📊 Số dòng ban đầu: {len(df)}")
    
    # Nếu tên cột khác, bạn cần thay đổi ở đây
    image_column = 'Image Index_no' 
    
    # Kiểm tra xem cột có tồn tại không
    if image_column not in df.columns:
        print(f"❌ Không tìm thấy cột '{image_column}'")
        print(f"📋 Các cột có sẵn: {list(df.columns)}")
        return
    
    # Lấy danh sách ảnh duy nhất
    df_unique = df.drop_duplicates(subset=[image_column])
    
    print(f"✅ Số dòng sau khi làm sạch: {len(df_unique)}")
    print(f"🎯 Giảm được {len(df) - len(df_unique)} dòng trùng lặp")
    print(f"📷 Số ảnh duy nhất: {len(df_unique)}")
    
    # Lưu CSV mới
    df_unique.to_csv(output_path, index=False)
    print(f"💾 Đã lưu file mới: {output_path}")
    
    # Thống kê thêm
    print("\n📈 THỐNG KÊ SAU KHI LÀM SẠCH:")
    print(f"📁 Data root: images_1")
    print(f"📄 CSV file mới: {os.path.basename(output_path)}")
    print(f"📋 Tổng số dòng trong CSV mới: {len(df_unique)}")
    print(f"🖼️ Số ảnh duy nhất: {len(df_unique)}")
    print(f"🔄 Số ảnh bị trùng lặp đã loại bỏ: {len(df) - len(df_unique)}")
    
    return df_unique

# THỰC THI
if __name__ == "__main__":
    input_csv = "paired_existing_images_3.csv"
    output_csv = "cleaned_paired_images3.csv"
    
    # Chạy làm sạch
    cleaned_df = clean_duplicate_images(input_csv, output_csv)
    
    print(f"\n🎉 HOÀN THÀNH! File mới: {output_csv}")


import pandas as pd
import os

def merge_cleaned_csv_files(file_list, output_path):
    """
    Gộp nhiều file CSV đã làm sạch thành một file duy nhất
    """
    print("🔄 Đang gộp các file CSV...")
    
    all_dfs = []
    
    for i, csv_file in enumerate(file_list):
        if os.path.exists(csv_file):
            print(f"📖 Đang đọc file {i+1}: {csv_file}")
            df = pd.read_csv(csv_file)
            print(f"   - Số dòng: {len(df)}")
            print(f"   - Số cột: {len(df.columns)}")
            print(f"   - Các cột: {list(df.columns)}")
            all_dfs.append(df)
        else:
            print(f"❌ File không tồn tại: {csv_file}")
            return None
    
    # Kiểm tra xem tất cả DataFrame có cùng cấu trúc không
    if all_dfs:
        # Gộp tất cả DataFrame
        merged_df = pd.concat(all_dfs, ignore_index=True)
        
        print(f"\n📊 THỐNG KÊ TRƯỚC KHI GỘP:")
        for i, (csv_file, df) in enumerate(zip(file_list, all_dfs)):
            print(f"   {i+1}. {os.path.basename(csv_file)}: {len(df)} dòng")
        
        print(f"\n🎯 SAU KHI GỘP:")
        print(f"   Tổng số dòng: {len(merged_df)}")
        
        # Kiểm tra duplicate images (giả sử cột image_path)
        image_column = 'Image Index_no'  # Thay đổi nếu cần
        
        if image_column in merged_df.columns:
            unique_images = merged_df[image_column].nunique()
            print(f"   Số ảnh duy nhất: {unique_images}")
            print(f"   Số ảnh trùng lặp giữa các file: {len(merged_df) - unique_images}")
            
            # Loại bỏ duplicate images giữa các file
            merged_clean = merged_df.drop_duplicates(subset=[image_column])
            print(f"\n🧹 SAU KHI LOẠI BỎ TRÙNG LẶP:")
            print(f"   Số dòng cuối cùng: {len(merged_clean)}")
            print(f"   Đã loại bỏ thêm: {len(merged_df) - len(merged_clean)} ảnh trùng")
        else:
            print(f"⚠️  Không tìm thấy cột '{image_column}'")
            print(f"   Các cột có sẵn: {list(merged_df.columns)}")
            merged_clean = merged_df
        
        # Lưu file kết quả
        merged_clean.to_csv(output_path, index=False)
        print(f"\n💾 Đã lưu file gộp: {output_path}")
        
        return merged_clean
    else:
        print("❌ Không có file nào để gộp")
        return None

# THỰC THI
# if __name__ == "__main__":
#     # Danh sách file cần gộp
#     csv_files = [
#         "cleaned_paired_images.csv",
#         "cleaned_paired_images2.csv", 
#         "cleaned_paired_images3.csv"
#     ]
    
#     # File output
#     output_file = "merged_cleaned_images.csv"
    
#     # Gộp các file
#     result_df = merge_cleaned_csv_files(csv_files, output_file)
    
#     if result_df is not None:
#         print(f"\n🎉 HOÀN THÀNH GỘP FILE!")
#         print(f"📁 File kết quả: {output_file}")
#         print(f"📊 Tổng số dòng: {len(result_df)}")
        
#         # Thống kê cuối cùng
#         image_column = 'image_path'
#         if image_column in result_df.columns:
#             unique_count = result_df[image_column].nunique()
#             print(f"🖼️  Số ảnh duy nhất: {unique_count}")
            
#             # Kiểm tra text diversity
#             text_columns = [col for col in result_df.columns if 'text' in col.lower()]
#             if text_columns:
#                 text_column = text_columns[0]
#                 unique_texts = result_df[text_column].nunique()
#                 print(f"📝 Số text descriptions duy nhất: {unique_texts}")