import os
import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import train_test_split

def extract_info_from_filename(filename):
    """
    从文件名中提取垃圾类型、垃圾桶容量和重量信息
    文件名格式: {垃圾类别}_{垃圾桶容量类别}_{重量}.jpg
    """
    # 移除文件扩展名
    name_without_ext = filename.replace('.jpg', '')
    
    # 使用正则表达式匹配文件名格式
    # 匹配模式: 垃圾类型_容量_重量
    pattern = r'([A-Za-z]+)_(\d+)L_([\d,\.]+)kg'
    match = re.match(pattern, name_without_ext)
    
    if match:
        trash_type = match.group(1)
        bin_capacity = match.group(2) + 'L'
        weight = match.group(3).replace(',', '.')  # 处理逗号分隔符
        
        return trash_type, bin_capacity, float(weight)
    else:
        print(f"警告: 无法解析文件名 {filename}")
        return None, None, None

def process_dataset():
    """
    处理整个数据集，生成标签文件
    """
    # 定义数据目录和类别映射
    data_dirs = {
        'Glass': 'Glass_datas',
        'Metal': 'Metal_datas', 
        'Paper': 'Paper_datas',
        'Platic': 'Platic_datas'  # 注意这里保持原始拼写
    }
    
    # 类别映射（修正拼写）
    class_mapping = {
        'Glass': 'Glass',
        'Metal': 'Metal',
        'Paper': 'Paper', 
        'Platic': 'Plastic'  # 修正拼写
    }
    
    all_data = []
    
    for class_name, dir_name in data_dirs.items():
        class_dir = Path(dir_name)
        if not class_dir.exists():
            print(f"警告: 目录 {dir_name} 不存在")
            continue
            
        # 遍历该类别下的所有子目录
        for subdir in class_dir.iterdir():
            if subdir.is_dir():
                # 从子目录名提取容量信息
                capacity_match = re.match(r'(\d+)L,', subdir.name)
                if capacity_match:
                    expected_capacity = capacity_match.group(1) + 'L'
                else:
                    print(f"警告: 无法从目录名 {subdir.name} 提取容量信息")
                    continue
                
                # 处理该子目录下的所有图片
                for img_file in subdir.glob('*.jpg'):
                    trash_type, bin_capacity, weight = extract_info_from_filename(img_file.name)
                    
                    if trash_type and bin_capacity and weight is not None:
                        # 验证提取的信息是否与目录结构一致
                        if trash_type == class_name and bin_capacity == expected_capacity:
                            all_data.append({
                                'image_path': str(img_file),
                                'trash_type': class_mapping[trash_type],
                                'bin_capacity': bin_capacity,
                                'weight': weight,
                                'original_filename': img_file.name
                            })
                        else:
                            print(f"警告: 文件名与目录结构不匹配: {img_file}")
                    else:
                        print(f"警告: 无法解析文件 {img_file}")
    
    return all_data

def create_dataset_splits(data, test_size=0.2, val_size=0.2, random_state=42):
    """
    创建训练集、验证集和测试集
    """
    # 首先分离出测试集
    train_val_data, test_data = train_test_split(
        data, test_size=test_size, random_state=random_state, 
        stratify=[item['trash_type'] for item in data]
    )
    
    # 再从训练+验证集中分离出验证集
    train_data, val_data = train_test_split(
        train_val_data, test_size=val_size/(1-test_size), random_state=random_state,
        stratify=[item['trash_type'] for item in train_val_data]
    )
    
    return train_data, val_data, test_data

def main():
    """
    主函数：处理数据并生成标签文件
    """
    print("开始处理数据集...")
    
    # 处理数据
    all_data = process_dataset()
    
    if not all_data:
        print("错误: 没有找到有效的数据文件")
        return
    
    print(f"总共找到 {len(all_data)} 个有效样本")
    
    # 统计各类别分布
    df = pd.DataFrame(all_data)
    print("\n数据集统计:")
    print("垃圾类型分布:")
    print(df['trash_type'].value_counts())
    print("\n垃圾桶容量分布:")
    print(df['bin_capacity'].value_counts())
    print("\n重量统计:")
    print(df['weight'].describe())
    
    # 创建数据分割
    train_data, val_data, test_data = create_dataset_splits(all_data)
    
    print(f"\n数据分割:")
    print(f"训练集: {len(train_data)} 样本")
    print(f"验证集: {len(val_data)} 样本") 
    print(f"测试集: {len(test_data)} 样本")
    
    # 保存完整的标签文件
    df_all = pd.DataFrame(all_data)
    df_all.to_csv('all_labels.csv', index=False)
    print(f"\n已保存完整标签文件: all_labels.csv")
    
    # 保存分割后的标签文件
    pd.DataFrame(train_data).to_csv('train_labels.csv', index=False)
    pd.DataFrame(val_data).to_csv('val_labels.csv', index=False)
    pd.DataFrame(test_data).to_csv('test_labels.csv', index=False)
    
    print("已保存分割后的标签文件:")
    print("- train_labels.csv (训练集)")
    print("- val_labels.csv (验证集)")
    print("- test_labels.csv (测试集)")
    
    # 显示一些样本
    print(f"\n样本示例:")
    print(df_all.head(10).to_string(index=False))

if __name__ == "__main__":
    main()