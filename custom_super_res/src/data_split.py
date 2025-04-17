import pandas as pd
import random
import os

def main():
    """
    Split data in train, validation, and test subsets. Images from the original train and valid subsets are first grouped,
    and the split is then performed through all the images.
    Three output .csv (train.csv, valid.csv, test.csv) files are generated, which contain the list of images in each split.
    """

    # image directories
    image_dir = "../../data/LSUN-church_outdoor"
    train_sub_dir = "train"
    val_sub_dir = "val"

    # split parameters
    train_valid_ratio = 0.85
    train_ratio = 0.85

    image_paths = [os.path.join(train_sub_dir, fname) for fname in os.listdir(os.path.join(image_dir, train_sub_dir)) if fname.endswith('webp')]
    image_paths.extend([os.path.join(val_sub_dir, fname) for fname in os.listdir(os.path.join(image_dir, val_sub_dir)) if fname.endswith('webp')])

    random.shuffle(image_paths)
    
    print(f"Found {len(image_paths)} elements")

    # development (train, valid) and test split
    train_test_split_idx = int(len(image_paths) * train_valid_ratio)
    train_valid_image_paths = image_paths[:train_test_split_idx]
    test_paths = image_paths[train_test_split_idx:]
    
    # train and valid splits
    train_valid_split_idx = int(len(train_valid_image_paths) * train_ratio)
    train_paths = train_valid_image_paths[:train_valid_split_idx]
    valid_paths = train_valid_image_paths[train_valid_split_idx:]

    # save to CSV files
    pd.DataFrame(train_paths).to_csv(os.path.join(image_dir, "train.csv"), index=False, header=False)
    pd.DataFrame(valid_paths).to_csv(os.path.join(image_dir, "valid.csv"), index=False, header=False)
    pd.DataFrame(test_paths).to_csv(os.path.join(image_dir, "test.csv"), index=False, header=False)
    
    len_train = len(train_paths) 
    len_valid = len(valid_paths) 
    len_test = len(test_paths) 
    len_total = len_train + len_valid + len_test
    
    print(f"Train set size: {len_train} elements")
    print(f"Valid set size: {len_valid} elements")
    print(f"Test set size: {len_test} elements")
    print(f"Total: {len_total}")
    
    assert len_total == len(image_paths), "Total before and after split should match"
    
    # verify all files exist
    for pth in train_paths+valid_paths+test_paths:
        assert os.path.exists(os.path.join(image_dir, pth)), f"File {pth} was not found"
    
    

if __name__ == "__main__":
    main()