import os
import pandas as pd
import subprocess

def extract_metafeatures_from_datasets(data_root="test_datasets", extraction_script="extract_meta_features.py"):
    """
    Extract meta-features from all valid datasets.
    
    Args:
        data_root (str): Root directory containing dataset folders
        extraction_script (str): Path to the meta-feature extraction script
        
    Returns:
        dict: Statistics about extraction process
    """
    
    print("=== Extracting meta-features ===")
    
    extracted_count = 0
    skipped_count = 0
    
    for dataset_name in os.listdir(data_root):
        dataset_path = os.path.join(data_root, dataset_name)
        
        if os.path.isdir(dataset_path):
            predictors_file = os.path.join(dataset_path, f"{dataset_name}_py.dat")
            labels_file = os.path.join(dataset_path, "labels_py.dat")
            
            if os.path.exists(predictors_file) and os.path.exists(labels_file):
                print(f"Extracting meta-features for: {dataset_name}")
                try:
                    result = subprocess.run(
                        ["python", extraction_script, "--file", dataset_name],
                        capture_output=True, text=True, check=True
                    )
                    extracted_count += 1
                except subprocess.CalledProcessError as e:
                    print(f"Error extracting meta-features for {dataset_name}: {e}")
                    skipped_count += 1
            else:
                print(f"Skipping {dataset_name} — missing predictors or labels")
                skipped_count += 1
    
    print(f"Meta-feature extraction completed: {extracted_count} successful, {skipped_count} skipped/failed")
    return {"extracted": extracted_count, "skipped": skipped_count}

def combine_metafeature_files(extracted_folder="extracted", output_file="combined_metafeatures.csv"):
    """
    Combine individual meta-feature CSV files into a single DataFrame.
    
    Args:
        extracted_folder (str): Directory containing individual meta-feature CSVs
        output_file (str): Output filename for combined meta-features
        
    Returns:
        pd.DataFrame: Combined meta-features DataFrame
    """
    
    print("=== Combining meta-features ===")
    
    if not os.path.exists(extracted_folder):
        print(f"Error: '{extracted_folder}' folder not found. No meta-features to combine.")
        return None
    
    dfs = []
    
    for file in os.listdir(extracted_folder):
        if file.endswith(".csv"):
            file_path = os.path.join(extracted_folder, file)
            
            try:
                df = pd.read_csv(file_path, index_col=0)
                df.index = [os.path.splitext(file)[0]]  # Use filename as index
                dfs.append(df)
            except Exception as e:
                print(f"Error reading {file}: {e}")
    
    if dfs:
        combined_df = pd.concat(dfs)
        combined_df.to_csv(output_file)
        print(f"Combined {len(dfs)} files into '{output_file}'")
        print(f"Final meta-features shape: {combined_df.shape}")
        return combined_df
    else:
        print("No valid meta-feature files found to combine.")
        return None

def extract_and_combine_metafeatures(data_root="test_datasets", extracted_folder="extracted", output_file="test_combined_metafeatures.csv"):
    """
    Extract meta-features from all datasets and combine into a single CSV.
    
    Args:
        data_root (str): Root directory containing dataset folders
        extracted_folder (str): Directory where individual meta-feature CSVs are saved
        output_file (str): Output filename for combined meta-features
        
    Returns:
        pd.DataFrame: Combined meta-features DataFrame
    """
    
    # Step 1: Extract meta-features
    extraction_stats = extract_metafeatures_from_datasets(data_root)
    
    # Step 2: Combine meta-features
    combined_df = combine_metafeature_files(extracted_folder, output_file)
    
    return combined_df

def extract_metafeatures_for_suite(suite_id, data_root="test_datasets"):
    """
    Convenience function to extract meta-features for a specific suite.
    
    Args:
        suite_id (int): OpenML suite ID
        data_root (str): Root directory containing dataset folders
        
    Returns:
        pd.DataFrame: Combined meta-features DataFrame
    """
    
    output_file = f"suite_{suite_id}_metafeatures.csv"
    extracted_folder = "extracted"
    
    print(f"Extracting meta-features for suite {suite_id}...")
    combined_df = extract_and_combine_metafeatures(data_root, extracted_folder, output_file)
    
    if combined_df is not None:
        print(f"Suite {suite_id} meta-features saved to '{output_file}'")
    
    return combined_df

# Example usage:
if __name__ == "__main__":
    # Extract and combine meta-features for all datasets in test_datasets/
    combined_df = extract_and_combine_metafeatures()
    
    # Or for a specific suite:
    # combined_df = extract_metafeatures_for_suite(99)