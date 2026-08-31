import os
import pickle
import argparse
import sys
sys.path.append('code')
from stage_1_dataset_creator import Dataset
from MicroclimateModelAnalysis import MicroclimateModelAnalysis

def main():
    maps_folder = "/data/idan/complete_subimages_cropped"
    models_folder = os.path.expanduser('models')
    trainset_path = os.path.expanduser('data/trainset_ofir.pkl')
    maps_csv = os.path.expanduser('data/desert_maps.csv')
    
    # Load dataset to get transforms
    trainset = Dataset.load_data(trainset_path)
    
    sizes = [5, 9, 15, 21, 31, 47, 63, 81]
    for size in sizes:
        pred_maps_file = f'predicted_maps_model_size_{size}.pkl'
        true_maps_file = f'true_maps_model_size_{size}.pkl'
        
        if os.path.exists(pred_maps_file) and os.path.exists(true_maps_file):
            print(f"Regenerating CSV for spatial size {size}...")
            
            # Initialize analysis object (device doesn't matter much here since we just do basic ops)
            irg = MicroclimateModelAnalysis(maps_folder, models_folder, trainset.maps_transform, trainset.met_data_transform, map_size=size, device='cpu')
            
            # Load maps directly
            irg.load_maps()
            
            # Calculate errors and save new CSV with N column
            irg.calculate_and_save_all_error_maps(maps_csv)
            print(f"Successfully updated error_maps_model_size_{size}.csv")

if __name__ == '__main__':
    main()
