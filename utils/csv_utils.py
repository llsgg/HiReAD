import pandas as pd
import os
import numpy as np # Make sure to import numpy

def write_results(results:dict, cur_class, total_classes, csv_path):
    # Specify the columns for which you want to calculate the mean
    keys_for_mean = ['i_roc', 'p_roc', 'i_aupr', 'p_aupr']
    # Get all potential keys that might be in the results
    keys_from_results = list(results.keys())
    # Combine specific keys and result keys, ensuring no duplicates
    all_possible_keys = list(dict.fromkeys(keys_for_mean + keys_from_results))

    # --- File Initialization Logic ---
    if not os.path.exists(csv_path):
        df_all = None
        # Initialize DataFrame with all classes and all potential columns set to NaN
        for class_name_with_prefix in total_classes:
            r = {k: np.nan for k in all_possible_keys} # Initialize with NaN
            df_temp = pd.DataFrame(r, index=[class_name_with_prefix])
            if df_all is None:
                df_all = df_temp
            else:
                df_all = pd.concat([df_all, df_temp], axis=0)
        # No need to add Mean row during initialization, it will be added after updates
        df = df_all # Start with the initialized DataFrame
    else:
        # Read existing DataFrame if file exists
        df = pd.read_csv(csv_path, index_col=0)
    # --- End File Initialization ---

    # --- Remove existing 'Mean' row before calculations ---
    if 'Mean' in df.index:
        df_data_only = df.drop(index='Mean')
    else:
        df_data_only = df.copy() # Work on a copy

    # --- Update or Add current class results ---
    # Ensure all columns from results exist in the DataFrame, fill with NaN if not
    for k in keys_from_results:
        if k not in df_data_only.columns:
            df_data_only[k] = np.nan

    for k in keys_for_mean:
        if k not in df_data_only.columns:
            df_data_only[k] = np.nan

    # Ensure the current class row exists
    if cur_class not in df_data_only.index:
        new_row = pd.Series(index=df_data_only.columns, name=cur_class)
        # Use loc for potentially adding a new row/columns if needed
        df_data_only = pd.concat([df_data_only, new_row.to_frame().T])


    # Update the values for the current class
    for k in keys_from_results:
        df_data_only.loc[cur_class, k] = results[k]
    # --- End Update ---

    # ==================== Calculate and Prepare Mean Row ====================
    # 1. Select the columns designated for mean calculation
    df_numeric_subset = df_data_only[keys_for_mean]

    # 2. Attempt numeric conversion, coercing errors
    df_numeric_subset = df_numeric_subset.apply(pd.to_numeric, errors='coerce')

    # 3. Calculate mean (ignores NaNs)
    mean_values = df_numeric_subset.mean()

    

    # 5. Create the 'Mean' Series, ensuring it has all columns (fill others with NaN)
    mean_series_data = {col: np.nan for col in df_data_only.columns} # Initialize all columns with NaN
    mean_series_data.update(mean_values.to_dict())

    mean_series = pd.Series(mean_series_data, name='Mean')
    # =======================================================================

    # --- Combine data and the new Mean row ---
    df_final = pd.concat([df_data_only, mean_series.to_frame().T])

    # --- Save the final DataFrame back to CSV ---
    df_final.to_csv(csv_path, header=True, float_format='%.2f')

    # Optional: Print confirmation
    print(f"Results updated in {csv_path}, including Mean row.")

# --- The save_metric function remains the same ---
def save_metric(metrics, total_classes, class_name, dataset, csv_path):
    # Add dataset prefix to class names
    prefixed_total_classes = [f"{dataset}-{cls}" for cls in total_classes]
    prefixed_class_name = f"{dataset}-{class_name}"
    write_results(metrics, prefixed_class_name, prefixed_total_classes, csv_path)