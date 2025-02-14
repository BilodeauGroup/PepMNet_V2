#%%
import pandas as pd
import glob
import os

# Define the directory
directory_path = '027'

# Get all CSV files in the directory
all_csv_files = glob.glob(os.path.join(directory_path, "*.csv"))

# Eliminar 'testing_metrics.csv' de la lista, sin borrar el archivo
all_csv_files = [file for file in all_csv_files if not file.endswith("testing_metrics.csv")]

# Initialize a dictionary to store the results, where keys are 'Metric' and values are lists of 'Value'
results_dict = {
    'ACC': [], 
    'roc_auc': [], 
    'avg_precision': []
}

# Loop through the list of CSV files
for file in all_csv_files:
    try:
        # Read each CSV file into a dataframe
        df = pd.read_csv(file)
        
        # Check if required columns are present
        if 'Metric' in df.columns and 'Value' in df.columns:
            # Extract values for each metric if they exist
            acc_value = df.loc[df['Metric'] == 'ACC_validation', 'Value'].values
            roc_auc_value = df.loc[df['Metric'] == 'roc_auc_validation', 'Value'].values
            avg_precision_value = df.loc[df['Metric'] == 'avg_precision_validation', 'Value'].values
            
            # Extract the file name without the extension
            file_name = os.path.splitext(os.path.basename(file))[0]
            
            # Append the results to the corresponding lists, or append None if the metric is not found
            results_dict['ACC'].append(acc_value[0] if acc_value.size > 0 else None)
            results_dict['roc_auc'].append(roc_auc_value[0] if roc_auc_value.size > 0 else None)
            results_dict['avg_precision'].append(avg_precision_value[0] if avg_precision_value.size > 0 else None)
    
    except Exception as e:
        print(f"Error processing file {file}: {e}")

# Convert the dictionary into a dataframe, where each key becomes a row
results_df = pd.DataFrame(results_dict)

# Transpose the dataframe to have metrics as rows and files as columns
results_df = results_df.T

# Add file names as column headers (results_1, results_2, etc.)
sorted_columns = sorted([os.path.splitext(os.path.basename(file))[0] for file in all_csv_files], 
                        key=lambda x: int(x.split('_')[1]))
results_df.columns = sorted_columns

# Calculate the average and stdv for each row (each metric)
results_df['Average'] = results_df.mean(axis=1)
results_df['Stdv'] = results_df.std(axis=1)

# Save the results to a new Excel file
output_path = os.path.join(directory_path, '0_Metrics.xlsx')
results_df.to_excel(output_path, index=True)

# Print the results
print(results_df)

#%% ///Scatter Plot ///
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr, pearsonr

# Cargar datos del CSV
result_number= "015"

file_path = f"{result_number}/testing_prediction.xlsx"  # Cambia esto a la ruta de tu archivo CSV
data = pd.read_excel(file_path)

# Extraer las columnas
target = data['Score Target']
average = data['Average score']

# Calcular métricas
r, _ = pearsonr(target, average)
spearman, _ = spearmanr(target, average)
r2 = r2_score(target, average)
mse = mean_squared_error(target, average)
rmse = np.sqrt(mse)
mae = mean_absolute_error(target, average)

# Crear scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(average,target, alpha=0.6, label="Data Points")
plt.plot([min(target), max(target)], [min(target), max(target)], color='red', linestyle='--', label="Ideal Fit")

# Agregar texto con métricas
metrics_text = (
    f"$R$: {r:.4f}\n"
    f"Spearman: {spearman:.4f}\n"
    f"$R^2$: {r2:.4f}\n"
    f"MSE: {mse:.4f}\n"
    f"RMSE: {rmse:.4f}\n"
    f"MAE: {mae:.4f}"
)
plt.text(1.05, 0.05, metrics_text, transform=plt.gca().transAxes, 
         fontsize=14, verticalalignment='bottom', bbox=dict(facecolor='white', alpha=0.8))

# Configurar etiquetas y título
plt.title("Scatter Plot with Statistical Metrics")
plt.xlabel("Average Score")
plt.ylabel("Target Score")
plt.legend()
plt.grid(alpha=0.3)

# Mostrar el gráfico
plt.tight_layout()
plt.show()


#%%
import matplotlib.pyplot as plt

# Plotting the results after processing

# Set up the plot for 3 metrics: ACC_validation, roc_auc_validation, avg_precision_validation
fig, axs = plt.subplots(1, 3, figsize=(28, 9), sharey=True)

metrics = ['ACC', 'roc_auc', 'avg_precision']
titles = ['ACC', 'AUC-ROC', 'Avg. Precision']

# Remove 'result_' from column names to use only numbers in the x-axis
x_labels = [col.split('_')[1] for col in results_df.columns[:-2]]  # Extract the numbers from 'result_1', 'result_2', etc.

for i, metric in enumerate(metrics):
    # Bar plot for each metric
    axs[i].bar(x_labels, results_df.loc[metric, results_df.columns[:-2]], color='lightblue', label='Metric')
    
    # Adding average and std lines
    avg_value = results_df.loc[metric, 'Average']
    std_value = results_df.loc[metric, 'Stdv']
    axs[i].axhline(y=avg_value, color='red', linestyle='--', label='Average')
    axs[i].fill_between(x_labels, avg_value - std_value, avg_value + std_value, 
                        color='gray', alpha=0.3, label='Std. Deviation')
    
    # Titles and labels
    axs[i].set_title(titles[i], fontsize=22)
    axs[i].set_xlabel('Model', fontsize=20)
    axs[i].set_ylim(0, 1)  # Set y-axis limit from 0 to 1
    axs[i].set_ylabel('Evaluation Metric', fontsize=18)
    
    # Set fontsize for x and y ticks
    axs[i].tick_params(axis='x', labelsize=18)
    axs[i].tick_params(axis='y', labelsize=18)
    
    # Add text annotation for average and std
    axs[i].annotate(f'Avg: {avg_value:.3f}±{std_value:.3f}', 
                    xy=(0.05, 0.9), xycoords='axes fraction', fontsize=19, 
                    bbox=dict(boxstyle="round",pad=0.2, edgecolor="grey", facecolor="white"))

# Adjust layout for the entire plot
plt.suptitle('Metrics for the Different Models-Validation Set', fontsize=30)
plt.tight_layout(rect=[0, 0.1, 1, 0.95])

# Create a common legend below the figure with larger font size
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, ['Average', 'Std. Deviation', 'Metric'], loc='lower center', fontsize=24, bbox_to_anchor=(0.5, 0), ncol=3)

output_path = os.path.join(directory_path, '0_Metrics.png')
plt.savefig(output_path , format='png', dpi=400)

# Show the plot
plt.show()

# %%
import pandas as pd
import glob
import os
import matplotlib.pyplot as plt

# Define the directory
directory_path = '035'

# Get all CSV files in the directory
all_csv_files = [file for file in glob.glob(os.path.join(directory_path, "*.csv")) if not os.path.basename(file).startswith("testing")]

# Define types of files to process
file_types = ["% Bacterial Survival", "JMI MIC50 (mg*L-1)", "MIC KPN WT (mg*L-1)"]

# Loop through each type of file and process independently
for file_type in file_types:
    # Filter files of the current type
    type_files = [file for file in all_csv_files if file_type in file]
    
    # Initialize a dictionary to store the results for the current file type
    results_dict = {
        'R2': [], 
        'Pearson': [], 
        'MAE': [], 
        'MSE': [], 
        'RMSE': []
    }

    # Process each file in the filtered list
    for file in type_files:
        try:
            # Read each CSV file into a dataframe
            df = pd.read_csv(file)
            
            # Check if required columns are present
            if 'Metric' in df.columns and 'Value' in df.columns:
                # Extract values for each metric if they exist
                r2_value = df.loc[df['Metric'] == 'R2 Val', 'Value'].values
                pearson_value = df.loc[df['Metric'] == 'Pearson Val', 'Value'].values
                mae_value = df.loc[df['Metric'] == 'MAE Val', 'Value'].values
                mse_value = df.loc[df['Metric'] == 'MSE Val', 'Value'].values
                rmse_value = df.loc[df['Metric'] == 'RMSE Val', 'Value'].values
                
                # Append the results to the corresponding lists, or append None if the metric is not found
                results_dict['R2'].append(r2_value[0] if r2_value.size > 0 else None)
                results_dict['Pearson'].append(pearson_value[0] if pearson_value.size > 0 else None)
                results_dict['MAE'].append(mae_value[0] if mae_value.size > 0 else None)
                results_dict['MSE'].append(mse_value[0] if mse_value.size > 0 else None)
                results_dict['RMSE'].append(rmse_value[0] if rmse_value.size > 0 else None)
        
        except Exception as e:
            print(f"Error processing file {file}: {e}")

    # Convert the dictionary into a dataframe, where each key becomes a row
    results_df = pd.DataFrame(results_dict)

    # Transpose the dataframe to have metrics as rows and files as columns
    results_df = results_df.T

    # Add file names as column headers
    sorted_columns = sorted([os.path.splitext(os.path.basename(file))[0] for file in type_files], 
                            key=lambda x: int(x.split('_')[1]))
    results_df.columns = sorted_columns

    # Calculate the average and stdv for each row (each metric)
    results_df['Average'] = results_df.mean(axis=1)
    results_df['Stdv'] = results_df.std(axis=1)

    # Save the results to a new Excel file for the current file type
    output_path = os.path.join(directory_path, f'0_{file_type}_Metrics.xlsx')
    results_df.to_excel(output_path, index=True)

    # Print the results
    print(f"Results for {file_type}:")
    print(results_df)

    # Plotting the results for the current file type
    fig, axs = plt.subplots(1, 5, figsize=(40, 9), sharey=False)

    metrics = ['R2', 'Pearson', 'MAE', 'MSE', 'RMSE']
    titles = ['R2', 'Pearson', 'MAE', 'MSE', 'RMSE']

    # Remove 'result_' from column names to use only numbers in the x-axis
    x_labels = [col.split('_')[1] for col in results_df.columns[:-2]]  # Extract the numbers from 'result_1', 'result_2', etc.

    for i, metric in enumerate(metrics):
        # Bar plot for each metric
        axs[i].bar(x_labels, results_df.loc[metric, results_df.columns[:-2]], color='lightblue', label='Metric')
        
        # Adding average and std lines
        avg_value = results_df.loc[metric, 'Average']
        std_value = results_df.loc[metric, 'Stdv']
        axs[i].axhline(y=avg_value, color='red', linestyle='--', label='Average')
        axs[i].fill_between(x_labels, avg_value - std_value, avg_value + std_value, 
                            color='gray', alpha=0.3, label='Std. Deviation')
        
        # Titles and labels
        axs[i].set_title(titles[i], fontsize=22)
        axs[i].set_xlabel('Model', fontsize=20)
        axs[i].set_ylabel('Evaluation Metric', fontsize=18)
        
        # Set fontsize for x and y ticks
        axs[i].tick_params(axis='x', labelsize=14)
        axs[i].tick_params(axis='y', labelsize=18)
        
        # Add text annotation for average and std
        axs[i].annotate(f'Avg: {avg_value:.3f}±{std_value:.3f}', 
                        xy=(0.05, 0.9), xycoords='axes fraction', fontsize=19, 
                        bbox=dict(boxstyle="round",pad=0.2, edgecolor="grey", facecolor="white"))

    # Adjust layout for the entire plot
    plt.suptitle(f'Metrics for the Different Models - {file_type} Validation Set', fontsize=30)
    plt.tight_layout(rect=[0, 0.1, 1, 0.95])

    # Create a common legend below the figure with larger font size
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, ['Average', 'Std. Deviation', 'Metric'], loc='lower center', fontsize=24, bbox_to_anchor=(0.5, 0), ncol=3)

    # Save the plot for the current file type
    output_path = os.path.join(directory_path, f'0_{file_type}_Metrics.png')
    plt.savefig(output_path, format='png', dpi=400)

    # Show the plot
    plt.show()


# %%
import os
import pandas as pd
import matplotlib.pyplot as plt

num = "039.5"
# Inicializar variables
metrics_to_extract_results = [
    "Validation MIC Accuracy", 
    "Validation MIC Avg Precision", 
    "Validation Alamar Accuracy", 
    "Validation Alamar Avg Precision"
]
metrics_to_extract_testing = [
    "Testing MIC Accuracy", 
    "Testing MIC Avg Precision", 
    "Testing Alamar Accuracy", 
    "Testing Alamar Avg Precision"
]
data = []

# Ruta base
base_path = "./"  # Ajusta esta ruta según sea necesario

# Buscar directorios que comiencen con "034"
for dir_name in os.listdir(base_path):
    if os.path.isdir(os.path.join(base_path, dir_name)) and dir_name.startswith(f"{num}"):
        dir_path = os.path.join(base_path, dir_name)

        # Procesar archivos results_1.csv a results_5.csv
        for i in range(1, 6):
            results_file = os.path.join(dir_path, f"results_{i}.csv")
            if os.path.exists(results_file):
                df_results = pd.read_csv(results_file)
                metrics_results = df_results.loc[df_results['Metric'].isin(metrics_to_extract_results)]
                for _, row in metrics_results.iterrows():
                    data.append({
                        "Directory": dir_name,
                        "Source": "results",
                        "Metric": row["Metric"],
                        "Value": row["Value"]
                    })

        # Procesar archivo testing_metrics.csv
        testing_file = os.path.join(dir_path, "testing_metrics.csv")
        if os.path.exists(testing_file):
            df_testing = pd.read_csv(testing_file)
            metrics_testing = df_testing.loc[df_testing['Metric'].isin(metrics_to_extract_testing)]
            for _, row in metrics_testing.iterrows():
                data.append({
                    "Directory": dir_name,
                    "Source": "testing",
                    "Metric": row["Metric"],
                    "Value": row["Value"]
                })

# Crear un DataFrame a partir de los datos recopilados
data_df = pd.DataFrame(data)

# Calcular promedios por directorio para results y testing
results_avg = data_df[data_df['Source'] == "results"].groupby("Directory")["Value"].mean()
testing_avg = data_df[data_df['Source'] == "testing"].groupby("Directory")["Value"].mean()

# Identificar directorios con el promedio más alto
top_results_dir = results_avg.idxmax()
top_testing_dir = testing_avg.idxmax()

# Preparar datos para graficar
directories = sorted(set(results_avg.index).union(testing_avg.index))
results_means = [results_avg.get(directory, 0) for directory in directories]
testing_means = [testing_avg.get(directory, 0) for directory in directories]

# Configurar un bar plot para comparar promedios
plt.figure(figsize=(100, 20))  # Aumentar el tamaño de la figura

x = range(len(directories))
width = 0.35  # Ancho de las barras

# Colores para resaltar las barras máximas
colors_results = ["red" if directory == top_results_dir else "blue" for directory in directories]
colors_testing = ["red" if directory == top_testing_dir else "green" for directory in directories]

plt.bar([pos - width / 2 for pos in x], results_means, width, label="Results Average", color=colors_results)
plt.bar([pos + width / 2 for pos in x], testing_means, width, label="Testing Average", color=colors_testing)

plt.title(f"Average Metrics Comparison Across Directories\nTop Results: {top_results_dir}, Top Testing: {top_testing_dir}", fontsize=40)
plt.xticks(x, directories, rotation=0, ha="right", fontsize=50)
plt.yticks(fontsize=30)
plt.ylabel("Average Value", fontsize=16)
plt.xlabel("Directory", fontsize=30)
plt.legend(fontsize=14)
plt.tight_layout()

# Guardar la imagen
output_file = f"{num}_summary_new.png"
plt.savefig(output_file, dpi=300)
plt.show()

# Guardar todos los directorios ordenados por promedio para results y testing
results_sorted = results_avg.sort_values(ascending=False).reset_index()
testing_sorted = testing_avg.sort_values(ascending=False).reset_index()

# Crear un DataFrame combinado y guardar como CSV
combined_sorted = pd.concat([
    results_sorted.assign(Source="results"),
    testing_sorted.assign(Source="testing")
])
combined_sorted.to_csv(f"{num}_sorted_directories.csv", index=False)

# Combinar promedios en un solo DataFrame
combined_avg = pd.DataFrame({
    "Directory": directories,
    "Results_Avg": [results_avg.get(directory, 0) for directory in directories],
    "Testing_Avg": [testing_avg.get(directory, 0) for directory in directories],
})

# Agregar una columna para el promedio combinado (opcional)
combined_avg["Combined_Avg"] = combined_avg[["Results_Avg", "Testing_Avg"]].mean(axis=1)

# Ordenar por el promedio combinado en orden descendente
top_combined = combined_avg.sort_values(by="Combined_Avg", ascending=False).head(12)

# Imprimir los 12 mejores directorios
print(top_combined)

# Guardar los 12 mejores en un archivo CSV
top_combined.to_csv(f"{num}_top_12_combined_directories.csv", index=False)


# %%
