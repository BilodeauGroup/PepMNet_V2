#%%
import pandas as pd
import glob
import os

# Define the directory
directory_path = '259'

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
directory_path = '045'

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

num = "051"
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
plt.xticks(x, directories, rotation=90, ha="right", fontsize=30)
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

import os
import pandas as pd
import matplotlib.pyplot as plt

num = "final?"

# Inicializar variables
metrics_to_extract_results = [
    "Validation MIC Accuracy", 
    "Validation MIC Avg Precision", 
    "Validation Alamar Avg Precision"
    "Validation MIC Better Precision"  
    "Validation MIC Same Precision"
    "Validation MIC Worse Precision"
    "Validation Alamar Accuracy", 
    "Validation Alamar Avg Precision"
]
data = []

# Ruta base
base_path = "./"  # Ajusta esta ruta según sea necesario

# Buscar directorios que comiencen con el número dado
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
                        "Metric": row["Metric"],
                        "Value": row["Value"]
                    })

# Crear un DataFrame a partir de los datos recopilados
data_df = pd.DataFrame(data)

# Calcular promedios por directorio para results
results_avg = data_df.groupby("Directory")["Value"].mean()

# Identificar directorio con el promedio más alto
top_results_dir = results_avg.idxmax()

# Preparar datos para graficar
directories = sorted(results_avg.index)
results_means = [results_avg[d] for d in directories]

# Configurar un bar plot para comparar promedios
plt.figure(figsize=(100, 20))  # Aumentar el tamaño de la figura

x = range(len(directories))
width = 0.5  # Ancho de las barras

# Colores para resaltar la barra máxima
colors_results = ["red" if directory == top_results_dir else "blue" for directory in directories]

plt.bar(x, results_means, width, label="Results Average", color=colors_results)

plt.title(f"Average Validation Metrics Across Directories\nTop: {top_results_dir}", fontsize=40)
plt.xticks(x, directories, rotation=0, ha="right", fontsize=50)
plt.yticks(fontsize=30)
plt.ylabel("Average Value", fontsize=30)
plt.xlabel("Directory", fontsize=30)
plt.legend(fontsize=20)
plt.tight_layout()

# Guardar la imagen
output_file = f"{num}_summary_results_only.png"
plt.savefig(output_file, dpi=300)
plt.show()

# Guardar los resultados ordenados en un archivo CSV
results_sorted = results_avg.sort_values(ascending=False).reset_index()
results_sorted.columns = ["Directory", "Results_Avg"]
results_sorted.to_csv(f"{num}_sorted_directories_results_only.csv", index=False)

# Imprimir los 12 mejores directorios
top_results = results_sorted.head(12)
print(top_results)

# Guardar los 12 mejores en un archivo CSV
top_results.to_csv(f"{num}_top_12_results_only.csv", index=False)

# Promedio por métrica por directorio
avg_per_metric = data_df.groupby(["Directory", "Metric"])["Value"].mean().reset_index()

# Guardar en CSV
avg_per_metric.to_csv(f"{num}_avg_per_metric_per_directory.csv", index=False)

# Imprimir tabla pivoteada para visualización más clara
pivot_table = avg_per_metric.pivot(index="Directory", columns="Metric", values="Value")
print(pivot_table)


# %%
import os
import pandas as pd
from sklearn.metrics import average_precision_score

# Funciones métricas
def precision(true, pred):
    TP = ((true == 1) & (pred == 1)).sum()
    FP = ((true == 0) & (pred == 1)).sum()
    return TP / (TP + FP) if (TP + FP) > 0 else 0

def recall(true, pred):
    TP = ((true == 1) & (pred == 1)).sum()
    FN = ((true == 1) & (pred == 0)).sum()
    return TP / (TP + FN) if (TP + FN) > 0 else 0

def f1(true, pred):
    prec = precision(true, pred)
    rec = recall(true, pred)
    return 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

# Ruta base
num = '110'
base_path = '/home/vvd9fd/Documents/Bilodeau Group/Codes/0.Research/PepMNet-v2.0 (copy)/results/AMP'
threshold = 0.5

# Iterar sobre subdirectorios que comiencen por "065"
for folder in sorted(os.listdir(base_path)):
    folder_path = os.path.join(base_path, folder)
    if os.path.isdir(folder_path) and folder.startswith(num):
        print(f"Procesando: {folder_path}")
        processed_dfs = []
        
        for i in range(1, 26):
            filename = os.path.join(folder_path, f"validation_prediction_{i}.xlsx")
            if not os.path.isfile(filename):
                continue
            
            df = pd.read_excel(filename)

            # Crear columna MIC
            has_targets_MIC = df[['Target_1', 'Target_2']].notnull().all(axis=1)
            df.loc[has_targets_MIC, 'MIC_gran_pocket'] = (
                (df.loc[has_targets_MIC, 'Target_1'] == 1) &
                (df.loc[has_targets_MIC, 'Target_2'] == 1)
            ).astype(int)

            df['prediction_MIC_gran_pocket'] = (
                (df['Score_1'] > threshold) &
                (df['Score_2'] > threshold)
            ).astype(int)

            # Guardar archivo procesado
            processed_file = os.path.join(folder_path, f"processed_validation_prediction_{i}.xlsx")
            df.to_excel(processed_file, index=False)
            processed_dfs.append(df)

        # Métricas por carpeta
        results = []
        for i in range(1, 26):
            filename = os.path.join(folder_path, f"processed_validation_prediction_{i}.xlsx")
            if not os.path.isfile(filename):
                continue

            df = pd.read_excel(filename)

            # --- MIC ---
            has_targets_MIC = df[['Target_1', 'Target_2']].notnull().all(axis=1)
            df_MIC = df[has_targets_MIC]

            if not df_MIC.empty:
                y_true_MIC = df_MIC['MIC_gran_pocket']
                y_pred_MIC = df_MIC['prediction_MIC_gran_pocket']
                n_MIC = len(y_true_MIC)

                precision_MIC = precision(y_true_MIC, y_pred_MIC)
                recall_MIC = recall(y_true_MIC, y_pred_MIC)
                f1_MIC = f1(y_true_MIC, y_pred_MIC)
            else:
                precision_MIC = recall_MIC = f1_MIC = float('nan')
                n_MIC = 0

            # --- Alamar ---
            has_targets_Alamar = df['Target_3'].notnull()
            df_Alamar = df[has_targets_Alamar]

            if not df_Alamar.empty:
                y_true_Alamar = df_Alamar['Target_3']
                y_pred_Alamar = (df_Alamar['Score_3'] > threshold).astype(int)
                y_score_Alamar = df_Alamar['Score_3']
                n_Alamar = len(y_true_Alamar)

                precision_Alamar = precision(y_true_Alamar, y_pred_Alamar)
                recall_Alamar = recall(y_true_Alamar, y_pred_Alamar)
                f1_Alamar = f1(y_true_Alamar, y_pred_Alamar)
                pr_auc_Alamar = average_precision_score(y_true_Alamar, y_score_Alamar)
            else:
                precision_Alamar = recall_Alamar = f1_Alamar = pr_auc_Alamar = float('nan')
                n_Alamar = 0

            # --- Combinadas ---
            n_total = n_MIC + n_Alamar
            if n_total > 0:
                combined_precision = (precision_MIC * n_MIC + precision_Alamar * n_Alamar) / n_total
                combined_recall = (recall_MIC * n_MIC + recall_Alamar * n_Alamar) / n_total
                combined_f1 = (f1_MIC * n_MIC + f1_Alamar * n_Alamar) / n_total
            else:
                combined_precision = combined_recall = combined_f1 = float('nan')

            results.append({
                'File': f'validation_prediction_{i}.xlsx',
                'MIC_Precision': precision_MIC,
                'MIC_Recall': recall_MIC,
                'MIC_F1': f1_MIC,
                'Alamar_Precision': precision_Alamar,
                'Alamar_Recall': recall_Alamar,
                'Alamar_F1': f1_Alamar,
                'Alamar_PR_AUC': pr_auc_Alamar,
                'Combined_Precision': combined_precision,
                'Combined_Recall': combined_recall,
                'Combined_F1': combined_f1
            })

        results_df = pd.DataFrame(results)
        results_df = results_df.round(4)

        # Agregar promedio y desviación estándar
        avg_metrics = results_df.drop(columns='File').mean(numeric_only=True)
        std_metrics = results_df.drop(columns='File').std(numeric_only=True)

        results_df.loc[len(results_df)] = ['Average'] + avg_metrics.tolist()
        results_df.loc[len(results_df)] = ['Std'] + std_metrics.tolist()

        # Guardar resumen
        summary_file = os.path.join(folder_path, "0_MIC_Alamar_metrics_summary.xlsx")
        results_df.to_excel(summary_file, index=False)


# Lista para guardar resumen global por directorio
global_summary = []

# Vuelve a recorrer los directorios procesados
for folder in sorted(os.listdir(base_path)):
    folder_path = os.path.join(base_path, folder)
    if os.path.isdir(folder_path) and folder.startswith(num):
        summary_file = os.path.join(folder_path, "0_MIC_Alamar_metrics_summary.xlsx")
        if not os.path.isfile(summary_file):
            continue
        
        # Leer el archivo de resumen
        df_summary = pd.read_excel(summary_file)
        avg_row = df_summary[df_summary['File'] == 'Average']
        
        if not avg_row.empty:
            precision = avg_row['Combined_Precision'].values[0]
            recall = avg_row['Combined_Recall'].values[0]
            f1 = avg_row['Combined_F1'].values[0]
            global_score = (precision + recall + f1) / 3
            
            global_summary.append({
                'Directory': folder,
                'Combined_Precision': precision,
                'Combined_Recall': recall,
                'Combined_F1': f1,
                'Global_Score': global_score
            })

# Crear DataFrame final y ordenar
global_df = pd.DataFrame(global_summary)
global_df = global_df.sort_values(by='Global_Score', ascending=False).round(4)

# Guardar Excel final
output_file = os.path.join(base_path , f"{num}_Global_Combined_Summary.xlsx")
global_df.to_excel(output_file, index=False)


# %%
import os
import pandas as pd
import glob

# Ruta base donde están los resultados
base_path = "/home/vvd9fd/Documents/Bilodeau Group/Codes/0.Research/PepMNet-v2.0 (copy)/results/AMP"
num = "241"  # Prefijo de las carpetas a procesar

# Métricas a extraer
metrics = [
    "Testing Full Precision",
    "Testing Full Recall"

]

# Buscar todos los directorios que empiezan por '228' y terminan con 3 números
dirs = glob.glob(os.path.join(base_path, f"{num}*_[0-9][0-9][0-9]"))

# Lista para guardar los resultados
data = []

for d in dirs:
    dir_name = os.path.basename(d)
    last3 = dir_name[-3:]  # Últimos 3 dígitos del nombre del directorio
    csv_path = os.path.join(d, "testing_metrics.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        metric_dict = dict(zip(df["Metric"], df["Value"]))
        row = [int(last3)]
        for m in metrics:
            row.append(metric_dict.get(m, None))
        data.append(row)
    else:
        print(f"Archivo NO encontrado: {csv_path}")

# Crear DataFrame final con columna de los 3 dígitos
result_df = pd.DataFrame(data, columns=["#Sequences Trained", *metrics])

# Ordenar de menor a mayor según #Sequences Trained
result_df = result_df.sort_values(by="#Sequences Trained", ascending=True)

# Guardar el DataFrame original
result_df.to_csv(f"metrics_summary_{num}.csv", index=False)

# Calcular promedio y desviación estándar agrupando por #Sequences Trained
grouped = result_df.groupby("#Sequences Trained").agg(['mean', 'std']).reset_index()

# Aplanar los nombres de las columnas
grouped.columns = [' '.join(col).strip() if col[1] else col[0] for col in grouped.columns.values]

# Guardar el DataFrame de promedios y std
grouped.to_csv(f"metrics_summary_{num}_avg_std.csv", index=False)


import matplotlib.pyplot as plt

# Leer el archivo de promedios y desviaciones estándar
df = pd.read_csv(f"metrics_summary_{num}_avg_std.csv")

# Graficar cada métrica con barras de error
plt.figure(figsize=(12, 7))
for metric in metrics:
    avg_col = f"{metric} mean"
    std_col = f"{metric} std"
    plt.errorbar(
        df["#Sequences Trained"], 
        df[avg_col], 
        yerr=df[std_col], 
        marker='o', 
        capsize=5, 
        label=metric
    )

plt.xlabel("#Sequences Trained", fontsize=18)
plt.ylabel("Metric Value", fontsize=18)
plt.ylim([-0.3, 1.3])
plt.title("Transfer Learning", fontsize=16)
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=20)
plt.grid(True, alpha=0.3)
plt.tick_params(axis='x', labelsize=20)
plt.tick_params(axis='y', labelsize=20)
plt.tight_layout()
plt.savefig("metrics_vs_sequences_trained.png", dpi=300)
plt.show()


#%%
import os
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score
)

# Configuración
threshold = 0.5
base_path = '/home/vvd9fd/Documents/Bilodeau Group/Codes/0.Research/PepMNet-v2.0 copy/results/AMP' # Reemplaza con tu ruta
num = '260'  # Prefijo de las carpetas a procesar
transfer_learning=True
folds = list(range(1, 26)) if transfer_learning==True else list(range(1, 6))

# Lógica de clasificación binaria
def assign_binary_classes(df):
    def determine_class(mic, alamar):
        if mic == 'Better':
            return 'Positive'
        elif pd.isna(mic):
            if alamar == 'AMP':
                return 'Positive'
            else:
                return 'Negative'
        else:  # mic is 'Same' or 'Worse'
            return 'Negative'

    df['Binary Class Target'] = df.apply(
        lambda row: determine_class(row.get('MIC Pocket'), row.get('Alamar Blue Pocket')), axis=1
    )
    df['Binary Class Prediction'] = df.apply(
        lambda row: determine_class(row.get('Prediction MIC Pocket'), row.get('Prediction Alamar Blue Pocket')), axis=1
    )
    return df


# Procesamiento por carpeta
for folder in sorted(os.listdir(base_path)):
    folder_path = os.path.join(base_path, folder)
    if os.path.isdir(folder_path) and folder.startswith(num):
        print(f"Procesando carpeta: {folder_path}")
        binary_results = []
        
        for i in folds:
            filename = os.path.join(folder_path, f"validation_prediction_full_{i}.xlsx")
            if not os.path.isfile(filename):
                continue
            
            df = pd.read_excel(filename)
            
            # --- MIC Pocket ---
            has_targets_MIC = df[['Target_1', 'Target_2']].notnull().all(axis=1)
            df.loc[has_targets_MIC, 'MIC Pocket'] = (
                (df.loc[has_targets_MIC, 'Target_1'] == 1) &
                (df.loc[has_targets_MIC, 'Target_2'] == 1)
            ).map({True: 'Better', False: 'Same'})
            
            df['Prediction MIC Pocket'] = (
                (df['Score_1'] > threshold) & (df['Score_2'] > threshold)
            ).map({True: 'Better', False: 'Same'})
            
            # --- Alamar Blue Pocket ---
            has_targets_Alamar = df['Target_3'].notnull()
            df.loc[has_targets_Alamar, 'Alamar Blue Pocket'] = df.loc[has_targets_Alamar, 'Target_3'].map({1: 'AMP', 0: 'nonAMP'})
            df['Prediction Alamar Blue Pocket'] = df['Score_3'].map(lambda x: 'AMP' if x > threshold else 'nonAMP')
            
            # --- Asignar clases binarias con tu lógica personalizada
            df = assign_binary_classes(df)
            
            # Guardar archivo procesado
            df.to_excel(os.path.join(folder_path, f"processed_binary_prediction_{i}.xlsx"), index=False)
            
            # Calcular métricas binarias
            df_bin = df[['Binary Class Target', 'Binary Class Prediction']].dropna()
            if df_bin.empty:
                acc_bin = prec_bin = rec_bin = f1_bin = float('nan')
            else:
                y_true_bin = df_bin['Binary Class Target'].map({'Negative': 0, 'Positive': 1})
                y_pred_bin = df_bin['Binary Class Prediction'].map({'Negative': 0, 'Positive': 1})
                
                acc_bin = accuracy_score(y_true_bin, y_pred_bin)
                prec_bin = precision_score(y_true_bin, y_pred_bin, zero_division=0)
                rec_bin = recall_score(y_true_bin, y_pred_bin, zero_division=0)
                f1_bin = f1_score(y_true_bin, y_pred_bin, zero_division=0)
            
            
            binary_results.append({
                'File': f'validation_prediction_{i}.xlsx',
                'Binary_Accuracy': acc_bin,
                'Binary_Precision': prec_bin,
                'Binary_Recall': rec_bin,
                'Binary_F1': f1_bin
            })
        
        # --- Guardar resumen con fila de promedio
        df_summary = pd.DataFrame(binary_results)
        
        avg_metrics = df_summary[['Binary_Accuracy', 'Binary_Precision', 'Binary_Recall', 'Binary_F1']].mean()
        avg_row = {
            'File': 'AVERAGE',
            'Binary_Accuracy': avg_metrics['Binary_Accuracy'],
            'Binary_Precision': avg_metrics['Binary_Precision'],
            'Binary_Recall': avg_metrics['Binary_Recall'],
            'Binary_F1': avg_metrics['Binary_F1']
        }
        df_summary = pd.concat([df_summary, pd.DataFrame([avg_row])], ignore_index=True)
        
        df_summary.to_excel(os.path.join(folder_path, 'binary_classification_summary.xlsx'), index=False)

# Lista para guardar resumen global por directorio
global_summary = []

# Recorrer las carpetas
for folder in sorted(os.listdir(base_path)):
    folder_path = os.path.join(base_path, folder)
    if os.path.isdir(folder_path) and folder.startswith(num):
        summary_file = os.path.join(folder_path, "binary_classification_summary.xlsx")
        if not os.path.isfile(summary_file):
            continue
        
        # Leer el archivo
        df_summary = pd.read_excel(summary_file)
        avg_row = df_summary[df_summary['File'] == 'AVERAGE']
        
        if not avg_row.empty:
            precision = avg_row['Binary_Precision'].values[0]
            recall = avg_row['Binary_Recall'].values[0]
            f1 = avg_row['Binary_F1'].values[0]
            accuracy = avg_row['Binary_Accuracy'].values[0]
            global_score = (precision + recall + f1) / 3
            
            global_summary.append({
                                    'Directory': folder,
                                    'Binary_Accuracy': accuracy,
                                    'Binary_Precision': precision,
                                    'Binary_Recall': recall,
                                    'Binary_F1': f1,
                                    'Global_Score': global_score
                                })

# Crear DataFrame global
global_df = pd.DataFrame(global_summary)

# Ordenar y redondear
global_df = global_df.sort_values(by='Global_Score', ascending=False).round(4)

# Guardar archivo final
output_file = os.path.join(base_path, f"{num}_{threshold}_Global_Binary_Summary.xlsx")
global_df.to_excel(output_file, index=False)


# %%
import pandas as pd
from collections import Counter

csv_files = [
    "259_0.5_Global_Binary_Summary.xlsx",
    "259_0.6_Global_Binary_Summary.xlsx",
    "259_0.7_Global_Binary_Summary.xlsx",
    "259_0.8_Global_Binary_Summary.xlsx",
    "259_0.9_Global_Binary_Summary.xlsx"
]

K = 10  # cambia a 5, 10, 15, etc.

top_k_counter = Counter()

for path in csv_files:
    df = pd.read_excel(path)

    first_col = df.columns[0]
    last_col = df.columns[-1]

    # Ordenar por la última columna (descendente)
    df_sorted = df.sort_values(last_col, ascending=False)

    # Tomar el top-K
    top_k_values = df_sorted[first_col].head(K).tolist()

    # Acumular cuántas veces aparece cada valor en los top-K
    top_k_counter.update(top_k_values)

# Encontrar los valores más consistentes en el top-K
most_common = top_k_counter.most_common()

print("Aparición total dentro del top-K en los 5 CSV:")
for val, count in most_common:
    print(f"{val}: {count} veces")

# El más consistente
best_value, total_count = most_common[0]
print("\nValor más consistente en el top-K:", best_value)
print("Apareció en top-K un total de:", total_count, "veces")

# %%
