import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

def evaluating_predictions(df):
    # Crear una máscara para las filas que tienen información de los Targets (no nulas)
    has_targets_MIC = df[['Target_1', 'Target_2']].notnull().all(axis=1)
    has_targets_Alamar = df[['Target_3']].notnull().all(axis=1)
    
    # MIC
    df.loc[has_targets_MIC, 'MIC Pocket'] = df.loc[has_targets_MIC].apply(
        lambda row: 'Worse' if row['Target_1'] == 0 and row['Target_2'] == 0 else
                    'Same' if (row['Target_1'] == 1 and row['Target_2'] == 0) or (row['Target_1'] == 0 and row['Target_2'] == 1) else
                    'Better',
        axis=1
    )
    
    df['Prediction MIC Pocket'] = df.apply(
        lambda row: 'Worse' if row['Prediction_1'] == 0 and row['Prediction_2'] == 0 else
                    'Same' if (row['Prediction_1'] == 1 and row['Prediction_2'] == 0) or (row['Prediction_1'] == 0 and row['Prediction_2'] == 1) else
                    'Better',
        axis=1
    )
    #  Alamar Blue
    df.loc[has_targets_Alamar, 'Almar Blue Pocket'] = df.loc[has_targets_Alamar, 'Target_3'].apply(lambda x: 'nonAMP' if x == 0 else 'AMP')
    df['Prediction Almar Blue Pocket'] = df['Prediction_3'].apply(lambda x: 'nonAMP' if x == 0 else 'AMP')
    
    return df


def evaluate_and_save_confusion_matrices(df, tipo, result_directory, i):
    # Filtrar las filas con información válida para cada conjunto de targets
    has_targets_MIC = df[['Target_1', 'Target_2']].notnull().all(axis=1)
    has_targets_Alamar = df[['Target_3']].notnull().all(axis=1)
    
    # Filtrar datos para MIC Pocket
    mic_data = df.loc[has_targets_MIC, ['MIC Pocket', 'Prediction MIC Pocket']]
    mic_true = mic_data['MIC Pocket']
    mic_pred = mic_data['Prediction MIC Pocket']
    
    # Filtrar datos para Alamar Blue Pocket
    alamar_data = df.loc[has_targets_Alamar, ['Almar Blue Pocket', 'Prediction Almar Blue Pocket']]
    alamar_true = alamar_data['Almar Blue Pocket']
    alamar_pred = alamar_data['Prediction Almar Blue Pocket']
    
    # Generar la matriz de confusión 
    mic_conf_matrix = confusion_matrix(mic_true, mic_pred, labels=['Worse', 'Same', 'Better'])
    alamar_conf_matrix = confusion_matrix(alamar_true, alamar_pred, labels=['nonAMP', 'AMP'])
    
    # Imprimir los reportes
    mic_class_report = classification_report(mic_true, mic_pred, target_names=['Worse', 'Same', 'Better'], output_dict=True, zero_division=0)
    alamar_class_report = classification_report(alamar_true, alamar_pred, target_names=['nonAMP', 'AMP'], output_dict=True, zero_division=0)
    #print("Classification Report for MIC Pocket:")
    #print(mic_class_report)
    #print("Classification Report for Alamar Blue Pocket:")
    #print(alamar_class_report)
    
    # MIC Pockets
    plt.figure(figsize=(8, 6))
    plt.imshow(mic_conf_matrix, interpolation='nearest', cmap='Blues')
    plt.title(f'MIC Pocket Confusion Matrix (Fold {i}) - {tipo[0].upper() + tipo[1:]}', size=18) 
    plt.colorbar()
    tick_marks = range(len(['Worse', 'Same', 'Better']))
    plt.xticks(tick_marks, ['Worse', 'Same', 'Better'], rotation=0, size= 20)
    plt.yticks(tick_marks, ['Worse', 'Same', 'Better'], size=20)
    
    for j in range(mic_conf_matrix.shape[0]):
        for k in range(mic_conf_matrix.shape[1]):
            plt.text(k, j, mic_conf_matrix[j, k], ha='center', va='center', color='black', size=24)
    
    plt.xlabel('Predicted', size=24)
    plt.ylabel('True', size=24)
    plt.tight_layout()
    plt.savefig(f'{result_directory}/{tipo}_mic_conf_matrix_{i}.png', format="png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    
    # Alamar Blue Pocket
    plt.figure(figsize=(8, 6))
    plt.imshow(alamar_conf_matrix, interpolation='nearest', cmap='Greens')
    plt.title(f'Alamar Blue Pocket Confusion Matrix (Fold {i})- {tipo[0].upper() + tipo[1:]}', size=18)
    plt.colorbar()
    tick_marks = range(len(['nonAMP', 'AMP']))
    plt.xticks(tick_marks, ['nonAMP', 'AMP'], rotation=0, size=20)
    plt.yticks(tick_marks, ['nonAMP', 'AMP'], size=20)
    
    for j in range(alamar_conf_matrix.shape[0]):
        for k in range(alamar_conf_matrix.shape[1]):
            plt.text(k, j, alamar_conf_matrix[j, k], ha='center', va='center', color='black', size=24)
    
    plt.xlabel('Predicted',size=24)
    plt.ylabel('True', size=24)
    plt.tight_layout()
    plt.savefig(f'{result_directory}/{tipo}_alamar_conf_matrix_{i}.png', format="png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    
    return mic_conf_matrix, alamar_conf_matrix, mic_class_report, alamar_class_report

def extract_metrics_from_class_report(class_report):
    """
    Extrae las métricas (precision, recall, f1-score, accuracy) de un reporte de clasificación.
    
    :param class_report: Diccionario del reporte de clasificación generado por classification_report.
    
    :return: Diccionario con las métricas extraídas.
    """
    metrics = {
        'accuracy': class_report['accuracy'],  # Exactitud general
        'avg_precision': class_report['macro avg']['precision'],  # Precisión promedio
        'avg_recall': class_report['macro avg']['recall'],  # Recall promedio
        'avg_f1_score': class_report['macro avg']['f1-score'],  # F1-score promedio
            }

    # Agregar métricas por clase
    for label, metrics_dict in class_report.items():
        if label not in ['accuracy', 'macro avg', 'weighted avg']:  # Excluir promedios y exactitud
            metrics[f'{label}_precision'] = metrics_dict.get('precision', None)
            metrics[f'{label}_recall'] = metrics_dict.get('recall', None)
            metrics[f'{label}_f1_score'] = metrics_dict.get('f1-score', None)

    return metrics

def print_metrics(metrics, decimals=4):
    for category, values in metrics.items():
        if isinstance(values, dict):  # Para cada categoría (e.g., 'Worse', 'Same', etc.)
            print(f"\n{category}:")
            for metric, value in values.items():
                print(f"  {metric}: {round(value, decimals)}")
        else:  # Para las métricas generales como 'accuracy', 'macro avg', etc.
            print(f"{category}: {round(values, decimals)}")