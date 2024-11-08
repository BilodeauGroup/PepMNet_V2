#%%
import torch
import matplotlib.pyplot as plt
import numpy as np
import os

# Lista de nombres de archivos de pesos
model_paths = [
    "weights/RT/a1/atlantis_silica_best_model_weights.pth",
    "weights/RT/a1/hela_mod3_best_model_weights.pth",
    "weights/RT/a1/luna_hilic_best_model_weights.pth",
    "weights/RT/a1/luna_silica_best_model_weights.pth",
    "weights/RT/a1/misc_dia_best_model_weights.pth",
    "weights/RT/a1/scx_best_model_weights.pth",
    "weights/RT/a1/xbridge_amide_best_model_weights.pth",
    "weights/RT/a1/yeast_unmod_best_model_weights.pth",
]

# Función para extraer el nombre del modelo a partir del path
def extract_model_name(path):
    # Extraer el nombre del archivo sin la extensión
    filename = os.path.basename(path)
    # Encontrar la parte del nombre antes de "_best"
    model_name = filename.split('_best')[0]
    return model_name

# Función para cargar pesos y sesgos de un modelo
def load_weights_and_biases(model_path):
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    weights = {}
    biases = {}

    for name, param in state_dict.items():
        if "weight" in name:
            weights[name] = param.numpy()
        elif "bias" in name:
            biases[name] = param.numpy()

    return weights, biases

# Cargar pesos y sesgos de todos los modelos
models_weights = []
models_biases = []
model_names = []  # Lista para guardar los nombres de los modelos

for path in model_paths:
    weights, biases = load_weights_and_biases(path)
    models_weights.append(weights)
    models_biases.append(biases)
    model_names.append(extract_model_name(path))  # Extraer el nombre del modelo

# Visualización de pesos y sesgos con el modelo promediado
def plot_comparison(models_params, param_type="weights"):
    layers = set()
    # Obtener nombres de capas de todos los modelos
    for params in models_params:
        layers.update(params.keys())
    layers = sorted(layers)

    # Crear subplots para cada capa
    fig, axes = plt.subplots(len(layers), 1, figsize=(10, 5 * len(layers)))
    if len(layers) == 1:
        axes = [axes]  # Asegurar que axes sea una lista si solo hay un subplot

    for ax, layer in zip(axes, layers):
        values = [params.get(layer) for params in models_params]
        # Filtrar valores nulos (si alguna capa no está en todos los modelos)
        values = [v for v in values if v is not None]
        ax.boxplot([v.flatten() for v in values], labels=model_names)  # Usar los nombres de los modelos

        ax.set_title(f"{param_type.capitalize()} comparison for layer: {layer}")
        ax.set_ylabel(f"{param_type.capitalize()} values")

    plt.tight_layout()
    plt.show()

# Visualizar pesos con el modelo promediado
plot_comparison(models_weights, param_type="weights")

# Visualizar sesgos con el modelo promediado
plot_comparison(models_biases, param_type="biases")

# %%
import torch
import matplotlib.pyplot as plt
import numpy as np

# Lista de nombres de archivos de pesos
model_paths = [
                "weights/AMP/004_model_just_ld_features_full/best_model_weights_fold_1.pth",
                "weights/AMP/004_model_just_ld_features_full/best_model_weights_fold_2.pth",
                "weights/AMP/004_model_just_ld_features_full/best_model_weights_fold_3.pth",
                "weights/AMP/004_model_just_ld_features_full/best_model_weights_fold_4.pth",
                "weights/AMP/004_model_just_ld_features_full/best_model_weights_fold_5.pth"
                ]

""" model_paths = [
                "weights/AMP/011/best_model_weights_1.pth",
                "weights/AMP/011/best_model_weights_2.pth",
                "weights/AMP/011/best_model_weights_3.pth",
                "weights/AMP/011/best_model_weights_4.pth",
                "weights/AMP/011/best_model_weights_5.pth",
                "weights/AMP/011/best_model_weights_6.pth",
                "weights/AMP/011/best_model_weights_7.pth",
                "weights/AMP/011/best_model_weights_8.pth",
                "weights/AMP/011/best_model_weights_9.pth",
                "weights/AMP/011/best_model_weights_10.pth",
                "weights/AMP/011/best_model_weights_11.pth",
                "weights/AMP/011/best_model_weights_12.pth",
                "weights/AMP/011/best_model_weights_13.pth",
                "weights/AMP/011/best_model_weights_14.pth",
                "weights/AMP/011/best_model_weights_15.pth",
                "weights/AMP/011/best_model_weights_16.pth",
                "weights/AMP/011/best_model_weights_17.pth",
                "weights/AMP/011/best_model_weights_18.pth",
                "weights/AMP/011/best_model_weights_19.pth",
                "weights/AMP/011/best_model_weights_20.pth",
                "weights/AMP/011/best_model_weights_21.pth",
                "weights/AMP/011/best_model_weights_22.pth",
                "weights/AMP/011/best_model_weights_23.pth",
                "weights/AMP/011/best_model_weights_24.pth",
                "weights/AMP/011/best_model_weights_25.pth"
                ]
 """

# Función para cargar pesos y sesgos de un modelo
def load_weights_and_biases(model_path):
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    weights = {}
    biases = {}

    for name, param in state_dict.items():
        if "weight" in name:
            weights[name] = param.numpy()
        elif "bias" in name:
            biases[name] = param.numpy()

    return weights, biases

# Cargar pesos y sesgos de todos los modelos
models_weights = []
models_biases = []

for path in model_paths:
    weights, biases = load_weights_and_biases(path)
    models_weights.append(weights)
    models_biases.append(biases)


# Visualización de pesos y sesgos con el modelo promediado
def plot_comparison(models_params, param_type="weights"):
    layers = set()
    # Obtener nombres de capas de todos los modelos
    for params in models_params:
        layers.update(params.keys())
    layers = sorted(layers)

    # Crear subplots para cada capa
    fig, axes = plt.subplots(len(layers), 1, figsize=(10, 5 * len(layers)))
    if len(layers) == 1:
        axes = [axes]  # Asegurar que axes sea una lista si solo hay un subplot

    for ax, layer in zip(axes, layers):
        values = [params.get(layer) for params in models_params]
        # Filtrar valores nulos (si alguna capa no está en todos los modelos)
        values = [v for v in values if v is not None]
        flattened_values = [v.flatten() for v in values]
        ax.boxplot(flattened_values, labels=[f'Model {i+1}' for i in range(len(values))])

        # Calcular y agregar etiquetas de promedio y desviación estándar debajo del eje x
        for i, v in enumerate(flattened_values):
            avg = np.mean(v)
            std_dev = np.std(v)
            ax.text(i + 1, -0.08, f'Avg: {avg:.4f}\nSD: {std_dev:.4f}', 
                    ha='center', va='top', fontsize=10, color='blue', transform=ax.get_xaxis_transform())

        ax.set_title(f"{param_type.capitalize()} comparison for layer: {layer}")
        ax.set_ylabel(f"{param_type.capitalize()} values")

    plt.tight_layout()
    plt.show()

# Visualizar pesos con el modelo promediado
plot_comparison(models_weights, param_type="weights")

# Visualizar sesgos con el modelo promediado
plot_comparison(models_biases, param_type="biases")



# %%

import torch
import matplotlib.pyplot as plt
import numpy as np

# Lista de nombres de archivos de pesos
model_paths = [
                "weights/AMP/011/best_model_weights_1.pth",
                "weights/AMP/011/best_model_weights_2.pth",
                "weights/AMP/011/best_model_weights_3.pth",
                "weights/AMP/011/best_model_weights_4.pth",
                "weights/AMP/011/best_model_weights_5.pth",
                "weights/AMP/011/best_model_weights_6.pth",
                "weights/AMP/011/best_model_weights_7.pth",
                "weights/AMP/011/best_model_weights_8.pth",
                "weights/AMP/011/best_model_weights_9.pth",
                "weights/AMP/011/best_model_weights_10.pth",
                "weights/AMP/011/best_model_weights_11.pth",
                "weights/AMP/011/best_model_weights_12.pth",
                "weights/AMP/011/best_model_weights_13.pth",
                "weights/AMP/011/best_model_weights_14.pth",
                "weights/AMP/011/best_model_weights_15.pth",
                "weights/AMP/011/best_model_weights_16.pth",
                "weights/AMP/011/best_model_weights_17.pth",
                "weights/AMP/011/best_model_weights_18.pth",
                "weights/AMP/011/best_model_weights_19.pth",
                "weights/AMP/011/best_model_weights_20.pth",
                "weights/AMP/011/best_model_weights_21.pth",
                "weights/AMP/011/best_model_weights_22.pth",
                "weights/AMP/011/best_model_weights_23.pth",
                "weights/AMP/011/best_model_weights_24.pth",
                "weights/AMP/011/best_model_weights_25.pth"
                ]


# Función para cargar pesos y sesgos de un modelo
def load_weights_and_biases(model_path):
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    weights = {}
    biases = {}

    for name, param in state_dict.items():
        if "weight" in name:
            weights[name] = param.numpy()
        elif "bias" in name:
            biases[name] = param.numpy()

    return weights, biases

# Cargar pesos y sesgos de todos los modelos
models_weights = []
models_biases = []

for path in model_paths:
    weights, biases = load_weights_and_biases(path)
    models_weights.append(weights)
    models_biases.append(biases)

# Visualización de pesos y sesgos como gráficos de barras con barras de error, una figura por capa
def plot_individual_bar_with_error(models_params, param_type="weights"):
    layers = set()
    # Obtener nombres de capas de todos los modelos
    for params in models_params:
        layers.update(params.keys())
    layers = sorted(layers)

    for layer in layers:
        values = [params.get(layer) for params in models_params]
        # Filtrar valores nulos (si alguna capa no está en todos los modelos)
        values = [v for v in values if v is not None]
        flattened_values = [v.flatten() for v in values]
        
        # Calcular media y desviación estándar
        means = [np.mean(v) for v in flattened_values]
        stds = [np.std(v) for v in flattened_values]
        
        # Crear figura para cada capa
        plt.figure(figsize=(20, 6))
        plt.bar(range(len(means)), means, yerr=stds, capsize=5, alpha=0.7)
        plt.xticks(range(len(means)), [f'Model {i+1}' for i in range(len(means))])

        plt.title(f"{param_type.capitalize()} Comparison for Layer: {layer}")
        plt.ylabel(f"{param_type.capitalize()} values (mean ± std)")
        plt.xlabel("Models")
        
        plt.tight_layout()
        plt.show()

# Visualizar pesos con barras de error, una figura por capa
plot_individual_bar_with_error(models_weights, param_type="weights")

# Visualizar sesgos con barras de error, una figura por capa
plot_individual_bar_with_error(models_biases, param_type="biases")


# %%
