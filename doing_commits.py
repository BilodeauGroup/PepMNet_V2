#%%
import subprocess
import math
import os

MAX_SIZE = 100 * 1024 * 1024  # 100 MB

def run(cmd):
    print(f"→ {cmd}")
    return subprocess.check_output(cmd, shell=True).decode().strip()

# Obtener lista de archivos modificados o sin trackear
status = run("git status --porcelain").splitlines()
# Quitar espacios al inicio y final de cada archivo
files = [line[2:].strip() for line in status if line]

# Filtrar archivos demasiado grandes y archivos ignorados por git
filtered_files = []
for f in files:
    # Ignorar archivos > 100 MB
    if os.path.isfile(f) and os.path.getsize(f) > MAX_SIZE:
        print(f"⚠ Ignorado (muy grande): {f}")
        continue
    # Ignorar archivos que git ya ignora
    try:
        ignored = run(f"git check-ignore {f}")
        if ignored:
            print(f"⚠ Ignorado (.gitignore): {f}")
            continue
    except subprocess.CalledProcessError:
        # No está en gitignore
        pass
    filtered_files.append(f)

if not filtered_files:
    print("No hay archivos para commitear después de filtrar archivos grandes o ignorados.")
    exit()

batch_size = 100
num_batches = math.ceil(len(filtered_files) / batch_size)

print(f"Total archivos a commitear: {len(filtered_files)}")
print(f"Haciendo commits + pushes en {num_batches} batches...\n")

for i in range(num_batches):
    batch_files = filtered_files[i*batch_size : (i+1)*batch_size]

    # Agregar archivos (maneja nombres con espacios)
    run("git add " + " ".join(f'"{f}"' for f in batch_files))

    part_number = 101 + i + 1
    commit_msg = f"adding results part {part_number}"
    try:
        run(f'git commit -m "{commit_msg}"')
    except subprocess.CalledProcessError:
        print(f"⚠ No se pudo commitear batch {part_number}, quizá no había cambios.")
        continue

    run("git push")
    print(f"✔ Batch {part_number} OK\n")

print("\n🎉 Listo!")
# %%
