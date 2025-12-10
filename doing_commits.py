#%%
import subprocess
import math

def run(cmd):
    print(f"→ {cmd}")
    return subprocess.check_output(cmd, shell=True).decode().strip()

# Obtener lista de archivos modificados o sin trackear
status = run("git status --porcelain").splitlines()
files = [line[2:] for line in status if line]

if not files:
    print("No hay archivos para commitear.")
    exit()

batch_size = 2
num_batches = math.ceil(len(files) / batch_size)

print(f"Total archivos: {len(files)}")
print(f"Haciendo commits + pushes en {num_batches} batches...\n")

for i in range(num_batches):
    batch_files = files[i*batch_size : (i+1)*batch_size]

    # FIX: quitar comillas — importante
    run("git add " + " ".join(batch_files))

    part_number = 101 + i + 1
    commit_msg = f"adding results part {part_number}"
    run(f'git commit -m "{commit_msg}"')

    run("git push")
    print(f"✔ Batch {part_number} OK\n")

print("\n🎉 Listo!")



# %%
