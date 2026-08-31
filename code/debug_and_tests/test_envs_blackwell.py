import os
import subprocess

envs = [
    "/home/ofir/miniconda3/bin/python",
    "/home/ofir/.local/share/mamba/envs/env_ants/bin/python",
    "/home/ofir/.local/share/mamba/envs/nichmapr_env/bin/python",
    "/home/ofir/.local/share/mamba/envs/pymc_env/bin/python",
    "/home/ofir/miniconda3/envs/computer_vision/bin/python",
    "/home/ofir/miniconda3/envs/megadetector_new_server/bin/python",
    "/home/ofir/miniconda3/envs/microclimate_gpu/bin/python",
    "/home/ofir/miniconda3/envs/pymc_env_jax/bin/python",
    "/home/ofir/miniconda3/envs/qt5/bin/python",
    "/home/ofir/miniconda3/envs/sam/bin/python",
    "/home/ofir/miniconda3/envs/sani/bin/python",
    "/home/ofir/miniconda3/envs/whisper/bin/python",
]

for py in envs:
    if not os.path.exists(py):
        continue
    cmd = [py, "-c", "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}'); x = torch.ones(10).cuda(); print(x.sum().item())"]
    env_vars = os.environ.copy()
    env_vars["CUDA_VISIBLE_DEVICES"] = "0"
    res = subprocess.run(cmd, env=env_vars, capture_output=True, text=True)
    env_name = py.split("/")[-3] if "envs" in py else "base"
    if res.returncode == 0 and "10.0" in res.stdout:
        print(f"✅ SUCCESS: {env_name} ({py}) works with Blackwell GPU 0!")
    else:
        err = res.stderr.splitlines()[-1] if res.stderr else "No torch or error"
        print(f"❌ FAILED: {env_name} - {err[:100]}")
