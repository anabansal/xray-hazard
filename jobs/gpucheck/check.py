import subprocess, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
    x = torch.randn(4096, 4096, device="cuda"); print("matmul ok", (x @ x).sum().item() != 0)
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
