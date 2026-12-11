import torch


N = 8192
N_WARMUP = 10
N_ITERS = 20

assert torch.cuda.is_available(), "CUDA gpu not found"
device = "cuda"
print("GPU: ", torch.cuda.get_device_name(0))
print("torch: ", torch.__version__)

# ---- make the matrices (outside the timer) ----
# bf16 = 2 bytes per number, so each matrix is 8192*8192*2 = 128 MiB
a = torch.randn(N, N, dtype=torch.bfloat16, device= device)
b = torch.randn(N, N, dtype=torch.bfloat16, device= device)

#warmup
for _ in range(N_WARMUP):
    c = a @ b
torch.cuda.synchronize() #wait till warmup is done

#timed part
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
for _ in range(N_ITERS):
    c = a @ b
end.record()

torch.cuda.synchronize() #wait until all copies are done

#elapsed time 
total_seconds = start.elapsed_time(end) / 1000 #elapsed time in seconds
seconds = total_seconds / N_ITERS

#tflops

flops = 2 * N**3
tflops = flops / seconds / 1e12


print(f"time per matmul : {seconds * 1000:.2f} ms")
print(f"speed: {tflops:.1f} TFLOPS")
      