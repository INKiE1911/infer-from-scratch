import torch 


SIZE_BYTES = 1 << 30 #1 GiB = 2^30 bytes
N_COPIES = 50 #number of timed copies
N_WARMUP = 10   #number of warmup copies, do first and do not time them
SPEC_GBPS = 384 #spec bandwidth of the gpu in GB/s


assert torch.cuda.is_available(), "CUDA is not available"
device = "cuda"
print("GPU: ", torch.cuda.get_device_name(0))
print("torch:", torch.__version__)

dtype = torch.float32
n_elems = SIZE_BYTES // torch.tensor([], dtype=dtype).element_size() #number of elements in 1 GiB

src = torch.empty(n_elems, dtype=dtype, device=device)
dst = torch.empty_like(src) 

src.normal_() #fill src with something so that mem is allocated

real_bytes = src.numel() * src.element_size() #real number of bytes allocated
assert real_bytes == SIZE_BYTES, real_bytes 

#warmup
for _ in range(N_WARMUP):
    dst.copy_(src)
torch.cuda.synchronize() #wait until warmup is fully done


#timed part
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
for _ in range(N_COPIES):
    dst.copy_(src) #reads 1GiB from src and writes 1GiB to dst
end.record()

torch.cuda.synchronize() #wait until all copies are done

seconds = start.elapsed_time(end) / 1000 #elapsed time in seconds

#compute bandwidth in GB/s
total_bytes = 2 * real_bytes * N_COPIES
gbps = total_bytes / seconds / 1e9 #decimal gb to match the spec

print(f"time        : {seconds:.4f} s for {N_COPIES} copies")
print(f"bandwidth   : {gbps:.1f} GB/s")
print(f"% of spec   : {gbps / SPEC_GBPS * 100:.1f} %  (spec = {SPEC_GBPS} GB/s)") 