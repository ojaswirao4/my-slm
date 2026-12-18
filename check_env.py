import torch, numpy, datasets, tokenizers, tiktoken
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
x = torch.randn(4, 8)
print("matmul ok:", (x @ x.T).shape)
enc = tiktoken.get_encoding("gpt2")
print("gpt2 tokens:", enc.encode("Once upon a time"))
