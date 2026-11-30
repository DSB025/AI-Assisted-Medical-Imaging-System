import torch

print("=" * 45)
print("PYTORCH GPU VERIFICATION")
print("=" * 45)

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("GPU Name:", torch.cuda.get_device_name(0))

    print("CUDA Version:", torch.version.cuda)

    print(
        "GPU Memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2
        ),
        "GB"
    )

    device = torch.device("cuda")

    x = torch.rand(1000, 1000, device=device)
    y = torch.rand(1000, 1000, device=device)

    result = torch.matmul(x, y)

    print("Matrix Multiplication:", result.shape)

    print("GPU TEST PASSED!")

else:
    print("GPU NOT DETECTED!")
    print("Check NVIDIA drivers and PyTorch installation.")