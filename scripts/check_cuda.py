"""Run an offline GPU training and vision smoke test without model downloads."""

import torch
import torchvision
from torchvision.ops import nms


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and PyTorch build.")

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    layer = torch.nn.Conv2d(3, 8, kernel_size=3).to(device)
    inputs = torch.randn(4, 3, 128, 128, device=device)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
    initial = layer.weight.detach().clone()

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = layer(inputs)
    loss = output.float().square().mean()
    loss.backward()
    optimizer.step()

    if not torch.isfinite(loss) or not torch.isfinite(layer.weight).all():
        raise SystemExit("Non-finite loss or parameters.")
    if torch.equal(initial, layer.weight):
        raise SystemExit("The optimizer did not update the CUDA parameters.")

    boxes = torch.tensor([[0, 0, 20, 20], [1, 1, 21, 21]], device=device, dtype=torch.float32)
    scores = torch.tensor([0.9, 0.7], device=device)
    if nms(boxes, scores, 0.5).tolist() != [0]:
        raise SystemExit("Unexpected torchvision CUDA NMS result.")
    torch.cuda.synchronize()
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}")
    print(f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
    print(f"PASS: {output.dtype} convolution, gradient update and CUDA NMS")


if __name__ == "__main__":
    main()
