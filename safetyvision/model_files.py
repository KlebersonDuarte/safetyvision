"""Shared path and SHA-256 pins for the runtime and standard-library installer."""

CATALOG = {
    "yolo26s-ppe": (
        "runs/tuning-02/pair/yolo26s/fit/weights/best.pt",
        "a603ef53c398f669059caaee87c6bc902fc09e2252477de5837e139baeb4311c",
        "ppe",
    ),
    "yolo26n-ppe": (
        "runs/tuning-02/pair/yolo26n/fit/weights/best.pt",
        "afba5872472b4fb04f1b3f9c461563b498f91476e290e97280a2f30e79d48974",
        "ppe",
    ),
    "yolo26n-coco": (
        "weights/yolo26n.pt",
        "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
        "person_only",
    ),
}


PPE = "yolo26s-ppe"
ONNX_PATH = "runs/onnx-02/ppe.onnx"
ONNX_DIGEST = "a87690e7119e345d39bc63a81a7d4b1c1fd3c440acb63d424b18415c19b8c0fd"
