"""Run a delivered five-class RF-DETR Nano checkpoint on one image."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from rfdetr import RFDETRNano
from torchvision.ops import box_iou
from torchvision.transforms import functional as F


CLASSES = ["person", "car", "motorcycle", "tv", "cell phone"]


def select(boxes, logits, flipped=False):
    scores, index = logits[:, :5].sigmoid().flatten().topk(300)
    classes = index % 5
    x, y, w, h = boxes[index // 5].unbind(-1)
    if flipped:
        x = 1 - x
    return torch.stack((x - w / 2, y - h / 2, x + w / 2, y + h / 2), dim=-1), scores, classes


def refine(original, flipped):
    boxes, scores, classes = original
    other, other_scores, other_classes = flipped
    overlaps = box_iou(boxes, other).masked_fill(classes[:, None] != other_classes[None, :], -1)
    best, index = overlaps.max(1)
    averaged = (boxes * scores[:, None] + other[index] * other_scores[index, None])
    averaged = averaged / (scores + other_scores[index]).clamp_min(1e-12)[:, None]
    return torch.where((best >= 0.55)[:, None], averaged, boxes), scores, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted V7 or V9 five-class checkpoint")
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--flip-refine", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    api = RFDETRNano.from_checkpoint(str(args.checkpoint), trust_checkpoint=True, device="cpu")
    if api.class_names != CLASSES:
        raise ValueError("Checkpoint does not match the project class order")
    model = api.model.model.to(args.device).float().eval()
    use_bf16 = args.precision == "bf16"
    if use_bf16 and torch.device(args.device).type != "cuda":
        parser.error("The benchmarked BF16 setting requires CUDA")
    with Image.open(args.image) as opened:
        width, height = opened.size
        tensor = F.to_tensor(opened.convert("RGB"))
    tensor = F.resize(tensor, [384, 384], antialias=False)
    tensor = F.normalize(tensor, api.means, api.stds).to(args.device)

    with torch.inference_mode():
        batch = torch.stack((tensor, tensor.flip(-1))) if args.flip_refine else tensor[None]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            output = model(batch)
        boxes, logits = output["pred_boxes"].float(), output["pred_logits"].float()
        predictions = select(boxes[0], logits[0])
        if args.flip_refine:
            mirrored = select(boxes[1], logits[1], flipped=True)
            predictions = refine(predictions, mirrored)
        boxes, scores, classes = predictions
        corners = boxes[:, :2]
        sizes = (boxes[:, 2:] - corners).clamp_min(0)
        scale = boxes.new_tensor([width, height, width, height])
        rows = [
            {"class": CLASSES[label], "confidence": score, "bbox_xywh_pixels": box}
            for box, score, label in zip(
                (torch.cat((corners, sizes), dim=1) * scale).tolist(), scores.tolist(), classes.tolist()
            )
            if score >= args.threshold
        ]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
