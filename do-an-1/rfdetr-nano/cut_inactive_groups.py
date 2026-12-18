"""Remove inactive RF-DETR inference query groups.

Verified against the v7 five-class model in PyTorch eval mode.
On 300 validation images both pred_boxes and pred_logits were bitwise equal.
This transformation is for an inference model.
"""
import torch


def cut_groups(core):
    assert core.group_detr == 13 and core.num_queries == 300
    removed = []
    for name in ("query_feat", "refpoint_embed"):
        old = getattr(core, name)
        assert old.num_embeddings == 3900
        new = torch.nn.Embedding.from_pretrained(
            old.weight[:300].detach().clone(), freeze=False
        )
        setattr(core, name, new)
        removed.append(name)

    transformer = core.transformer
    for name in (
        "enc_output",
        "enc_output_norm",
        "enc_out_class_embed",
        "enc_out_bbox_embed",
    ):
        old = getattr(transformer, name)
        assert len(old) == 13
        setattr(transformer, name, torch.nn.ModuleList([old[0]]))
        removed.append("transformer." + name)

    modules = []
    for name, module in core.named_modules():
        if hasattr(module, "group_detr"):
            assert module.group_detr == 13
            module.group_detr = 1
            modules.append(name)
    return removed, modules
