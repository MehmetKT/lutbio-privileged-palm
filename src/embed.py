"""Frozen-encoder embeddings for LUTBIO image modalities."""
import numpy as np, torch, timm
from PIL import Image
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_encoder(name="vit_base_patch14_dinov2.lvd142m", device="cuda", size=224):
    # img_size resizes the position embeddings of the pretrained ViT to the input size
    enc = timm.create_model(name, pretrained=True, num_classes=0, img_size=size).eval().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def default_transform(size=224):
    return T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def augment_transform(size=224):
    # no horizontal flip: LUTBIO palms are left hands, a flip would make a right hand
    return T.Compose([
        T.RandomResizedCrop((size, size), scale=(0.6, 1.0), ratio=(0.6, 1.0),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomRotation(10, interpolation=T.InterpolationMode.BILINEAR),
        T.ColorJitter(0.3, 0.3, 0.2, 0.02),
        T.ToTensor(), T.Normalize(MEAN, STD)])


@torch.no_grad()
def embed_paths(enc, paths, tf, device="cuda", bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(device)
        out.append(torch.nn.functional.normalize(enc(x), dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
