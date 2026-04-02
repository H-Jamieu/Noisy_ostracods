import torch
import json
import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from collections import defaultdict

from dinov3.hub.backbones import dinov3_vitl16
from dinov3.hub.backbones import dinov3_vit7b16

"""
DINOv3 Native Resolution Embedding Computation

Leverages DINOv3's RoPE-based position encoding for variable resolution inference.
Images are grouped by their patch-aligned target resolution for efficient batching
(no padding waste, full batch utilization per resolution group).

Output format mirrors E:/operational_scripts/text_embeddings/:
  {output_stem}_chunk_{N:05d}.npy          — embedding matrix
  {output_stem}_chunk_{N:05d}_meta.json    — metadata with per-image records
Up to 131072 entries per chunk.
"""

CHUNK_SIZE = 131072


def list_all_images(directory):
    """Lists all images in a directory recursively."""
    images = []
    valid_ext = {'.tif', '.jpg', '.png', '.jpeg', '.bmp', '.webp'}
    for root, dirs, files in os.walk(directory):
        for file in files:
            if os.path.splitext(file)[1].lower() in valid_ext:
                images.append(os.path.join(root, file))
    return sorted(images)


def align_to_patch_size(size, patch_size=16):
    """Round size to nearest multiple of patch_size (minimum one patch)."""
    return max(patch_size, round(size / patch_size) * patch_size)


def compute_target_size(w, h, min_size=224, max_size=1024, patch_size=16):
    """
    Compute patch-aligned target size preserving aspect ratio.
    Shorter edge is scaled to min_size, then clamped so longer edge <= max_size.
    Both dimensions are rounded to nearest multiple of patch_size.
    """
    scale = min_size / min(w, h)
    if max(w, h) * scale > max_size:
        scale = max_size / max(w, h)
    target_w = align_to_patch_size(int(w * scale), patch_size)
    target_h = align_to_patch_size(int(h * scale), patch_size)
    return target_w, target_h


class FixedSizeGroup(Dataset):
    """Dataset for a group of images sharing the same target resolution."""

    def __init__(self, image_paths, target_w, target_h):
        self.image_paths = image_paths
        self.target_w = target_w
        self.target_h = target_h
        self.transform = transforms.Compose([
            transforms.Resize(
                (self.target_h, self.target_w),
                interpolation=transforms.InterpolationMode.LANCZOS,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        return image, img_path


def group_images_by_resolution(image_paths, min_size=224, max_size=1024, patch_size=16):
    """
    Scan images, compute their patch-aligned target sizes, and group by resolution.
    Returns list of ((target_w, target_h), [paths]) sorted by group size descending.
    """
    groups = defaultdict(list)

    print("Scanning image resolutions...")
    for img_path in tqdm(image_paths, desc="Scanning"):
        try:
            with Image.open(img_path) as img:
                w, h = img.size
            target_w, target_h = compute_target_size(w, h, min_size, max_size, patch_size)
            groups[(target_w, target_h)].append(img_path)
        except Exception as e:
            print(f"  Skipping {img_path}: {e}")

    sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)

    print(f"\n{len(sorted_groups)} resolution groups:")
    for (tw, th), paths in sorted_groups[:10]:
        print(f"  {tw}x{th}: {len(paths)} images")
    if len(sorted_groups) > 10:
        print(f"  ... and {len(sorted_groups) - 10} more groups")

    return sorted_groups


@torch.no_grad()
def extract_embeddings(
    model,
    device,
    image_paths,
    batch_size=16,
    num_workers=8,
    min_size=224,
    max_size=1024,
    patch_size=16,
    use_fp16=True,
):
    """
    Extract DINOv3 embeddings with resolution-grouped batching.
    Batch size is auto-scaled per resolution group (larger images -> smaller batch).
    Returns embeddings tensor in the same order as image_paths.
    """
    model.eval()
    model.to(device)

    resolution_groups = group_images_by_resolution(
        image_paths, min_size, max_size, patch_size
    )

    path_to_embedding = {}
    total_processed = 0
    ref_pixels = 224 * 224  # reference pixel count for batch size scaling

    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_fp16):
        for (target_w, target_h), group_paths in resolution_groups:
            # Scale batch size inversely with resolution
            pixels = target_w * target_h
            adjusted_bs = max(1, int(batch_size * ref_pixels / pixels))

            dataset = FixedSizeGroup(group_paths, target_w, target_h)
            loader = DataLoader(
                dataset,
                batch_size=adjusted_bs,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=False,
            )

            desc = f"{target_w}x{target_h} (bs={adjusted_bs}, n={len(group_paths)})"
            for images, paths in tqdm(loader, desc=desc):
                images = images.to(device, non_blocking=True)
                embeddings = model(images)  # [B, D] cls token via RoPE
                embeddings_cpu = embeddings.cpu()
                for i, path in enumerate(paths):
                    path_to_embedding[path] = embeddings_cpu[i]
                del embeddings, images

            total_processed += len(group_paths)
            torch.cuda.empty_cache()

    print(f"\nTotal embeddings extracted: {total_processed}")

    ordered_embeddings = torch.stack([path_to_embedding[p] for p in image_paths])
    return ordered_embeddings


# ---------------------------------------------------------------------------
# Label JSON helpers
# ---------------------------------------------------------------------------

# Cache loaded label.json files so we don't re-read the same directory twice
_label_cache: dict[str, dict] = {}


def load_label_json(img_path: str) -> dict:
    """
    Look for labels.json in the same directory as img_path.
    Returns the relevant entry (or full dict if no per-file key exists), or {}.
    """
    img_dir = os.path.dirname(img_path)
    label_file = os.path.join(img_dir, 'labels.json')

    if img_dir not in _label_cache:
        if os.path.isfile(label_file):
            try:
                with open(label_file, 'r', encoding='utf-8') as f:
                    _label_cache[img_dir] = json.load(f)
            except Exception as e:
                print(f"  Warning: could not read {label_file}: {e}")
                _label_cache[img_dir] = {}
        else:
            _label_cache[img_dir] = {}

    label_data = _label_cache[img_dir]
    if not label_data:
        return {}

    # If the json is a dict keyed by filename, look up this image
    img_filename = os.path.basename(img_path)
    if img_filename in label_data:
        entry = label_data[img_filename]
        return entry if isinstance(entry, dict) else {"label": entry}

    # Fall back: include the whole dict as directory-level metadata
    return label_data


# ---------------------------------------------------------------------------
# Chunked npy + json output
# ---------------------------------------------------------------------------

def save_chunks(embeddings: np.ndarray, image_paths: list[str], output_stem: str,
                chunk_size: int = CHUNK_SIZE) -> None:
    """
    Save embeddings as chunked .npy files with companion _meta.json files.

    File naming mirrors the text_embeddings reference format:
      {output_stem}_chunk_{N:05d}.npy
      {output_stem}_chunk_{N:05d}_meta.json
    """
    out_dir = os.path.dirname(os.path.abspath(output_stem))
    os.makedirs(out_dir, exist_ok=True)

    n_total = len(image_paths)
    embedding_dim = embeddings.shape[1]
    n_chunks = (n_total + chunk_size - 1) // chunk_size

    print(f"\nSaving {n_total} embeddings in {n_chunks} chunk(s) "
          f"(up to {chunk_size} per chunk) ...")

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, n_total)

        chunk_basename = f"{os.path.basename(output_stem)}_chunk_{chunk_idx + 1:05d}"
        npy_filename = chunk_basename + ".npy"
        meta_filename = chunk_basename + "_meta.json"
        npy_path = os.path.join(out_dir, npy_filename)
        meta_path = os.path.join(out_dir, meta_filename)

        chunk_embeddings = embeddings[start:end]  # (N_chunk, D)
        np.save(npy_path, chunk_embeddings)

        records = []
        for row_in_chunk, global_idx in enumerate(range(start, end)):
            img_path = image_paths[global_idx]

            label_info = load_label_json(img_path)
            if label_info:
                record = {
                    "index": global_idx,
                    "image_path": img_path,
                    "image_filename": os.path.basename(img_path),
                    "embedding_shape": embedding_dim,
                    "chunk_npy": npy_filename,
                    "row_in_chunk": row_in_chunk,
                }
                for k, v in label_info.items():
                    if k not in record:
                        record[k] = v
            else:
                record = img_path

            records.append(record)

        meta = {
            "chunk_npy": npy_filename,
            "count": end - start,
            "embedding_dim": embedding_dim,
            "records": records,
        }

        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        print(f"  Chunk {chunk_idx + 1:05d}: {npy_path}  ({end - start} entries)")

    print("Done.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='DINOv3 native-resolution embedding extraction'
    )
    parser.add_argument(
        '--img-dir', type=str,
        default=r'E:\play_ground\yolo11_inf_images',
        help='Directory containing images',
    )
    parser.add_argument(
        '--weights', type=str,
        default=r'D:\Explores\dinov3\weights\dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth',
        help='Path to DINOv3 weights (.pth)',
    )
    parser.add_argument(
        '--output', type=str,
        default='embeddings_dinov3_native',
        help='Output path stem (produces {stem}_chunk_NNNNN.npy + _meta.json)',
    )
    parser.add_argument(
        '--batch-size', type=int, default=16,
        help='Base batch size (auto-scaled per resolution)',
    )
    parser.add_argument(
        '--min-size', type=int, default=224,
        help='Minimum size for shorter edge',
    )
    parser.add_argument(
        '--max-size', type=int, default=1024,
        help='Maximum size for longer edge',
    )
    parser.add_argument(
        '--num-workers', type=int, default=8,
        help='DataLoader workers',
    )
    parser.add_argument(
        '--no-fp16', action='store_true',
        help='Disable FP16 inference',
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device (cuda or cpu)',
    )
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # Load model
    print("Loading DINOv3...")
    if 'vitl16' in args.weights.lower():
        model = dinov3_vitl16(pretrained=False)
    elif 'vit7b16' in args.weights.lower():
        model = dinov3_vit7b16(pretrained=False)
    else:
        raise ValueError("Unsupported model type in weights path. Please add it yourself if needed.")
    state_dict = torch.load(args.weights, map_location='cpu')
    model.load_state_dict(state_dict)

    if not args.no_fp16 and device == 'cuda':
        model.half()
        print("Model converted to FP16")

    for param in model.parameters():
        param.requires_grad = False
    print("Model loaded")

    # Discover images
    image_list = list_all_images(args.img_dir)
    print(f"Found {len(image_list)} images in {args.img_dir}")
    if not image_list:
        print("No images found. Exiting.")
        return

    # Extract
    embeddings = extract_embeddings(
        model, device, image_list,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        min_size=args.min_size,
        max_size=args.max_size,
        patch_size=16,
        use_fp16=not args.no_fp16,
    )

    del model
    torch.cuda.empty_cache()

    save_chunks(embeddings.numpy(), image_list, args.output)


if __name__ == "__main__":
    main()
