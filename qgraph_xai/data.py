"""Locked-manifest Kvasir v2 loader.

The archive stays as a ZIP so Phase 4 uses precisely the audited bytes. Each
DataLoader worker opens its own ZipFile lazily; no test sample is loaded by a
training command.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from build_duplicate_aware_split import CLASSES, read_csv
from verify_data_split import verify
from qgraph_xai.robustness import edit_real_image


CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform(split: str) -> T.Compose:
    normalize = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if split == "train":
        return T.Compose([
            T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.75, 1.333333), interpolation=InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(p=0.5),
            *normalize,
        ])
    if split in {"val", "test"}:
        return T.Compose([
            T.Resize(256, interpolation=InterpolationMode.BILINEAR),
            T.CenterCrop(224),
            *normalize,
        ])
    raise ValueError(f"Unknown split {split}")


def full_frame_validation_transform() -> T.Compose:
    """Exploratory full-frame 224-square view of a real validation image.

    This retains the entire frame but changes its aspect ratio. It is a
    validation-only diagnostic until a common inference rule is frozen.
    """
    return T.Compose([
        T.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class KvasirZipDataset(Dataset):
    def __init__(
        self,
        split: str,
        archive: str | Path = "data/raw/kvasir-dataset-v2.zip",
        manifest_dir: str | Path = "data/phase3",
        *,
        check_lock: bool = True,
        image_edit: str | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(split)
        self.split = split
        self.image_edit = image_edit
        self.archive = Path(archive)
        self.manifest_dir = Path(manifest_dir)
        if check_lock:
            verify(self.manifest_dir, lock=False)
        self.rows = read_csv(self.manifest_dir / f"{split}_manifest.csv")
        self.transform = image_transform(split)
        self._zip: zipfile.ZipFile | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_zip"] = None
        return state

    def __del__(self) -> None:
        archive = getattr(self, "_zip", None)
        if archive is not None:
            archive.close()

    def __getitem__(self, index: int) -> tuple:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.archive, "r")
        row = self.rows[index]
        raw = self._zip.read(row["archive_path"])
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            if self.image_edit is not None:
                rgb = edit_real_image(rgb, self.image_edit)
            tensor = self.transform(rgb)
        return tensor, CLASS_TO_INDEX[row["label"]], row["image_id"]


