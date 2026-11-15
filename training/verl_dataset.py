"""Let the saved B1 processor perform the single image resize on every worker."""
from io import BytesIO

from PIL import Image
from verl.utils.dataset.rl_dataset import RLHFDataset


class Stage7Dataset(RLHFDataset):
    def _build_messages(self, example):
        images = example[self.image_key]
        if len(images) != 1:
            raise ValueError("Expected one image per stage-seven prompt")
        with Image.open(BytesIO(images[0]["bytes"])) as image:
            example[self.image_key] = [image.convert("RGB")]
        return super()._build_messages(example)

    @classmethod
    async def process_vision_info(cls, messages, image_patch_size, config):
        images = [part["image"] for msg in messages for part in msg["content"] if part["type"] == "image"]
        if len(images) != 1:
            raise ValueError("Image placeholder count changed in the rollout worker")
        return images, None
