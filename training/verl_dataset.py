"""Let the saved B1 processor perform the single image resize on every worker."""
from io import BytesIO

from PIL import Image
from verl.utils.dataset.rl_dataset import RLHFDataset


# #example = {
#     "prompt": [
#         {"role": "system", "content": "请根据图片回答问题。"},
#         {"role": "user", "content": "<image>图中有几只猫？"},
#     ],
#     "images": [
#         {"bytes": image_bytes}
#     ],
# }


class Stage7Dataset(RLHFDataset):

    #_build_messages 把图片字节变成能放进消息的图片对象
    def _build_messages(self, example):
        images = example[self.image_key]
        #"images"，保存的是字段名，父类中定义的
        if len(images) != 1:
            raise ValueError("Expected one image per stage-seven prompt")
        with Image.open(BytesIO(images[0]["bytes"])) as image:
            example[self.image_key] = [image.convert("RGB")]
            #	直接更新当前样本，把字段值从 [{"bytes": image_bytes}] 换成 [rgb_image]。外层列表保留，因为后续接口按图片列表接收。
        return super()._build_messages(example)
        #这里就是用刚刚更新的example去执行父类的同名方法
        #这时，`"images" 里有一张可直接使用的图片，"prompt"里的<image>` 指明这张图应该出现在什么位置。父类的 _build_messages 接手后，
        # 会按照这个位置把图片和文字组织成消息。
        #简单来说就是，子类先检查“每题恰好一张图”，并把图片字节转成 RGB 图片对象。父类再按提示词里 <image> 的位置，把这张图和文字组装成 messages

    @classmethod
    async def process_vision_info(cls, messages, image_patch_size, config):
    #async def 表示它按异步接口供框架调用。函数体里没有 await，因为它做的事情只是遍历消息、收集图片。
    #image_patch_size 和 config 是框架接口传入的参数，这个实现没有使用它们。文件开头说明了设计目的：
    # 把图片缩放留给随 B1 模型保存的 processor，避免在 worker 取图时额外缩放一次

        images = [part["image"] for msg in messages for part in msg["content"] if part["type"] == "image"]
        if len(images) != 1:
            raise ValueError("Image placeholder count changed in the rollout worker")
        return images, None
    #这就解释了为什么前后各有一次 len(images) != 1。第一次检查原始样本带了几张图，第二次检查构建好的消息里实际有几个图片块。
    # 如果原始样本确实带了一张图，但传给 worker 的消息遗漏了图片块，第一次会通过，第二次就会发现问题。

    #最后，`return images, None` 返回一个二元组，可以读成 ([rgb_image], None)。第一个位置放图片列表，第二个位置留给视频。
    # 这个阶段每道题只有一张静态图，所以视频位置返回 None
