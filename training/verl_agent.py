"""Bind each actual generation to its prompt before verl reorders the batch."""
from uuid import uuid4

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop



#这一段 Stage7SingleTurn 负责接下来的一次单轮生成：给模型这道题，让它在指定的 token 上限内生成一条回答，然后给结果附上三个标识，供后续评分时核对。
class Stage7SingleTurn(SingleTurnAgentLoop):

    #这个 run 方法负责让模型针对一道题生成一条回答。它接收采样参数 sampling_params 和其他信息 **kwargs，
    # 设置回答长度上限，调用父类生成回答，再给结果附上题目、采样组和本次回答的 ID，供后续评分使用。

    async def run(self, sampling_params, **kwargs):
        #sampling_params 是本次生成的采样参数，例如 temperature、`top_p`。
        #把调用方传入的其余关键字参数收进一个字典。这段代码用到了其中的 extra_info 和 uid，也会把其余参数转交给父类
        #async def 表示这是异步方法，后面可以用 await 等待模型生成结果。

        #这里容易混淆的是“单轮”和“一题采样多次”。单轮指给定一次输入后生成一条回答。同一道题可以独立执行多次这样的生成。
        # 项目配置里 n: 4，表示训练时对同一个输入采样四条回答，每条回答都是一次单轮生成

        options = dict(sampling_params, max_tokens=self.response_length)
        #它创建一份新的参数字典，保留原来的采样设置，再写入 max_tokens。如果原字典已经有 max_tokens，新字典里以 self.response_length 为准，原字典本身保持原值。
        #代码注释解释了为什么要显式设置这个值。按项目注释描述，verl v0.7 的默认路径会把提示词没用完的长度预算分给回答，生成结束后再裁剪。例如，一道题的提示词很短，
        # 生成端就可能继续生成第 257 个及以后的 token，最后这些 token 又被裁掉。这里把限制提前传给生成端，可以省去这部分解码计算。


        identity = kwargs["extra_info"]["sample_id"]
        completion_id = uuid4().hex
        #记下原题，并为这次回答生成一个 ID

        output = await super().run(options, **kwargs)
        #super().run(...) 调用父类 SingleTurnAgentLoop 的生成流程。
        #await 让当前这次 run 等待父类返回；拿到结果后，才继续执行下一行。
        #output 是父类返回的结果对象。它除了携带生成结果，还提供了 extra_fields 字典，允许项目附加自己的元数据。

        output.extra_fields.update(generated_sample_id=identity, generated_uid=str(kwargs["uid"]),
                                   completion_id=completion_id)
        #update(...) 把三个键值写入 output.extra_fields。其中 uid 来自调用方，`str(...)` 把它统一转成字符串。三个字段分别回答三个不同层次的问题：
        #generated_sample_id	这条回答对应数据集里的哪道题？	4 条回答相同
        #generated_uid	这条回答属于本次 GRPO 的哪个采样组？	同组的 4 条回答相同
        #completion_id	具体是哪一次生成？	4 次生成各有自己的 ID

        return output
