"""Bind each actual generation to its prompt before verl reorders the batch."""
from uuid import uuid4

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop


class Stage7SingleTurn(SingleTurnAgentLoop):
    async def run(self, sampling_params, **kwargs):
        # v0.7 otherwise allocates unused prompt space to the completion and slices afterwards.
        options = dict(sampling_params, max_tokens=self.response_length)
        identity = kwargs["extra_info"]["sample_id"]
        completion_id = uuid4().hex
        output = await super().run(options, **kwargs)
        output.extra_fields.update(generated_sample_id=identity, generated_uid=str(kwargs["uid"]),
                                   completion_id=completion_id)
        return output
