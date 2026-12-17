"""Apply the single budget decision at verl 0.7's post-rollout, pre-validation boundary."""
import inspect
import textwrap


def budget_source(source):
    old = "                # validate\n"
    new = ("                is_last_step = is_last_step or getattr(self, '_group_budget_reached', False)\n" + old)
    if source.count(old) != 1 or not (source.index("self._log_rollout_data(") < source.index(old)
                                      < source.index("self._save_checkpoint()") < source.rindex("if is_last_step:")):
        raise ValueError("Unrecognised verl fit loop for token-budget stopping")
    return textwrap.dedent(source.replace(old, new))


def install_token_stop(cls):
    from importlib.metadata import version
    if version("verl") != "0.7.0":
        raise ValueError("Token budget adapter requires pinned verl 0.7.0")
    if getattr(cls.fit, "_group_budget", False):
        return
    original = cls.fit
    local = {}
    exec(compile(budget_source(inspect.getsource(original)), inspect.getfile(original), "exec"), original.__globals__, local)
    cls.fit = local["fit"]
    cls.fit._group_budget = True
