from .. import config


def get(name: str):
    cfg = config.task_cfg(name)
    if name == "alfworld":
        from .alfworld import AlfWorld
        return AlfWorld(cfg)
    if name == "musique":
        from .musique import MuSiQue
        return MuSiQue(cfg)
    if name == "longmemeval":
        from .longmemeval import LongMemEval
        return LongMemEval(cfg)
    raise KeyError(name)
