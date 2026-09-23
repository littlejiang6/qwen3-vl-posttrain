"""证据由答案程序的对象依赖得到，不手工填写。"""

from data_engine.generators.executor import execute_program


def extract_evidence(scene: dict, program: list[dict]) -> list[str]:
    return execute_program(scene, program)[1]
