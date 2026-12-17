"""Launch one independent stage-seven experiment with the pinned verl trainer."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from evaluation.record_baseline import sha256_file
from training.stage7 import ROOT, read_json, save_json, verify_b1

PROFILES = {"smoke2": (2, 20), "smoke4": (4, 100), "B3": (4, 500), "B4": (4, 500)}


#`launch_args()` 根据实验方案、工作目录、目标训练步数和可选的检查点路径，拼出并返回启动或恢复 verl 训练所需的命令行参数列表。
def launch_args(profile, work, steps, resume):
    run = work / "runs" / profile
    prefix = "smoke_" if profile.startswith("smoke") else ""              #决定用那个数据
    method = "B4" if profile == "B4" else "B3"      #奖励计算方式
    overrides = {
        "actor_rollout_ref.model.path": str(work / "b1"),
        "data.train_files": str(work / "data" / f"{prefix}train.parquet"),
        "data.val_files": str(work / "data" / f"{prefix}validation.parquet"),
        "actor_rollout_ref.rollout.n": PROFILES[profile][0],
        "reward_model.reward_kwargs.method": method,
        "trainer.experiment_name": profile,
        "trainer.default_local_dir": str(run / "checkpoints"),
        "trainer.rollout_data_dir": str(run / "rollouts"),
        "trainer.validation_data_dir": str(run / "validation"),
        "trainer.total_training_steps": steps,
        "trainer.resume_mode": "disable",
    }
    if profile == "smoke4":
        overrides["trainer.test_freq"] = 10
    if resume is not None:
        overrides.update({"trainer.resume_mode": "resume_path", "trainer.resume_from_path": str(resume)})
    args = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-dir", str(ROOT / "configs/verl"),
            "--config-name", "stage7"]
    return args + [f"{key}={json.dumps(value)}" for key, value in overrides.items()]


#这个 main() 是阶段七 GRPO 训练的启动入口。它根据你选的实验方案准备好模型、数据和运行配置，然后启动 verl 执行训练，并记录这次运行的过程和结果。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--work", type=Path, default=Path("/root/autodl-tmp/stage7"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    steps = args.steps if args.steps is not None else PROFILES[args.profile][1]
    if steps < 1:
        parser.error("--steps must be positive")
    run = work / "runs" / args.profile
    checkpoint = None
    if args.resume:
        latest = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text().strip())       #得到最新的步数
        if steps <= latest:
            parser.error("--steps must exceed the last completed checkpoint step")
        checkpoint = run / "checkpoints" / f"global_step_{latest}"
        for relative in ("data.pt", "actor/model_world_size_1_rank_0.pt", "actor/optim_world_size_1_rank_0.pt",
                         "actor/extra_state_world_size_1_rank_0.pt"):
            if not (checkpoint / relative).is_file():           #某一文件缺失则报错
                raise FileNotFoundError(checkpoint / relative)
    command = launch_args(args.profile, work, steps, checkpoint)        #得到一个参数列表
    if args.print_command:
        print(shlex.join(command))  ## 把参数列表拼成一条可复制到 shell 的命令，并打印出来
        return
    if not (work / "data/dataset.json").is_file():
        parser.error(f"Prepared dataset is missing: {work / 'data/dataset.json'}. "
                     "Run `bash scripts/run_verl.sh data` successfully before starting training.")
    import torch
    if not torch.cuda.is_available() or version("verl") != "0.7.0" or version("vllm") != "0.12.0":
        raise RuntimeError("Use the stage-seven Linux CUDA environment (requirements-stage7.txt)")
    verify_b1(work / "b1")  #核对基础模型版本、第二轮 LoRA 的标识，以及四类任务的合并和重新加载验证结果。最后，它重新计算目录中各个模型相关文件的 SHA-256，与报告中的记录逐一比对。
    eos = read_json(work / "b1/generation_config.json")["eos_token_id"]
    if set(eos if isinstance(eos, list) else [eos]) != {151645, 151643}:
        raise ValueError("B1 EOS identities differ from the stage-seven reward configuration")
    dataset = read_json(work / "data/dataset.json")
    #读取数据集的说明文件，把内容存进字典 dataset。其中 dataset["b1_binding_sha256"] 记录了准备数据时 B1 验证报告的 SHA-256 哈希值，可以理解为那份报告的“指纹”。

    binding_sha = sha256_file(work / "b1/stage7_b1.json")
    if dataset["b1_binding_sha256"] != binding_sha:
        raise ValueError("Dataset was prepared with a different B1")
    for name, digest in dataset["files"].items():
        if sha256_file(work / "data" / name) != digest:
            raise ValueError(f"Parquet checksum mismatch: {name}")
    binding = dict(profile=args.profile, b1=binding_sha, dataset=sha256_file(work / "data/dataset.json"),
                   code={str(p.relative_to(ROOT)): sha256_file(p) for p in [
                       *sorted((ROOT / "configs/verl").glob("*.yaml")), *sorted((ROOT / "training").glob("verl_*.py")),
                       Path(__file__).resolve(), *sorted((ROOT / "rewards").glob("*.py")),
                       ROOT / "training/stage7.py", ROOT / "evaluation/parse_output.py",
                       ROOT / "evaluation/evaluate_accuracy.py", ROOT / "evaluation/evaluate_evidence.py"]})
    if args.resume and read_json(run / "binding.json") != binding:
        raise ValueError("Resume binding differs from the original run")
    #上面就是一堆又臭又长的防御性检查

    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
        save_json(run / "binding.json", binding)
    import fcntl
    lock = (run / "run.lock").open("a")         #以追加的模式打开文件
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    #给文件上锁，LOCK_EX 表示申请独占锁，`LOCK_NB` 表示不等待，中间的 | 把两个选项组合起来。如果锁可用，这句立即成功，程序继续运行。

    if args.resume and latest != int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text()):
        raise RuntimeError("Latest checkpoint changed while acquiring the run lock")

    #`attempt` 对应该实验的一次启动
    attempt = run / datetime.now(timezone.utc).strftime("attempt_%Y%m%dT%H%M%S%fZ")
    attempt.mkdir()

    #准备传给子进程的环境变量
    env = dict(os.environ, STAGE7_REPO=str(ROOT), VERL_FILE_LOGGER_PATH=str(attempt / "metrics.jsonl"),
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))


    #把启动命令、依赖版本和配置记下来， command = launch_args(args.profile, work, steps, checkpoint)由此得到的
    save_json(attempt / "command.json", command)

    #sys.executable 是正在运行当前脚本的 Python 解释器路径。比如脚本用的是训练虚拟环境里的 Python，这里查的就是那个环境。
    with (attempt / "environment.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    #subprocess.run() 是 Python 标准库 subprocess 里的一个函数。它的作用是：让当前 Python 脚本启动另一个程序，并等它执行完，再继续往下走。
    #可以把它理解成：当前脚本请另一个 Python 进程执行 python -m pip freeze。列表的第一项是要启动的程序，
    # 这里是 sys.executable，也就是当前 Python 解释器的路径；后面几项是传给它的命令行参数。

    #"-m", "pip", "freeze" 合起来是 -m pip freeze，让这个 Python 运行 pip，列出环境里的包及版本。
    #stdout=f 对应命令里的 >。原本会显示在终端的包列表，直接写进第一行打开的文件 f。
    #`check=True` 表示命令如果以非零退出码结束，脚本就在这里抛出异常。

    with (attempt / "resolved.yaml").open("w") as f:
        subprocess.run(command + ["--cfg", "job", "--resolve"], stdout=f, env=env, cwd=ROOT, check=True)
    #正式训练前，先让程序打印本次训练的完整配置，并把它保存到 attempt 目录下的 resolved.yaml 文件里。



    with (attempt / "console.log").open("w", encoding="utf-8", buffering=1) as log:
        #buffering=1 表示按行缓冲。写入带换行符的一行时，Python 会刷新文件缓冲区，方便你在训练过程中查看日志。
        #也就是在训练过程就能通过该文件看日志

        #Popen() 启动子进程后就把进程对象交给当前脚本。因此训练还在跑，脚本就可以通过 process 读取它的输出。
        with subprocess.Popen(command, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as process:
        #stdout=subprocess.PIPE	把子进程的标准输出接到一条管道上。父脚本可以从 process.stdout 这一端读取。
        #stderr=subprocess.STDOUT	把标准错误也合并到同一条管道。普通训练消息和报错信息都能被下面的循环读到。
        #text=True	让 Python 把读到的字节解码成字符串，这样可以逐行打印和写入。
        #errors="replace"	如果某些字节无法解码，就用替代字符 � 代替，继续读取日志。

            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise RuntimeError(f"verl failed; see {log.name}")
            #当子进程关闭输出管道、剩余内容也读完后，`for` 循环结束。接着 process.wait() 会等子进程退出，并返回一个整数退出码。

    save_json(attempt / "finished.json", dict(steps=steps, resumed_from=str(checkpoint) if checkpoint else None))
    lock.close()


if __name__ == "__main__":
    main()
