"""Cloud-ready CLI for single-image and JSONL Qwen3-VL inference."""

from __future__ import annotations

import argparse
import json
import logging
import time
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TextIO

from evaluation.inference_engine import (
    PROJECT_ROOT,
    ConfigurationError,
    InferenceSample,
    QwenVLInferenceEngine,
    apply_overrides,
    build_messages,
    build_prompt,
    config_digest,
    environment_snapshot,
    generation_kwargs,
    load_config,
    processor_pixel_bounds,
    section,
    validate_image,
)
from evaluation.parse_output import parse_output
from evaluation.record_baseline import sha256_file


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "inference" / "base.yaml"
LOGGER = logging.getLogger("evigrpo.inference")#日志记录器，括号里面是名字


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
#datetime.now()得到当前时间，是一个datetime对象
#timezone.utc限定utc时区
#.isoformat转字符串



#用来读取用户在命令行中提供的参数
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    #创建一个命令行参数解析器
    #description在--help时会显示，为程序说明
    parser = argparse.ArgumentParser(
        description=(
            "Run Qwen3-VL inference for one local image or a JSONL manifest."
        )
    )

    #source为一个互斥参数组对象，即下面添加的两个参数一次只能传进来一个
    #required=True表示这个组是必选的
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Local image path for one sample.")
    source.add_argument(
        "--input-jsonl",
        type=Path,
        help="JSONL manifest with sample_id, image_path, and question fields.",
    )


    parser.add_argument(
        "--question",
        help="Question for --image mode; invalid with --input-jsonl.",
    )
    parser.add_argument(
        "--sample-id",
        help="Optional sample ID for --image mode; defaults to the image stem.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"YAML configuration (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        help="Structured JSONL output; required for batch mode.",
    )
    parser.add_argument(
        "--run-metadata",
        type=Path,
        help="Run metadata JSON; defaults next to --output-jsonl.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="Log file; defaults next to --output-jsonl.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output and skip successful sample IDs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first sample failure instead of recording and continuing.",
    )
    parser.add_argument(
        "--save-traceback",
        action="store_true",
        help="Include Python tracebacks in failed JSONL records.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process at most this many manifest samples.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and images without loading model weights.",
    )
    parser.add_argument("--text-only", action="store_true",
                        help="Omit the image entirely; accept question-only JSONL and preserve the same prompt.")

    parser.add_argument("--model", help="Override model.name_or_path.")
    parser.add_argument("--revision", help="Override model.revision.")
    parser.add_argument("--adapter", type=Path, help="Stage 5 local LoRA adapter with matching base-model provenance")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        help="Override model.dtype.",
    )
    parser.add_argument(
        "--device-map",
        help="Override model.device_map, for example auto or balanced_low_0.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("eager", "sdpa", "flash_attention_2"),
        help="Override the attention backend.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Override generation.max_new_tokens.",
    )
    #上面都只是在给parser这个命令行参数解析器定规矩，可以传哪些参数


    #这句才是真正读取用户从命令行传入的数据，args的类型是Namespace
    args = parser.parse_args(argv)

    #在一些不合法的条件下报错
    if args.image and not args.question:
        parser.error("--question is required with --image.")
    if args.input_jsonl and args.question:
        parser.error("--question can only be used with --image.")
    if args.input_jsonl and not args.output_jsonl and not args.dry_run:
        parser.error("--output-jsonl is required with --input-jsonl.")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive.")
    if args.resume and not args.output_jsonl:
        parser.error("--resume requires --output-jsonl.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    return args


#用来配置日志级别、日志显示格式和输出位置，使日志能够输出到终端，并按需同时保存到文件。
def configure_logging(level: str, log_file: Path | None) -> None:
    """Configure repeatable console and optional UTF-8 file logging."""

    #getattr就是从一个对象中获取对应属性，即从logging对象中获取level.upper()属性，upper（）就是大写，level.upper()就是日志名字
    #这里logging.level.upper()就是日志对应的数字
    #如logging.DEBUG==10,logging.INFO==20
    numeric_level = getattr(logging, level.upper(), None)



    if not isinstance(numeric_level, int):
        raise ConfigurationError(f"Invalid runtime.log_level: {level}")

    #logging.StreamHandler()为日志处理器，负责接收日志，把日志写入对应输出流，即sys.stderr
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]

    if log_file is not None:

        #就是把log_file转成标准的绝对路径，.resolve()就是转换成规范的绝对路径
        resolved = log_file.expanduser().resolve()

        #.parent得到该文件路径的父目录路径，mkdir就是为log文件创建一个父目录，注意这里的log_file不是已经存在的，而是这里要创建的
        #parents=True就是说要创建的父目录如果是D:/project/output/logs，但目前只有D:/project，这里会自己创建output
        #resolved就是日志文件的完整路径，这句代码就是保证这个文件的父目录是存在的
        resolved.parent.mkdir(parents=True, exist_ok=True)

        #logging.FileHandler()就是创建一个文件日志处理器，负责把产生的日志写入resolved指定的日志文件
        #这里handlers列表就有两个处理器了，之前那个是把日志送到终端
        handlers.append(logging.FileHandler(resolved, encoding="utf-8"))

    #就是把括号里的这些设置到日志系统
    logging.basicConfig(
        level=numeric_level,     #设置最低日志级别，即只输出对应等级以及更高的等级
        format="%(asctime)s %(levelname)s %(message)s",      #设置日志的显示格式
        handlers=handlers,   #指定日志处理器
        force=True,     #强制清除之前的日志系统，使用这次新设置的
    )


#返回完整的绝对路径
#这里raw是用户传入的图片的路径，可能是绝对的也可能是相对的
#base_dir就是规定一个查找相对路径时使用的基础路径
def _resolve_image(raw: str, base_dir: Path) -> Path:

    #.expanduser()的作用是如果路径中包含 ~，就把它替换为当前用户的主目录。
    path = Path(raw).expanduser()

    #判断path是不是绝对路径
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()



#校验并整理一条字典形式的原始样本数据，然后将其转换成规范的 InferenceSample 对象。
def sample_from_mapping(
    payload: Mapping[str, Any],
    *,
    base_dir: Path,
    line_number: int,
    text_only: bool = False,
) -> InferenceSample:
    #这里payload必须是键值映射的类型，其中键必须是str，值可以是任何
    #这里的*表示的是后面的参数只能通过命名参数的方法传递
    #line_number表示该条数据在文件的第几行

    """Validate one manifest object and resolve its image path."""
    sample_id = str(payload.get("sample_id", "")).strip()   #.strip()删除字符串开头结尾的空白
    question = str(payload.get("question", "")).strip()
    image_value = payload.get("image_path", payload.get("image"))


    if not sample_id:
        raise ConfigurationError(f"Line {line_number}: sample_id is required.")
    if not question:
        raise ConfigurationError(f"Line {line_number}: question is required.")
    if not text_only and (not isinstance(image_value, str) or not image_value.strip()):
        raise ConfigurationError(f"Line {line_number}: image_path is required.")

    #metadata为这条样本的补充信息
    metadata = payload.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ConfigurationError(f"Line {line_number}: metadata must be an object.")

    #InferenceSample 是一张“推理任务单”，把一次推理所需要的样本编号、图片、问题和附加信息装在一起
    return InferenceSample(
        sample_id=sample_id,
        image_path=None if text_only else _resolve_image(image_value, base_dir),
        question=question,
        metadata=metadata,
    )



#用来逐行读取并校验 JSONL 样本清单，将其中的数据转换成 InferenceSample 对象列表。
#limit为样本数的上限，None则为没有上限
def load_manifest(path: Path, limit: int | None = None, *, text_only: bool = False) -> list[InferenceSample]:
    """Load a JSONL manifest while rejecting malformed or duplicate samples."""

    resolved = path.expanduser().resolve()
    if not resolved.is_file():      #is_file()用来判断一个文件是否真实存在
        raise FileNotFoundError(f"Input manifest does not exist: {resolved}")

    samples: list[InferenceSample] = []
    seen: set[str] = set()      #保存样本编号的集合
    with resolved.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():    #空行
                continue


            #如果try语句发生了json.JSONDecodeError错误，则把错误信息保存到exc中
            try:
                payload = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(       #转成项目自己定义的ConfigurationError
                    f"Line {line_number}: invalid JSON: {exc.msg}."
                ) from exc      #from exc可以保留原始错误原因，即json.JSONDecodeError


            if not isinstance(payload, dict):
                raise ConfigurationError(
                    f"Line {line_number}: each JSONL record must be an object."
                )

            sample = sample_from_mapping(
                payload,
                base_dir=resolved.parent,
                line_number=line_number,
                text_only=text_only,
            )

            if sample.sample_id in seen:
                raise ConfigurationError(
                    f"Line {line_number}: duplicate sample_id `{sample.sample_id}`."
                )

            seen.add(sample.sample_id)
            samples.append(sample)
            if limit is not None and len(samples) >= limit:
                break
    if not samples:
        raise ConfigurationError(f"No samples found in manifest: {resolved}")
    return samples



#根据命令行参数选择从 JSONL 清单批量加载样本，或者直接根据单张图片和问题创建一个 InferenceSample 对象列表。
def load_samples(args: argparse.Namespace) -> list[InferenceSample]:
    if args.input_jsonl:
        return load_manifest(args.input_jsonl, args.limit, text_only=args.text_only)
    image_path = args.image.expanduser().resolve()
    return [
        InferenceSample(
            sample_id=(args.sample_id or image_path.stem).strip(),
            image_path=None if args.text_only else image_path,
            question=args.question.strip(),
        )
    ]

#用来从已有的 JSONL 输出文件中读取所有推理成功的 sample_id，以便断点续跑时跳过这些样本
def load_successful_ids(path: Path) -> set[str]:
    """Read successful IDs from an existing JSONL output for resume mode."""
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    f"Existing output line {line_number} is invalid JSON."
                ) from exc

            if record.get("status") == "ok" and record.get("sample_id"):
                completed.add(str(record["sample_id"]))

    return completed


#用来检查并准备推理结果的输出路径，同时根据续跑或覆盖设置决定如何处理已存在的输出文件
def prepare_output(
    path: Path | None,
    *,
    resume: bool,       #是否断点续跑；为 True 时读取已有文件中成功的样本编号，以便跳过它们
    overwrite: bool,    #是否允许覆盖已有输出文件；为 False 且文件已存在、又没有启用续跑时会报错。
) -> tuple[Path | None, set[str]]:
    """Validate output semantics and return successful IDs to skip."""

    if path is None:
        return None, set()
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.exists():
        if resume:
            return resolved, load_successful_ids(resolved)      #续写模式，则返回文件路径和已处理的样本集合
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {resolved}. Use --resume or --overwrite."
            )
    return resolved, set()      #文件之前不存在或者允许覆盖，那直接返回空集合


def validate_resume_records(path: Path, config: Mapping[str, Any]) -> None:
    """Prevent mixed input conditions; accept equivalent pre-stage-3 image records."""
    mode = section(config, "runtime").get("input_mode", "image")
    allowed = {config_digest(config)}
    if mode == "image":
        legacy = dict(config)
        legacy["runtime"] = {key: value for key, value in section(config, "runtime").items() if key != "input_mode"}
        allowed.add(config_digest(legacy))
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        previous = json.loads(line)
        if previous.get("input_mode", "image") != mode:
            raise ConfigurationError("Cannot resume with a different image/text-only mode")
        if previous.get("config_digest") not in allowed:
            raise ConfigurationError("Cannot resume with a different inference configuration")


#把一条记录转换成 JSON，追加写入已经打开的 JSONL 文件，然后立即刷新写入缓冲区
def append_record(handle: TextIO, record: Mapping[str, Any]) -> None:

    #json.dumps是把python对象转为json字符串
    # ensure_ascii=False表示中文直接以中文保存，如不这样设置则中文可能被转换成 Unicode 转义
    #default=str表示遇到 JSON 默认无法处理的对象时，尝试使用 str() 将它转换成字符串
    handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    #文件写入通常会先进入内存中的缓冲区
    #.flush()表示立即把 Python 缓冲区中尚未提交的数据推送给操作系统
    handle.flush()

#该方法先将数据写入目标文件同目录下的临时 JSON 文件，再原子替换目标文件，并清理残留临时文件，从而避免写入中断产生不完整的 JSON。
def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write metadata through a sibling temporary file to avoid partial JSON."""
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)

    #resolved.name即为文件名
    #uuid.uuid4()得到一个不会重复的id，.hex得到id的十六进制，且去掉连字符
    #resolved.with_name()是保留父目录，用括号里的名字替换原来的文件名（原来的文件还在，这是新的一个临时文件）
    temporary = resolved.with_name(f".{resolved.name}.{uuid.uuid4().hex}.tmp")

    #
    try:
        with temporary.open("w", encoding="utf-8") as handle:   #'w'模式下，文件不存在则创建，存在则清楚后重写
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)   #indent=2表示写入时按两个空格进行缩进
            handle.write("\n")
        temporary.replace(resolved)     #替换成功后resolved中是新写入的临时文件中的内容，而temporary这个路径也不再存在
    finally:
        if temporary.exists():
            temporary.unlink()      #删除

#根据主输出文件的名称，在相同目录下生成对应附属文件的默认路径。
def default_sidecar_path(output_path: Path, suffix: str) -> Path:
    return output_path.with_name(f"{output_path.stem}{suffix}")


#在不加载模型的情况下验证所有图片、生成提示消息，并返回样本数、配置摘要及前三条样本预览。
def dry_run_summary(
    samples: Iterable[InferenceSample],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate all images and render prompts without loading model weights."""

    prompt_config = section(config, "prompt")
    system_prompt = prompt_config.get("system")
    preview: list[dict[str, Any]] = []      #样本消息预览列表
    count = 0
    for sample in samples:
        text_only = section(config, "runtime").get("input_mode", "image") == "text_only"
        image_path = None if text_only else validate_image(sample.image_path)  # 无图模式不会读取图片

        #就是把question填入template中
        prompt = build_prompt(sample.question, str(prompt_config.get("template", "")))

        #把系统提示词和用户提示词按格式放进一个消息列表
        messages = build_messages(
            image_path,
            prompt,
            str(system_prompt) if system_prompt is not None else None,
        )


        count += 1
        if len(preview) < 3:
            preview.append({"sample_id": sample.sample_id, "messages": messages})
    return {
        "status": "dry-run-ok",
        "input_mode": section(config, "runtime").get("input_mode", "image"),
        "sample_count": count,
        "config_digest": config_digest(config),
        "model": section(config, "model"),
        "processor": processor_pixel_bounds(config),
        "generation": generation_kwargs(config),
        "preview": preview,
    }


def error_record(
    sample: InferenceSample,
    exc: Exception,
    *,
    digest: str,
    save_traceback: bool,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_id": sample.sample_id,
        "status": "error",
        "created_at": utc_now(),
        "image_path": str(sample.image_path) if sample.image_path is not None else None,
        "input_mode": "text_only" if sample.image_path is None else "image",
        "question": sample.question,
        "metadata": dict(sample.metadata),
        "config_digest": digest,
        "error": {"type": type(exc).__name__, "message": str(exc)},
    }
    if save_traceback:
        record["error"]["traceback"] = traceback.format_exc()
    return record


def run(args: argparse.Namespace) -> int:
    config_path = args.config.expanduser().resolve()
    config = apply_overrides(
        load_config(config_path),       #得到配置字典
        model=args.model,
        revision=args.revision,
        dtype=args.dtype,
        device_map=args.device_map,
        attention=args.attn_implementation,
        max_new_tokens=args.max_new_tokens,
    )

    if getattr(args, "adapter", None):
        from evaluation.adapters import adapter_identity
        config["model"]["adapter"] = adapter_identity(args.adapter, config)
    runtime = section(config, "runtime")
    # 唯一变化是移除图像，系统提示和输出格式保持一致，以便进行成对对照。
    runtime["input_mode"] = "text_only" if args.text_only else "image"

    #output_jsonl表示模型推理结果要保存到哪个 JSONL 文件
    output_path_hint = args.output_jsonl.expanduser().resolve() if args.output_jsonl else None

    #log_file是用户明确指定的日志文件路径
    log_file = args.log_file

    #用户没指明日志文件，则生成一个日志文件名
    if log_file is None and output_path_hint is not None:
        log_file = default_sidecar_path(output_path_hint, ".log")

        #读取配置中的日志等级，并结合前面确定的日志文件路径，初始化整个程序的日志系统
    configure_logging(str(runtime.get("log_level", "INFO")), log_file)

    #样本列表
    samples = load_samples(args)

    #若开启了试运行模式，在不加载模型的情况下验证所有图片、生成提示消息，并返回样本数、配置摘要及前三条样本预览。
    if args.dry_run:
        print(json.dumps(dry_run_summary(samples, config), ensure_ascii=False, indent=2))
        return 0

    #得到输出路径以及要跳过的样本编号
    output_path, completed_ids = prepare_output(
        args.output_jsonl,
        resume=args.resume,
        overwrite=args.overwrite,
    )

    #获得该配置唯一的哈希指纹
    digest = config_digest(config)
    if args.resume and output_path is not None and output_path.exists():
        validate_resume_records(output_path, config)
    #元数据文件的路径
    metadata_path = args.run_metadata

    #用户没提供就创建一个
    if metadata_path is None and output_path is not None:
        metadata_path = default_sidecar_path(output_path, ".run.json")

    attempt_history = []
    if args.resume and metadata_path is not None and metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        previous_sha = previous.get("input", {}).get("sha256")
        if args.input_jsonl and previous_sha and previous_sha != sha256_file(args.input_jsonl):
            raise ConfigurationError("Cannot resume with a changed input manifest")
        attempt_history = previous.pop("attempt_history", []) + [previous]
    attempt_started = time.perf_counter()

    run_metadata: dict[str, Any] = {
        "run_id": uuid.uuid4().hex,
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "config_path": str(config_path),
        "config_digest": digest,
        "effective_config": config,
        "environment": environment_snapshot(),
        "input": {
            "mode": "jsonl" if args.input_jsonl else "single",
            "path": str(args.input_jsonl.resolve()) if args.input_jsonl else None,
            "sample_count": len(samples),
        },
        "output_jsonl": str(output_path) if output_path else None,
        "counts": {"ok": 0, "error": 0, "skipped": 0, "parse_failed": 0},
        "model": None,
        "attempt_history": attempt_history,
    }
    run_metadata["input"]["sha256"] = sha256_file(args.input_jsonl) if args.input_jsonl else None

    if metadata_path is not None:
        write_json_atomic(metadata_path, run_metadata)

    engine = QwenVLInferenceEngine(config)
    output_handle: TextIO | None = None
    try:
        LOGGER.info("Loading model %s", section(config, "model")["name_or_path"])
        engine.load()
        run_metadata["model"] = engine.model_snapshot()
        if metadata_path is not None:
            write_json_atomic(metadata_path, run_metadata)  #就是更加谨慎地把run_metadata写入metadata_path

        if output_path is not None:
            mode = "a" if args.resume else "w"      #resume为true则表示继续上次的运行
            output_handle = output_path.open(mode, encoding="utf-8")

        for index, sample in enumerate(samples, start=1):
            if sample.sample_id in completed_ids:
                run_metadata["counts"]["skipped"] += 1
                LOGGER.info("[%d/%d] skip %s", index, len(samples), sample.sample_id)
                continue
            LOGGER.info("[%d/%d] infer %s", index, len(samples), sample.sample_id)
            try:
                record = engine.infer(sample)
                record["created_at"] = utc_now()
                record["config_digest"] = digest
                record["model"] = engine.model_snapshot()
                record["parsed"] = parse_output(record["response"])
                if not record["parsed"]["parse_success"]:
                    run_metadata["counts"]["parse_failed"] += 1
                run_metadata["counts"]["ok"] += 1
                if output_handle is not None:
                    append_record(output_handle, record)
                else:
                    print(record["response"])
            except Exception as exc:
                run_metadata["counts"]["error"] += 1

                #会记录错误发生的位置和完整调用链，方便排查问题。
                LOGGER.exception("Sample %s failed", sample.sample_id)
                record = error_record(
                    sample,
                    exc,
                    digest=digest,
                    save_traceback=args.save_traceback,
                )
                if output_handle is not None:
                    append_record(output_handle, record)

                #表示：某个样本推理失败后，是否立即停止整个批量任务
                if args.fail_fast:
                    break

        run_metadata["status"] = (
            "completed" if run_metadata["counts"]["error"] == 0 else "completed_with_errors"
        )
    except KeyboardInterrupt:       #用户主动中断
        run_metadata["status"] = "interrupted"
        LOGGER.warning("Inference interrupted by user")
        return_code = 130       #命令行程序表示被 Ctrl+C 中断的常见退出码
    except Exception:
        run_metadata["status"] = "failed"
        LOGGER.exception("Inference run failed")
        return_code = 1     #表示程序执行失败
    else:
        #这是因为单个样本发生错误时，可能已经被内部的 try...except 捕获并记录了
        # 所以外层 try 仍然能够正常结束。此时需要根据错误计数决定整个任务是否成功
        return_code = 1 if run_metadata["counts"]["error"] else 0
    finally:
        if output_handle is not None:
            output_handle.close()
        run_metadata["finished_at"] = utc_now()
        run_metadata["wall_seconds"] = time.perf_counter() - attempt_started
        if metadata_path is not None:
            write_json_atomic(metadata_path, run_metadata)
    return return_code


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (ConfigurationError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
