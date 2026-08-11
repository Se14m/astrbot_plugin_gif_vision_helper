"""
AstrBot 插件：GIF Vision Helper

功能概述：
- 识别 QQ 传输过来的 GIF 动图（哪怕本地临时文件扩展名是 .jpg/.png，但魔数仍是 GIF）。
- 在 on_waiting_llm_request 阶段（build_main_agent 之前）把 GIF 拆帧为多张 JPEG，
  并用多帧 Image 组件替换消息中的原 GIF 组件。
- AStrBot 的 _build_llm_request 随后会把所有帧写入 req.image_urls；
  若配置了图片转述模型（default_image_caption_provider_id）且主模型不支持图片，
  _ensure_img_caption 会一次性把全部帧交给转述模型 —— 转述模型看完所有帧后
  生成综合转述，再转述给主模型。全程只调用一次转述，无重复消耗。
- on_llm_request 阶段根据事件标记：
  - 已转述（req.image_urls 已清空）：清理帧附件文本，主模型只收转述文字；
  - 未转述（主模型支持图片 / 未配置转述）：多帧直传 + 注入 GIF 提示，
    或按配置用自定义 prompt 兜底转述。
- 维护自己的临时帧文件集合，并在后台异步清理过期文件。
- v1.5 起多帧综合转述的模型来源（优先级从高到低）：
  - caption_provider_id 下拉选中：使用 AStrBot 已配置的该 provider；
  - 填写 caption_custom_url（可配 caption_custom_api_key / caption_custom_model）：
    自填 OpenAI 兼容接口；
  - 均未配置：跟随 AStrBot 全局图片转述模型（default_image_caption_provider_id）。

部分临时文件管理与提示注入思路参考自：
https://github.com/piexian/astrbot_plugin_gif_to_video
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Optional

from PIL import Image, UnidentifiedImageError
from PIL.Image import DecompressionBombError  # 单独引入炸弹异常

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import filter
from astrbot.api.provider import ProviderRequest
from astrbot.core.agent.message import TextPart  # extra_user_content_parts 需 ContentPart 对象而非 dict
from astrbot.api.message_components import Image as AstrBotImage
from astrbot.api.star import Context, Star, register


PLUGIN_ID = "astrbot_plugin_gif_vision_helper"
PLUGIN_VERSION = "1.3"
PLUGIN_DESC = "将 QQ 的 GIF 动图转为多帧静态图，让视觉模型真正看懂动图；转述模型支持下拉选择已配置 provider 或自定义 URL/API Key（vibe coding 产物）"

# 事件 extra 键：记录 on_waiting 阶段已拆帧的信息，供 on_llm_request 阶段判断
GIF_FRAMES_EXTRA_KEY = "_gif_vision_frames"


@register(PLUGIN_ID, "YanL & _Se14m", PLUGIN_DESC, PLUGIN_VERSION)
class GifVisionHelper(Star):
    """
    GIF → 多帧 JPEG 抽样 + 提示注入 + 临时文件管理
    """

    def __init__(self, context: Context, config: AstrBotConfig = None) -> None:
        super().__init__(context)

        # 从 WebUI 配置（_conf_schema.json）读取参数，未配置时回退默认值
        cfg = dict(config) if config is not None else {}
        self._max_side: int = int(cfg.get("max_side", 768))
        self._jpeg_quality: int = int(cfg.get("jpeg_quality", 90))
        self._min_frames: int = int(cfg.get("min_frames", 3))
        self._max_frames: int = int(cfg.get("max_frames", 6))
        # 自适应映射饱和点：GIF 总帧数达到该值时拆帧数顶格为 max_frames
        self._saturation_frames: int = int(cfg.get("saturation_frames", 24))
        self._inject_prompt: bool = bool(cfg.get("inject_prompt", True))
        self._cleanup_ttl_hours: float = float(cfg.get("cleanup_ttl_hours", 24))

        # —— 全帧模式 ——
        # 开启后拆帧不再抽样，尽量把 GIF 的全部帧都交给转述模型 / 主模型
        # （受 _all_frames_max 上限保护），满足“转述模型看完所有帧”的诉求
        self._use_all_frames: bool = bool(cfg.get("use_all_frames", False))
        self._all_frames_max: int = int(cfg.get("all_frames_max", 60))

        # —— 拆帧后二次转述（多帧综合转述）——
        # 仅作为 on_waiting 未生效时的兜底：让 AStrBot 的图片转述模型
        # （default_image_caption_provider_id）看完所有帧，生成完整转述交给主模型
        self._caption_after_split: bool = bool(cfg.get("caption_after_split", True))
        self._caption_timeout: float = float(cfg.get("caption_timeout", 30))
        self._caption_prompt: str = str(cfg.get("caption_prompt", "")).strip()
        self._caption_clear_images: bool = bool(cfg.get("caption_clear_images", True))

        # —— 转述模型来源选择（v1.5）——
        # caption_provider_id 非空 → 使用该 provider（下拉选中）；
        # 否则 caption_custom_url 非空 → 自填 OpenAI 兼容接口；
        # 否则 → 跟随 AStrBot 全局图片转述模型（default_image_caption_provider_id）
        self._caption_provider_id: str = str(
            cfg.get("caption_provider_id", "")
        ).strip()
        self._caption_custom_url: str = str(cfg.get("caption_custom_url", "")).strip()
        self._caption_custom_api_key: str = str(
            cfg.get("caption_custom_api_key", "")
        ).strip()
        self._caption_custom_model: str = str(
            cfg.get("caption_custom_model", "")
        ).strip()

        # 仅记录本插件创建的临时帧文件，不碰 AStrBot 自己的 temp 管理
        self._temp_files: set[Path] = set()
        self._temp_files_lock = threading.Lock()

        # 轻量缓存：Path -> 创建时间戳，用于过期清理
        self._temp_cache: dict[Path, float] = {}
        # 临时帧文件 TTL（小时 -> 秒），默认 24 小时
        self._cache_ttl: float = self._cleanup_ttl_hours * 3600

        # Pillow 重采样算法（兼容新旧版本）
        try:
            # Pillow >= 10
            self._resample_lanczos = Image.Resampling.LANCZOS  # type: ignore[attr-defined]
        except Exception:
            # Pillow < 10 仍然可能存在 Image.LANCZOS；再不行就退到 BICUBIC
            self._resample_lanczos = getattr(Image, "LANCZOS", Image.BICUBIC)

        # 保存 AstrBotConfig 引用：用于动态改写 schema 的 options（WebUI 下拉）
        self.config = config

    def _refresh_provider_options(self) -> list[str]:
        """
        将 AStrBot 已配置的 provider 刷新为 caption_provider_id 的 WebUI 下拉选项。
        - 改写内存 schema（self.config.schema），WebUI 配置页实时生效；
        - 同步持久化到 _conf_schema.json，重启/重载插件后仍有基础选项。
        """
        provs = self.context.get_all_providers()
        items: list[tuple[str, str]] = []
        for p in provs or []:
            try:
                pid = p.meta().id
            except Exception:
                continue
            if not pid or any(pid == it[0] for it in items):
                continue
            try:
                model = str(p.get_model() or "")
            except Exception:
                model = ""
            items.append((pid, model))

        ids = [""] + [it[0] for it in items]
        labels = ["跟随全局（auto）"] + [
            it[0] + (f"（{it[1]}）" if it[1] else "") for it in items
        ]

        # 1) 内存 schema：WebUI 配置页实时生效
        cfg_obj = getattr(self, "config", None)
        schema = getattr(cfg_obj, "schema", None) if cfg_obj is not None else None
        if isinstance(schema, dict):
            entry = schema.get("caption_provider_id")
            if isinstance(entry, dict):
                entry["options"] = ids
                entry["labels"] = labels

        # 2) 持久化：_conf_schema.json 兜底（重启/重载插件后仍有选项）
        try:
            schema_file = Path(__file__).resolve().parent / "_conf_schema.json"
            if schema_file.exists():
                data = json.loads(schema_file.read_text(encoding="utf-8"))
                entry = data.get("caption_provider_id")
                if isinstance(entry, dict):
                    entry["options"] = ids
                    entry["labels"] = labels
                    schema_file.write_text(
                        json.dumps(data, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
        except Exception as e:
            logger.debug(f"[{PLUGIN_ID}] 持久化 provider 下拉选项失败: {e}")

        logger.info(f"[{PLUGIN_ID}] caption_provider_id 下拉选项已刷新: {ids}")
        return ids

    def _on_provider_changed(
        self, provider_id: str, provider_type: Any, umo: Optional[str]
    ) -> None:
        """
        provider 增删/切换时的同步回调：自动刷新下拉选项。
        """
        try:
            self._refresh_provider_options()
        except Exception as e:
            logger.debug(f"[{PLUGIN_ID}] provider 变更后刷新下拉选项失败: {e}")

    async def initialize(self) -> None:
        logger.info(f"[{PLUGIN_ID}] 插件已初始化 (v{PLUGIN_VERSION})")
        # 动态刷新 caption_provider_id 下拉选项（v1.4）
        try:
            self._refresh_provider_options()
        except Exception as e:
            logger.debug(f"[{PLUGIN_ID}] 刷新 provider 下拉选项失败: {e}")

        # 打印可用 provider，方便用户配置 caption_provider_id（v1.3）
        try:
            provs = self.context.get_all_providers()
            if provs:
                names = "、".join(
                    f"{p.meta().id}（模型:{p.get_model()}）" for p in provs if p
                )
                logger.info(f"[{PLUGIN_ID}] 可用转述 provider: {names}")
            else:
                logger.info(f"[{PLUGIN_ID}] 当前没有已配置的 chat provider")
        except Exception as e:
            logger.debug(f"[{PLUGIN_ID}] 枚举可用 provider 失败: {e}")

        # provider 增删/切换时自动刷新下拉选项
        try:
            pm = getattr(self.context, "provider_manager", None)
            if pm is not None and hasattr(pm, "register_provider_change_hook"):
                pm.register_provider_change_hook(self._on_provider_changed)
                logger.info(f"[{PLUGIN_ID}] 已注册 provider 变更钩子，下拉选项将自动刷新")
        except Exception as e:
            logger.debug(f"[{PLUGIN_ID}] 注册 provider 变更钩子失败: {e}")

    async def terminate(self) -> None:
        """
        插件卸载时尽量清理自己注册的临时帧文件。
        """
        logger.info(f"[{PLUGIN_ID}] 插件终止，开始清理临时帧文件 …")
        await asyncio.to_thread(self._cleanup_temp_files)

    # -------------------- 临时文件管理 --------------------

    def _register_temp_file(self, path: Path) -> None:
        """
        仅在本插件自己创建的附加帧文件上调用。
        """
        now = time.time()
        with self._temp_files_lock:
            self._temp_files.add(path)
            self._temp_cache[path] = now

    def _cleanup_temp_files(self) -> None:
        """
        在插件终止时调用：强制清理所有已注册的临时帧文件。
        不操作目录，只删除文件本身，避免误伤共享 temp 目录。
        """
        with self._temp_files_lock:
            paths = list(self._temp_files)

        for p in paths:
            try:
                if p.exists():
                    p.unlink()
            except FileNotFoundError:
                pass
            except Exception as e:
                logger.warning(f"[{PLUGIN_ID}] 清理临时文件失败 {p}: {e}")
            finally:
                with self._temp_files_lock:
                    self._temp_files.discard(p)
                    self._temp_cache.pop(p, None)

    def _cleanup_expired_cache(self) -> None:
        """
        按 TTL 清理过期的临时帧文件。

        ⚠ 注意：该方法会被放入 asyncio.to_thread 中执行，
        避免在事件钩子里同步阻塞事件循环。
        """
        now = time.time()
        with self._temp_files_lock:
            items = list(self._temp_cache.items())

        for path, ts in items:
            if now - ts <= self._cache_ttl:
                continue

            try:
                if path.exists():
                    path.unlink()
            except FileNotFoundError:
                pass
            except Exception as e:
                logger.warning(f"[{PLUGIN_ID}] 清理过期临时文件失败 {path}: {e}")
            finally:
                with self._temp_files_lock:
                    self._temp_cache.pop(path, None)
                    self._temp_files.discard(path)

    # -------------------- GIF 检测 + 抽样策略 --------------------

    def _is_gif_file(self, path: Path) -> bool:
        """
        通过魔数判断是否为 GIF。
        即便扩展名是 .jpg/.png，只要 QQ 保留了 GIF 原始二进制，这里仍能识别。
        """
        try:
            with path.open("rb") as f:
                header = f.read(6)
        except FileNotFoundError:
            return False
        except OSError as e:
            logger.warning(f"[{PLUGIN_ID}] 读取文件头失败 {path}: {e}")
            return False

        return header in (b"GIF87a", b"GIF89a")

    def _decide_frame_count(self, total_frames: int, file_size: int) -> int:
        """
        自适应决定抽样帧数：GIF 帧多则拆多、帧少则拆少。

        规则（所有参数均可在 WebUI 配置）：
        1. 总帧数 <= 1：仅 1 帧；
        2. 总帧数 <= min_frames：帧太少，全部保留（信息最完整，拆帧数
           天然不超过总帧数，即“帧少则拆少”）；
        3. 其余情况：按平方根曲线把 [min_frames, saturation_frames] 的总帧数
           映射到 [min_frames, max_frames]——帧越多拆得越多，总帧数达到
           saturation_frames 后顶格为 max_frames（“帧多则拆多”）；
        4. 超大文件惩罚：>5MB 减 1 帧、>10MB 减 2 帧（不低于 min_frames）。
        """
        if total_frames <= 1:
            return 1

        min_frames = self._min_frames
        max_frames = max(self._max_frames, min_frames)
        saturation = max(self._saturation_frames, min_frames + 1)

        # 帧太少：全部保留，保证动作完整
        if total_frames <= min_frames:
            logger.info(
                f"[{PLUGIN_ID}] 自适应拆帧: 总帧数={total_frames}, 体积={file_size}字节, "
                f"决策={total_frames}帧 (帧数<=min_frames={min_frames}，全部保留)"
            )
            return total_frames

        # 平方根曲线：total 从 min_frames 增长到 saturation 时，
        # 拆帧数从 min_frames 平滑逼近 max_frames
        ratio = math.sqrt(
            (total_frames - min_frames) / (saturation - min_frames)
        )
        frames = int(round(min_frames + (max_frames - min_frames) * ratio))
        frames = max(min_frames, min(frames, max_frames))

        if file_size > 10 * 1024 * 1024:
            frames = max(min_frames, frames - 2)
        elif file_size > 5 * 1024 * 1024:
            frames = max(min_frames, frames - 1)

        frames = min(frames, total_frames)
        logger.info(
            f"[{PLUGIN_ID}] 自适应拆帧: 总帧数={total_frames}, 体积={file_size}字节, "
            f"决策={frames}帧 (min={min_frames}, max={max_frames}, 饱和点={saturation})"
        )
        return max(1, frames)

    def _sample_indices(self, n_frames: int, target: int) -> list[int]:
        """
        在 [0, n_frames-1] 区间等间距抽样 target 个帧索引。
        确保包含首尾帧。
        """
        if n_frames <= 0:
            return []
        if target <= 1 or n_frames <= target:
            return list(range(min(n_frames, target)))

        step = (n_frames - 1) / (target - 1)
        indices = sorted({int(round(i * step)) for i in range(target)})
        if not indices:
            return [0]

        indices[0] = 0
        indices[-1] = n_frames - 1
        return indices

    def _resize_frame(self, img: Image.Image, max_side: int) -> Image.Image:
        """
        按最长边等比例缩放到不超过 max_side，使用 LANCZOS（或兼容降级）。
        """
        w, h = img.size
        longest = max(w, h)
        if longest <= max_side:
            return img

        scale = max_side / float(longest)
        new_size = (int(w * scale), int(h * scale))

        try:
            return img.resize(new_size, resample=self._resample_lanczos)
        except Exception as e:
            logger.warning(
                f"[{PLUGIN_ID}] 帧缩放使用 LANCZOS 失败，将使用 Pillow 默认算法: {e}"
            )
            return img.resize(new_size)

    # -------------------- 提示注入 --------------------

    def _inject_preview_hint(self, original_prompt: Optional[str], frame_count: int) -> str:
        """
        为 LLM 注入“这是动图抽帧”的系统提示，尽量不破坏原始 prompt 语义。
        """
        if frame_count > 1:
            hint = (
                f"[系统提示] 本次用户发送的是 GIF 动图，"
                f"插件已将其抽样为 {frame_count} 帧静态图片。"
                f"请综合所有帧理解完整的动作和表情变化，不要只依据第一张图。"
            )
        else:
            hint = (
                "[系统提示] 本次用户发送的是 GIF 动图，"
                "但只成功保留了第一帧静态图片，可能丢失部分动作信息，"
                "请结合上下文和细节进行合理推断。"
            )

        original_prompt = original_prompt or ""
        if hint in original_prompt:
            return original_prompt

        if not original_prompt:
            return hint
        return f"{hint}\n\n{original_prompt}"

    # -------------------- GIF → 多帧 JPEG 核心逻辑 --------------------

    def _convert_gif_to_multi_jpeg(
        self,
        main_path: Path,
        max_side: int,
        target_frames: Optional[int] = None,
    ) -> tuple[list[Path], int]:
        """
        核心：把 main_path 指向的 GIF 文件拆帧为若干 JPEG。

        target_frames 为 None 时按 min/max_frames 自适应抽样；
        传入正整数时（如全帧模式的上限）按该数量等间距拆帧，
        帧数不足时自然取全部帧。

        ⚠ 重要语义约定：
        - 永远不覆盖 main_path（原 GIF / 原始临时文件保持不动），
          所有帧一律输出为独立 `{stem}_f{idx}.jpg` 文件；
        - 任何异常（包括 Pillow 的 DecompressionBombError）都会被捕获并记录日志，
          然后返回 ([], 0)，上层将“放行原始请求”，不拦截也不清空图片。
        """
        try:
            file_size = main_path.stat().st_size
        except FileNotFoundError:
            return [], 0

        paths: list[Path] = []

        try:
            with Image.open(main_path) as im:
                total_frames = getattr(im, "n_frames", 1)

                if target_frames is None:
                    target = self._decide_frame_count(total_frames, file_size)
                else:
                    target = max(1, min(int(target_frames), total_frames))

                indices = self._sample_indices(total_frames, target)
                if not indices:
                    return [], 0

                parent = main_path.parent
                stem = main_path.stem
                suffix = ".jpg"

                real_count = 0

                for frame_idx in indices:
                    try:
                        im.seek(frame_idx)
                        frame = im.convert("RGB")
                    except (EOFError, UnidentifiedImageError):
                        # 某些 GIF 标记帧数比实际可读帧数多，跳过异常帧
                        continue

                    frame_resized = self._resize_frame(frame, max_side)

                    # 每帧都输出独立 JPEG 文件，绝不覆盖原 GIF 文件。
                    # 若把第一帧写回 main_path，会破坏 Pillow 已打开的文件
                    # 句柄，导致后续帧 seek 全部 EOFError，最终只保留首帧。
                    out_path = parent / f"{stem}_f{frame_idx}{suffix}"
                    frame_resized.save(out_path, format="JPEG", quality=self._jpeg_quality)
                    paths.append(out_path)
                    real_count += 1
                    self._register_temp_file(out_path)

                if not paths:
                    return [], 0

                return paths, real_count

        except DecompressionBombError as e:
            # 日志里的炸弹异常，只打 warning
            logger.warning(
                f"[{PLUGIN_ID}] GIF 触发 Pillow DecompressionBomb 防御，"
                f"已放弃拆帧并回退到原始请求: {e}"
            )
            return [], 0

        except Exception as e:
            # 其它真正异常仍然视为 error，保留堆栈便于调试
            logger.error(f"[{PLUGIN_ID}] 处理 GIF 时发生异常: {e}", exc_info=True)
            return [], 0

    # -------------------- on_waiting_llm_request：提前拆帧 --------------------

    @filter.on_waiting_llm_request()
    async def on_waiting_llm_request(self, event: Any) -> None:
        """
        在 AStrBot build_main_agent 之前介入：把消息里的 GIF 拆帧为多张 JPEG，
        并用多帧 Image 组件替换原 GIF 组件。

        这样 AStrBot 的 _build_llm_request 会把所有帧写入 req.image_urls；
        若配置了图片转述模型（default_image_caption_provider_id）且主模型不支持图片，
        _ensure_img_caption 会一次性把全部帧交给转述模型 —— 转述模型看完所有帧后
        生成综合转述，再转述给主模型。全程只调用一次转述。

        注意：本钩子绝不能调用 event.stop_event()，否则会中断整个 LLM 流程。
        任何异常都应静默放行原始请求。
        """
        try:
            msg_obj = getattr(event, "message_obj", None)
            msg_comps = getattr(msg_obj, "message", None)
            if not msg_comps:
                return

            # 异步后台清理过期临时帧文件（不会阻塞当前请求）
            asyncio.create_task(asyncio.to_thread(self._cleanup_expired_cache))

            new_comps = []
            changed = False
            frame_paths_all: list[str] = []
            total_count = 0

            for comp in msg_comps:
                if not isinstance(comp, AstrBotImage):
                    new_comps.append(comp)
                    continue

                try:
                    raw_path = await comp.convert_to_file_path()
                except Exception as e:
                    logger.debug(f"[{PLUGIN_ID}] on_waiting 提取图片路径失败: {e}")
                    new_comps.append(comp)
                    continue

                if not raw_path:
                    new_comps.append(comp)
                    continue

                main_path = Path(raw_path)
                if not self._is_gif_file(main_path):
                    new_comps.append(comp)
                    continue

                # 全帧模式：尽量拆全部帧（受上限保护）；否则自适应抽样
                target = self._all_frames_max if self._use_all_frames else None
                try:
                    frame_paths, frame_count = await asyncio.to_thread(
                        self._convert_gif_to_multi_jpeg,
                        main_path,
                        self._max_side,
                        target,
                    )
                except Exception as e:
                    logger.error(
                        f"[{PLUGIN_ID}] on_waiting 拆帧异常: {e}", exc_info=True
                    )
                    new_comps.append(comp)
                    continue

                if not frame_paths or frame_count <= 0:
                    logger.warning(
                        f"[{PLUGIN_ID}] on_waiting 拆帧无结果，保留原组件: {main_path}"
                    )
                    new_comps.append(comp)
                    continue

                # 用多帧组件替换原 GIF 组件
                for fp in frame_paths:
                    new_comps.append(AstrBotImage.fromFileSystem(str(fp)))
                frame_paths_all.extend(str(p) for p in frame_paths)
                total_count += frame_count
                changed = True
                logger.info(
                    f"[{PLUGIN_ID}] on_waiting 已将 GIF {main_path.name} "
                    f"拆分为 {frame_count} 帧并替换消息组件"
                )

            if not changed:
                return

            # 写回消息组件（不 stop_event，继续后续 LLM 流程）
            msg_obj.message = new_comps
            event.set_extra(
                GIF_FRAMES_EXTRA_KEY,
                {
                    "frame_paths": frame_paths_all,
                    "count": total_count,
                    "use_all_frames": self._use_all_frames,
                },
            )
        except Exception as e:
            logger.warning(
                f"[{PLUGIN_ID}] on_waiting_llm_request 异常，放行原始请求: {e}"
            )

    # -------------------- LLM 请求 Hook --------------------

    @filter.on_llm_request()
    async def on_llm_request(self, event: Any, req: ProviderRequest) -> ProviderRequest:
        """
        在 AStrBot 准备调用 LLM 时拦截请求。

        优先处理 on_waiting 阶段已拆帧的 GIF（事件 extra 标记），
        未标记时回退到方案 A：从 event.message_obj 提取原始 Image 组件，
        统一转为本地路径后继续处理（兼容插件热加载 / 旧路径等场景）。
        """
        frames_extra = event.get_extra(GIF_FRAMES_EXTRA_KEY)
        if isinstance(frames_extra, dict):
            return await self._handle_pre_splitted(event, req, frames_extra)

        # —— 兜底：方案 A（on_waiting 未生效时）——
        image_urls: list[str] = []

        # 1) 优先使用 req.image_urls（未开转述 / 正常视觉请求）
        raw_urls = getattr(req, "image_urls", None)
        if raw_urls and isinstance(raw_urls, list):
            image_urls = [str(u) for u in raw_urls if isinstance(u, str)]

        # 2) 回退：从事件原始消息组件中提取图片（方案 A）
        if not image_urls:
            try:
                msg_comps = getattr(event.message_obj, "message", None) or []
                for comp in msg_comps:
                    if isinstance(comp, AstrBotImage):
                        p = await comp.convert_to_file_path()
                        if p:
                            image_urls.append(p)
                if image_urls:
                    logger.info(
                        f"[{PLUGIN_ID}] req.image_urls 为空，已从 event.message_obj "
                        f"回退提取 {len(image_urls)} 张图片"
                    )
            except Exception as e:
                logger.debug(f"[{PLUGIN_ID}] 回退提取图片失败: {e}")

        if not image_urls:
            return req

        first_path = image_urls[0]
        if not isinstance(first_path, str):
            return req

        main_path = Path(first_path)

        # 仅当本地文件头确认为 GIF 时才介入，避免误伤正常 JPEG
        if not self._is_gif_file(main_path):
            return req

        logger.info(
            f"[{PLUGIN_ID}] on_llm_request 捕获到图片请求，尝试处理 GIF: {main_path}"
        )

        try:
            frame_paths, frame_count = await asyncio.to_thread(
                self._convert_gif_to_multi_jpeg,
                main_path,
                self._max_side,
                self._all_frames_max if self._use_all_frames else None,
            )
        except Exception as e:
            # 理论上不会走到这里，因为内部已经吃掉了异常；这里只做兜底日志
            logger.error(
                f"[{PLUGIN_ID}] GIF 转多帧 JPEG 失败（外层兜底），将回退到原始请求: {e}",
                exc_info=True,
            )
            return req

        # 如果没能成功抽出任何帧，就保持行为与之前一致：完全不改 req
        if not frame_paths or frame_count <= 0:
            return req

        # 第一帧替换原始路径，其余帧追加到 image_urls
        new_urls: list[str] = [str(frame_paths[0])]
        if len(image_urls) > 1:
            new_urls.extend(str(u) for u in image_urls[1:] if isinstance(u, str))
        for extra in frame_paths[1:]:
            new_urls.append(str(extra))

        try:
            req.image_urls = new_urls  # type: ignore[attr-defined]
        except Exception:
            pass

        current_prompt = getattr(req, "prompt", None)
        try:
            if self._inject_prompt:
                req.prompt = self._inject_preview_hint(current_prompt, frame_count)  # type: ignore[attr-defined]
        except Exception:
            pass

        # —— 兜底二次转述：让图片转述模型看完所有帧，再把综合转述交给主模型 ——
        captioned = False
        if self._caption_after_split:
            try:
                captioned = await self._caption_frames_for_main(
                    frame_paths, frame_count, req
                )
                if captioned and self._caption_clear_images:
                    # 已有完整的多帧综合转述，清空图片，避免非视觉主模型报错 / 重复消耗
                    try:
                        req.image_urls = []
                    except Exception:
                        pass
            except Exception as e:
                logger.warning(
                    f"[{PLUGIN_ID}] 拆帧后转述流程异常，回退为多帧图片直传: {e}"
                )

        if captioned and self._caption_clear_images:
            logger.info(
                f"[{PLUGIN_ID}] GIF 已拆分为 {frame_count} 帧，"
                f"转述模型已综合全部帧生成转述，图片已转文字交给主模型"
            )
        else:
            logger.info(
                f"[{PLUGIN_ID}] GIF 已拆分为 {frame_count} 帧 JPEG，"
                f"image_urls 数量从 {len(image_urls)} → {len(new_urls)}"
            )

        return req

    # -------------------- on_waiting 已拆帧后的处理 --------------------

    async def _handle_pre_splitted(
        self,
        event: Any,
        req: ProviderRequest,
        frames_extra: dict,
    ) -> ProviderRequest:
        """
        on_waiting 阶段已把 GIF 拆帧并替换消息组件，此处根据 AStrBot
        的后续处理结果决定放行方式：
        - req.image_urls 已清空：说明 _ensure_img_caption 已用全部帧转述成功，
          主模型只接收文字转述（这是本插件的最优路径）；
        - req.image_urls 非空：主模型支持图片或未配置转述，保持多帧直传，
          若配置了二次转述则用自定义 prompt 兜底转述。
        """
        count = int(frames_extra.get("count", 0) or 0)
        frame_paths = frames_extra.get("frame_paths") or []
        frame_paths = [str(p) for p in frame_paths if isinstance(p, str)]

        # 情况 1：AStrBot 图片转述已完成（image_urls 被清空）
        # → 转述模型已经看过全部帧并生成综合转述，直接放行文字转述
        if not req.image_urls:
            self._strip_frame_attachments(req, frame_paths)
            logger.info(
                f"[{PLUGIN_ID}] 转述模型已看完 {count} 帧生成综合转述，"
                f"主模型将只接收转述文字"
            )
            return req

        # 情况 2：未转述（主模型支持图片 / 未配置转述 provider）
        # → 多帧直传 + 注入 GIF 提示；若配置了二次转述则用自定义 prompt 兜底
        if self._inject_prompt:
            try:
                req.prompt = self._inject_preview_hint(  # type: ignore[attr-defined]
                    getattr(req, "prompt", None), count
                )
            except Exception:
                pass

        if self._caption_after_split and frame_paths:
            try:
                captioned = await self._caption_frames_for_main(
                    frame_paths, count, req
                )
                if captioned and self._caption_clear_images:
                    try:
                        req.image_urls = []  # type: ignore[attr-defined]
                    except Exception:
                        pass
                    self._strip_frame_attachments(req, frame_paths)
                    logger.info(
                        f"[{PLUGIN_ID}] 兜底转述完成（{count} 帧），"
                        f"图片已转文字交给主模型"
                    )
                    return req
            except Exception as e:
                logger.warning(
                    f"[{PLUGIN_ID}] 兜底转述失败，保留多帧直传: {e}"
                )

        logger.info(
            f"[{PLUGIN_ID}] GIF 多帧直传主模型（{count} 帧）"
            f"{'并已注入抽帧提示' if self._inject_prompt else ''}"
        )
        return req

    def _strip_frame_attachments(self, req: ProviderRequest, frame_paths: list[str]) -> None:
        """
        清理 extra_user_content_parts 中指向帧文件的 `[Image Attachment: path ...]`
        文本块。AStrBot 的 _build_llm_request 会给每个帧组件追加一条附件文本，
        主模型已经拿到综合转述时这些路径文本是冗余噪音，应丢弃。
        """
        frame_set = set(frame_paths)
        parts = getattr(req, "extra_user_content_parts", None)
        if not isinstance(parts, list):
            return

        new_parts = []
        for part in parts:
            text = ""
            if isinstance(part, dict):
                text = str(part.get("text", "") or "")
            elif hasattr(part, "text"):
                text = str(getattr(part, "text", "") or "")

            if "[Image Attachment: path " in text:
                ref = text.split("path ", 1)[-1].rstrip("]").strip()
                if ref in frame_set:
                    continue
            new_parts.append(part)

        try:
            req.extra_user_content_parts = new_parts  # type: ignore[attr-defined]
        except Exception:
            pass

    def _build_caption_prompt(self, provider_settings: dict, frame_count: int) -> str:
        """
        组装多帧综合转述 prompt：优先插件配置 caption_prompt，
        其次 AStrBot 全局 image_caption_prompt，最后内置默认。
        """
        prompt = self._caption_prompt
        if not prompt:
            prompt = str(
                provider_settings.get("image_caption_prompt", "") or ""
            ).strip()
        if not prompt:
            prompt = "Please describe the image using Chinese."
        return (
            f"[GIF 多帧转述] 以下 {frame_count} 张图片是一个 GIF 动图的连续帧"
            f"（按时间顺序排列）。请综合所有帧，完整描述画面中的动作过程、"
            f"场景变化、人物/角色表情变化及图中可读文字。\n\n{prompt}"
        )

    def _get_astrbot_caption_provider(self, provider_settings: dict) -> Optional[Any]:
        """
        解析 AStrBot 侧的转述 provider：
        - caption_provider_id 非空且有效：使用下拉指定的 provider；
        - 其余情况 / 指定 provider 不存在：回退到全局图片转述模型
          （default_image_caption_provider_id）；
        - 仍未配置：返回 None（上层跳过拆帧后转述）。
        """
        # 下拉手动指定 provider（v1.5）
        if self._caption_provider_id:
            prov = self.context.get_provider_by_id(self._caption_provider_id)
            if prov is not None:
                logger.info(
                    f"[{PLUGIN_ID}] 使用指定转述 provider: "
                    f"{self._caption_provider_id}"
                )
                return prov
            logger.warning(
                f"[{PLUGIN_ID}] 指定转述 provider 不存在: "
                f"{self._caption_provider_id}，回退到 AStrBot 图片转述模型"
            )

        # auto / 回退：AStrBot 全局图片转述模型
        prov_id = str(
            provider_settings.get("default_image_caption_provider_id", "") or ""
        )
        if not prov_id:
            logger.debug(
                f"[{PLUGIN_ID}] 未配置 default_image_caption_provider_id，"
                f"跳过拆帧后转述"
            )
            return None

        prov = self.context.get_provider_by_id(prov_id)
        if prov is None:
            logger.warning(
                f"[{PLUGIN_ID}] 转述 provider 不存在: {prov_id}，跳过拆帧后转述"
            )
        return prov

    async def _caption_via_custom_http(
        self, frame_paths: list, prompt: str
    ) -> str:
        """
        通过 OpenAI 兼容 /chat/completions 接口调用自填的多模态模型，
        帧图片以 base64 data URL 内联发送。返回转述文本；失败抛出异常由上层捕获。
        """
        import httpx  # 懒加载，避免污染插件导入

        base_url = self._caption_custom_url.rstrip("/")
        if base_url.endswith("/chat/completions"):
            endpoint = base_url
        else:
            endpoint = f"{base_url}/chat/completions"

        content: list[dict] = [{"type": "text", "text": prompt}]
        for p in frame_paths:
            try:
                data = Path(p).read_bytes()
                b64 = base64.b64encode(data).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                        },
                    }
                )
            except Exception as e:
                logger.warning(
                    f"[{PLUGIN_ID}] 自定义转述读取帧图片失败 {p}: {e}"
                )

        payload = {
            "model": self._caption_custom_model,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {"Content-Type": "application/json"}
        if self._caption_custom_api_key:
            headers["Authorization"] = f"Bearer {self._caption_custom_api_key}"

        async with httpx.AsyncClient(timeout=self._caption_timeout) as client:
            resp = await client.post(endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            snippet = str(data)[:300] if isinstance(data, (dict, list)) else str(data)
            logger.warning(
                f"[{PLUGIN_ID}] 自定义转述响应解析失败: {snippet} ({e})"
            )
            return ""
        return (text or "").strip()

    async def _caption_frames_for_main(
        self, frame_paths: list, frame_count: int, req: ProviderRequest
    ) -> bool:
        """
        让选定的多模态转述模型看完 GIF 的所有抽样帧，生成一份完整的“多帧综合转述”，
        替换掉旧转述（旧转述只看过原始 GIF 单图，容易漏掉动作/表情变化），
        再作为用户消息的一部分交给主模型。

        转述模型来源优先级（v1.5）：
        - caption_provider_id 下拉选中 → 使用该 provider；
        - caption_custom_url 非空 → 自填 OpenAI 兼容接口（URL + Key + 模型名）；
        - 均未配置 → 跟随 AStrBot 全局图片转述模型
          （default_image_caption_provider_id）。

        返回 True 表示转述成功并已写入 req.extra_user_content_parts；
        任何失败都会静默回退（保持拆帧直传原行为），不阻塞主请求。
        """
        provider_settings: dict = {}
        try:
            cfg = self.context.get_config()
            ps = (cfg or {}).get("provider_settings", {}) or {}
            if isinstance(ps, dict):
                provider_settings = ps
        except Exception as e:
            logger.debug(f"[{PLUGIN_ID}] 读取 provider_settings 失败: {e}")

        prompt = self._build_caption_prompt(provider_settings, frame_count)

        # 优先级：下拉指定 provider > 自定义 URL > 跟随全局（回退）
        if not self._caption_provider_id and self._caption_custom_url:
            if not (self._caption_custom_url and self._caption_custom_model):
                logger.warning(
                    f"[{PLUGIN_ID}] 自定义转述配置不完整（URL/模型名为空），"
                    f"回退到 AStrBot 图片转述模型"
                )
            else:
                logger.info(
                    f"[{PLUGIN_ID}] 使用自定义转述模型: {self._caption_custom_model} "
                    f"@ {self._caption_custom_url}"
                )
                try:
                    caption = await asyncio.wait_for(
                        self._caption_via_custom_http(frame_paths, prompt),
                        timeout=self._caption_timeout,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        f"[{PLUGIN_ID}] 自定义转述超时（>{self._caption_timeout}s），"
                        f"回退为多帧图片直传"
                    )
                    return False
                except Exception as e:
                    logger.warning(
                        f"[{PLUGIN_ID}] 自定义转述失败: {e}，回退为多帧图片直传"
                    )
                    return False

                if caption:
                    return self._write_caption_to_req(req, caption, frame_count)

        # 未走自定义 → 走 AStrBot provider（下拉指定或全局图片转述模型）
        prov = self._get_astrbot_caption_provider(provider_settings)
        if prov is None:
            return False

        try:
            resp = await asyncio.wait_for(
                prov.text_chat(
                    prompt=prompt,
                    image_urls=[str(p) for p in frame_paths],
                ),
                timeout=self._caption_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"[{PLUGIN_ID}] 拆帧后转述超时（>{self._caption_timeout}s），"
                f"回退为多帧图片直传"
            )
            return False
        except Exception as e:
            logger.warning(
                f"[{PLUGIN_ID}] 拆帧后转述失败: {e}，回退为多帧图片直传"
            )
            return False

        caption = (getattr(resp, "completion_text", "") or "").strip()
        if not caption:
            logger.warning(
                f"[{PLUGIN_ID}] 转述模型返回空文本，回退为多帧图片直传"
            )
            return False
        return self._write_caption_to_req(req, caption, frame_count)

    def _write_caption_to_req(
        self, req: ProviderRequest, caption: str, frame_count: int
    ) -> bool:
        """
        把多帧综合转述写入 req.extra_user_content_parts：
        丢弃原有 <image_caption> 文本块（旧转述只看过原始 GIF 单图），
        替换为本次完整的多帧转述。
        """
        final_text = f"<image_caption>{caption}</image_caption>"

        # 替换旧转述：丢弃 extra_user_content_parts 里原有的 <image_caption> 文本块
        parts = getattr(req, "extra_user_content_parts", None)
        new_parts: list = []
        replaced = False
        if isinstance(parts, list):
            for part in parts:
                text = ""
                if isinstance(part, dict):
                    text = str(part.get("text", "") or "")
                elif hasattr(part, "text"):
                    text = str(getattr(part, "text", "") or "")
                if "<image_caption>" in text:
                    replaced = True
                    continue  # 丢弃旧转述（只看过原始 GIF）
                new_parts.append(part)
        new_parts.append(TextPart(text=final_text))
        try:
            req.extra_user_content_parts = new_parts  # type: ignore[attr-defined]
        except Exception:
            pass

        logger.info(
            f"[{PLUGIN_ID}] 转述模型已综合 {frame_count} 帧生成多帧转述"
            f"{'（替换旧转述）' if replaced else '（新增转述）'}"
        )
        return True
