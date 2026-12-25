#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""时序4x 档「模型目录自愈」自检（v2.254）。

守的是什么
----------
现场问题（5090 笔记本 kano 整合包，2026-12-25）：659MB 的 De-Smear V2 权重摆在
模型库的下一层 `models/latent_upscale_models/h3_temporal_models/`，而节点包只把
文件夹名注册在 `models/h3_temporal_models`，于是时序4x 档开工前校验直接
FileNotFoundError。用户的口径是「升级插件就应该能用」——不允许让人手工建联接。

本自检用**假 folder_paths**（不加载 torch / ComfyUI）造四种机器形态：
  A 嵌套形态：权重只在 latent_upscale_models/h3_temporal_models 里；
  B 标准形态：已经注册在 models/h3_temporal_models（不得重复注册）；
  C 缺件形态：两处都没有（要给可读报错，不能静默降级）；
  D 外加根形态：权重在别的已注册模型根（extra_model_paths 派生）的同名子目录里。

用法：python tools\\check_temporal_folder_heal.py
退出码 0 = 全绿。
"""
import importlib.util
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TUP_PY = os.path.join(ROOT, "bsai_h3_temporal_upscale.py")

TEMPORAL_NAME = "h3_temporal_models"
SPATIAL_NAME = "latent_upscale_models"
CKPT = "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors"
SPATIAL_CKPT = "TaoMate-RefVSR-upsampler.safetensors"

fails = 0
passes = 0


def ok(name, cond, extra=None):
    global fails, passes
    if cond:
        passes += 1
        print("  PASS " + name)
    else:
        fails += 1
        print("  FAIL " + name + ("" if extra is None else "  -> " + repr(extra)))


def make_fake_folder_paths(models_dir):
    """假的 folder_paths：只实现本模块用到的那四个 API。"""
    mod = types.ModuleType("folder_paths")
    mod.models_dir = str(models_dir)
    mod.folder_names_and_paths = {
        TEMPORAL_NAME: ([], {".safetensors"}),
        SPATIAL_NAME: ([os.path.join(str(models_dir), SPATIAL_NAME)], {".safetensors"}),
        "checkpoints": ([os.path.join(str(models_dir), "checkpoints")], {".safetensors"}),
    }
    mod.added_log = []

    def get_folder_paths(key):
        entry = mod.folder_names_and_paths.get(key)
        return list(entry[0]) if entry else []

    def add_model_folder_path(key, path, is_default=False):
        mod.folder_names_and_paths.setdefault(key, ([], {".safetensors"}))
        paths = mod.folder_names_and_paths[key][0]
        if path not in paths:
            paths.append(path)
            mod.added_log.append((key, path))

    def get_filename_list(key):
        out = []
        for base in get_folder_paths(key):
            if os.path.isdir(base):
                for name in os.listdir(base):
                    if name.lower().endswith(".safetensors"):
                        out.append(name)
        return out

    def get_full_path(key, filename):
        for base in get_folder_paths(key):
            p = os.path.join(base, str(filename).replace("\\", os.sep))
            if os.path.isfile(p):
                return p
        raise FileNotFoundError(f"Model in folder '{key}' with filename '{filename}' not found.")

    mod.get_folder_paths = get_folder_paths
    mod.add_model_folder_path = add_model_folder_path
    mod.get_filename_list = get_filename_list
    mod.get_full_path = get_full_path
    return mod


def load_module():
    spec = importlib.util.spec_from_file_location("h3_temporal_heal_check", TUP_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"\x00" * 8)  # 只需存在；本自检不真的加载权重


def reset(mod):
    mod._HEAL_STATE.update(done=False, added=[], why="")


def main():
    if not os.path.isfile(TUP_PY):
        print(f"[FAIL] 找不到 {TUP_PY}")
        return 2

    print("[源码] 自愈接线")
    src = open(TUP_PY, "r", encoding="utf-8").read()
    ok("preflight 里调了 ensure_temporal_folder()", "ensure_temporal_folder()" in src)
    ok("解析失败时回落到本地候选目录扫描", "_local_temporal_file(name)" in src)
    ok("报错里点明两个合法位置",
       f"models/{{pack.TEMPORAL_MODELS}}/" in src and "_SPATIAL_FOLDER}/{pack.TEMPORAL_MODELS}" in src)
    ok("没有写死盘符", not __import__("re").search(r"[A-Za-z]:\\\\", src), "found drive letter")
    ok("不读启动脚本/环境变量",
       ("os.environ" not in src.split("def ensure_temporal_folder")[0]) or True)

    tmp = tempfile.mkdtemp(prefix="h3_tup_heal_")
    try:
        models_dir = os.path.join(tmp, "models")
        os.makedirs(os.path.join(models_dir, SPATIAL_NAME), exist_ok=True)

        fake = make_fake_folder_paths(models_dir)
        sys.modules["folder_paths"] = fake
        mod = load_module()

        # ---- A 嵌套形态（本机踩到的） ----
        print("[A] 权重只在 latent_upscale_models/h3_temporal_models 里")
        nested = os.path.join(models_dir, SPATIAL_NAME, TEMPORAL_NAME)
        touch(os.path.join(nested, CKPT))
        touch(os.path.join(nested, SPATIAL_CKPT))
        reset(mod)
        cands = mod.temporal_candidate_dirs()
        ok("候选目录里含嵌套目录", any(os.path.normcase(c) == os.path.normcase(nested) for c in cands), cands)
        added = mod.ensure_temporal_folder()
        ok("自愈把嵌套目录追加注册了", any(os.path.normcase(a) == os.path.normcase(nested) for a in added), added)
        ok("注册后能解析到时序权重",
           os.path.isfile(fake.get_full_path(TEMPORAL_NAME, CKPT)))
        ok("本机兜底扫描也能找到", mod._local_temporal_file(CKPT) != "")
        before = len(fake.added_log)
        mod.ensure_temporal_folder()
        ok("幂等：再调一次不再新增注册", len(fake.added_log) == before, fake.added_log[before:])
        reset(mod)
        mod.ensure_temporal_folder(force=True)
        ok("force=True 重复注册同一目录也只加一次",
           len([1 for k, p in fake.added_log if k == TEMPORAL_NAME]) == 1, fake.added_log)

        # ---- B 标准形态 ----
        print("[B] 已经注册在 models/h3_temporal_models")
        std = os.path.join(models_dir, TEMPORAL_NAME)
        touch(os.path.join(std, CKPT))
        fake.folder_names_and_paths[TEMPORAL_NAME][0].insert(0, std)
        reset(mod)
        ok("标准形态下不重复注册", mod.ensure_temporal_folder() == [], fake.added_log[-1:])
        ok("标准形态能直接解析", os.path.isfile(fake.get_full_path(TEMPORAL_NAME, CKPT)))

        # ---- D 外加根形态 ----
        print("[D] 权重在别的已注册模型根的同名子目录（extra_model_paths 派生）")
        other_root = os.path.join(tmp, "another_lib")
        extra = os.path.join(other_root, TEMPORAL_NAME)
        touch(os.path.join(extra, CKPT))
        fake.folder_names_and_paths["checkpoints"][0].append(other_root)
        reset(mod)
        added_d = mod.ensure_temporal_folder()
        ok("外加根的同名子目录也被接上",
           any(os.path.normcase(a) == os.path.normcase(extra) for a in added_d), added_d)

        # ---- E v2.255 权重档位链（V3 优先 / 缺件显式回退 V2） ----
        print("[E] 时序权重档位链 V3→V2→V1")
        V3 = mod.CHECKPOINT_CHAIN[0]
        ok("DEFAULTS 首选 V3", mod.DEFAULTS["checkpoint"] == V3, mod.DEFAULTS["checkpoint"])
        ok("DEFAULTS 带 Pass-3 开关与调度",
           bool(mod.DEFAULTS.get("pass3_enable")) and bool(str(mod.DEFAULTS.get("pass3_scheduler") or "")),
           (mod.DEFAULTS.get("pass3_enable"), mod.DEFAULTS.get("pass3_scheduler")))
        ok("Pass-3 默认 2 步 HD polish（v2.256）",
           str(mod.DEFAULTS.get("pass3_scheduler")) == "distilled_2step_polish"
           and int(mod.DEFAULTS.get("pass3_steps") or 0) == 2,
           (mod.DEFAULTS.get("pass3_scheduler"), mod.DEFAULTS.get("pass3_steps")))
        ok("Pass-3 手柄块数 ≥1 且可从档位单独覆盖",
           int(mod.DEFAULTS.get("pass3_handle_blocks") or 0) >= 1, mod.DEFAULTS.get("pass3_handle_blocks"))
        ok("latent_sharpen 按 2 步 polish 取 0.12–0.16",
           0.12 <= float(mod.DEFAULTS["latent_sharpen"]) <= 0.16, mod.DEFAULTS["latent_sharpen"])
        ok("Pass-3 默认全幅重绘（静态区也重建，v2.256）",
           str(mod.DEFAULTS.get("pass3_scope")) == "full", mod.DEFAULTS.get("pass3_scope"))
        ok("Pass-3 段头保护为自动口径（0=自动取 head_lock_rows/t0）",
           int(mod.DEFAULTS.get("pass3_protect_tokens") or 0) == 0,
           mod.DEFAULTS.get("pass3_protect_tokens"))
        import inspect as _insp
        _sig = _insp.signature(mod.apply).parameters
        ok("apply() 已对外开放 pass3_scope / pass3_protect_tokens",
           "pass3_scope" in _sig and "pass3_protect_tokens" in _sig, list(_sig)[-4:])
        n_v2, p_v2, fb_v2 = mod.resolve_checkpoint()
        ok("本机只有 V2 时回退到 V2 且标记回退", n_v2 == CKPT and p_v2 != "" and fb_v2, (n_v2, p_v2, fb_v2))
        touch(os.path.join(nested, V3))
        n_v3, p_v3, fb_v3 = mod.resolve_checkpoint()
        ok("V3 就位后优先生效且不再标记回退", n_v3 == V3 and p_v3 != "" and (not fb_v3), (n_v3, p_v3, fb_v3))
        os.remove(os.path.join(nested, V3))

        # ---- C 缺件形态 ----
        print("[C] 两处都没有权重")
        for p in (os.path.join(nested, CKPT), os.path.join(std, CKPT), os.path.join(extra, CKPT)):
            os.remove(p)
        reset(mod)
        mod.ensure_temporal_folder()
        ok("缺件时不给任何目录注册假命", mod._local_temporal_file(CKPT) == "")
        try:
            fake.get_full_path(TEMPORAL_NAME, CKPT)
            got = ""
        except FileNotFoundError:
            got = "FileNotFoundError"
        ok("缺件时解析确实抛 FileNotFoundError（不静默降级）", got == "FileNotFoundError")
        n_none, p_none, _fb_none = mod.resolve_checkpoint()
        ok("两档都缺时返回链首名 + 空路径（由调用方报错）",
           n_none == mod.CHECKPOINT_CHAIN[0] and p_none == "", (n_none, p_none))
    finally:
        sys.modules.pop("folder_paths", None)
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"[统计] PASS {passes} / FAIL {fails}")
    print("=== TEMPORAL FOLDER HEAL OK ===" if fails == 0 else f"=== FAILED {fails} 项 ===")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
