# -*- coding: utf-8 -*-
"""不联网、不排队的离线自检：验证看护器状态机（补排 / 重试 / 暂停）。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch

calls = []


def fake_enqueue(seed):
    calls.append(seed)
    return "fake-%d" % seed


watch.enqueue = fake_enqueue
watch.save = lambda st: None
watch.log = lambda m: None

now = time.time()
ok = 0
bad = []

# 1) 段完成后续排节点没排下一段 → 30s 后补排
st = {"status": "waiting", "seed": 4, "next": 5, "total": 21, "wait_since": now - 40, "paused": False}
watch.do_pending_actions(st)
if st["status"] == "queued" and calls == [5]:
    ok += 1
else:
    bad.append(("补排", st["status"], calls))

# 2) 还没到宽限时间 → 不动
calls.clear()
st = {"status": "waiting", "seed": 4, "next": 5, "total": 21, "wait_since": now - 5, "paused": False}
watch.do_pending_actions(st)
if st["status"] == "waiting" and not calls:
    ok += 1
else:
    bad.append(("宽限内不动", st["status"], calls))

# 3) 重试到点 → 重排同一段
calls.clear()
st = {"status": "retrying", "seed": 7, "next": 8, "total": 21, "retry": 1, "retry_at": now - 1, "paused": False}
watch.do_pending_actions(st)
if st["status"] == "queued" and calls == [7]:
    ok += 1
else:
    bad.append(("重试同段", st["status"], calls))

# 4) 暂停状态 → 什么都不做
calls.clear()
st = {"status": "retrying", "seed": 7, "next": 8, "total": 21, "retry": 1, "retry_at": now - 1, "paused": True}
watch.do_pending_actions(st)
if not calls:
    ok += 1
else:
    bad.append(("暂停不动作", st["status"], calls))

# 5) 第一次失败 → 进入重试
st = {"status": "running", "seed": 9, "retry": 0, "paused": False}
watch.retry_or_pause(st, "测试失败")
if st["status"] == "retrying" and st["retry"] == 1:
    ok += 1
else:
    bad.append(("首次失败转重试", st))

# 6) 连续失败到上限 → 暂停并记住断点段号
st = {"status": "running", "seed": 9, "retry": watch.MAX_RETRY, "paused": False}
watch.retry_or_pause(st, "测试失败")
if st["status"] == "paused" and st["next"] == 9:
    ok += 1
else:
    bad.append(("上限后暂停", st))

# 7) 全部跑完 → done
calls.clear()
st = {"status": "waiting", "seed": 21, "next": 22, "total": 21, "wait_since": now - 40, "paused": False}
watch.do_pending_actions(st)
if st["status"] == "done" and not calls:
    ok += 1
else:
    bad.append(("跑完收工", st["status"], calls))

# 8) 从外部队列里识别续排节点与 seed
prompt = {
    "481": {"class_type": "SeedNode", "inputs": {"seed": 12, "control": "fixed"}},
    "729": {"class_type": "A_MiniMaxH3AutoChainAll", "inputs": {"seed": ["481", 0], "enable": True}},
}
ctx = watch.chain_ctx(prompt)
if ctx and ctx["seed"] == 12 and ctx["seed_node"] == "481":
    ok += 1
else:
    bad.append(("识别 seed", ctx))

print("通过 %d/8" % ok)
for b in bad:
    print("失败:", b)
