// BSAI · PrefixStream 续写帧数双向联动
// =================================================================
// 目的：让「帧数补足」和「续写重叠」永远保持同一个数值，不再出现
//   736 MiniMaxPrefixCacheConfig.continuation_frames = 22
//   473 A_MiniMaxH3StoryboardRefVideo.frame_bonus 的来源 Int = 39
// 这种一边 22 一边 39 的情况（那天会让段尾又短 0.67s）。
//
// 配对关系（不是靠节点 id，而是靠真实连线识别）：
//   Int 节点（数字字面量） → 473.frame_bonus
//   该 Int 与图上所有 MiniMaxPrefixCacheConfig 的 continuation_frames 互通。
//
// 联动方向：
//   1) 点 736 面板上的 5/22/39/56/73… 或改它的值 → Int 立刻跟着变
//   2) 改 Int 的 Number → 736 立刻跟着变（不在档位表里的数会吸附到最近档位）
//   3) 加载工作流时以 736 为准（736 才是裁剪口径，它大就必须补够）
//   4) 队列提交前再强制对齐一次（兜底，保证真正开跑的口径一定一致）
//
// 只做数值同步，不改任何节点结构、不改后端、不写工作流文件。

import { app } from "../../../scripts/app.js";

const CFG_TYPE = "MiniMaxPrefixCacheConfig";
const PACK_TYPE = "A_MiniMaxH3StoryboardRefVideo";
const CFG_WIDGET = "continuation_frames";
const BONUS_INPUT = "frame_bonus";
const NUM_WIDGET = "Number";
const MIN_FRAMES = 5;

let _locked = false;

const num = (v) => {
    const n = Number(String(v ?? "").replace(/[^\d.+-]/g, ""));
    return Number.isFinite(n) ? n : NaN;
};

const typeOf = (n) => n && (n.comfyClass || n.type);
const widgetOf = (n, name) => n?.widgets?.find((w) => w.name === name);

function allNodes() {
    return app.graph?._nodes || [];
}

function cfgNodes() {
    return allNodes().filter((n) => typeOf(n) === CFG_TYPE);
}

// 736 面板可选档位（后端是 COMBO，值是字符串）
function allowedFrames(w) {
    let vals = w?.options?.values;
    if (typeof vals === "function") {
        try { vals = vals(w); } catch { vals = null; }
    }
    if (!Array.isArray(vals)) return [];
    return vals.map(num).filter((v) => Number.isFinite(v) && v >= MIN_FRAMES);
}

function nearestAllowed(list, v) {
    if (!list.length) return Math.max(MIN_FRAMES, Math.round(v));
    let best = list[0];
    let dist = Math.abs(list[0] - v);
    for (const x of list) {
        const d = Math.abs(x - v);
        if (d < dist) { dist = d; best = x; }
    }
    return best;
}

function linkOf(node, linkId) {
    const g = node?.graph || app.graph;
    if (!g || linkId == null) return null;
    const raw = g.links;
    if (Array.isArray(raw)) return raw[linkId] || null;
    if (raw?.get) return raw.get(linkId) || null;
    return raw?.[linkId] || null;
}

// 找出所有「接了 473.frame_bonus」的 Int 节点
function bonusIntNodes() {
    const found = new Set();
    for (const n of allNodes()) {
        if (typeOf(n) !== PACK_TYPE) continue;
        const inp = (n.inputs || []).find((i) => i.name === BONUS_INPUT);
        if (!inp || inp.link == null) continue;
        const link = linkOf(n, inp.link);
        if (!link) continue;
        const origin = n.graph?.getNodeById?.(link.origin_id) || app.graph?.getNodeById?.(link.origin_id);
        if (origin && widgetOf(origin, NUM_WIDGET)) found.add(origin);
    }
    return [...found];
}

function writeWidget(node, name, value) {
    const w = widgetOf(node, name);
    if (!w) return false;
    if (String(w.value) === String(value)) return false;
    w.value = value;
    try { w.callback?.(value); } catch (e) { console.warn("[BSAI 帧数联动] widget callback 异常：", e); }
    node.setDirtyCanvas?.(true, true);
    return true;
}

// 736 → Int
function pushCfgToInts(reason = "") {
    if (_locked) return 0;
    const targets = bonusIntNodes();
    if (!targets.length) return 0;
    let changed = 0;
    _locked = true;
    try {
        for (const cfg of cfgNodes()) {
            const w = widgetOf(cfg, CFG_WIDGET);
            const frames = num(w?.value);
            if (!Number.isFinite(frames)) continue;
            for (const t of targets) if (writeWidget(t, NUM_WIDGET, String(frames))) changed++;
        }
        if (reason) console.log(`[BSAI 帧数联动] ${reason}：736=${num(widgetOf(cfgNodes()[0], CFG_WIDGET)?.value)} → Int=${targets.map((t) => String(widgetOf(t, NUM_WIDGET)?.value)).join("/")}${changed ? "（已同步）" : "（本就一致）"}`);
    } finally {
        _locked = false;
    }
    return changed;
}

// Int → 736（非档位值吸附到最近档位，再回写 Int，保证两边同值）
function pushIntToCfgs(source) {
    if (_locked) return;
    const sw = widgetOf(source, NUM_WIDGET);
    const raw = num(sw?.value);
    if (!Number.isFinite(raw) || raw < MIN_FRAMES) return;
    const cfgs = cfgNodes();
    if (!cfgs.length) return;
    _locked = true;
    try {
        let snapped = raw;
        for (const cfg of cfgs) {
            const cw = widgetOf(cfg, CFG_WIDGET);
            if (!cw) continue;
            snapped = nearestAllowed(allowedFrames(cw), raw);
            if (snapped !== raw) writeWidget(source, NUM_WIDGET, String(snapped));
            writeWidget(cfg, CFG_WIDGET, String(snapped));
            break;
        }
        if (snapped !== raw) {
            console.log(`[BSAI 帧数联动] ${raw} 不在 736 档位表内，已吸附为 ${snapped}`);
            app.extensionManager?.toast?.add?.({
                severity: "info",
                summary: "续写帧数已吸附",
                detail: `${raw} 不在 736 档位表内，两边统一为 ${snapped} 帧`,
                life: 4000,
            });
        }
    } finally {
        _locked = false;
    }
}

// 给 widget 挂监听（幂等，只包一层）
function watch(node, name, handler) {
    const w = widgetOf(node, name);
    if (!w || w.__bsaiFrameSync) return;
    const prev = w.callback;
    w.callback = function (...args) {
        const r = prev?.apply(this, args);
        try { handler(node); } catch (e) { console.warn("[BSAI 帧数联动] 同步失败：", e); }
        return r;
    };
    w.__bsaiFrameSync = true;
}

function bindAll(reason = "") {
    for (const cfg of cfgNodes()) watch(cfg, CFG_WIDGET, () => pushCfgToInts("面板改动"));
    for (const t of bonusIntNodes()) watch(t, NUM_WIDGET, (n) => pushIntToCfgs(n));
    if (reason) console.log(`[BSAI 帧数联动] ${reason}：绑定完成`);
}

function auditAndAlign() {
    bindAll();
    const cfgs = cfgNodes();
    const targets = bonusIntNodes();
    if (cfgs.length && !targets.length) {
        console.warn("[BSAI 帧数联动] 图里有 736 续写配置，但没有任何 Int 接在 473.frame_bonus 上 —— 段尾仍会短掉「续写重叠帧数」那么多帧。");
        return;
    }
    // 加载/提交时以 736 为准
    pushCfgToInts("对齐检查");
}

// 「运镜锚点 1f (Origin 1f)」+ 多段接力 = 每段段首被钉到同一个全局原点画面：
// 段首 22 帧跨段重复，同时不再承接上一段尾巴（实测 段首vs段首 0.99 / 段首vs上段尾 0.35）。
// 提交前显式告警，避免又一次静默出废片。
let _anchorWarned = "";
function guardAnchorMode() {
    for (const cfg of cfgNodes()) {
        const anchor = String(widgetOf(cfg, "anchor_sink_mode")?.value ?? "");
        const frames = num(widgetOf(cfg, CFG_WIDGET)?.value);
        if (/origin\s*1f|global\s*rope|运镜锚点/i.test(anchor) && frames > 0) {
            const key = `${anchor}|${frames}`;
            if (_anchorWarned === key) return;
            _anchorWarned = key;
            console.error(
                `[BSAI 锚点护栏] 736 现在是「${anchor}」+ 重叠 ${frames}f：多段接力时每段段首都会被钉到同一个全局原点画面（段首重复、也不再接上一段尾巴）。一镜到底请改用「⚪ 关闭（常规续写）」，或直接点「⚡ 一镜到底★」。`
            );
        }
    }
}

// 提交前的最后一道闸：graphToPrompt 是「把画布序列化成 API payload」的唯一入口，
// 在这里再对齐一次，无论前面某个连线/回调有没有漏掉，跑出去的数值一定一致。
function installQueueGuard() {
    if (app.__bsaiFrameSyncGuard || typeof app.graphToPrompt !== "function") return;
    const orig = app.graphToPrompt;
    app.graphToPrompt = async function (...args) {
        try { auditAndAlign(); } catch (e) { console.warn("[BSAI 帧数联动] 提交前对齐失败：", e); }
        try { guardAnchorMode(); } catch (e) { console.warn("[BSAI 锚点护栏] 检查失败：", e); }
        return orig.apply(this, args);
    };
    app.__bsaiFrameSyncGuard = true;
    console.log("[BSAI 帧数联动] 已接管 graphToPrompt，提交前强制对齐");
}

app.registerExtension({
    name: "BSAI.PrefixStreamFrameSync",
    setup() {
        installQueueGuard();
        setTimeout(() => auditAndAlign(), 0);
    },
    nodeCreated(node) {
        const t = typeOf(node);
        if (t === CFG_TYPE) watch(node, CFG_WIDGET, () => pushCfgToInts("面板改动"));
        else if (t === PACK_TYPE) setTimeout(() => bindAll(), 0);
    },
    loadedGraphNode(node) {
        const t = typeOf(node);
        if (t === CFG_TYPE || t === PACK_TYPE) setTimeout(() => bindAll(), 0);
    },
    onConnectionsChange() {
        // 连线变化后重新识别配对（防抖）
        clearTimeout(app.__bsaiFrameSyncTimer);
        app.__bsaiFrameSyncTimer = setTimeout(() => bindAll(), 120);
    },
    async afterConfigureGraph() {
        setTimeout(() => auditAndAlign(), 0);
    },
});
