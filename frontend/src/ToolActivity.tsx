import { useState } from "react";
import {
  ChevronDown,
  Check,
  AlertCircle,
  LoaderCircle,
  CircleX,
  Scan,
  ScanSearch,
  PanelsTopLeft,
  Search,
  Images,
  ImagePlus,
  PencilLine,
  Eye,
  Wrench,
} from "lucide-react";
import type { Run, ToolEvent } from "./api";
import "./activity.css";

const icons: Record<string, typeof Scan> = {
  inspect_product: Scan,
  search_subjects: ScanSearch,
  search_designs: PanelsTopLeft,
  search_products: Search,
  analyze_references: Images,
  create_product_set: ImagePlus,
  revise_product_set: PencilLine,
  show_product_image: Eye,
};
const duration = (ms: number) =>
  ms < 100 ? "< 0.1 秒" : (ms / 1000).toFixed(1) + " 秒";

const labels: Record<string, string> = {
  chat: "对话决策",
  agent_decision: "子 Agent 决策",
  copy_angles: "多角度文案创作",
  copy_facts: "文案事实核验",
  copywriting: "文案创作",
  copy_judge: "文案独立评审",
  concept: "图文识别",
  reference: "参考图分析",
  category: "品类识别",
  creative: "创意策划",
  particles: "颗粒定位",
  screen: "空景复核",
  review: "成品质检",
  image: "背景生图",
  edit: "参考图生图",
};

const roles: Record<string, string> = {
  supervisor: "主 Agent",
  product: "商品分析",
  retrieval: "竞品检索",
  marketing: "营销文案",
  visual: "视觉设计",
  quality: "质量评审",
};

const work: Record<string, string> = {
  inspect_product: "识别商品",
  verify_source: "核对底图",
  verify_materials: "核对素材",
  verify_revision: "核对旧版主体",
  search_subjects: "检索主体库",
  search_designs: "检索设计库",
  search_products: "搜索竞品",
  analyze_references: "筛选参考图",
  lookup_catalog: "检索目录",
  study_layout: "分析版式",
  draft_copy: "初拟文案",
  plan_campaign: "策划卖点",
  edit_campaign: "精修文案",
  selling_copy: "评审文案",
  revise_copy: "更新文案",
  direct_shots: "规划分镜",
  generate_plate: "生成背景",
  compose_white: "白底合成",
  compose_candidates: "比较构图",
  repair_layout: "重排版式",
  render_revision: "重绘",
  screen_plate: "复核背景",
  evaluate_layout: "评估版式",
  review_campaign: "整套择优",
  review_exports: "复核一致性",
  check_delivery: "交付检查",
};
const frames: Record<string, string> = {
  scene: "海报",
  feature: "卖点",
  detail: "细节",
  white: "白底",
};

const observed: Record<string, string> = {
  measure_source: "原片画质",
  measure_coverage: "同类覆盖",
  compare_evidence: "卖点依据",
  read_composition: "构图策略",
  measure_legibility: "版式可读性",
};
const strategies: Record<string, string> = {
  detailed: "加强核验",
  wide: "扩大候选",
  strict: "严格检查",
  产品说明: "产品说明",
  日常对话: "日常对话",
  设计叙事: "设计叙事",
};

function Delegations({ audit }: { audit: NonNullable<Run["execution"]> }) {
  const entries = audit.delegations;
  if (!entries?.length) return null;
  const used = [...new Set(entries.map((step) => step.agent))];
  return (
    <details className="activity-plan team-log">
      <summary>
        主 Agent 调度 · {used.length} 个角色 · {entries.length} 次委派
      </summary>
      <div className="team-meters">
        {used.map((id) => {
          const meter = audit.agents?.[id];
          return (
            meter && (
              <div key={id}>
                <strong>{roles[id] ?? id}</strong>
                <span>
                  工具 {meter.steps}/{meter.limits.steps}
                </span>
                <span>
                  模型请求 {meter.requests}/{meter.limits.requests}
                </span>
                {!!meter.limits.images && (
                  <span>
                    生图 {meter.images}/{meter.limits.images}
                  </span>
                )}
                {!!meter.tokens && (
                  <span>
                    Token {meter.tokens.toLocaleString()}/
                    {meter.limits.tokens.toLocaleString()}
                  </span>
                )}
              </div>
            )
          );
        })}
        {!!audit.estimated && (
          <small>Token 含预留额度，实际消耗以模型回执为准。</small>
        )}
      </div>
      {entries.map((step, i) => (
        <div className="team-action" key={i} data-outcome={step.status}>
          <span>
            {i + 1} · {roles[step.agent] ?? step.agent}
          </span>
          <span>
            {frames[step.shot] && frames[step.shot] + " · "}
            {work[step.tool] ?? step.tool}
            {step.status === "empty"
              ? " · 无候选"
              : step.status === "repair"
                ? " · 需重排"
                : step.status === "failed"
                  ? " · 失败"
                  : step.count
                    ? " · " + step.count + " 张"
                    : ""}
            {step.probe && observed[step.probe] && (
              <small className="team-choice">
                {step.policy === "model"
                  ? "模型决策"
                  : step.policy === "fallback"
                    ? "回退本地"
                    : "本地决策"}
                {" · " + observed[step.probe]}
                {step.variant &&
                  strategies[step.variant] &&
                  " · " + strategies[step.variant]}
              </small>
            )}
          </span>
          <span>{duration(step.elapsed_ms)}</span>
        </div>
      ))}
    </details>
  );
}

function Usage({ audit }: { audit: NonNullable<Run["execution"]> }) {
  const amount = audit.cost_cny;
  return (
    <div className="usage-summary">
      <strong>本轮模型用量</strong>
      <div>
        {audit.requests} 次请求 · 已确认{" "}
        {(audit.confirmed_tokens ?? 0).toLocaleString()} Token
        {amount != null && <> · 已知费用估算 ¥{amount}</>}
        {!!audit.unpriced && <> · {audit.unpriced} 次费用未知</>}
      </div>
      {!!audit.estimated && (
        <div>
          另预留 {audit.estimated.toLocaleString()} Token，未确认实际用量
        </div>
      )}
      {audit.calls?.map((call, index) => (
        <div className="usage-call" key={index}>
          <span>
            {call.agent && roles[call.agent] && roles[call.agent] + " · "}
            {labels[call.operation] ?? "模型请求"}
            {call.error &&
              (call.http_status
                ? " · HTTP " + call.http_status
                : call.error === "timeout"
                  ? " · 超时"
                  : " · 失败")}
          </span>
          <span>
            {duration(call.elapsed_ms)}
            {call.total_tokens != null && " · " + call.total_tokens + " Token"}
            {call.cost_cny != null && " · ¥" + call.cost_cny}
          </span>
        </div>
      ))}
      {!!audit.blocked.length && <div>已拦截 · {audit.blocked.join("、")}</div>}
      <div>费用按配置费率估算，以服务商账单为准。</div>
      {audit.trace_id && <code>Trace ID {audit.trace_id}</code>}
    </div>
  );
}

export function ToolActivity({ run }: { run: Run }) {
  const [expanded, setExpanded] = useState<boolean | null>(null);
  const latest = new Map<string, ToolEvent>();
  for (const event of run.events)
    if (event.call_id) latest.set(event.call_id, event);
  const calls = Array.from(latest.values());
  const live = run.state === "running";
  const warning = calls.some((c) => c.status === "warning");
  const open = expanded ?? (live || warning || run.state === "failed");
  const last = calls.at(-1);
  const audit = run.execution;
  const showUsage =
    !!audit &&
    (!!audit.requests || !!audit.blocked.length || run.state === "failed");
  if (!last && !live && !showUsage) return null;
  const event = run.events.at(-1);
  const title =
    live && event?.type === "QUEUE_STATE" && event.detail
      ? event.detail
      : live
        ? !last
          ? "正在理解需求"
          : last.status
            ? "正在安排下一步"
            : last.detail || last.label
        : run.state === "failed"
          ? "本轮已中断"
          : warning
            ? "工具调用已结束，有提示"
            : last
              ? "已完成 " + calls.length + " 步"
              : "查看本轮用量";
  return (
    <section className="activity" data-live={live}>
      <button
        type="button"
        aria-label={title}
        aria-expanded={open}
        onClick={() => setExpanded(!open)}
        disabled={!last && !showUsage}
      >
        {live ? <LoaderCircle className="spin" /> : <Wrench />}
        <span role="status">
          {title}
          {live ? "…" : ""}
        </span>
        {(last || showUsage) && <ChevronDown className="disclosure" />}
      </button>
      {open && last && (
        <ol aria-label="工具调用过程">
          {calls.map((call) => {
            const Icon = icons[call.name] ?? Wrench;
            const State =
              call.status === "done"
                ? Check
                : call.status === "warning"
                  ? AlertCircle
                  : call.status === "failed"
                    ? CircleX
                    : LoaderCircle;
            return (
              <li key={call.call_id} data-status={call.status ?? "running"}>
                <span className="activity-icon">
                  <Icon />
                </span>
                <div>
                  <strong>{call.label}</strong>
                  {call.detail && (
                    <div className="activity-detail">{call.detail}</div>
                  )}
                  {!call.status && call.progress != null && (
                    <progress
                      value={call.progress}
                      max={100}
                      aria-label={call.label}
                    />
                  )}
                </div>
                <span className="activity-state">
                  {call.status === "warning"
                    ? "提示"
                    : call.status === "failed"
                      ? "失败"
                      : call.status === "done"
                        ? call.elapsed_ms == null
                          ? "完成"
                          : duration(call.elapsed_ms)
                        : "执行中"}
                  <State className={call.status ? "" : "spin"} />
                </span>
              </li>
            );
          })}
        </ol>
      )}
      {open && audit && <Delegations audit={audit} />}
      {open && !!audit?.planning?.length && (
        <details className="activity-plan">
          <summary>规划与调整 · {audit.planning.length} 条</summary>
          {audit.planning.map((item, index) => (
            <p key={index}>{item.detail}</p>
          ))}
        </details>
      )}
      {open && showUsage && audit && <Usage audit={audit} />}
    </section>
  );
}
