import { ArrowUpRight, ChevronDown, Globe2 } from "lucide-react";
import type { Result, Run } from "./api";

export function ReferenceReport({ job, run }: { job?: Result; run?: Run }) {
  const study = job?.plan.references ?? run?.report;
  if (!study) return null;
  const reports = study.platforms?.length ? (
    <div className="market-results">
      {study.platforms.map((r) => (
        <span key={r.platform} data-state={r.ingestion?.failed ? "partial" : r.status}>
          <strong>{r.platform}</strong> {r.candidates > 0 ? r.candidates + " 件 " : ""}
          {r.message || "已获取图片"}
          {r.query && (
            <>
              <br />
              搜索「{r.query}」 · {r.encoder} 比对 {r.compared ?? 0} 张 · 排除 {r.rejected ?? 0} 张
            </>
          )}
          {r.ingestion && (
            <>
              <br />
              {!!r.ingestion.mysql && "MySQL 同步 " + r.ingestion.mysql + " 张 · "}
              主体入库 {r.ingestion.subject} · 设计入库 {r.ingestion.design}
              {r.ingestion.duplicate > 0 && " · 重复 " + r.ingestion.duplicate}
              {r.ingestion.filtered > 0 && " · 过滤 " + r.ingestion.filtered}
              {r.ingestion.failed > 0 && " · 失败 " + r.ingestion.failed}
              {r.ingestion.pending > 0 && " · 待处理 " + r.ingestion.pending}
            </>
          )}
        </span>
      ))}
    </div>
  ) : null;
  if (study.status !== "ready")
    return (
      <>
        <div className="ref-fallback">
          <Globe2 />
          {study.message}
        </div>
        {reports}
      </>
    );
  const thumb = (i: number) =>
    !job
      ? "/api/runs/" + run?.id + "/references/" + i
      : "/api/jobs/" + job.id + "/files/reference-" + i + ".jpg";
  const local = study.samples.filter((s) => s.library).length;
  const label = local
    ? local === study.samples.length
      ? "本地参考"
      : "混合参考"
    : study.platforms?.some((r) => r.query)
      ? "同类商品参考"
      : reports && !study.message
        ? "以图搜图"
        : "同类参考";
  return (
    <details className="reference-report">
      <summary>
        <span className="ref-icons" aria-hidden="true">
          {study.samples.slice(0, 3).map((item, i) => (
            <img key={item.url + i} alt="" src={thumb(i)} />
          ))}
        </span>
        <strong>{label}</strong>
        <span>已分析 {study.samples.length} 张</span>
        <ChevronDown />
      </summary>
      <div className="ref-body">
        {reports}
        {study.message && <p>{study.message}</p>}
        <div className="ref-intro">
          <b>{study.category || "按图匹配"}</b> · 从 {study.candidates} 条候选中筛选 ·{" "}
          {study.visual_ranked ? "视觉相似度与构图" : "品类与画面特征"}
        </div>
        <div className="ref-grid">
          {study.samples.map((item, i) => (
            <a
              key={item.url + i}
              href={item.library ? thumb(i) : item.url}
              target="_blank"
              rel="noopener noreferrer"
              referrerPolicy="no-referrer"
              title={item.title + (item.library ? " · 查看本地参考图" : " · 在新窗口打开商品页")}
            >
              <img alt={item.title} src={thumb(i)} />
              <b>
                {study.art?.advice.reference === i + 1 && <span>版式参考</span>}
                {item.store}{" "}
                {item.demo ? (
                  <span>示例</span>
                ) : (
                  item.role && item.role !== "展示图" && <span>{item.role}</span>
                )}
                <ArrowUpRight />
              </b>
              {item.similarity != null && <small>余弦相似度 {item.similarity.toFixed(3)}</small>}
              {item.design_quality != null && (
                <small>设计评分 {Math.round(item.design_quality * 100)}/100</small>
              )}
              <small>
                {item.position} · {item.tone}
              </small>
              <small>
                {item.copy_source} · {item.writing}
              </small>
            </a>
          ))}
        </div>
        <dl>
          {[
            ["构图", study.composition],
            ["风格", study.visual],
            ["文案", study.writing],
          ].map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
        <small>
          {local > 0 && "相似度仅在同一库内比较。"}
          {study.ocr ? "已检查图中文字，文字不足时参考标题或描述。" : "使用标题或描述分析文案。"}
          参考图仅用于构图和风格，请核对本品文案与包装。
        </small>
      </div>
    </details>
  );
}
