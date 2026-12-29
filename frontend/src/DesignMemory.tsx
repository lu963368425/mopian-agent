import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { BookHeart, Heart, Plus, ThumbsDown, Trash2, Check, ChevronRight } from "lucide-react";
import { api, errorMessage } from "./api";
import { Dialog } from "./Dialog";
import "./memory.css";

const fields = {
  palette: [
    "主色板",
    {
      amber: "暖金",
      jade: "薄荷绿",
      lagoon: "湖蓝",
      cobalt: "冰蓝",
      oat: "米白",
      rose: "粉色",
      citrus: "黄青",
    },
  ],
  anchor: ["主体位置", { left: "靠左", center: "居中", right: "靠右" }],
  face: [
    "标题字形",
    {
      heavy: "粗黑标题",
      brush: "手写标题",
      display: "紧凑字体",
      book: "常规字体",
    },
  ],
  strategy: ["创意方向", { studio: "摄影棚", graphic: "动感海报", editorial: "杂志编排" }],
  copy_mode: ["附加文案", { title: "只留主标题", none: "不加文字" }],
  series: ["套图风格", { unified: "统一风格", varied: "多样风格" }],
  props: ["场景道具", { minimal: "不加道具" }],
} as const;
const tints: Record<string, string> = {
  amber: "#e6a043",
  jade: "#68ac8d",
  lagoon: "#55acc6",
  cobalt: "#6891d7",
  oat: "#e1d1b3",
  rose: "#e7a9b9",
  citrus: "#d3c64a",
};
const reasons = {
  like: "已设为佳作",
  palette: "换个色调",
  face: "换种字体",
  anchor: "调整主体位置",
  copy_like: "喜欢这类文案",
  copy_dislike: "少用这类文案",
  less_text: "减少文案",
  less_props: "减少道具",
};
type Rules = Partial<Record<keyof typeof fields, string | null>>;
type Reason = keyof typeof reasons;
type Rating = {
  scope: string;
  job: string;
  reason: Reason;
  category: string;
  rules: Rules;
};
type Settings = {
  enabled: boolean;
  revision: number;
  personal: Rules;
  active: string;
  brands: { id: string; name: string; rules: Rules }[];
};
type Memory = Settings & { feedback: Rating[] };
const activeBrand = (m: Settings) => m.brands.find((b) => b.id === m.active);
function useStore() {
  const [data, setData] = useState<Memory>();
  const [error, setError] = useState("");
  const [saving, save] = useState(false);
  const tick = useRef(0);
  async function refresh() {
    const version = ++tick.current;
    try {
      const next = await api<Memory>("memory");
      if (tick.current === version) {
        setData(next);
        setError("");
      }
    } catch (e) {
      if (tick.current === version) setError(errorMessage(e));
    }
  }
  useEffect(() => {
    void refresh();
    const focus = () => void refresh();
    window.addEventListener("focus", focus);
    return () => window.removeEventListener("focus", focus);
  }, []);
  async function write(method: string, body?: object, suffix = "") {
    save(true);
    ++tick.current;
    try {
      const next = await api<Memory>("memory" + suffix, {
        method,
        ...(body && {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
      });
      ++tick.current;
      setData(next);
      setError("");
      return next;
    } finally {
      save(false);
    }
  }
  const vote = (job: string, reason: Reason | "undo", snapshot = data!) =>
    write(
      "POST",
      { revision: snapshot.revision, scope: snapshot.active, job, reason },
      "/feedback",
    );
  return { data, error, saving, write, vote, refresh };
}
const Context = createContext<ReturnType<typeof useStore> | null>(null);
export function MemoryProvider({ children }: { children: ReactNode }) {
  const store = useStore();
  return <Context.Provider value={store}>{children}</Context.Provider>;
}
export function useMemory() {
  return useContext(Context)!;
}
export function MemoryStatus({ open, compact }: { open: () => void; compact: boolean }) {
  const { data, error } = useMemory();
  const brand = data && activeBrand(data)?.name;
  const label = error ? "记忆不可用" : !data?.enabled ? "记忆已暂停" : brand || "设计记忆";
  if ((!data && !error) || (!compact && !error && data?.enabled && !brand)) return null;
  return (
    <button className="memory-status" title={"设计记忆 · " + label} onClick={open}>
      <BookHeart />
      <span>{label}</span>
    </button>
  );
}

function Fields({
  value,
  update,
  brand,
}: {
  value: Rules;
  update: (v: Rules) => void;
  brand: boolean;
}) {
  return (
    <div className="memory-grid">
      {(Object.keys(fields) as (keyof Rules)[]).map((k) => {
        const [label, options] = fields[k];
        return (
          <label key={k}>
            {label}
            <div className={k === "palette" && value.palette ? "with-tint" : ""}>
              {k === "palette" && value.palette && (
                <i style={{ background: tints[value.palette] }} />
              )}
              <select
                aria-label={label}
                value={value[k] || ""}
                onChange={(e) => update({ ...value, [k]: e.target.value || null })}
              >
                <option value="">{brand ? "沿用个人偏好" : "自动选择"}</option>
                {Object.entries(options).map(([key, title]) => (
                  <option key={key} value={key}>
                    {title}
                  </option>
                ))}
              </select>
            </div>
          </label>
        );
      })}
    </div>
  );
}

export function MemoryPanel({ close }: { close: () => void }) {
  const { data, error, refresh } = useMemory();
  if (!data || error)
    return (
      <Dialog title="设计记忆" close={close}>
        <p>{error || "正在读取偏好…"}</p>
        {error && (
          <button className="mini" onClick={refresh}>
            重新读取
          </button>
        )}
      </Dialog>
    );
  return <SettingsPanel initial={data} close={close} />;
}

function SettingsPanel({ initial, close }: { initial: Memory; close: () => void }) {
  const { saving, write, vote } = useMemory();
  const [page, show] = useState(initial.active ? 1 : 0);
  const [draft, set] = useState(initial);
  const [baseline, rebase] = useState(initial);
  const [failure, fail] = useState("");
  const [confirm, ask] = useState("");
  const brand = activeBrand(draft);
  const ratings = draft.feedback.filter((r) => r.scope === draft.active);
  function patch(changes: Partial<Memory>) {
    set({ ...draft, ...changes });
    ask("");
    fail("");
  }
  function updateBrand(changes: Partial<Settings["brands"][number]>) {
    patch({
      brands: draft.brands.map((b) => (b === brand ? { ...b, ...changes } : b)),
    });
  }
  function add() {
    const id = crypto.randomUUID().replaceAll("-", "");
    patch({
      active: id,
      brands: [...draft.brands, { id, name: "", rules: {} }],
    });
  }
  const dirty = JSON.stringify(baseline) !== JSON.stringify(draft);
  async function submit() {
    const { active, enabled, brands, personal, revision } = draft;
    const names = brands.map((b) => b.name.trim().toLowerCase());
    if (names.some((n) => !n) || new Set(names).size !== names.length) {
      show(1);
      fail("请填写品牌名称，并确保名称不重复。");
      return;
    }
    try {
      await write("PUT", { active, enabled, brands, personal, revision });
      close();
    } catch (e) {
      fail(errorMessage(e));
    }
  }
  async function remove(job: string) {
    try {
      const next = await vote(job, "undo", draft);
      set(next);
      rebase(next);
      fail("");
    } catch (e) {
      fail(errorMessage(e));
    }
  }
  async function clear() {
    try {
      await write("DELETE", undefined, "?revision=" + draft.revision);
      close();
    } catch (e) {
      fail(errorMessage(e));
    }
  }
  return (
    <Dialog title="设计记忆" close={() => !saving && close()}>
      <div className="memory-panel">
        <div className="row memory-switch">
          <div>
            <b>跨对话沿用设计</b>
            <small>{draft.enabled ? "本次明确提出的要求优先" : "已暂停，原有记忆仍会保留"}</small>
          </div>
          <button
            role="switch"
            aria-label="跨对话沿用设计"
            aria-checked={draft.enabled}
            onClick={() => patch({ enabled: !draft.enabled })}
          >
            <span />
          </button>
        </div>
        <div className="memory-tabs">
          {["个人偏好", "品牌规范", "作品反馈"].map((t, i) => (
            <button
              key={t}
              aria-pressed={page === i}
              onClick={() => {
                show(i);
                ask("");
              }}
            >
              {t}
              {i === 2 && ratings.length > 0 ? " · " + ratings.length : ""}
            </button>
          ))}
        </div>
        {page === 0 && (
          <>
            <p>新对话会沿用这些偏好。选中品牌后，优先使用它的规范。</p>
            <Fields
              value={draft.personal}
              update={(personal) => patch({ personal })}
              brand={false}
            />
          </>
        )}
        {page === 1 && (
          <>
            <p>保存后将使用所选品牌。不同品牌的佳作与反馈分开记录。</p>
            <div className="row memory-brands">
              <select
                aria-label="当前品牌"
                value={draft.active}
                onChange={(e) => patch({ active: e.target.value })}
              >
                <option value="">不使用品牌规范</option>
                {draft.brands.map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.name || "未命名品牌"}
                  </option>
                ))}
              </select>
              <button
                className="mini"
                disabled={draft.brands.length >= 30 || draft.brands.some((b) => !b.name.trim())}
                onClick={add}
              >
                <Plus />
                新增品牌
              </button>
            </div>
            {brand && (
              <>
                <div className="row">
                  <input
                    aria-label="品牌名称"
                    autoFocus={!brand.name}
                    placeholder="输入品牌名称"
                    maxLength={32}
                    value={brand.name}
                    onChange={(e) => updateBrand({ name: e.target.value })}
                  />
                  <button className="icon" aria-label="删除当前品牌" onClick={() => ask("brand")}>
                    <Trash2 />
                  </button>
                </div>
                <Fields value={brand.rules} update={(rules) => updateBrand({ rules })} brand />
              </>
            )}
          </>
        )}
        {page === 2 && (
          <>
            <p>
              当前范围为{brand?.name || "个人"}
              。新套图会参考同类佳作，按反馈调整未被品牌规范和个人偏好指定的选项。
            </p>
            {dirty && <small>请先保存修改，再管理反馈。</small>}
            <div className="memory-history">
              {!ratings.length && (
                <div className="memory-empty">
                  <Heart />
                  在套图下方选择「设为佳作」或「需要调整」即可记录。
                </div>
              )}
              {ratings.map((r) => (
                <div className="row" key={r.job}>
                  <a
                    href={"/api/jobs/" + r.job + "/files/scene.jpg"}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <img
                      alt="查看作品"
                      src={"/api/jobs/" + r.job + "/files/scene-small.jpg"}
                      loading="lazy"
                    />
                  </a>
                  <div>
                    <strong>{r.category || "品类待确认"}</strong>
                    <small>
                      {reasons[r.reason]}
                      {r.rules.palette &&
                        " · " +
                          fields.palette[1][r.rules.palette as keyof (typeof fields.palette)[1]]}
                    </small>
                  </div>
                  <button
                    className="mini"
                    disabled={dirty || saving}
                    onClick={() => void remove(r.job)}
                  >
                    撤销
                  </button>
                </div>
              ))}
            </div>
          </>
        )}
        {failure && (
          <div className="error" role="alert">
            {failure}
          </div>
        )}
        {confirm ? (
          <div className="memory-confirm">
            <b>
              {confirm === "brand"
                ? "删除该品牌及其全部反馈？保存后生效。"
                : "立即清空所有品牌、个人偏好和作品反馈？作品和对话仍会保留。"}
            </b>
            <div className="delete-actions">
              <button className="mini" onClick={() => ask("")}>
                取消
              </button>
              <button
                disabled={saving}
                className="primary"
                onClick={() =>
                  confirm === "brand"
                    ? patch({
                        brands: draft.brands.filter((b) => b !== brand),
                        active: "",
                      })
                    : void clear()
                }
              >
                确认删除
              </button>
            </div>
          </div>
        ) : (
          <div className="row memory-actions">
            <button disabled={saving} onClick={() => ask("clear")}>
              清空记忆
            </button>
            <button className="primary" disabled={saving} onClick={submit}>
              {saving ? "保存中…" : "保存设置"}
            </button>
          </div>
        )}
        <small>
          保存在本机，按浏览器区分。使用在线模型时，仅传递匹配的设计选项，不发送品牌档案和历史作品。
        </small>
      </div>
    </Dialog>
  );
}

export function WorkFeedback({ job }: { job: string }) {
  const { data, saving, vote } = useMemory();
  const [more, expand] = useState(false);
  const [error, fail] = useState("");
  if (!data?.enabled || job === "demo") return null;
  const previous = data.feedback.find((r) => r.job === job && r.scope === data.active)?.reason;
  const liked = previous === "like";
  const other = previous && !liked;
  async function choose(reason: Reason | "undo") {
    try {
      await vote(job, previous === reason ? "undo" : reason);
      fail("");
      expand(false);
    } catch (e) {
      fail(errorMessage(e));
    }
  }
  return (
    <>
      <button
        disabled={saving}
        className="mini memory-like"
        aria-pressed={liked}
        title={"记入" + (activeBrand(data)?.name || "个人") + "的同类参考"}
        onClick={() => choose("like")}
      >
        <Heart fill={liked ? "currentColor" : "none"} />
        {liked ? "已设为佳作" : "设为佳作"}
      </button>
      <button
        disabled={saving}
        className="mini memory-like"
        aria-pressed={!!other}
        onClick={() => expand(true)}
      >
        <ThumbsDown />
        {other ? reasons[previous!] : "设计与文案反馈"}
      </button>
      {error && !more && <small role="alert">{error}</small>}
      {more && (
        <Dialog title="下次怎样调整？" close={() => expand(false)}>
          <p>
            保存到{activeBrand(data)?.name || "个人"}
            的同类商品反馈中。每套作品保留最近一次选择，原图不变。文案反馈只调整同类商品的选稿偏好，可随时撤销。
          </p>
          <div className="memory-reasons">
            {(Object.keys(reasons) as Reason[])
              .filter((k) => k !== "like")
              .map((k) => (
                <button key={k} disabled={saving} onClick={() => choose(k)}>
                  {reasons[k]}
                  {previous === k ? <Check /> : <ChevronRight />}
                </button>
              ))}
          </div>
          {previous && (
            <button className="mini" onClick={() => choose("undo")} disabled={saving}>
              撤销反馈
            </button>
          )}
          {error && <div role="alert">{error}</div>}
        </Dialog>
      )}
    </>
  );
}
