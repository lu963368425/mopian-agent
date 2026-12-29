import { useEffect, useState, type RefObject } from "react";
import { ArrowUp, Plus, X, LoaderCircle } from "lucide-react";
import { styles, roleNames, extraRoles, type ExtraRole, type Draft, type Style } from "./api";
import { ModelPicker, type PickerProps } from "./ModelPicker";

export function LocalPhoto({ image, onSize }: { image: File; onSize?: (w: number, h: number) => void }) {
  const [src, url] = useState("");
  useEffect(() => {
    const path = URL.createObjectURL(image);
    url(path);
    return () => URL.revokeObjectURL(path);
  }, [image]);
  return src ? <img src={src} alt={image.name} onLoad={({ currentTarget }) => onSize?.(currentTarget.naturalWidth, currentTarget.naturalHeight)} /> : null;
}
export function Composer({
  draft,
  setDraft,
  catalog,
  selection,
  select,
  send,
  focusRef,
  fileRef,
  choose,
  busy,
  home,
  error,
}: {
  draft: Draft;
  setDraft: (d: Draft) => void;
  send: () => void;
  focusRef: RefObject<HTMLTextAreaElement>;
  fileRef: RefObject<HTMLInputElement>;
  choose: (image: File | File[], role?: ExtraRole | "master") => void;
  busy: boolean;
  home: boolean;
  error: string;
} & PickerProps) {
  useEffect(() => {
    const el = focusRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(156, el.scrollHeight) + "px";
  }, [draft.text, focusRef]);
  const [size, setSize] = useState<{ file: File; w: number; h: number }>();
  const canSend = !!(draft.text.trim() || draft.image) && !busy && !!selection;
  const offline =
    selection?.chat_model_id === "local" &&
    selection.image_model_id === "local" &&
    (["off", "local"].includes(selection.search_mode) ||
      !catalog?.search_modes.some((m) => m.id === "web"));
  return (
    <div className="compose-stack">
      <div className="composer">
        {draft.image && (
          <div className="upload-row">
            <div className="attachment">
              <LocalPhoto image={draft.image} onSize={(w, h) => setSize({ file: draft.image!, w, h })} />
              <button
                className="clear icon"
                onClick={() => setDraft({ text: draft.text, image: null })}
                aria-label="移除图片"
              >
                <X />
              </button>
            </div>
            <div className="upload-status">
              <strong>
                {draft.text.trim() ? "已添加商品底图" : "直接发送，自动设计四张商品图"}
              </strong>
              {size?.file === draft.image && size && Math.max(size.w, size.h) < 1200 && !draft.viewSet && (
                <small role="status" style={{ color: "#975213" }}>
                  仅 {size.w} × {size.h} px，放大后可能模糊。
                  {draft.master ? (
                    <>已选 {draft.master.name}，核对通过后使用原片。
                      <button type="button" disabled={busy} onClick={() => setDraft({ ...draft, master: undefined })}>移除原片</button>
                    </>
                  ) : (
                    <label style={{ color: "#354dd7", cursor: "pointer" }}>
                      补充同一照片的高清原片
                      <input type="file" hidden disabled={busy} accept="image/png,image/jpeg,image/webp" onChange={(e) => {
                        if (e.target.files?.[0]) choose(e.target.files[0], "master");
                        e.target.value = "";
                      }} />
                    </label>
                  )}
                </small>
              )}
              <small>
                {offline ? "仅在本地处理" : "所选服务可能接收对话、底图和含附图的成品缩略图"}
              </small>
            </div>
          </div>
        )}
        {draft.image && (
          <div className="extra-photos" role="group" aria-label="同款附图">
            {draft.viewSet && draft.viewSet.roles.some((role) => !draft[role]) && (
              <div className="reused-views">
                <span>
                  沿用原作品的
                  {draft.viewSet.roles
                    .filter((role) => !draft[role])
                    .map((role) => roleNames[role])
                    .join("、")}
                </span>
                <button type="button" onClick={() => setDraft({ ...draft, viewSet: undefined })}>
                  取消复用
                </button>
              </div>
            )}
            <span>选填</span>
            {extraRoles.map((role) => {
              const label = roleNames[role];
              const image = draft[role];
              return (
                <div className="photo-slot" key={role}>
                  <label
                    title={
                      role === "loose"
                        ? "请用纯色背景，实物之间留出空隙"
                        : role === "detail"
                          ? "同款商品的细节近照"
                          : "同款商品的完整" + label + "，请用纯色或透明背景"
                    }
                  >
                    <input
                      type="file"
                      aria-label={label}
                      accept="image/jpeg,image/webp,image/png"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) choose(file, role);
                        e.target.value = "";
                      }}
                    />
                    {image ? <LocalPhoto image={image} /> : <Plus />}
                    {!image && label}
                  </label>
                  {image && (
                    <select
                      className="view-role"
                      aria-label={label + "用途"}
                      value={role}
                      onChange={(e) => {
                        const dest = e.target.value as ExtraRole;
                        setDraft({ ...draft, [dest]: image, [role]: draft[dest] });
                      }}
                    >
                      {extraRoles.map((key) => (
                        <option key={key} value={key}>
                          {roleNames[key]}
                        </option>
                      ))}
                    </select>
                  )}
                  {image && (
                    <button
                      type="button"
                      aria-label={"移除" + label}
                      onClick={() => setDraft({ ...draft, [role]: undefined })}
                    >
                      <X />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        )}
        {draft.image && (
          <div className="poster-tones" role="group" aria-label="主海报色调">
            <span>主海报</span>
            {([undefined, "warm", "garden", "cool"] as const).map((style: Style | undefined) => (
              <button
                type="button"
                key={style || "auto"}
                disabled={busy}
                aria-pressed={draft.style === style}
                onClick={() => setDraft({ ...draft, style })}
              >
                {style && <i className={style} aria-hidden="true" />}
                {style ? styles[style] : "自动搭配"}
              </button>
            ))}
          </div>
        )}
        <textarea
          ref={focusRef}
          aria-label="消息"
          rows={1}
          maxLength={2000}
          placeholder={
            draft.image
              ? "可留空，或补充品名、卖点…"
              : home
                ? "拖入商品底图，或先说说你的想法…"
                : "继续描述想法，或告诉我哪里需要调整…"
          }
          value={draft.text}
          onChange={(e) => setDraft({ ...draft, text: e.target.value })}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing &&
              e.keyCode !== 229
            ) {
              e.preventDefault();
              if (canSend) {
                send();
              }
            }
          }}
        />
        <div className="compose-row">
          <input
            hidden
            type="file"
            multiple
            accept="image/jpeg,image/webp,image/png"
            aria-label="选择底图"
            ref={fileRef}
            onChange={(e) => {
              choose(Array.from(e.target.files || []));
              e.target.value = "";
            }}
          />
          <button
            className="icon add"
            title="上传商品底图"
            aria-label="上传商品底图"
            onClick={() => {
              fileRef.current?.click();
            }}
          >
            <Plus />
          </button>
          <span className="rule" />
          <ModelPicker {...{ catalog, selection, select, busy }} />
          <button
            className="icon send"
            disabled={!canSend}
            title="发送 · Enter"
            aria-label="发送"
            onClick={() => {
              send();
            }}
          >
            {busy ? <LoaderCircle className="spin" /> : <ArrowUp />}
          </button>
        </div>
      </div>
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
    </div>
  );
}
