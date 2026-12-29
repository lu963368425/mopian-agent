import { useEffect, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";
import { api, errorMessage, type Text, type Result, type Shot } from "./api";

export function Dialog({
  title,
  close,
  children,
  large = false,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
  large?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog
      className={large ? "large" : ""}
      ref={ref}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="dialog-inner">
        <div className="row">
          <h2>{title}</h2>
          <button className="icon" aria-label="关闭" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

export function Editor({
  job,
  shot,
  close,
  save,
}: {
  job: Result;
  shot: Shot;
  close: () => void;
  save: (j: Result) => void;
}) {
  const [text, write] = useState<Text>(shot.text!);
  const [busy, wait] = useState(false);
  const [err, warning] = useState("");
  async function commit() {
    wait(true);
    try {
      const result = await api<Result>("jobs/" + job.id + "/shots/" + shot.kind, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(text),
      });
      save(result);
    } catch (e) {
      warning(errorMessage(e));
    } finally {
      wait(false);
    }
  }
  return (
    <Dialog
      close={() => {
        if (!busy) close();
      }}
      title={"编辑文案 · " + shot.label}
    >
      <form
        className="edit-form"
        onSubmit={(e) => {
          e.preventDefault();
          void commit();
        }}
      >
        <label>
          主标题
          <input
            required
            maxLength={16}
            value={text.headline}
            onChange={(e) => write({ ...text, headline: e.target.value })}
          />
        </label>
        <label>
          副标题
          <input
            maxLength={36}
            value={text.subtitle}
            onChange={(e) => write({ ...text, subtitle: e.target.value })}
          />
        </label>
        <small>仅重排当前图片的文字，保留商品和背景。</small>
        {err && (
          <div className="error" role="alert">
            {err}
          </div>
        )}
        <button className="primary" disabled={busy || !text.headline.trim()}>
          {busy ? "正在排版…" : "保存并更新"}
        </button>
      </form>
    </Dialog>
  );
}
