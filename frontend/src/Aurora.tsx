import { useEffect, useRef } from "react";

// 根据页面实际宽度绘制两条交错的粒子曲面，输入时不重绘。
export function Aurora() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d");
    if (!ctx) return;
    function draw() {
      if (!ctx) return;
      const w = canvas.clientWidth,
        h = canvas.clientHeight,
        d = Math.min(2, window.devicePixelRatio || 1);
      if (!w || !h) return;
      canvas.width = w * d;
      canvas.height = h * d;
      ctx.scale(d, d);
      const gradient = ctx.createLinearGradient(0, 0, w, 0);
      ["#12bde3", "#3989ff", "#5877ff", "#a074fb", "#d671e0", "#f587ac"].forEach((c, i) =>
        gradient.addColorStop(i / 5, c),
      );
      ctx.fillStyle = gradient;
      let seed = 81;
      const rand = () => {
        seed = (seed * 16807) % 2147483647;
        return seed / 2147483647;
      };
      const paths = Math.max(105, Math.floor(w / 5));
      for (let j = 0; j < 42; j++) {
        const t = j / 41;
        for (let i = -3; i < paths + 3; i++) {
          const x = (i + t * 2) / paths;
          const y =
            0.68 -
            0.27 * Math.sin(6.75 * x + 1.53 + t * 2.05) +
            0.07 * Math.sin(11 * x + t * 3) +
            t * 0.34;
          const u = Math.abs(t - 0.48);
          const fuzz = 1.2 + Math.pow(u, 3) * 240;
          const cy = y * h + (rand() - 0.48) * fuzz;
          ctx.globalAlpha =
            (0.14 + 0.35 * rand()) * (1 - u * 1.3) * Math.min(1, Math.max(0, (h - cy) / 40));
          ctx.beginPath();
          ctx.arc(x * w + (rand() - 0.5) * fuzz * 0.51, cy, 0.51 + rand() * 0.66, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      for (let i = 0; i < w * 0.68; i++) {
        const x = rand(),
          y = rand();
        ctx.globalAlpha = 0.32 * y * rand();
        ctx.beginPath();
        ctx.arc(w * x, h * y, 0.25 + rand(), 0, Math.PI * 2);
        ctx.fill();
      }
    }
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);
  return (
    <div className="aurora" aria-hidden="true">
      <canvas ref={ref} />
    </div>
  );
}
