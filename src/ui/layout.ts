// Shared geometry. The CSS uses the same numbers (--u, --m, --r, --bar), set on the root from here.
export interface Insets { top: number; right: number; bottom: number; left: number }
export interface Layout {
  W: number; H: number;
  /** design unit: 1 px at 1920×1080 */
  u: number;
  /** left and right margin; on ultrawide displays the interface stays inside a 2.1:1 field, on phones it stays clear of the notch */
  m: number; r: number;
  /** letterbox bar height, also the top of the line */
  bar: number;
  /** x of the vertical line, y of its two ends */
  x: number; top: number; bottom: number;
}

export function computeLayout(W: number, H: number, safe: Insets): Layout {
  const u = Math.min(2.6, Math.max(0.36, Math.min(W / 1920, H / 1080)));
  const wide = (W - H * 2.1) / 2, small = Math.min(W, H) < 500;
  const m = Math.max(100 * u, small ? 24 : 60, wide * (small ? 0 : 1), safe.left + 14);
  const r = Math.max(100 * u, 60, wide * (small ? 0 : 1), safe.right + 54); // the altitude labels stand in the right margin
  const bar = Math.max(H * 0.105, Math.min(H * 0.14, (H - W / 2.39) / 2), safe.top + 30, safe.bottom + 16);
  return { W, H, u, m, r, bar, x: Math.round(W - r) + 0.5, top: Math.round(bar), bottom: Math.round(H - bar) };
}
