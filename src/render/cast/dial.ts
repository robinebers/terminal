// Wrist altimeter dial, drawn to a canvas. 0-13,000 ft, one turn = 14,000 ft; yellow = open now, red = too low.
const S = 512, C = S / 2; const ang = (kft: number) => (kft / 14) * Math.PI * 2 - Math.PI / 2;
export class Dial {
  readonly canvas = new OffscreenCanvas(S, S); private c = this.canvas.getContext('2d', { willReadFrequently: true })!; private back = new OffscreenCanvas(S, S); private shown = NaN;
  constructor() {
    const c = this.back.getContext('2d')!; c.fillStyle = '#e9e7df'; c.fillRect(0, 0, S, S);
    const arc = (a: number, b: number, col: string) => { c.beginPath(); c.arc(C, C, 236, ang(a), ang(b)); c.arc(C, C, 196, ang(b), ang(a), true); c.closePath(); c.fillStyle = col; c.fill(); }; arc(0, 2.5, '#c8201a'); arc(2.5, 3.5, '#f0b818');
    c.strokeStyle = '#141414'; for (let i = 0; i <= 130; i++) { const a = ang(i / 10), big = i % 10 === 0, mid = i % 5 === 0; c.lineWidth = big ? 9 : mid ? 5 : 2.5; c.beginPath(); c.moveTo(C + Math.cos(a) * 240, C + Math.sin(a) * 240); const r = big ? 196 : mid ? 208 : 220; c.lineTo(C + Math.cos(a) * r, C + Math.sin(a) * r); c.stroke(); }
    c.fillStyle = '#121212'; c.textAlign = 'center'; c.textBaseline = 'middle'; for (let i = 0; i <= 13; i++) { const a = ang(i); c.font = `800 ${i > 9 ? 50 : 60}px "Helvetica Neue", Arial, sans-serif`; c.fillText('' + i, C + Math.cos(a) * 158, C + Math.sin(a) * 158 + 3); }
    c.font = '700 21px "Helvetica Neue", Arial, sans-serif'; c.fillText('FEET x 1000', C, C + 66); c.font = '800 25px "Helvetica Neue", Arial, sans-serif'; c.fillText('ALTUS', C, C - 62);
  }
  pixels() { return this.c.getImageData(0, 0, S, S).data; }
  /** Redraws when the needle moved visibly. Returns true when the canvas changed. */
  draw(metres: number): boolean {
    const k = Math.max(-0.4, Math.min(13.6, (metres * 3.28084) / 1000)); if (Math.abs(k - this.shown) < 0.004) return false; this.shown = k; const c = this.c; c.drawImage(this.back, 0, 0);
    c.save(); c.translate(C, C); c.rotate(ang(k) + Math.PI / 2); c.shadowColor = 'rgba(0,0,0,.45)'; c.shadowBlur = 9; c.shadowOffsetX = 4; c.shadowOffsetY = 6; c.fillStyle = '#101010'; c.beginPath(); c.moveTo(-11, 58); c.lineTo(11, 58); c.lineTo(8, -120); c.lineTo(0, -216); c.lineTo(-8, -120); c.closePath(); c.fill(); c.shadowColor = 'transparent'; c.fillStyle = '#e2461c'; c.beginPath(); c.moveTo(-5, -122); c.lineTo(5, -122); c.lineTo(0, -204); c.closePath(); c.fill(); c.fillStyle = '#1c1c1c'; c.beginPath(); c.arc(0, 0, 23, 0, 7); c.fill(); c.fillStyle = '#6d6d6d'; c.beginPath(); c.arc(0, 0, 7, 0, 7); c.fill(); c.restore(); return true;
  }
}
