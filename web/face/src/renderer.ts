/**
 * 60 FPS OLED-friendly Canvas parametric eye renderer.
 */
import type { FaceGeometry } from "./faceModel";

export function renderFace(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  g: FaceGeometry,
  timeS: number,
): void {
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#05070d";
  ctx.fillRect(0, 0, width, height);

  const minDim = Math.min(width, height);
  const eyeW = minDim * 0.29 * g.eyeScale;
  const eyeH = minDim * 0.34 * g.eyeScale;
  const separation = minDim * 0.38;

  const tremorX = g.microTremor > 0 ? Math.sin(timeS * 58) * g.microTremor * 5 : 0;
  const tremorY = g.microTremor > 0 ? Math.cos(timeS * 71) * g.microTremor * 4 : 0;
  const centerX = width * 0.5 + g.gazeX * minDim * 0.09 + tremorX;
  const centerY = height * 0.5 + g.gazeY * minDim * 0.08 + tremorY;

  const mainColor = `hsl(${g.hueDeg.toFixed(1)}, 92%, ${(52 + 22 * g.glow).toFixed(1)}%)`;
  const glowColor = `hsla(${g.hueDeg.toFixed(1)}, 95%, 60%, ${(0.45 * g.glow).toFixed(2)})`;

  for (const side of [-1, 1] as const) {
    const cx = centerX + side * (separation * 0.5);
    const asym = side === -1 ? 1 + g.squintAsymmetry : 1 - g.squintAsymmetry;
    const w = eyeW;
    const h = Math.max(8, eyeH * asym * (1 - g.blinkClosed * 0.94));
    const r = Math.min(w, h) * 0.38;

    ctx.save();
    ctx.translate(cx, centerY);

    // Soft outer glow
    ctx.shadowColor = glowColor;
    ctx.shadowBlur = 28 * g.glow;

    // Rounded eye capsule
    ctx.beginPath();
    ctx.roundRect(-w / 2, -h / 2, w, h, r);
    ctx.fillStyle = mainColor;
    ctx.fill();
    ctx.shadowBlur = 0;

    // Clip eyelids & specular inside eye silhouette
    ctx.save();
    ctx.clip();

    // Specular highlight / subtle pupil depth shifted slightly with gaze
    const px = g.gazeX * w * 0.14;
    const py = g.gazeY * h * 0.14;
    const pr = Math.min(w, h) * 0.15 * g.pupilScale;
    ctx.beginPath();
    ctx.arc(px - w * 0.12, py - h * 0.16, pr * 0.55, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.32)";
    ctx.fill();

    // Upper eyelid droop + expressive brow slant
    const droopPx = h * g.upperLidDroop;
    const slantPx = g.upperLidSlant * h * 0.24 * side;
    if (droopPx > 1 || Math.abs(slantPx) > 1) {
      ctx.beginPath();
      ctx.moveTo(-w, -h);
      ctx.lineTo(w, -h);
      ctx.lineTo(w, -h / 2 + droopPx + slantPx);
      ctx.lineTo(-w, -h / 2 + droopPx - slantPx);
      ctx.closePath();
      ctx.fillStyle = "#05070d";
      ctx.fill();
    }

    // Lower eyelid Duchenne smile curve (pushes crescent upward on positive dopamine)
    if (g.lowerLidCurve > 0.04) {
      const lift = h * 0.52 * g.lowerLidCurve;
      ctx.beginPath();
      ctx.moveTo(-w, h);
      ctx.lineTo(w, h);
      ctx.lineTo(w, h / 2 - lift * 0.15);
      ctx.quadraticCurveTo(0, h / 2 - lift * 1.45, -w, h / 2 - lift * 0.15);
      ctx.closePath();
      ctx.fillStyle = "#05070d";
      ctx.fill();
    }

    ctx.restore();
    ctx.restore();
  }
}
