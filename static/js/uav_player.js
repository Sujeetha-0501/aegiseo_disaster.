/** Onboard Annotated UAV Video Frame Renderer & Interactive Player. */

const CLASS_COLORS = {
  person: "#fde047",
  vehicle: "#38bdf8",
  building: "#fb923c",
  affected_area: "#ef4444",
};

export class UAVVideoPlayer {
  constructor(canvas, onSelectDetection) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSelectDetection = onSelectDetection;
    this.frame = null;
    this.scenario = null;
    this.edgeTelemetry = null;
    this.showBoxes = true;
    this.selectedId = null;

    this.canvas.addEventListener("click", (evt) => this.handleClick(evt));
  }

  setState({ frame, scenario, edgeTelemetry, showBoxes, selectedId }) {
    this.frame = frame;
    this.scenario = scenario;
    this.edgeTelemetry = edgeTelemetry;
    this.showBoxes = showBoxes;
    this.selectedId = selectedId;
    this.render();
  }

  handleClick(evt) {
    if (!this.frame || !this.frame.detections) return;
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.canvas.width / rect.width;
    const scaleY = this.canvas.height / rect.height;
    const px = (evt.clientX - rect.left) * scaleX;
    const py = (evt.clientY - rect.top) * scaleY;

    for (let i = this.frame.detections.length - 1; i >= 0; i -= 1) {
      const det = this.frame.detections[i];
      const { x, y, w, h } = det.bbox;
      if (px >= x && px <= x + w && py >= y && py <= y + h) {
        this.onSelectDetection(det);
        return;
      }
    }
  }

  render() {
    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);

    if (!this.frame || !this.scenario) {
      ctx.fillStyle = "#0b111b";
      ctx.fillRect(0, 0, W, H);
      return;
    }

    this._drawAerialBackdrop(ctx, W, H);

    if (this.showBoxes) {
      for (const det of this.frame.detections) {
        this._drawDetection(ctx, det, det.id === this.selectedId);
      }
    }

    this._drawTelemetryHud(ctx, W, H);
  }

  _drawAerialBackdrop(ctx, W, H) {
    const dtype = this.scenario.disaster_type;
    const grad = ctx.createLinearGradient(0, 0, W, H);
    if (dtype === "Earthquake") {
      grad.addColorStop(0, "#3b3a34");
      grad.addColorStop(0.5, "#4b463c");
      grad.addColorStop(1, "#2f352e");
    } else if (dtype === "Cyclone") {
      grad.addColorStop(0, "#1f3c42");
      grad.addColorStop(0.55, "#2b4b3e");
      grad.addColorStop(1, "#1e3a4c");
    } else {
      grad.addColorStop(0, "#243b30");
      grad.addColorStop(0.5, "#344636");
      grad.addColorStop(1, "#1d3544");
    }
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 80) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }
    for (let y = 0; y < H; y += 80) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    const shift = (this.frame.frame_index || 0) * 35;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 26;
    ctx.beginPath();
    ctx.moveTo(0, H * 0.65 - shift * 0.2);
    ctx.bezierCurveTo(W * 0.35, H * 0.58, W * 0.68, H * 0.45, W, H * 0.42);
    ctx.stroke();

    ctx.fillStyle =
      dtype === "Earthquake"
        ? "rgba(120, 92, 66, 0.45)"
        : "rgba(14, 116, 144, 0.42)";
    ctx.beginPath();
    ctx.ellipse(W * 0.42 - shift * 0.3, H * 0.54, 340, 175, -0.18, 0, Math.PI * 2);
    ctx.fill();

    for (const det of this.frame.detections) {
      const { x, y, w, h } = det.bbox;
      if (det.object_class === "building") {
        ctx.fillStyle = det.damage_state === "destroyed" ? "#6b4f41" : "#64748b";
        ctx.fillRect(x + 4, y + 6, Math.max(8, w - 8), Math.max(8, h - 10));
        ctx.strokeStyle = "#cbd5e1";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x + 4, y + 6, Math.max(8, w - 8), Math.max(8, h - 10));
      } else if (det.object_class === "vehicle") {
        ctx.fillStyle = "#e2e8f0";
        ctx.fillRect(x + 3, y + 4, Math.max(6, w - 6), Math.max(6, h - 8));
      } else if (det.object_class === "person") {
        ctx.fillStyle = "#fef08a";
        ctx.beginPath();
        ctx.arc(x + w / 2, y + h * 0.35, Math.max(3, w * 0.25), 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = "rgba(239, 68, 68, 0.22)";
        ctx.fillRect(x, y, w, h);
      }
    }
  }

  _drawDetection(ctx, det, isSelected) {
    const { x, y, w, h } = det.bbox;
    const color = CLASS_COLORS[det.object_class] || "#ffffff";

    ctx.save();
    ctx.strokeStyle = isSelected ? "#ffffff" : color;
    ctx.lineWidth = isSelected ? 3.5 : 2.2;
    ctx.strokeRect(x, y, w, h);

    if (isSelected) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x - 4, y - 4, w + 8, h + 8);
    }

    const ax = det.anchor_px ? det.anchor_px[0] : x + w / 2;
    const ay = det.anchor_px ? det.anchor_px[1] : y + h;
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.arc(ax, ay, 4, 0, Math.PI * 2);
    ctx.fill();

    const tag = `${det.object_class.toUpperCase()} (${Math.round(det.confidence * 100)}%) [${det.damage_state}]`;
    ctx.font = "bold 12px system-ui, sans-serif";
    const textW = ctx.measureText(tag).width + 12;
    const labelY = Math.max(20, y - 4);
    ctx.fillStyle = "rgba(11, 17, 27, 0.88)";
    ctx.fillRect(x, labelY - 18, textW, 18);
    ctx.fillStyle = color;
    ctx.fillText(tag, x + 6, labelY - 5);

    if (isSelected && det.lat !== undefined) {
      const geoTag = `${det.lat.toFixed(5)}, ${det.lon.toFixed(5)} (±${det.estimated_uncertainty_m}m)`;
      const geoW = ctx.measureText(geoTag).width + 12;
      ctx.fillStyle = "rgba(11, 17, 27, 0.9)";
      ctx.fillRect(x, y + h + 2, geoW, 18);
      ctx.fillStyle = "#22c55e";
      ctx.fillText(geoTag, x + 6, y + h + 15);
    }
    ctx.restore();
  }

  _drawTelemetryHud(ctx, W, H) {
    const tel = this.frame.telemetry;
    ctx.save();
    ctx.fillStyle = "rgba(7, 11, 18, 0.78)";
    ctx.fillRect(14, 14, 540, 44);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.5)";
    ctx.strokeRect(14, 14, 540, 44);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "12px ui-monospace, Consolas, monospace";
    const line1 = `${this.frame.frame_id} | GNSS ${tel.lat.toFixed(5)}, ${tel.lon.toFixed(5)} | ALT ${tel.altitude_m}m`;
    const line2 = `GIMBAL YAW ${tel.yaw_deg}° PITCH ${tel.pitch_deg}° | EDGE ${this.edgeTelemetry ? this.edgeTelemetry.fps : "--"} FPS`;
    ctx.fillText(line1, 24, 32);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText(line2, 24, 49);

    ctx.fillStyle = "rgba(7, 11, 18, 0.78)";
    ctx.fillRect(W - 230, H - 34, 216, 22);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(this.frame.timestamp, W - 220, H - 19);
    ctx.restore();
  }
}
