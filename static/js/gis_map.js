/** Interactive Post-Mission GIS Map & ISRO Multi-Sensor Satellite Viewer. */

const EARTH_R = 6378137.0;
const CLASS_COLORS = {
  person: "#fde047",
  vehicle: "#38bdf8",
  building: "#fb923c",
  affected_area: "#ef4444",
};

export class GISMapViewer {
  constructor(canvas, onSelectDetection) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSelectDetection = onSelectDetection;
    this.data = null;
    this.activeFrameIndex = 0;
    this.selectedId = null;
    this.satLayer = "optical";
    this.showRoads = true;
    this.showFov = true;
    this.showRoutes = true;

    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.dragging = false;
    this.dragMoved = false;
    this.lastX = 0;
    this.lastY = 0;
    this.renderedMarkers = [];

    this._bindEvents();
  }

  _bindEvents() {
    this.canvas.addEventListener("mousedown", (e) => {
      this.dragging = true;
      this.dragMoved = false;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
    });

    window.addEventListener("mousemove", (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) this.dragMoved = true;
      this.panX += dx;
      this.panY += dy;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.render();
    });

    window.addEventListener("mouseup", () => {
      this.dragging = false;
    });

    this.canvas.addEventListener("click", (e) => {
      if (this.dragMoved) return;
      const rect = this.canvas.getBoundingClientRect();
      const sx = (e.clientX - rect.left) * (this.canvas.width / rect.width);
      const sy = (e.clientY - rect.top) * (this.canvas.height / rect.height);
      for (let i = this.renderedMarkers.length - 1; i >= 0; i -= 1) {
        const m = this.renderedMarkers[i];
        if (Math.hypot(sx - m.px, sy - m.py) <= 13) {
          this.onSelectDetection(m.det);
          return;
        }
      }
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.adjustZoom(e.deltaY < 0 ? 1.15 : 0.87);
      },
      { passive: false }
    );

    this.canvas.addEventListener("keydown", (e) => {
      if (e.key === "+" || e.key === "=") this.adjustZoom(1.2);
      else if (e.key === "-") this.adjustZoom(0.83);
      else if (e.key === "ArrowLeft") { this.panX += 25; this.render(); }
      else if (e.key === "ArrowRight") { this.panX -= 25; this.render(); }
      else if (e.key === "ArrowUp") { this.panY += 25; this.render(); }
      else if (e.key === "ArrowDown") { this.panY -= 25; this.render(); }
    });
  }

  adjustZoom(factor) {
    this.zoom = Math.max(0.45, Math.min(4.0, this.zoom * factor));
    this.render();
  }

  resetView() {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.render();
  }

  setState(opts) {
    Object.assign(this, opts);
    this.render();
  }

  _latLonToCanvas(lat, lon) {
    const origin = this.data.scenario.origin;
    const latRad = (origin.lat * Math.PI) / 180;
    const northM = ((lat - origin.lat) * Math.PI) / 180 * EARTH_R;
    const eastM = ((lon - origin.lon) * Math.PI) / 180 * EARTH_R * Math.cos(latRad);
    const scale = 1.08 * this.zoom;
    const cx = this.canvas.width / 2 + this.panX - 40 * this.zoom;
    const cy = this.canvas.height / 2 + this.panY + 20 * this.zoom;
    return [cx + eastM * scale, cy - northM * scale];
  }

  render() {
    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    this.renderedMarkers = [];

    if (!this.data) {
      ctx.fillStyle = "#08101a";
      ctx.fillRect(0, 0, W, H);
      return;
    }

    this._drawSatelliteBase(ctx, W, H);
    this._drawFloodPolygons(ctx);
    if (this.showRoads) this._drawRoadNetwork(ctx);
    if (this.showRoutes) this._drawDispatchRoutes(ctx);
    if (this.showFov) this._drawUavPathAndFov(ctx);
    this._drawFacilitiesAndDepots(ctx);
    this._drawDetections(ctx);
    this._drawMapOverlayTag(ctx);
  }

  _drawSatelliteBase(ctx, W, H) {
    if (this.satLayer === "sar") {
      ctx.fillStyle = "#14181f";
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    } else if (this.satLayer === "hyperspectral") {
      const g = ctx.createLinearGradient(0, 0, W, H);
      g.addColorStop(0, "#1d1433");
      g.addColorStop(0.5, "#153238");
      g.addColorStop(1, "#2e2418");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(192, 132, 252, 0.10)";
    } else if (this.satLayer === "temporal") {
      ctx.fillStyle = "#111622";
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(248, 113, 113, 0.10)";
    } else {
      const g = ctx.createLinearGradient(0, 0, W, H);
      g.addColorStop(0, "#162620");
      g.addColorStop(1, "#12212b");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    }

    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 60) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }
    for (let y = 0; y < H; y += 60) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }

    if (this.satLayer === "temporal") {
      for (const spot of this.data.scenario.satellite.change_hotspots || []) {
        const [px, py] = this._latLonToCanvas(spot.lat, spot.lon);
        const rad = 85 * this.zoom;
        const hg = ctx.createRadialGradient(px, py, 6, px, py, rad);
        hg.addColorStop(0, `rgba(239, 68, 68, ${0.55 * spot.intensity})`);
        hg.addColorStop(0.6, "rgba(245, 158, 11, 0.22)");
        hg.addColorStop(1, "rgba(239, 68, 68, 0)");
        ctx.fillStyle = hg;
        ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  _drawFloodPolygons(ctx) {
    const polys = this.data.scenario.satellite.flood_polygons || [];
    for (const poly of polys) {
      if (!poly.length) continue;
      ctx.save();
      ctx.beginPath();
      poly.forEach(([lat, lon], idx) => {
        const [px, py] = this._latLonToCanvas(lat, lon);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();

      if (this.satLayer === "sar") {
        ctx.fillStyle = "rgba(6, 182, 212, 0.36)";
        ctx.strokeStyle = "#22d3ee";
      } else if (this.satLayer === "hyperspectral") {
        ctx.fillStyle = "rgba(192, 132, 252, 0.30)";
        ctx.strokeStyle = "#e879f9";
      } else {
        ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
        ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
      }
      ctx.lineWidth = 1.8;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  _drawRoadNetwork(ctx) {
    const net = this.data.scenario.road_network;
    const byId = Object.fromEntries(net.nodes.map((n) => [n.id, n]));
    for (const edge of net.edges) {
      const u = byId[edge.from_node];
      const v = byId[edge.to_node];
      if (!u || !v) continue;
      const [x1, y1] = this._latLonToCanvas(u.lat, u.lon);
      const [x2, y2] = this._latLonToCanvas(v.lat, v.lon);

      ctx.save();
      if (edge.status === "blocked") {
        ctx.strokeStyle = "#dc2626";
        ctx.setLineDash([7, 5]);
        ctx.lineWidth = 3;
      } else if (edge.status === "restricted") {
        ctx.strokeStyle = "#f59e0b";
        ctx.setLineDash([10, 4]);
        ctx.lineWidth = 3;
      } else {
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 3;
      }
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      if (edge.status === "blocked") {
        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2;
        ctx.setLineDash([]);
        ctx.fillStyle = "#dc2626";
        ctx.beginPath(); ctx.arc(mx, my, 6, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 10px system-ui";
        ctx.fillText("X", mx - 3.5, my + 3.5);
      }
      ctx.restore();
    }
  }

  _drawDispatchRoutes(ctx) {
    for (const dep of this.data.deployments || []) {
      const wps = dep.route_waypoints || [];
      if (wps.length < 2) continue;
      ctx.save();
      ctx.strokeStyle = "#c084fc";
      ctx.lineWidth = dep.rank === 1 ? 4 : 2.5;
      ctx.setLineDash(dep.access_mode === "BOAT_OR_HELICOPTER_ONLY" ? [5, 5] : []);
      ctx.beginPath();
      wps.forEach((wp, idx) => {
        const [px, py] = this._latLonToCanvas(wp.lat, wp.lon);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }
  }

  _drawUavPathAndFov(ctx) {
    const frames = this.data.frames || [];
    if (!frames.length) return;
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    frames.forEach((f, idx) => {
      const [px, py] = this._latLonToCanvas(f.telemetry.lat, f.telemetry.lon);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    const activeFrame = frames[this.activeFrameIndex] || frames[0];
    if (activeFrame.footprint && activeFrame.footprint.length === 4) {
      ctx.fillStyle = "rgba(56, 189, 248, 0.10)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      activeFrame.footprint.forEach((pt, idx) => {
        const [px, py] = this._latLonToCanvas(pt.lat, pt.lon);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    const [ux, uy] = this._latLonToCanvas(activeFrame.telemetry.lat, activeFrame.telemetry.lon);
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath(); ctx.arc(ux, uy, 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 11px system-ui";
    ctx.fillText("UAV", ux + 8, uy + 4);
    ctx.restore();
  }

  _drawFacilitiesAndDepots(ctx) {
    ctx.save();
    ctx.font = "11px system-ui, sans-serif";
    for (const fac of this.data.scenario.facilities || []) {
      const [px, py] = this._latLonToCanvas(fac.lat, fac.lon);
      ctx.fillStyle = fac.status === "offline" ? "#ef4444" : "#10b981";
      ctx.fillRect(px - 7, py - 7, 14, 14);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(px - 7, py - 7, 14, 14);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(fac.type === "hospital" ? "H" : fac.type === "shelter" ? "S" : "P", px - 4, py + 4);
      ctx.fillText(fac.name, px + 10, py + 4);
    }

    for (const dep of this.data.scenario.depots || []) {
      const [px, py] = this._latLonToCanvas(dep.lat, dep.lon);
      ctx.fillStyle = "#a855f7";
      ctx.beginPath();
      ctx.moveTo(px, py - 9);
      ctx.lineTo(px + 8, py + 6);
      ctx.lineTo(px - 8, py + 6);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = "#f3e8ff";
      ctx.fillText(dep.name, px + 10, py + 4);
    }
    ctx.restore();
  }

  _drawDetections(ctx) {
    const seen = new Set();
    const records = this.data.georef_records || [];
    for (const det of records) {
      if (det.id !== this.selectedId && seen.has(det.target_ref)) continue;
      seen.add(det.target_ref);
      const [px, py] = this._latLonToCanvas(det.lat, det.lon);
      const isSelected = det.id === this.selectedId;
      const color = CLASS_COLORS[det.object_class] || "#ffffff";

      ctx.save();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, py, isSelected ? 7.5 : 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = isSelected ? "#ffffff" : "#0b111b";
      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.stroke();

      if (isSelected) {
        ctx.fillStyle = "rgba(11, 17, 27, 0.9)";
        const label = `${det.object_class.toUpperCase()}: ${det.label}`;
        const tw = ctx.measureText(label).width + 12;
        ctx.fillRect(px + 10, py - 14, tw, 20);
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 11px system-ui";
        ctx.fillText(label, px + 16, py);
      }
      ctx.restore();

      this.renderedMarkers.push({ px, py, det });
    }
  }

  _drawMapOverlayTag(ctx) {
    const names = {
      optical: "LAYER: ISRO Optical High-Res",
      sar: "LAYER: ISRO EOS-04 C-Band SAR (Cloud/Night Flood Mask)",
      hyperspectral: "LAYER: HySIS Hyperspectral Material Index",
      temporal: "LAYER: Multi-Temporal Change Detection (Pre vs Post)",
    };
    ctx.save();
    ctx.fillStyle = "rgba(7, 11, 18, 0.82)";
    ctx.fillRect(10, 10, 415, 24);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 12px ui-monospace, Consolas, monospace";
    ctx.fillText(names[this.satLayer] || names.optical, 18, 26);
    ctx.restore();
  }
}
