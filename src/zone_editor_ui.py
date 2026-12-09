"""
Module zone_editor_ui.py
Éditeur visuel et interactif de zones de sécurité basé sur HTML5 Canvas + Streamlit Components v2.
Permet aux utilisateurs de :
- Déplacer les sommets ou une zone entière à la souris (glisser-déposer fluide 60 FPS)
- Tracer un nouveau rectangle en un seul glisser-déposer ou un polygone libre clic par clic
- Ajouter un sommet en cliquant sur le milieu d'une arête ou le supprimer par clic droit
- Gérer plusieurs zones (Restreintes / Autorisées), les renommer et appliquer des gabarits 1-clic
- Visualiser en temps réel l'état d'intrusion par rapport au réticule anatomique détecté
"""

import base64
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import streamlit as st


_EDITOR_HTML = """
<div class="ze-root">
  <div class="ze-toolbar">
    <div class="ze-group">
      <button class="ze-btn ze-mode active" data-mode="edit" title="Déplacer les coins ou la zone entière">✋ Ajuster</button>
      <button class="ze-btn ze-mode" data-mode="rect" title="Cliquer-glisser pour tracer un rectangle">▭ Rectangle</button>
      <button class="ze-btn ze-mode" data-mode="poly" title="Cliquer pour placer des sommets, double-clic pour fermer">⬠ Polygone</button>
    </div>

    <div class="ze-sep"></div>

    <div class="ze-group">
      <button class="ze-btn ze-preset" data-preset="center" title="Idéal pour webcam de bureau">🎯 Centre Bureau</button>
      <button class="ze-btn ze-preset" data-preset="right" title="Moitié droite de l'image">➡️ Droite</button>
      <button class="ze-btn ze-preset" data-preset="left" title="Moitié gauche de l'image">⬅️ Gauche</button>
      <button class="ze-btn ze-preset" data-preset="full" title="Couvre presque tout l'écran">🔲 Plein Cadre</button>
    </div>

    <div class="ze-sep"></div>

    <div class="ze-group ze-right">
      <button class="ze-btn" id="ze-undo" title="Annuler la dernière action (Ctrl+Z)">↩️ Annuler</button>
      <button class="ze-btn ze-save" id="ze-save" title="Enregistrer dans configs/zones.json">💾 Sauvegarder</button>
    </div>
  </div>

  <div class="ze-status-bar">
    <div id="ze-live-status" class="ze-badge ze-badge-ok">✅ HORS ZONE</div>
    <div id="ze-hint" class="ze-hint">Glissez un coin ou l'intérieur d'une zone • Cliquez sur un « + » pour ajouter un coin • Clic droit sur un coin pour le supprimer</div>
    <div id="ze-dirty" class="ze-dirty hidden">● Non enregistré</div>
  </div>

  <div class="ze-canvas-wrap">
    <canvas id="ze-canvas"></canvas>
  </div>

  <div class="ze-zones-panel">
    <div class="ze-zones-list" id="ze-zones-list"></div>
    <div class="ze-zone-props" id="ze-zone-props">
      <label class="ze-label">Nom :</label>
      <input type="text" id="ze-name-input" class="ze-input" placeholder="Nom de la zone" />
      <button class="ze-btn" id="ze-toggle-type"></button>
      <button class="ze-btn ze-danger" id="ze-delete-zone" title="Supprimer cette zone">🗑️ Supprimer</button>
    </div>
  </div>
</div>
"""

_EDITOR_CSS = """
.ze-root {
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #f1f5f9;
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 10px 12px;
  user-select: none;
  box-sizing: border-box;
}
.ze-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.ze-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.ze-right {
  margin-left: auto;
}
.ze-sep {
  width: 1px;
  height: 22px;
  background: #334155;
}
.ze-btn {
  background: #1e293b;
  color: #e2e8f0;
  border: 1px solid #475569;
  border-radius: 7px;
  padding: 6px 11px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.14s ease;
  line-height: 1.2;
}
.ze-btn:hover {
  background: #334155;
  border-color: #64748b;
}
.ze-btn.active {
  background: #2563eb;
  border-color: #60a5fa;
  color: #ffffff;
  box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.25);
}
.ze-btn.ze-save {
  background: #059669;
  border-color: #10b981;
  color: #ffffff;
  font-weight: 600;
}
.ze-btn.ze-save:hover {
  background: #047857;
}
.ze-btn.ze-save.dirty {
  background: #10b981;
  box-shadow: 0 0 12px rgba(16, 185, 129, 0.55);
}
.ze-btn.ze-danger {
  background: #450a0a;
  border-color: #991b1b;
  color: #fecaca;
}
.ze-btn.ze-danger:hover {
  background: #7f1d1d;
}
.ze-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
.ze-status-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
  padding: 6px 10px;
  background: #1e293b;
  border-radius: 8px;
  border: 1px solid #334155;
}
.ze-badge {
  font-size: 12px;
  font-weight: 700;
  padding: 3px 9px;
  border-radius: 999px;
  white-space: nowrap;
}
.ze-badge-ok {
  background: #064e3b;
  color: #6ee7b7;
  border: 1px solid #10b981;
}
.ze-badge-alert {
  background: #7f1d1d;
  color: #fecaca;
  border: 1px solid #ef4444;
}
.ze-badge-info {
  background: #1e3a5f;
  color: #93c5fd;
  border: 1px solid #3b82f6;
}
.ze-hint {
  font-size: 12px;
  color: #94a3b8;
  flex: 1;
}
.ze-dirty {
  font-size: 12px;
  font-weight: 600;
  color: #fbbf24;
  white-space: nowrap;
}
.ze-dirty.hidden {
  display: none;
}
.ze-canvas-wrap {
  position: relative;
  width: 100%;
  background: #020617;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid #334155;
  display: flex;
  justify-content: center;
  align-items: center;
}
#ze-canvas {
  display: block;
  width: 100%;
  height: auto;
  touch-action: none;
}
.ze-zones-panel {
  margin-top: 10px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding-top: 8px;
  border-top: 1px solid #1e293b;
}
.ze-zones-list {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.ze-zone-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #1e293b;
  border: 1px solid #475569;
  color: #e2e8f0;
  border-radius: 999px;
  padding: 5px 11px;
  font-size: 12.5px;
  cursor: pointer;
  transition: all 0.14s ease;
}
.ze-zone-pill:hover {
  border-color: #94a3b8;
}
.ze-zone-pill.selected {
  background: #1d4ed8;
  border-color: #60a5fa;
  color: #ffffff;
  font-weight: 600;
}
.ze-zone-pill.add-pill {
  background: transparent;
  border-style: dashed;
  border-color: #64748b;
  color: #cbd5e1;
}
.ze-zone-pill.add-pill:hover {
  background: #1e293b;
  color: #ffffff;
}
.ze-zone-props {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.ze-label {
  font-size: 12.5px;
  color: #cbd5e1;
}
.ze-input {
  background: #020617;
  color: #f8fafc;
  border: 1px solid #475569;
  border-radius: 6px;
  padding: 5px 9px;
  font-size: 13px;
  width: 175px;
  outline: none;
}
.ze-input:focus {
  border-color: #3b82f6;
}
"""

_EDITOR_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (!data || !data.image_b64) return;

  const canvas = parentElement.getElementById("ze-canvas");
  const ctx = canvas.getContext("2d");
  const modeBtns = parentElement.querySelectorAll(".ze-mode");
  const presetBtns = parentElement.querySelectorAll(".ze-preset");
  const undoBtn = parentElement.getElementById("ze-undo");
  const saveBtn = parentElement.getElementById("ze-save");
  const statusBadge = parentElement.getElementById("ze-live-status");
  const hintEl = parentElement.getElementById("ze-hint");
  const dirtyEl = parentElement.getElementById("ze-dirty");
  const zonesListEl = parentElement.getElementById("ze-zones-list");
  const nameInput = parentElement.getElementById("ze-name-input");
  const toggleTypeBtn = parentElement.getElementById("ze-toggle-type");
  const deleteZoneBtn = parentElement.getElementById("ze-delete-zone");

  const imgW = data.width || 640;
  const imgH = data.height || 480;
  canvas.width = imgW;
  canvas.height = imgH;

  const reticles = Array.isArray(data.reticles) ? data.reticles : [];

  function cloneZones(zList) {
    return zList.map(z => ({
      name: z.name || "Zone Restreinte",
      is_restricted: z.is_restricted !== false,
      points: (z.points || []).map(p => [Math.round(p[0]), Math.round(p[1])])
    }));
  }

  let zones = cloneZones(Array.isArray(data.zones) ? data.zones : []);
  if (zones.length === 0) {
    zones = [{
      name: "Zone Restreinte",
      is_restricted: true,
      points: [
        [Math.round(imgW * 0.22), Math.round(imgH * 0.18)],
        [Math.round(imgW * 0.78), Math.round(imgH * 0.18)],
        [Math.round(imgW * 0.78), Math.round(imgH * 0.90)],
        [Math.round(imgW * 0.22), Math.round(imgH * 0.90)]
      ]
    }];
  }

  let selectedIdx = 0;
  let mode = "edit"; // 'edit' | 'rect' | 'poly'
  let dirty = false;
  const undoStack = [];

  // Drag / drawing state
  let dragState = null; // { type: 'vertex'|'zone'|'new_rect', zoneIdx, vertexIdx?, startPt, origPts }
  let polyDraft = [];
  let hoverPt = null;
  let hoverVertex = null;   // { zoneIdx, vertexIdx }
  let hoverMidpoint = null; // { zoneIdx, insertIdx, pt }
  let hoverZoneIdx = -1;

  const bgImg = new Image();
  let bgLoaded = false;
  bgImg.onload = () => {
    bgLoaded = true;
    render();
  };
  bgImg.src = "data:image/jpeg;base64," + data.image_b64;

  function pushUndo() {
    undoStack.push({ zones: cloneZones(zones), selectedIdx });
    if (undoStack.length > 30) undoStack.shift();
    updateUndoBtn();
  }

  function markDirty(val = true) {
    dirty = val;
    dirtyEl.classList.toggle("hidden", !dirty);
    saveBtn.classList.toggle("dirty", dirty);
  }

  function updateUndoBtn() {
    undoBtn.disabled = undoStack.length === 0 && polyDraft.length === 0;
  }

  function clampPt(x, y) {
    return [
      Math.max(0, Math.min(imgW - 1, Math.round(x))),
      Math.max(0, Math.min(imgH - 1, Math.round(y)))
    ];
  }

  function getCanvasPos(evt) {
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / Math.max(rect.width, 1);
    const sy = canvas.height / Math.max(rect.height, 1);
    return [
      (evt.clientX - rect.left) * sx,
      (evt.clientY - rect.top) * sy
    ];
  }

  function dist2(a, b) {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    return Math.hypot(dx, dy);
  }

  function pointInPolygon(pt, poly) {
    if (!poly || poly.length < 3) return false;
    let inside = false;
    const x = pt[0], y = pt[1];
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      const intersect = ((yi > y) !== (yj > y)) &&
        (x < ((xj - xi) * (y - yi)) / ((yj - yi) || 1e-9) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function getHitRadius() {
    const rect = canvas.getBoundingClientRect();
    const scale = canvas.width / Math.max(rect.width, 1);
    return Math.max(11, 12 * scale);
  }

  function findHit(pt) {
    const hitR = getHitRadius();
    // 1. Check vertices (prioritize selected zone)
    const order = [];
    if (selectedIdx >= 0 && selectedIdx < zones.length) order.push(selectedIdx);
    for (let i = 0; i < zones.length; i++) {
      if (i !== selectedIdx) order.push(i);
    }
    for (const zi of order) {
      const pts = zones[zi].points;
      for (let vi = 0; vi < pts.length; vi++) {
        if (dist2(pt, pts[vi]) <= hitR) {
          return { kind: "vertex", zoneIdx: zi, vertexIdx: vi };
        }
      }
    }
    // 2. Check edge midpoints on selected zone (to add a corner easily)
    if (selectedIdx >= 0 && selectedIdx < zones.length) {
      const pts = zones[selectedIdx].points;
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i];
        const b = pts[(i + 1) % pts.length];
        if (dist2(a, b) < 35) continue;
        const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        if (dist2(pt, mid) <= hitR * 0.85) {
          return { kind: "midpoint", zoneIdx: selectedIdx, insertIdx: i + 1, pt: clampPt(mid[0], mid[1]) };
        }
      }
    }
    // 3. Check inside any zone polygon
    for (const zi of order) {
      if (pointInPolygon(pt, zones[zi].points)) {
        return { kind: "zone", zoneIdx: zi };
      }
    }
    return { kind: "none" };
  }

  function setMode(newMode) {
    mode = newMode;
    polyDraft = [];
    modeBtns.forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
    if (mode === "edit") {
      hintEl.textContent = "Glissez un coin ou l'intérieur d'une zone • Cliquez un « + » pour ajouter un coin • Clic droit sur un coin pour le supprimer";
    } else if (mode === "rect") {
      hintEl.textContent = "Cliquez et glissez n'importe où sur l'image pour tracer le nouveau rectangle de la zone sélectionnée";
    } else {
      hintEl.textContent = "Cliquez pour placer chaque sommet • Double-cliquez ou cliquez sur le 1er point pour fermer le polygone";
    }
    updateUndoBtn();
    render();
  }

  function applyPreset(presetName) {
    if (selectedIdx < 0 || selectedIdx >= zones.length) return;
    pushUndo();
    let pts;
    if (presetName === "center") {
      pts = [
        [imgW * 0.22, imgH * 0.16],
        [imgW * 0.78, imgH * 0.16],
        [imgW * 0.78, imgH * 0.90],
        [imgW * 0.22, imgH * 0.90]
      ];
    } else if (presetName === "right") {
      pts = [
        [imgW * 0.50, imgH * 0.12],
        [imgW * 0.95, imgH * 0.12],
        [imgW * 0.95, imgH * 0.92],
        [imgW * 0.50, imgH * 0.92]
      ];
    } else if (presetName === "left") {
      pts = [
        [imgW * 0.05, imgH * 0.12],
        [imgW * 0.50, imgH * 0.12],
        [imgW * 0.50, imgH * 0.92],
        [imgW * 0.05, imgH * 0.92]
      ];
    } else {
      pts = [
        [imgW * 0.08, imgH * 0.08],
        [imgW * 0.92, imgH * 0.08],
        [imgW * 0.92, imgH * 0.92],
        [imgW * 0.08, imgH * 0.92]
      ];
    }
    zones[selectedIdx].points = pts.map(p => clampPt(p[0], p[1]));
    setMode("edit");
    markDirty(true);
    syncPropsUI();
    render();
  }

  function syncZonesListUI() {
    zonesListEl.innerHTML = "";
    zones.forEach((z, idx) => {
      const pill = document.createElement("button");
      pill.className = "ze-zone-pill" + (idx === selectedIdx ? " selected" : "");
      const icon = z.is_restricted ? "🔴" : "🟢";
      pill.textContent = `${icon} ${z.name}`;
      pill.onclick = () => {
        selectedIdx = idx;
        syncZonesListUI();
        syncPropsUI();
        render();
      };
      zonesListEl.appendChild(pill);
    });

    const addPill = document.createElement("button");
    addPill.className = "ze-zone-pill add-pill";
    addPill.textContent = "+ Ajouter une zone";
    addPill.onclick = () => {
      pushUndo();
      const offset = (zones.length % 4) * 24;
      zones.push({
        name: `Zone ${zones.length + 1}`,
        is_restricted: true,
        points: [
          clampPt(imgW * 0.30 + offset, imgH * 0.25 + offset),
          clampPt(imgW * 0.65 + offset, imgH * 0.25 + offset),
          clampPt(imgW * 0.65 + offset, imgH * 0.72 + offset),
          clampPt(imgW * 0.30 + offset, imgH * 0.72 + offset)
        ]
      });
      selectedIdx = zones.length - 1;
      markDirty(true);
      syncZonesListUI();
      syncPropsUI();
      render();
    };
    zonesListEl.appendChild(addPill);
  }

  function syncPropsUI() {
    const z = zones[selectedIdx];
    if (!z) return;
    nameInput.value = z.name;
    if (z.is_restricted) {
      toggleTypeBtn.textContent = "🔴 Zone Restreinte (Alerte)";
      toggleTypeBtn.style.borderColor = "#ef4444";
      toggleTypeBtn.style.color = "#fecaca";
    } else {
      toggleTypeBtn.textContent = "🟢 Zone Autorisée (Libre)";
      toggleTypeBtn.style.borderColor = "#10b981";
      toggleTypeBtn.style.color = "#a7f3d0";
    }
    deleteZoneBtn.disabled = zones.length <= 1;
  }

  function checkLiveIntrusion() {
    let intrudedZones = new Set();
    let anyIntrusion = false;
    for (let zi = 0; zi < zones.length; zi++) {
      const z = zones[zi];
      if (!z.is_restricted) continue;
      for (const r of reticles) {
        if (pointInPolygon([r.x, r.y], z.points)) {
          intrudedZones.add(zi);
          anyIntrusion = true;
        }
      }
    }
    if (reticles.length === 0) {
      statusBadge.className = "ze-badge ze-badge-info";
      statusBadge.textContent = "👤 Aucune personne sur l'aperçu";
    } else if (anyIntrusion) {
      statusBadge.className = "ze-badge ze-badge-alert";
      statusBadge.textContent = "🚨 INTRUSION DÉTECTÉE (Réticule dans la zone)";
    } else {
      statusBadge.className = "ze-badge ze-badge-ok";
      statusBadge.textContent = "✅ HORS ZONE (Déplacez la zone sur le réticule pour tester)";
    }
    return intrudedZones;
  }

  function render() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (bgLoaded) {
      ctx.drawImage(bgImg, 0, 0, canvas.width, canvas.height);
    } else {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }

    const intrudedZones = checkLiveIntrusion();

    // Draw all zones
    zones.forEach((z, zi) => {
      const pts = z.points;
      if (!pts || pts.length < 3) return;
      const isSelected = zi === selectedIdx;
      const isIntruded = intrudedZones.has(zi);

      let fillCol, strokeCol;
      if (z.is_restricted) {
        fillCol = isIntruded ? "rgba(239, 68, 68, 0.36)" : "rgba(249, 115, 22, 0.24)";
        strokeCol = isIntruded ? "#ef4444" : (isSelected ? "#fbbf24" : "#f97316");
      } else {
        fillCol = "rgba(16, 185, 129, 0.22)";
        strokeCol = isSelected ? "#34d399" : "#10b981";
      }

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = fillCol;
      ctx.fill();
      ctx.lineWidth = isSelected ? 3 : 2;
      ctx.strokeStyle = strokeCol;
      ctx.stroke();

      // Label tag
      const minX = Math.min(...pts.map(p => p[0]));
      const minY = Math.min(...pts.map(p => p[1]));
      const tag = `${z.name} (${z.is_restricted ? "RESTREINTE" : "LIBRE"})`;
      ctx.font = "bold 13px system-ui, sans-serif";
      const tw = ctx.measureText(tag).width;
      const lx = Math.max(4, Math.min(imgW - tw - 16, minX));
      const ly = Math.max(22, minY - 6);
      ctx.fillStyle = isIntruded ? "rgba(185, 28, 28, 0.92)" : "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(lx, ly - 17, tw + 12, 21);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, lx + 6, ly - 2);

      // Virtual entry line preview on first restricted zone
      if (zi === zones.findIndex(item => item.is_restricted)) {
        const maxY = Math.max(...pts.map(p => p[1]));
        const padY = Math.max(20, (maxY - minY) * 0.15);
        ctx.beginPath();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.moveTo(minX, Math.max(0, minY - padY));
        ctx.lineTo(minX, Math.min(imgH - 1, maxY + padY));
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Edge midpoint '+' handles for selected zone in edit mode
      if (isSelected && mode === "edit") {
        for (let i = 0; i < pts.length; i++) {
          const a = pts[i];
          const b = pts[(i + 1) % pts.length];
          if (dist2(a, b) < 42) continue;
          const mx = (a[0] + b[0]) / 2;
          const my = (a[1] + b[1]) / 2;
          const isHoverMid = hoverMidpoint && hoverMidpoint.zoneIdx === zi && hoverMidpoint.insertIdx === i + 1;
          ctx.beginPath();
          ctx.arc(mx, my, isHoverMid ? 8 : 6, 0, Math.PI * 2);
          ctx.fillStyle = isHoverMid ? "#38bdf8" : "rgba(15, 23, 42, 0.85)";
          ctx.fill();
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = "#94a3b8";
          ctx.stroke();
          ctx.fillStyle = isHoverMid ? "#0f172a" : "#e2e8f0";
          ctx.font = "bold 11px system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("+", mx, my + 0.5);
        }
      }

      // Corner handles
      pts.forEach((p, vi) => {
        const isHoverV = hoverVertex && hoverVertex.zoneIdx === zi && hoverVertex.vertexIdx === vi;
        const r = isHoverV ? 9 : (isSelected ? 7 : 4.5);
        ctx.beginPath();
        ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
        ctx.fillStyle = isHoverV ? "#ffffff" : strokeCol;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#0f172a";
        ctx.stroke();
      });

      ctx.restore();
    });

    // Draw polygon draft if in 'poly' mode
    if (mode === "poly" && polyDraft.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(polyDraft[0][0], polyDraft[0][1]);
      for (let i = 1; i < polyDraft.length; i++) {
        ctx.lineTo(polyDraft[i][0], polyDraft[i][1]);
      }
      if (hoverPt) ctx.lineTo(hoverPt[0], hoverPt[1]);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      polyDraft.forEach((p, idx) => {
        ctx.beginPath();
        ctx.arc(p[0], p[1], idx === 0 ? 8 : 6, 0, Math.PI * 2);
        ctx.fillStyle = idx === 0 ? "#22c55e" : "#38bdf8";
        ctx.fill();
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 2;
        ctx.stroke();
      });
      ctx.restore();
    }

    // Draw detected tracking reticles on top so user can align effortlessly
    reticles.forEach(r => {
      const isIn = zones.some(z => z.is_restricted && pointInPolygon([r.x, r.y], z.points));
      const col = isIn ? "#ef4444" : "#22c55e";
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(r.x, r.y, 12, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(r.x - 18, r.y); ctx.lineTo(r.x + 18, r.y);
      ctx.moveTo(r.x, r.y - 18); ctx.lineTo(r.x, r.y + 18);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(r.x, r.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();

      const lbl = r.label || "Point Suivi";
      ctx.font = "bold 11.5px system-ui, sans-serif";
      const tw = ctx.measureText(lbl).width;
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.fillRect(r.x + 14, r.y - 11, tw + 10, 18);
      ctx.fillStyle = col;
      ctx.fillText(lbl, r.x + 19, r.y + 2);
      ctx.restore();
    });
  }

  // Pointer Events
  canvas.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (mode !== "edit") return;
    const pt = getCanvasPos(e);
    const hit = findHit(pt);
    if (hit.kind === "vertex") {
      const z = zones[hit.zoneIdx];
      if (z.points.length > 3) {
        pushUndo();
        z.points.splice(hit.vertexIdx, 1);
        selectedIdx = hit.zoneIdx;
        markDirty(true);
        render();
      }
    }
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (e.button === 2) return;
    canvas.setPointerCapture(e.pointerId);
    const pt = getCanvasPos(e);

    if (mode === "poly") {
      // Close polygon if clicking near first vertex with >= 3 points
      if (polyDraft.length >= 3 && dist2(pt, polyDraft[0]) <= getHitRadius() * 1.4) {
        pushUndo();
        zones[selectedIdx].points = polyDraft.map(p => clampPt(p[0], p[1]));
        polyDraft = [];
        markDirty(true);
        setMode("edit");
        return;
      }
      polyDraft.push(clampPt(pt[0], pt[1]));
      updateUndoBtn();
      render();
      return;
    }

    if (mode === "rect") {
      pushUndo();
      const start = clampPt(pt[0], pt[1]);
      dragState = { type: "new_rect", zoneIdx: selectedIdx, startPt: start };
      zones[selectedIdx].points = [start, start, start, start];
      markDirty(true);
      render();
      return;
    }

    // Edit mode
    const hit = findHit(pt);
    if (hit.kind === "vertex") {
      pushUndo();
      selectedIdx = hit.zoneIdx;
      syncZonesListUI();
      syncPropsUI();
      dragState = { type: "vertex", zoneIdx: hit.zoneIdx, vertexIdx: hit.vertexIdx };
      markDirty(true);
      render();
    } else if (hit.kind === "midpoint") {
      pushUndo();
      zones[hit.zoneIdx].points.splice(hit.insertIdx, 0, hit.pt);
      dragState = { type: "vertex", zoneIdx: hit.zoneIdx, vertexIdx: hit.insertIdx };
      markDirty(true);
      render();
    } else if (hit.kind === "zone") {
      pushUndo();
      selectedIdx = hit.zoneIdx;
      syncZonesListUI();
      syncPropsUI();
      dragState = {
        type: "zone",
        zoneIdx: hit.zoneIdx,
        startPt: pt,
        origPts: zones[hit.zoneIdx].points.map(p => [...p])
      };
      markDirty(true);
      render();
    } else {
      // Click-drag on empty space also draws a rectangle smoothly!
      pushUndo();
      const start = clampPt(pt[0], pt[1]);
      dragState = { type: "new_rect", zoneIdx: selectedIdx, startPt: start };
      markDirty(true);
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    const pt = getCanvasPos(e);
    hoverPt = clampPt(pt[0], pt[1]);

    if (dragState) {
      const z = zones[dragState.zoneIdx];
      if (dragState.type === "vertex") {
        z.points[dragState.vertexIdx] = clampPt(pt[0], pt[1]);
        canvas.style.cursor = "grabbing";
      } else if (dragState.type === "zone") {
        const dx = pt[0] - dragState.startPt[0];
        const dy = pt[1] - dragState.startPt[1];
        // Clamp translation so polygon stays inside frame
        const xs = dragState.origPts.map(p => p[0]);
        const ys = dragState.origPts.map(p => p[1]);
        const minDx = -Math.min(...xs);
        const maxDx = (imgW - 1) - Math.max(...xs);
        const minDy = -Math.min(...ys);
        const maxDy = (imgH - 1) - Math.max(...ys);
        const cdx = Math.max(minDx, Math.min(maxDx, dx));
        const cdy = Math.max(minDy, Math.min(maxDy, dy));
        z.points = dragState.origPts.map(p => [Math.round(p[0] + cdx), Math.round(p[1] + cdy)]);
        canvas.style.cursor = "grabbing";
      } else if (dragState.type === "new_rect") {
        const x1 = Math.min(dragState.startPt[0], hoverPt[0]);
        const y1 = Math.min(dragState.startPt[1], hoverPt[1]);
        const x2 = Math.max(dragState.startPt[0], hoverPt[0]);
        const y2 = Math.max(dragState.startPt[1], hoverPt[1]);
        if (x2 - x1 >= 12 && y2 - y1 >= 12) {
          z.points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
        }
        canvas.style.cursor = "crosshair";
      }
      render();
      return;
    }

    // Hover feedback
    hoverVertex = null;
    hoverMidpoint = null;
    hoverZoneIdx = -1;

    if (mode === "rect" || mode === "poly") {
      canvas.style.cursor = "crosshair";
      render();
      return;
    }

    const hit = findHit(pt);
    if (hit.kind === "vertex") {
      hoverVertex = { zoneIdx: hit.zoneIdx, vertexIdx: hit.vertexIdx };
      canvas.style.cursor = "grab";
    } else if (hit.kind === "midpoint") {
      hoverMidpoint = { zoneIdx: hit.zoneIdx, insertIdx: hit.insertIdx, pt: hit.pt };
      canvas.style.cursor = "copy";
    } else if (hit.kind === "zone") {
      hoverZoneIdx = hit.zoneIdx;
      canvas.style.cursor = "move";
    } else {
      canvas.style.cursor = "crosshair";
    }
    render();
  });

  canvas.addEventListener("pointerup", (e) => {
    if (!dragState) return;
    if (dragState.type === "new_rect") {
      const z = zones[dragState.zoneIdx];
      const xs = z.points.map(p => p[0]);
      const ys = z.points.map(p => p[1]);
      if ((Math.max(...xs) - Math.min(...xs)) < 16 || (Math.max(...ys) - Math.min(...ys)) < 16) {
        // Accidental tiny click on empty background -> restore previous state
        const prev = undoStack.pop();
        if (prev) zones = prev.zones;
        updateUndoBtn();
      } else if (mode === "rect") {
        setMode("edit");
      }
    }
    dragState = null;
    render();
  });

  canvas.addEventListener("dblclick", () => {
    if (mode === "poly" && polyDraft.length >= 3) {
      pushUndo();
      zones[selectedIdx].points = polyDraft.map(p => clampPt(p[0], p[1]));
      polyDraft = [];
      markDirty(true);
      setMode("edit");
    }
  });

  // Toolbar bindings
  modeBtns.forEach(btn => {
    btn.onclick = () => setMode(btn.dataset.mode);
  });
  presetBtns.forEach(btn => {
    btn.onclick = () => applyPreset(btn.dataset.preset);
  });

  undoBtn.onclick = () => {
    if (mode === "poly" && polyDraft.length > 0) {
      polyDraft.pop();
      updateUndoBtn();
      render();
      return;
    }
    if (undoStack.length > 0) {
      const prev = undoStack.pop();
      zones = prev.zones;
      selectedIdx = Math.min(prev.selectedIdx, zones.length - 1);
      syncZonesListUI();
      syncPropsUI();
      updateUndoBtn();
      markDirty(true);
      render();
    }
  };

  nameInput.addEventListener("input", () => {
    if (!zones[selectedIdx]) return;
    zones[selectedIdx].name = nameInput.value || "Zone";
    markDirty(true);
    syncZonesListUI();
    render();
  });

  toggleTypeBtn.onclick = () => {
    if (!zones[selectedIdx]) return;
    pushUndo();
    zones[selectedIdx].is_restricted = !zones[selectedIdx].is_restricted;
    markDirty(true);
    syncZonesListUI();
    syncPropsUI();
    render();
  };

  deleteZoneBtn.onclick = () => {
    if (zones.length <= 1) return;
    pushUndo();
    zones.splice(selectedIdx, 1);
    selectedIdx = Math.max(0, selectedIdx - 1);
    markDirty(true);
    syncZonesListUI();
    syncPropsUI();
    render();
  };

  saveBtn.onclick = () => {
    markDirty(false);
    setTriggerValue("saved", {
      width: imgW,
      height: imgH,
      zones: cloneZones(zones)
    });
  };

  // Keyboard Ctrl+Z support
  const onKeyDown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      if (parentElement.activeElement === nameInput) return;
      e.preventDefault();
      undoBtn.click();
    }
  };
  window.addEventListener("keydown", onKeyDown);

  syncZonesListUI();
  syncPropsUI();
  updateUndoBtn();
  render();

  return () => {
    window.removeEventListener("keydown", onKeyDown);
  };
}
"""

_ZONE_EDITOR_COMPONENT = st.components.v2.component(
    "istic_interactive_zone_editor",
    html=_EDITOR_HTML,
    css=_EDITOR_CSS,
    js=_EDITOR_JS,
    isolate_styles=True,
)


def render_interactive_zone_editor(
    preview_bgr: np.ndarray,
    zones: List[Dict],
    reticles: Optional[List[Dict]] = None,
    key: str = "zone_canvas_editor"
) -> Optional[Dict]:
    """
    Monte l'éditeur HTML5 Canvas interactif sur l'image `preview_bgr` et retourne
    le payload sauvegardé (`{"width", "height", "zones"}`) lorsque l'utilisateur
    clique sur '💾 Sauvegarder', sinon None.
    """
    h, w = preview_bgr.shape[:2]
    ok, encoded = cv2.imencode(".jpg", preview_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    img_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")

    payload = {
        "width": int(w),
        "height": int(h),
        "image_b64": img_b64,
        "zones": [
            {
                "name": z.get("name", "Zone Restreinte"),
                "is_restricted": bool(z.get("is_restricted", True)),
                "points": [[int(p[0]), int(p[1])] for p in z.get("points", [])],
            }
            for z in zones
        ],
        "reticles": reticles or [],
    }

    result = _ZONE_EDITOR_COMPONENT(
        key=key,
        data=payload,
        width="stretch",
        height="content",
        on_saved_change=lambda: None,
    )

    if result and getattr(result, "saved", None):
        return result.saved
    return None
