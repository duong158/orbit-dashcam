"use strict";

const $ = (id) => document.getElementById(id);
const video = $("camera");
const playback = $("playback");
const playButton = $("playButton");
const seekBar = $("seekBar");
const elapsedTime = $("elapsedTime");
const totalTime = $("totalTime");
const muteButton = $("muteButton");
const overlay = $("overlay");
const context = overlay.getContext("2d");
const capture = document.createElement("canvas");
const captureContext = capture.getContext("2d");
const laneProbe = document.createElement("canvas");
laneProbe.width = 24;
laneProbe.height = 14;
const laneProbeContext = laneProbe.getContext("2d", { willReadFrequently: true });
const lanePaint = document.createElement("canvas");
lanePaint.width = 240;
lanePaint.height = 135;
const lanePaintContext = lanePaint.getContext("2d", { willReadFrequently: true });
const analyzeButton = $("analyzeButton");
const sourceMenu = $("sourceMenu");
const detailPanel = $("detailPanel");
const detectionNotice = $("detectionNotice");
const laneNotice = $("laneNotice");
const workspace = $("workspace");
const visionPanel = $("visionPanel");
const fullscreenButton = $("fullscreenButton");
const visionCanvas = $("visionCanvas");
const visionContext = visionCanvas.getContext("2d");
const visionEmpty = $("visionEmpty");
const visionScale = $("visionScale");
const roadTile = document.createElement("canvas");
roadTile.width = 128;
roadTile.height = 72;
const roadTileContext = roadTile.getContext("2d", { willReadFrequently: true });
const roadFill = document.createElement("canvas");
const roadFillContext = roadFill.getContext("2d", { willReadFrequently: true });
const roadFade = document.createElement("canvas");
const roadFadeContext = roadFade.getContext("2d");
const session = crypto.randomUUID();

const objectLaneLabels = {
  inside: "cùng làn",
  outside: "ngoài làn",
  unknown: "chưa rõ làn",
};

const laneLabels = {
  unknown: "Chưa rõ làn",
  held: "Bám vạch tạm",
  center: "Gần giữa làn",
  left: "Gần biên trái",
  right: "Gần biên phải",
};

const labels = {
  vehicle: ["Xe", "#a8bfdf"],
  two_wheeler: ["Xe hai bánh", "#a7e087"],
  person: ["Người đi bộ", "#ed9dca"],
  obstacle: ["Vật cản", "#f6a18b"],
};

let ready = false;
let source = null;
let sourceId = crypto.randomUUID();
let mediaRequest = 0;
let active = false;
let busy = false;
let lastTime = -1;
let analysisWidth = 512;
let jpegQuality = 0.72;
let timer;
let result = null;
let roadAnimation;
let scrubbing = false;
let roadFadeStarted = -Infinity;
const laneTransitionSeconds = .5;
const laneTrackingTimeout = 1.25;
let lastLane;
let lastScene;
let laneExpiry;
let partialLaneExpiry;
let focusTrack = null;
let pendingFocus = null;

function showError(message = "") {
  $("message").textContent = message;
  $("message").hidden = !message;
}

function formatTime(value) {
  const seconds = Math.floor(Math.max(0, value || 0));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function syncPlayback() {
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  const playing = !video.paused && !video.ended;
  const playLabel = playing ? "Tạm dừng video" : "Phát video";
  const muteLabel = video.muted ? "Bật tiếng" : "Tắt tiếng";
  playback.hidden = !source?.url;
  playButton.disabled = video.readyState < 2;
  playButton.dataset.playing = String(playing);
  playButton.setAttribute("aria-label", playLabel);
  playButton.title = playLabel;
  seekBar.disabled = !duration;
  seekBar.max = duration;
  if (!scrubbing) seekBar.value = duration ? video.currentTime : 0;
  const elapsed = formatTime(duration ? Number(seekBar.value) : video.currentTime);
  elapsedTime.textContent = elapsed;
  totalTime.textContent = duration ? formatTime(duration) : "—";
  seekBar.setAttribute("aria-valuetext", `${elapsed} / ${totalTime.textContent}`);
  muteButton.textContent = muteLabel;
  muteButton.setAttribute("aria-label", muteLabel);
  muteButton.title = muteLabel;
}

function syncControls() {
  analyzeButton.hidden = !source;
  analyzeButton.disabled = !ready || !source || video.readyState < 2;
  analyzeButton.textContent = active ? "Tắt phân tích" : "Bật phân tích";
  analyzeButton.setAttribute("aria-pressed", String(active));
  $("cameraButton").textContent = source?.stream ? "Tắt camera" : "Mở camera";
  drawVision();
}

function reportFrame(data) {
  const counts = { vehicle: 0, two_wheeler: 0, person: 0, obstacle: 0 };
  for (const item of data?.objects ?? []) counts[item.kind] += 1;
  $("roadMetric").textContent = data ? `${Math.round(data.road_fraction * 100)}%` : "—";
  $("vehicleMetric").textContent = data ? counts.vehicle : "—";
  $("bikeMetric").textContent = data ? counts.two_wheeler : "—";
  $("personMetric").textContent = data ? counts.person : "—";
  $("obstacleMetric").textContent = data ? counts.obstacle : "—";
  $("latencyMetric").textContent = data ? `${Math.round(data.inference_ms)} ms` : "—";

  reportFocus(data);
  reportLane(data?.ego_lane);
  drawVision();
}

function reportFocus(data) {
  const focus = data?.objects[data.focus_index];
  const suffix = data?.ego_lane?.held ? "đang được theo dõi" : data?.ego_lane ? "cùng làn" : "phía trước";
  const message = focus ? `${labels[focus.kind][0]} ${suffix}` : "";
  if (detectionNotice.textContent !== message) detectionNotice.textContent = message;
  detectionNotice.hidden = !message;
}

function reportLane(lane) {
  const position = lane?.held ? "held" : lane?.position;
  if (position && laneNotice.dataset.position !== position) {
    laneNotice.dataset.position = position;
    laneNotice.textContent = laneLabels[position];
  }
  laneNotice.hidden = !position;
}

let visionFrame = null;

function laneScene() {
  const { width, height } = laneProbe;
  laneProbeContext.drawImage(capture, 0, 0, width, height);
  const pixels = laneProbeContext.getImageData(0, 0, width, height).data;
  return Uint8Array.from({ length: width * height }, (_, i) =>
    (pixels[4 * i] + 2 * pixels[4 * i + 1] + pixels[4 * i + 2]) / 4);
}

function laneX(points, y) {
  const upper = points.findIndex(([, row]) => row >= y);
  if (upper < 0 || (upper === 0 && points[0][1] !== y)) return undefined;
  if (upper === 0) return points[0][0];
  const [x0, y0] = points[upper - 1];
  const [x1, y1] = points[upper];
  return x0 + (x1 - x0) * (y - y0) / (y1 - y0);
}

function laneRelation(object, width, height, lane, enterMargin = 1) {
  if (!lane || lane.position === "unknown") return "unknown";
  const [x, y, w, h] = object.box;
  const foot = (y + h) / height;
  const left = laneX(lane.left, foot);
  const right = laneX(lane.right, foot);
  if (left === undefined || right === undefined || right - left < .035) return "unknown";
  const center = (x + w / 2) / width;
  const margin = enterMargin * Math.min((right - left) * .17, Math.max(.012, .18 * w / width));
  if (center < left - margin || center > right + margin) return "outside";
  return center > left + margin && center < right - margin ? "inside" : "unknown";
}

function boxOverlap(a, b) {
  const [x, y, w, h] = a;
  const [u, v, d, e] = b;
  const area = Math.max(0, Math.min(x + w, u + d) - Math.max(x, u)) *
    Math.max(0, Math.min(y + h, v + e) - Math.max(y, v));
  return area / (w * h + d * e - area || 1);
}

function sameTarget(previous, candidate) {
  return previous?.kind === candidate.kind && boxOverlap(previous.box, candidate.box) >= .28;
}

function trackFocus(data, lane, at) {
  if (!lane || lane.position === "unknown") {
    focusTrack = pendingFocus = null;
    return { index: lane ? null : data.focus_index, relations: null };
  }

  const relations = data.objects.map((item) => laneRelation(item, data.width, data.height, lane));
  if (focusTrack && at - focusTrack.at > laneTransitionSeconds) focusTrack = null;

  let matched = null;
  let lead = null;
  let overlap = .28;
  for (const [index, object] of data.objects.entries()) {
    const foot = object.box[1] + object.box[3];
    if (focusTrack?.kind === object.kind) {
      const score = boxOverlap(focusTrack.box, object.box);
      if (score >= overlap) {
        matched = { object, index, foot };
        overlap = score;
      }
    }
    if (relations[index] === "inside" && (!lead || foot > lead.foot)) {
      lead = { object, index, foot };
    }
  }

  if (matched && laneRelation(matched.object, data.width, data.height, lane, 0) !== "inside") {
    focusTrack = null;
    matched = null;
  }
  if (matched && !lane.held) focusTrack = { ...matched.object, at };

  if (lane.held || !lead || (matched && lead.foot - matched.foot < data.height * .07)) {
    pendingFocus = null;
    return { index: matched?.index ?? null, relations: lane.held ? null : relations };
  }

  const repeat = sameTarget(pendingFocus, lead.object) && at - pendingFocus.at <= laneTransitionSeconds;
  if (video.paused || repeat) {
    focusTrack = { ...lead.object, at };
    pendingFocus = null;
    return { index: lead.index, relations };
  }
  pendingFocus = { ...lead.object, at };
  return { index: matched?.index ?? null, relations };
}

function laneTails(previous, current) {
  const trails = [];
  for (const side of ["left", "right"]) {
    for (const anchor of [current[side][0], current[side].at(-1)]) {
      const [x, y] = anchor;
      const oldX = laneX(previous[side], y);
      if (oldX === undefined || Math.abs(x - oldX) > .03) continue;
      const upper = anchor === current[side][0];
      const tail = previous[side].filter(([, row]) =>
        Math.abs(row - y) <= .12 && (upper ? row < y : row > y));
      if (tail.length) trails.push(upper ? [...tail, anchor] : [anchor, ...tail]);
    }
  }
  return trails;
}

function expireLaneTails() {
  if (!result?.ego_lane?.tails?.length) return;
  result.ego_lane.tails = [];
  drawOverlay();
  drawVision();
}

function alignLaneToPaint(lane, pixels, width, height) {
  const luminance = (x, y) => {
    const i = 4 * (y * width + Math.max(0, Math.min(x, width - 1)));
    return .299 * pixels[i] + .587 * pixels[i + 1] + .114 * pixels[i + 2];
  };
  const aligned = {};
  for (const side of ["left", "right"]) {
    const line = lane[side];
    const first = Math.round(Math.max(.67, line[0][1]) * height);
    const last = Math.round(Math.min(.94, line.at(-1)[1]) * height);
    if (last - first < 18) return null;
    const columns = Array.from({ length: last - first }, (_, i) =>
      Math.round(laneX(line, (first + i) / height) * width));
    let bestVotes = 0;
    let bestShift = 0;
    for (let shift = -5; shift <= 5; shift += 1) {
      let votes = 0;
      for (const [i, column] of columns.entries()) {
        if (!Number.isFinite(column)) continue;
        const x = column + shift;
        const y = first + i;
        const stripe = Math.max(luminance(x - 1, y), luminance(x, y), luminance(x + 1, y));
        const surround = (luminance(x - 5, y) + luminance(x + 5, y)) / 2;
        if (stripe >= 80 && stripe - surround >= 17) votes += 1;
      }
      if (votes - .25 * Math.abs(shift) > bestVotes - .25 * Math.abs(bestShift)) {
        bestVotes = votes;
        bestShift = shift;
      }
    }
    if (bestVotes < Math.max(6, .22 * columns.length) || Math.abs(bestShift) >= 4) return null;
    aligned[side] = line.map(([x, y]) => [x + bestShift / width, y]);
  }
  return aligned.left.every(([x], index) => aligned.right[index][0] - x >= .012) ? aligned : null;
}

function followVisiblePaint(lane) {
  const { width, height } = lanePaint;
  lanePaintContext.drawImage(capture, 0, 0, width, height);
  return alignLaneToPaint(lane, lanePaintContext.getImageData(0, 0, width, height).data, width, height);
}

function sceneChanged(scene) {
  return lastScene && scene.reduce((sum, value, index) =>
    sum + Math.abs(value - lastScene[index]), 0) > scene.length * 48;
}

function smoothSceneDepth(data, scene) {
  const depth = data.scene_depth;
  const previous = result?.scene_depth;
  if (!depth || !previous || previous.rows.length !== depth.rows.length || sceneChanged(scene)) return depth;

  const rows = depth.rows.map((value, index) => .72 * value + .28 * previous.rows[index]);
  const objects = depth.objects.map((value, index) => {
    if (value == null) return null;
    const current = data.objects[index];
    let overlap = .32;
    let earlier = null;
    for (const [j, object] of result.objects.entries()) {
      if (object.kind !== current.kind || previous.objects[j] == null) continue;
      const score = boxOverlap(current.box, object.box);
      if (score > overlap) {
        overlap = score;
        earlier = previous.objects[j];
      }
    }
    return earlier != null && Math.abs(earlier - value) < .20 ? .65 * value + .35 * earlier : value;
  });
  return { rows, objects };
}

function sceneCloseness(rows, row, estimate) {
  const imageCloseness = Math.pow(row, 1.5);
  if (!rows) return imageCloseness;
  const i = row * (rows.length - 1);
  const left = Math.floor(i);
  const floorDepth = rows[left] + (rows[Math.min(left + 1, rows.length - 1)] - rows[left]) * (i - left);
  return .88 * (estimate ?? floorDepth) + .12 * imageCloseness;
}

function trackLane(next, at, scene) {
  clearTimeout(laneExpiry);
  clearTimeout(partialLaneExpiry);
  const sceneCut = sceneChanged(scene);
  lastScene = scene;
  if (sceneCut) focusTrack = pendingFocus = null;
  if (!next || sceneCut || (lastLane && at - lastLane.at > laneTrackingTimeout)) lastLane = null;
  if (!next) return null;

  if (next.position === "unknown") {
    if (!next.hold_allowed || !lastLane || video.paused || video.currentTime - at >= laneTrackingTimeout) {
      lastLane = null;
      return next;
    }
    const aligned = followVisiblePaint(lastLane.lane);
    const sinceVerified = video.currentTime - lastLane.at;
    if (!aligned && sinceVerified >= laneTransitionSeconds) {
      lastLane = null;
      return next;
    }
    const lane = { ...lastLane.lane, ...aligned, tails: [], held: true };
    if (aligned) lastLane = { lane, at };
    const remaining = aligned ? laneTrackingTimeout
      : (laneTransitionSeconds - sinceVerified) / video.playbackRate;
    laneExpiry = setTimeout(expireLane, remaining * 1000);
    return lane;
  }

  const canBlend = lastLane && ["left", "right"].every((side) => {
    const deltas = next[side].flatMap(([x, y]) => {
      const earlier = laneX(lastLane.lane[side], y);
      return earlier === undefined ? [] : [Math.abs(x - earlier)];
    });
    return deltas.length >= 3 && deltas.filter((delta) => delta < .06).length >= .75 * deltas.length;
  });
  const lane = { position: next.position };
  for (const side of ["left", "right"]) {
    const points = next[side];
    lane[side] = points.map(([x, y], index) => {
      if (index > 0 && index < points.length - 1) {
        const [p, py] = points[index - 1];
        const [q, qy] = points[index + 1];
        x = .75 * x + .25 * (p + (q - p) * (y - py) / (qy - py));
      }
      const earlier = canBlend ? laneX(lastLane.lane[side], y) : undefined;
      const delta = earlier === undefined ? Infinity : Math.abs(x - earlier);
      const weight = delta < .024 ? .6 : delta < .075 ? .35 : 0;
      return [weight ? x + weight * (earlier - x) : x, y];
    });
  }
  if (canBlend) {
    const reference = Math.min(.91, lane.left.at(-1)[1], lane.right.at(-1)[1]);
    const left = laneX(lane.left, reference);
    const right = laneX(lane.right, reference);
    const relative = (.5 - left) / (right - left);
    const previous = lastLane.lane.position;
    lane.position = relative < (previous === "left" ? .34 : .27) ? "left"
      : relative > (previous === "right" ? .66 : .73) ? "right" : "center";
  }
  if (canBlend && !video.paused) {
    const remaining = laneTransitionSeconds - (video.currentTime - lastLane.at);
    if (remaining > 0) {
      lane.tails = laneTails(lastLane.lane, lane);
      if (lane.tails.length) partialLaneExpiry = setTimeout(expireLaneTails, remaining * 1000);
    }
  }
  lastLane = { lane, at };
  if (!video.paused) laneExpiry = setTimeout(expireLane, laneTrackingTimeout * 1000);
  return lane;
}

function expireLane() {
  if (!result?.ego_lane || (video.paused && !result.ego_lane.held)) return;
  if (result.ego_lane.position === "unknown") return;
  lastLane = null;
  result.ego_lane = { position: "unknown" };
  result.focus_index = null;
  result.lane_relations = null;
  focusTrack = pendingFocus = null;
  reportLane(result.ego_lane);
  reportFocus(result);
  drawOverlay();
  drawVision();
}

function drawLaneLines(ctx, lane, project, scale) {
  if (!lane || lane.position === "unknown") return;
  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  const stroke = (points, color, dashed) => {
    ctx.setLineDash(dashed ? [6 * scale, 5 * scale] : []);
    ctx.beginPath();
    points.forEach(([x, y], index) => {
      const [px, py] = project(x, y);
      if (index === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.lineWidth = 4.5 * scale;
    ctx.strokeStyle = "#101923";
    ctx.stroke();
    ctx.lineWidth = 2.3 * scale;
    ctx.strokeStyle = color;
    ctx.stroke();
  };
  stroke(lane.left, lane.position === "left" ? "#ffca55" : "#82eadc", lane.held);
  stroke(lane.right, lane.position === "right" ? "#ffca55" : "#82eadc", lane.held);
  for (const tail of lane.tails ?? []) stroke(tail, "#7aa6a4", true);
  ctx.restore();
}

function drawVision() {
  const width = visionCanvas.clientWidth;
  const height = visionCanvas.clientHeight;
  if (!width || !height) return;
  const scale = Math.min(2, devicePixelRatio || 1);
  if (visionCanvas.width !== Math.round(width * scale) || visionCanvas.height !== Math.round(height * scale)) {
    visionCanvas.width = Math.round(width * scale);
    visionCanvas.height = Math.round(height * scale);
  }

  const ctx = visionContext;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const originX = width / 2;
  const originY = height - 23;
  const fieldHeight = originY - 12;

  ctx.strokeStyle = "#203143";
  ctx.beginPath();
  for (let x = originX % 32; x < width; x += 32) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = originY % 32; y < height; y += 32) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();

  visionEmpty.hidden = Boolean(result);
  const scaleLabel = result?.scene_depth ? "Gần–xa tương đối" : "Theo khung ảnh";
  if (visionScale.textContent !== scaleLabel) visionScale.textContent = scaleLabel;
  if (!result) {
    const status = !source ? "Chọn nguồn để dựng sơ đồ." : !active ? "Đã tắt phân tích."
      : ready ? "Đang chờ kết quả nhận diện…" : "Đang chờ mô hình nhận diện…";
    if (visionEmpty.textContent !== status) visionEmpty.textContent = status;
  } else {
    if (visionFrame !== result) {
      roadTileContext.clearRect(0, 0, roadTile.width, roadTile.height);
      roadTileContext.drawImage(result.mask, 0, 0, roadTile.width, roadTile.height);
      const tile = roadTileContext.getImageData(0, 0, roadTile.width, roadTile.height);
      for (let i = 3; i < tile.data.length; i += 4) {
        tile.data[i] = tile.data[i] * 4;
      }
      roadTileContext.putImageData(tile, 0, 0);
      visionFrame = result;
    }

    // Put the road, lane boundaries and objects on the same near/far scale.
    const rows = result.scene_depth?.rows;
    const rowY = (v) => 12 + fieldHeight * sceneCloseness(rows, v);
    const rowWidth = (v) => width * (1 - v * .25);
    for (let row = 0; row < roadTile.height; row += 1) {
      const v = row / roadTile.height;
      const y = Math.round(rowY(v) * scale) / scale;
      const nextY = Math.round(rowY((row + 1) / roadTile.height) * scale) / scale;
      if (nextY === y) continue;
      const stripWidth = rowWidth(v);
      ctx.drawImage(roadTile, 0, row, roadTile.width, 1,
        originX - stripWidth / 2, y, stripWidth, nextY - y);
    }

    drawLaneLines(ctx, result.ego_lane, (x, y) =>
      [originX + (x - .5) * rowWidth(y), rowY(y)], .65);
    const ordered = result.objects.map(({ kind, box: [x, y, w, h] }, index) => {
      const row = Math.min(1, (y + h) / result.height);
      const near = sceneCloseness(rows, row, result.scene_depth?.objects[index]);
      return { kind, index, near, x: originX + ((x + w / 2) / result.width - .5) * rowWidth(row) };
    }).sort((a, b) => a.near - b.near);
    for (const { kind, index, near, x } of ordered) {
      drawVisionObject(ctx, kind, x, 12 + fieldHeight * near - 8, .48 + near * .27, index === result.focus_index);
    }
  }

  ctx.beginPath();
  ctx.arc(originX, originY, 12, 0, 2 * Math.PI);
  ctx.fillStyle = "#142333";
  ctx.fill();
  ctx.strokeStyle = "#75cce5";
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(originX, originY - 9);
  ctx.lineTo(originX + 7, originY + 6);
  ctx.lineTo(originX, originY + 3);
  ctx.lineTo(originX - 7, originY + 6);
  ctx.closePath();
  ctx.fillStyle = "#b5ebf8";
  ctx.fill();
}

function drawVisionObject(ctx, kind, x, y, size, focused) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size, size);
  ctx.fillStyle = labels[kind][1];
  ctx.strokeStyle = "#0e1825";
  ctx.lineWidth = 1.3;

  ctx.beginPath();
  if (kind === "vehicle") {
    ctx.roundRect(-9, -16, 18, 32, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#32465d";
    ctx.fillRect(-6, -9, 12, 6);
    ctx.fillRect(-6, 6, 12, 4);
  } else if (kind === "person") {
    ctx.arc(0, -6, 4, 0, 2 * Math.PI);
    ctx.roundRect(-4, 0, 8, 10, 4);
    ctx.fill();
    ctx.stroke();
  } else if (kind === "two_wheeler") {
    ctx.roundRect(-3, -12, 6, 24, 3);
    ctx.roundRect(-6, -5, 12, 4, 2);
    ctx.fill();
    ctx.stroke();
  } else {
    ctx.moveTo(0, -9);
    ctx.lineTo(9, 0);
    ctx.lineTo(0, 9);
    ctx.lineTo(-9, 0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  if (focused) {
    ctx.beginPath();
    ctx.roundRect(-15, -22, 30, 44, 6);
    ctx.strokeStyle = "#ffca55";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();
}

function updateRoadFill(mask, sceneCut) {
  const { width, height } = mask;
  const sameSize = roadFill.width === width && roadFill.height === height;
  const previous = result && !sceneCut && sameSize && roadFillContext.getImageData(0, 0, width, height);
  if (!sameSize) {
    roadFill.width = roadFade.width = width;
    roadFill.height = roadFade.height = height;
  }
  roadFillContext.clearRect(0, 0, width, height);
  roadFillContext.drawImage(mask, 0, 0);
  const fill = roadFillContext.getImageData(0, 0, width, height);
  const pixels = fill.data;
  const feather = Math.max(3, Math.round(Math.min(width, height) * .018));
  const distance = new Uint8Array(width * height);

  // Fade inwards from the predicted edge, including holes around occluding objects.
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      if (!pixels[4 * i + 3]) continue;
      distance[i] = Math.min(feather, x ? distance[i - 1] + 1 : feather,
        y ? distance[i - width] + 1 : feather);
    }
  }
  for (let y = height - 1; y >= 0; y -= 1) {
    for (let x = width - 1; x >= 0; x -= 1) {
      const i = y * width + x;
      distance[i] = Math.min(distance[i], x + 1 < width ? distance[i + 1] + 1 : feather,
        y + 1 < height ? distance[i + width] + 1 : feather);
      const t = distance[i] / feather;
      const alpha = 4 * i + 3;
      // The server has already softened the edge. Preserve thin road regions on bends.
      pixels[alpha] = Math.round(pixels[alpha] * (.45 + .27 * t * t * (3 - 2 * t)));
      if (previous && !pixels[alpha]) previous.data[alpha] = 0;
    }
  }
  roadFillContext.putImageData(fill, 0, 0);
  if (previous) {
    // Only crossfade where the latest mask still supports the road overlay.
    roadFadeContext.putImageData(previous, 0, 0);
    roadFadeStarted = performance.now();
  } else {
    roadFadeStarted = -Infinity;
  }
}

function drawOverlay() {
  cancelAnimationFrame(roadAnimation);
  const scale = Math.min(2, devicePixelRatio || 1);
  const width = Math.round(overlay.clientWidth * scale);
  const height = Math.round(overlay.clientHeight * scale);
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  context.clearRect(0, 0, width, height);
  if (!result || !video.videoWidth || !video.videoHeight) return;

  const contain = Math.min(width / video.videoWidth, height / video.videoHeight);
  const frameWidth = video.videoWidth * contain;
  const frameHeight = video.videoHeight * contain;
  const left = (width - frameWidth) / 2;
  const top = (height - frameHeight) / 2;
  if ($("roadToggle").checked) {
    const progress = Math.min(1, (performance.now() - roadFadeStarted) / 90);
    context.save();
    context.imageSmoothingQuality = "high";
    if (progress < 1) {
      context.globalAlpha = 1 - progress;
      context.drawImage(roadFade, left, top, frameWidth, frameHeight);
      context.globalCompositeOperation = "lighter";
      context.globalAlpha = progress;
      roadAnimation = requestAnimationFrame(drawOverlay);
    }
    context.drawImage(roadFill, left, top, frameWidth, frameHeight);
    context.restore();
  }

  drawLaneLines(context, result.ego_lane, (x, y) =>
    [left + x * frameWidth, top + y * frameHeight], scale);

  context.font = `600 ${12 * scale}px "Segoe UI", sans-serif`;
  context.lineCap = "round";
  const labelHeight = 18 * scale;
  for (const [index, { kind, box: [x, y, w, h] }] of result.objects.entries()) {
    const [objectLabel, color] = labels[kind];
    const focused = index === result.focus_index;
    if (!focused && !detailPanel.open) continue;
    const px = left + x * frameWidth / result.width;
    const py = top + y * frameHeight / result.height;
    const boxWidth = w * frameWidth / result.width;
    const boxHeight = h * frameHeight / result.height;
    context.strokeStyle = focused ? "#ffca55" : color;
    context.lineWidth = (focused ? 2.4 : 1.5) * scale;
    if (focused) {
      const dx = Math.min(boxWidth / 3, 14 * scale);
      const dy = Math.min(boxHeight / 3, 14 * scale);
      context.beginPath();
      for (const [cx, cy, sx, sy] of [
        [px, py, 1, 1], [px + boxWidth, py, -1, 1],
        [px, py + boxHeight, 1, -1], [px + boxWidth, py + boxHeight, -1, -1],
      ]) {
        context.moveTo(cx + sx * dx, cy);
        context.lineTo(cx, cy);
        context.lineTo(cx, cy + sy * dy);
      }
      context.stroke();
      continue;
    }
    context.strokeRect(px, py, boxWidth, boxHeight);
    const relation = objectLaneLabels[result.lane_relations?.[index]];
    const label = relation ? `${objectLabel} · ${relation}` : objectLabel;
    const labelWidth = context.measureText(label).width + 8 * scale;
    const labelX = Math.min(px, left + Math.max(0, frameWidth - labelWidth));
    const labelY = Math.max(top, py - labelHeight);
    context.fillStyle = color;
    context.fillRect(labelX, labelY, labelWidth, labelHeight);
    context.fillStyle = "#14202a";
    context.fillText(label, labelX + 4 * scale, labelY + 13 * scale);
  }
}

function clearAnalysis() {
  sourceId = crypto.randomUUID();
  lastTime = -1;
  lastLane = null;
  lastScene = null;
  focusTrack = pendingFocus = null;
  clearTimeout(laneExpiry);
  clearTimeout(partialLaneExpiry);
  result = null;
  drawOverlay();
  reportFrame(null);
}

function setSource(next) {
  clearTimeout(timer);
  source?.stream?.getTracks().forEach((track) => track.stop());
  if (source?.url) URL.revokeObjectURL(source.url);
  source = next;
  workspace.classList.toggle("has-source", Boolean(source));
  visionPanel.hidden = !source;
  sourceMenu.open = !source;
  detailPanel.open = false;
  detailPanel.hidden = !source;
  $("sourceName").hidden = !source;
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  video.hidden = !source;
  $("emptyState").hidden = Boolean(source);
  $("sourceName").textContent = source?.name || "";
  scrubbing = false;
  syncPlayback();
  active = Boolean(source);
  clearAnalysis();
  showError();
  syncControls();
  if (source?.stream) video.srcObject = source.stream;
  if (source?.url) video.src = source.url;
  if (source) video.play().catch(() => {});
}

async function captureFrame() {
  const ratio = Math.min(1, analysisWidth / Math.max(video.videoWidth, video.videoHeight));
  capture.width = Math.max(1, Math.round(video.videoWidth * ratio));
  capture.height = Math.max(1, Math.round(video.videoHeight * ratio));
  captureContext.drawImage(video, 0, 0, capture.width, capture.height);
  return new Promise((resolve) => capture.toBlob(resolve, "image/jpeg", jpegQuality));
}

function schedule(delay = 0) {
  clearTimeout(timer);
  if (!document.hidden && !busy && ready && active && source && !video.seeking && video.readyState >= 2) {
    timer = setTimeout(analyzeFrame, delay);
  }
}

async function analyzeFrame() {
  if (lastTime === video.currentTime) {
    if (!video.paused && !video.ended) schedule(80);
    return;
  }
  const token = sourceId;
  const frameTime = video.currentTime;
  const started = performance.now();
  lastTime = frameTime;
  busy = true;
  let retryDelay = 0;
  try {
    const frame = await captureFrame();
    if (!frame || token !== sourceId) return;
    const scene = laneScene();
    const form = new FormData();
    form.append("file", frame, "frame.jpg");
    const response = await fetch(`/api/dashcam/analyze?source_id=${token}`, {
      method: "POST",
      headers: { "X-Navigation-Session": session },
      body: form,
      signal: AbortSignal.timeout(10000),
    });
    if ([429, 503].includes(response.status)) {
      if (token === sourceId) lastTime = -1;
      retryDelay = 350;
      return;
    }
    if (!response.ok) throw new Error(`Phân tích thất bại (HTTP ${response.status}).`);
    const data = await response.json();
    const mask = new Image();
    mask.src = `data:image/png;base64,${data.road_overlay}`;
    await mask.decode();
    if (token !== sourceId || !active || !ready || document.hidden) return;
    updateRoadFill(mask, sceneChanged(scene));
    const sceneDepth = smoothSceneDepth(data, scene);
    const lane = trackLane(data.ego_lane, frameTime, scene);
    const focus = trackFocus(data, lane, frameTime);
    result = { ...data, mask: roadFill, ego_lane: lane, focus_index: focus.index,
      lane_relations: focus.relations, scene_depth: sceneDepth };
    reportFrame(result);
    drawOverlay();
    showError();
  } catch (error) {
    if (token === sourceId) {
      lastLane = null;
      lastScene = null;
      focusTrack = pendingFocus = null;
      clearTimeout(laneExpiry);
      clearTimeout(partialLaneExpiry);
      result = null;
      drawOverlay();
      reportFrame(null);
      showError(error.message || "Không thể phân tích khung hình.");
    }
    retryDelay = 650;
  } finally {
    busy = false;
    if (!video.paused || lastTime === -1 || token !== sourceId) {
      schedule(retryDelay || Math.max(0, 145 - (performance.now() - started)));
    }
  }
}

async function refreshHealth() {
  const health = $("health");
  try {
    const response = await fetch("/api/health", { signal: AbortSignal.timeout(4000) });
    if (!response.ok) throw new Error();
    const data = await response.json();
    ready = data.model_status === "ready" && data.models_loaded;
    analysisWidth = data.web_analysis_max_width || 512;
    jpegQuality = data.web_jpeg_quality || 0.72;
    const mock = data.app_mode === "demo";
    health.dataset.state = data.model_status === "error" ? "error" : ready && !mock ? "ready" : "loading";
    health.textContent = data.model_status === "error" ? "Lỗi mô hình"
      : ready ? (mock ? "Chế độ giả lập" : "Mô hình sẵn sàng") : "Đang tải mô hình";
  } catch {
    ready = false;
    health.dataset.state = "error";
    health.textContent = "Mất kết nối";
  }
  if (!ready && result) clearAnalysis();
  syncControls();
  schedule();
}

$("fileInput").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (!file) return;
  mediaRequest += 1;
  setSource({ name: file.name, url: URL.createObjectURL(file) });
  event.target.value = "";
});

$("cameraButton").addEventListener("click", async () => {
  const request = ++mediaRequest;
  if (source?.stream) {
    setSource(null);
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: { ideal: "environment" } },
    });
    if (request === mediaRequest) setSource({ name: "Camera trực tiếp", stream });
    else stream.getTracks().forEach((track) => track.stop());
  } catch {
    if (request === mediaRequest) showError("Không mở được camera. Hãy kiểm tra quyền truy cập.");
  }
});

analyzeButton.addEventListener("click", () => {
  active = !active;
  clearAnalysis();
  syncControls();
  schedule();
});
fullscreenButton.hidden = !document.fullscreenEnabled || !workspace.requestFullscreen;
fullscreenButton.addEventListener("click", async () => {
  try {
    if (document.fullscreenElement === workspace) await document.exitFullscreen();
    else await workspace.requestFullscreen();
  } catch {
    showError("Không mở được chế độ toàn màn hình.");
  }
});
document.addEventListener("fullscreenchange", () => {
  const full = document.fullscreenElement === workspace;
  const label = full ? "Thoát toàn màn hình" : "Toàn màn hình";
  fullscreenButton.setAttribute("aria-label", label);
  fullscreenButton.setAttribute("aria-pressed", String(full));
  fullscreenButton.title = label;
});

$("roadToggle").addEventListener("change", drawOverlay);
detailPanel.addEventListener("toggle", () => {
  if (detailPanel.open) sourceMenu.open = false;
  drawOverlay();
});
sourceMenu.addEventListener("toggle", () => {
  if (source && sourceMenu.open) detailPanel.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  const menu = source && sourceMenu.open ? sourceMenu : detailPanel.open ? detailPanel : null;
  if (menu) {
    menu.open = false;
    menu.querySelector("summary").focus();
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    clearTimeout(timer);
    clearAnalysis();
  } else {
    schedule();
  }
});
playButton.addEventListener("click", () => {
  if (video.paused || video.ended) {
    video.play().catch(() => showError("Không thể phát video."));
  } else {
    video.pause();
  }
});
muteButton.addEventListener("click", () => { video.muted = !video.muted; });
seekBar.addEventListener("input", () => {
  scrubbing = true;
  syncPlayback();
});
seekBar.addEventListener("change", () => {
  scrubbing = false;
  if (!seekBar.disabled) video.currentTime = Number(seekBar.value);
  syncPlayback();
});
for (const event of ["blur", "pointercancel"]) {
  seekBar.addEventListener(event, () => {
    scrubbing = false;
    syncPlayback();
  });
}
for (const event of ["loadedmetadata", "loadeddata", "durationchange", "emptied", "play", "pause", "ended", "timeupdate", "volumechange"]) {
  video.addEventListener(event, syncPlayback);
}

for (const event of ["loadeddata", "play", "seeked"]) {
  video.addEventListener(event, () => { syncControls(); schedule(); });
}
video.addEventListener("resize", () => {
  if (video.videoWidth && video.videoHeight) {
    drawOverlay();
  }
});
video.addEventListener("pause", () => {
  if (result?.ego_lane?.held) expireLane();
  expireLaneTails();
});
video.addEventListener("seeking", clearAnalysis);
video.addEventListener("error", () => {
  if (!source) return;
  setSource(null);
  showError("Không phát được video. Hãy thử MP4 (H.264) hoặc WebM.");
});
new ResizeObserver(drawOverlay).observe($("viewport"));
new ResizeObserver(drawVision).observe(visionCanvas);
window.addEventListener("pagehide", (event) => {
  if (source?.stream || !event.persisted) setSource(null);
});
refreshHealth();
setInterval(refreshHealth, 3500);
