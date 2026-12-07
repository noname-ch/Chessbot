"use strict";
// ============================================================ helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pct = (x) => `${Math.round(x * 100)}%`;

async function api(path, opts = {}) {
  const init = { method: opts.method || (opts.body ? "POST" : "GET") };
  if (opts.body instanceof FormData) init.body = opts.body;
  else if (opts.body !== undefined) { init.body = JSON.stringify(opts.body); init.headers = { "Content-Type": "application/json" }; }
  const r = await fetch(path, init);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

let toastTimer;
function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "show" + (err ? " err" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = ""), err ? 5000 : 2500);
}
const guard = (fn) => async (...a) => { try { await fn(...a); } catch (e) { toast(e.message, true); } };

// ============================================================ state
let S = { bots: [], datasets: [], jobs: [] };
const botName = (id) => (id === "human" ? "You" : (S.bots.find((b) => b.id === id) || {}).name || id);
const playable = () => S.bots.filter((b) => !b.error);

async function refresh() {
  S = await api("/api/state");
  renderBots();
  renderDatasets();
  renderTrainForm();
  fillBotSelects();
  renderAnchors();
  renderJobsPanel();
}

function botOptions(selected, { includeAnchors = true } = {}) {
  const groups = [
    ["Your bots", playable().filter((b) => !b.builtin)],
    ["Opponent ladder", playable().filter((b) => b.ladder).sort((a, b) => a.est_elo - b.est_elo)],
    ["Python bots", playable().filter((b) => b.kind === "python")],
    ["Anchors & engines", includeAnchors ? playable().filter((b) => b.builtin && !b.ladder && b.kind !== "python") : []],
  ];
  return groups.filter(([, l]) => l.length).map(([g, l]) =>
    `<optgroup label="${g}">${l.map((b) => `<option value="${b.id}" ${b.id === selected ? "selected" : ""}>${esc(b.name)}${b.anchor_elo ? ` (${b.anchor_elo})` : b.est_elo ? ` (~${b.est_elo})` : ""}</option>`).join("")}</optgroup>`).join("");
}

function fillBotSelects() {
  const userBots = playable().filter((b) => !b.builtin);
  const def = (userBots[0] || playable().find((b) => b.id === "anchor-casual") || {}).id;
  for (const [sel, fallback] of [["#play-bot", def], ["#watch-white", def], ["#watch-black", "anchor-club"], ["#match-a", def], ["#match-b", "anchor-casual"], ["#elo-bot", def]]) {
    const el = $(sel);
    const cur = el.value || fallback;
    el.innerHTML = botOptions(cur);
    if (cur) el.value = cur;
  }
  const tb = $("#tour-bots");
  const checked = new Set($$("input:checked", tb).map((i) => i.value));
  tb.innerHTML = playable().filter((b) => b.id !== "stockfish-full").map((b) =>
    `<label><input type="checkbox" value="${b.id}" ${checked.has(b.id) ? "checked" : ""}> ${esc(b.name)} <span class="tag ${b.kind}">${b.kind}</span>${b.anchor_elo ? `<span class="hint">anchor ${b.anchor_elo}</span>` : ""}</label>`).join("");
}

// ============================================================ tabs
function showTab(name) {
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  location.hash = name;
  if (name === "leaderboard") loadLeaderboard();
}
$$("#tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));

// ============================================================ board widget
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const GLYPH = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟︎" };
const sqName = (s) => "abcdefgh"[s % 8] + (Math.floor(s / 8) + 1);
const sqIndex = (n) => "abcdefgh".indexOf(n[0]) + 8 * (parseInt(n[1]) - 1);

function parseFen(fen) {
  const [placement, turn] = fen.split(" ");
  const pieces = new Array(64).fill(null);
  placement.split("/").forEach((row, i) => {
    let f = 0;
    for (const c of row) {
      if (/\d/.test(c)) f += +c;
      else { pieces[(7 - i) * 8 + f] = c; f++; }
    }
  });
  return { pieces, turn };
}

class Board {
  constructor(el, onMove) {
    this.el = el;
    this.onMove = onMove;
    this.flipped = false;
    this.fen = START_FEN;
    this.legal = [];
    this.last = null;
    this.check = false;
    this.sel = null;
    el.classList.add("board");
    this.cells = [];
    for (let i = 0; i < 64; i++) {
      const c = document.createElement("div");
      el.appendChild(c);
      this.cells.push(c);
    }
    el.addEventListener("pointerdown", (e) => this.down(e));
    window.addEventListener("pointermove", (e) => this.move(e));
    window.addEventListener("pointerup", (e) => this.up(e));
    this.render();
  }
  set({ fen, legal = [], last = null, check = false }) {
    if (fen !== this.fen) this.sel = null;
    Object.assign(this, { fen, legal, last, check });
    this.render();
  }
  flip() { this.flipped = !this.flipped; this.render(); }
  sqAt(i) { const r = Math.floor(i / 8), c = i % 8; return this.flipped ? r * 8 + (7 - c) : (7 - r) * 8 + c; }
  targetsFrom(sq) { const n = sqName(sq); return this.legal.filter((u) => u.startsWith(n)).map((u) => sqIndex(u.slice(2, 4))); }
  render() {
    const { pieces, turn } = parseFen(this.fen);
    const targets = this.sel != null ? new Set(this.targetsFrom(this.sel)) : new Set();
    const lastSq = this.last ? [sqIndex(this.last.slice(0, 2)), sqIndex(this.last.slice(2, 4))] : [];
    const kingChar = turn === "w" ? "K" : "k";
    this.cells.forEach((cell, i) => {
      const sq = this.sqAt(i);
      const file = sq % 8, rank = Math.floor(sq / 8);
      const p = pieces[sq];
      const cls = ["sq", (file + rank) % 2 ? "l" : "d"];
      if (lastSq.includes(sq)) cls.push("last");
      if (sq === this.sel) cls.push("sel");
      if (targets.has(sq)) cls.push("target", p ? "occ" : "");
      if (this.check && p === kingChar) cls.push("check");
      cell.className = cls.join(" ");
      cell.dataset.sq = sq;
      let html = "";
      if (p) {
        const white = p === p.toUpperCase();
        const movable = this.legal.length && this.targetsFrom(sq).length;
        html += `<span class="pc ${white ? "w" : "b"} ${movable ? "movable" : ""}">${GLYPH[p.toLowerCase()]}</span>`;
      }
      if (i % 8 === 0) html += `<span class="coord r">${rank + 1}</span>`;
      if (i >= 56) html += `<span class="coord f">${"abcdefgh"[file]}</span>`;
      cell.innerHTML = html;
    });
  }
  cellSq(e) {
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const cell = el && el.closest(".sq");
    return cell && this.el.contains(cell) ? +cell.dataset.sq : null;
  }
  down(e) {
    if (!this.legal.length) return;
    const sq = this.cellSq(e);
    if (sq == null) return;
    if (this.sel != null && this.targetsFrom(this.sel).includes(sq)) { this.tryMove(this.sel, sq); return; }
    if (this.targetsFrom(sq).length) {
      this.sel = sq;
      this.render();
      const pc = $(".pc", this.cells.find((c) => +c.dataset.sq === sq));
      if (pc) {
        this.drag = { sq, ghost: pc.cloneNode(true), src: pc };
        this.drag.ghost.classList.add("ghost");
        document.body.appendChild(this.drag.ghost);
        pc.classList.add("dragging");
        this.move(e);
      }
      e.preventDefault();
    } else { this.sel = null; this.render(); }
  }
  move(e) {
    if (!this.drag) return;
    this.drag.ghost.style.left = e.clientX + "px";
    this.drag.ghost.style.top = e.clientY + "px";
  }
  up(e) {
    if (!this.drag) return;
    const { sq, ghost } = this.drag;
    ghost.remove();
    this.drag = null;
    const to = this.cellSq(e);
    if (to != null && to !== sq && this.targetsFrom(sq).includes(to)) this.tryMove(sq, to);
    else this.render();
  }
  tryMove(from, to) {
    const base = sqName(from) + sqName(to);
    const opts = this.legal.filter((u) => u.startsWith(base));
    this.sel = null;
    if (opts.length > 1) return this.promote(base);
    this.render();
    this.onMove && this.onMove(opts[0]);
  }
  promote(base) {
    const white = parseFen(this.fen).turn === "w";
    const box = document.createElement("div");
    box.className = "promo";
    box.innerHTML = ["q", "r", "b", "n"].map((p) => `<button data-p="${p}"><span class="pc ${white ? "w" : "b"}">${GLYPH[p]}</span></button>`).join("");
    box.onclick = (e) => {
      const b = e.target.closest("button");
      box.remove();
      this.render();
      if (b) this.onMove && this.onMove(base + b.dataset.p);
    };
    this.el.appendChild(box);
  }
}

function renderMoves(el, sans, cur = sans.length - 1, onClick) {
  let html = "";
  for (let i = 0; i < sans.length; i += 2) {
    html += `<span class="n">${i / 2 + 1}.</span>`;
    for (const j of [i, i + 1]) html += j < sans.length ? `<span class="m ${j === cur ? "cur" : ""}" data-i="${j}">${esc(sans[j])}</span>` : "<span></span>";
  }
  el.innerHTML = html || '<span class="muted" style="grid-column: 1/-1">No moves yet</span>';
  if (onClick) $$(".m", el).forEach((m) => (m.onclick = () => onClick(+m.dataset.i)));
  el.scrollTop = el.scrollHeight;
}

const sansToPgn = (sans) => sans.map((s, i) => (i % 2 === 0 ? `${i / 2 + 1}. ` : "") + s).join(" ");

function resultText(st, humanColor) {
  if (!st.result) return null;
  if (st.result === "*") return "Game aborted";
  const winner = st.result === "1-0" ? "white" : st.result === "0-1" ? "black" : null;
  let who = winner ? `${winner === "white" ? "White" : "Black"} wins` : "Draw";
  if (humanColor && winner) who = winner === humanColor ? "You win! 🎉" : "You lost";
  return `${who} · ${st.termination}`;
}

function renderPlayers(el, st) {
  const turn = st.turn;
  el.innerHTML = ["black", "white"].map((c) =>
    `<div class="player ${!st.result && turn === c[0] ? "to-move" : ""}"><span class="dot ${c[0]}"></span>${esc(botName(st[c]))}</div>`).join("");
}

// ============================================================ play vs bot
const playBoard = new Board($("#play-board"), guard(async (uci) => {
  if (!play.id) return;
  const st = await api(`/api/live/${play.id}/move`, { body: { uci } });
  showPlay(st);
  pollPlay();
}));
const play = { id: null, color: "white", st: null, polling: false };

function showPlay(st) {
  play.st = st;
  playBoard.set({ fen: st.fen, legal: st.legal, last: st.last, check: st.check });
  renderPlayers($("#play-players"), st);
  const status = $("#play-status");
  const res = resultText(st, play.color);
  status.className = "status" + (st.thinking ? " thinking" : "");
  status.textContent = res || (st.thinking ? `${botName(play.color === "white" ? st.black : st.white)} is thinking` : "Your move");
  const info = (st.infos || []).filter(Boolean).slice(-1)[0];
  $("#play-info").textContent = st.error || (info ? `Bot: ${info.text || ""}` : "");
  renderMoves($("#play-moves"), st.sans);
}

async function pollPlay() {
  if (play.polling) return;
  play.polling = true;
  try {
    while (play.id) {
      const st = await api(`/api/live/${play.id}`);
      showPlay(st);
      if (st.result || !st.thinking) break;
      await sleep(300);
    }
  } finally { play.polling = false; }
}

$("#play-new").onclick = guard(async () => {
  const bot = $("#play-bot").value;
  let color = $("#play-color").value;
  if (color === "random") color = Math.random() < 0.5 ? "white" : "black";
  if (play.id && play.st && !play.st.result) api(`/api/live/${play.id}/abort`, { body: {} }).catch(() => {});
  const st = await api("/api/live", { body: color === "white" ? { white: "human", black: bot } : { white: bot, black: "human" } });
  play.id = st.id;
  play.color = color;
  if ((color === "black") !== playBoard.flipped) playBoard.flip();
  showPlay(st);
  pollPlay();
});
$("#play-flip").onclick = () => playBoard.flip();
$("#play-undo").onclick = guard(async () => { if (play.id) showPlay(await api(`/api/live/${play.id}/undo`, { body: {} })); pollPlay(); });
$("#play-resign").onclick = guard(async () => { if (play.id) showPlay(await api(`/api/live/${play.id}/resign`, { body: {} })); });
$("#play-pgn").onclick = () => { if (play.st) { navigator.clipboard.writeText(sansToPgn(play.st.sans)); toast("PGN copied"); } };

// ============================================================ watch
const watchBoard = new Board($("#watch-board"));
const watch = { id: null };
$("#watch-start").onclick = guard(async () => {
  if (watch.id) api(`/api/live/${watch.id}/abort`, { body: {} }).catch(() => {});
  const st = await api("/api/live", { body: { white: $("#watch-white").value, black: $("#watch-black").value, delay: +$("#watch-delay").value } });
  watch.id = st.id;
  $("#watch-area").hidden = false;
  const myId = st.id;
  while (watch.id === myId) {
    const s = await api(`/api/live/${myId}`);
    watchBoard.set({ fen: s.fen, last: s.last, check: s.check });
    renderPlayers($("#watch-players"), s);
    $("#watch-status").textContent = resultText(s) || `${s.turn === "w" ? "White" : "Black"} to move`;
    $("#watch-status").className = "status" + (s.result ? "" : " thinking");
    const info = (s.infos || []).filter(Boolean).slice(-1)[0];
    $("#watch-info").textContent = s.error || (info ? `${botName(s.turn === "w" ? s.black : s.white)}: ${info.text || ""}` : "");
    renderMoves($("#watch-moves"), s.sans);
    if (s.result) break;
    await sleep(250);
  }
});
$("#watch-stop").onclick = guard(async () => { if (watch.id) await api(`/api/live/${watch.id}/abort`, { body: {} }); watch.id = null; });

// ============================================================ jobs
const jobViews = {};   // container selector -> job id
const jobRenderers = {};

function jobHtml(j, extra = "") {
  const running = j.status === "running";
  return `<div class="job ${j.status}">
    <div class="row" style="justify-content:space-between"><b>${esc(j.title)}</b>${running ? `<button class="btn small" onclick="cancelJob('${j.id}')">Cancel</button>` : `<span class="muted">${j.status}</span>`}</div>
    <div class="progress"><div style="width:${pct(j.progress)}"></div></div>
    <div class="job-msg ${j.error ? "err" : ""}">${esc(j.error || j.message)}</div>${extra}</div>`;
}

async function trackJob(container, job, renderer) {
  jobViews[container] = job.id;
  jobRenderers[container] = renderer;
  while (jobViews[container] === job.id) {
    const j = await api(`/api/jobs/${job.id}`).catch(() => null);
    if (!j) break;
    $(container).innerHTML = jobHtml(j, renderer ? renderer(j) : "");
    if (j.status !== "running") {
      refresh();
      break;
    }
    await sleep(1000);
  }
}
window.cancelJob = guard(async (id) => { await api(`/api/jobs/${id}/cancel`, { body: {} }); toast("Cancelling…"); });

function renderJobsPanel() {
  const running = (S.jobs || []).filter((j) => j.status === "running");
  $("#jobs-panel").innerHTML = running.map((j) =>
    `<div class="jp"><div class="t"><span>${esc(j.title)}</span><span>${pct(j.progress)}</span></div>
     <div class="progress"><div style="width:${pct(j.progress)}"></div></div><div class="muted">${esc(j.message)}</div></div>`).join("");
}
setInterval(async () => {
  try {
    const jobs = await api("/api/jobs");
    const wasRunning = (S.jobs || []).some((j) => j.status === "running");
    S.jobs = jobs;
    renderJobsPanel();
    if (wasRunning && !jobs.some((j) => j.status === "running")) refresh();
  } catch (e) { /* server restarting */ }
}, 2000);

// ============================================================ bots view
function eloBadge(b) {
  if (b.anchor_elo) return `<div class="elo-badge"><div class="v">${b.anchor_elo}</div><div class="l">anchor Elo</div></div>`;
  if (b.est_elo) return `<div class="elo-badge"><div class="v">~${b.est_elo}</div><div class="l">est. Elo</div></div>`;
  if (b.elo_test) return `<div class="elo-badge"><div class="v">${b.elo_test.elo}</div><div class="l">± ${b.elo_test.ci95} · ${b.elo_test.games} games</div></div>`;
  return `<div class="elo-badge"><div class="v muted">?</div><div class="l">not tested</div></div>`;
}

function paramSummary(p) {
  if (!p) return "";
  const parts = [p.depth === 0 ? "no search (pure style)" : `depth ${p.depth}`, `${p.time_limit}s/move`];
  if (p.temperature) parts.push(`randomness ${p.temperature}`);
  if (p.style_weight) parts.push(`style ${p.style_weight}`);
  if (!p.qsearch) parts.push("no quiescence");
  if (!p.use_pst) parts.push("material only");
  if (p.blunder_rate) parts.push(`blunders ${pct(p.blunder_rate)}`);
  if (p.aggression) parts.push(p.aggression > 0 ? `aggressive ${p.aggression}` : `cautious ${-p.aggression}`);
  return parts.join(" · ");
}

function botCard(b) {
  const t = b.training;
  let stats = "";
  if (t) {
    const pol = t.policy || {};
    stats = `<dl class="stats">
      <dt>Trained on</dt><dd>${t.games} games${t.player ? ` of <b>${esc(t.player)}</b>` : ""}${t.source_elo ? ` (avg rating ${t.source_elo})` : ""}</dd>
      <dt>Move-match</dt><dd>${pol.top1 != null ? `${pct(pol.top1)} top-1 · ${pct(pol.top3)} top-3 <span class="muted">(random ${pct(pol.random_baseline)})</span>` : "—"}</dd>
      <dt>Book</dt><dd>${t.book_positions} positions</dd>
      ${t.selfplay_games ? `<dt>Self-play</dt><dd>${t.selfplay_games} games</dd>` : ""}
      ${t.style && t.style.length ? `<dt>Style</dt><dd>${t.style.slice(0, 4).map(([n, v]) => `${v > 0 ? "likes" : "avoids"} ${n.replaceAll("_", " ")}`).join(", ")}</dd>` : ""}
    </dl>`;
  }
  const tac = b.tactics ? `<div class="hint">Tactics: ${b.tactics.solved}/${b.tactics.total} puzzles</div>` : "";
  const editable = !b.builtin;
  const cloneable = ["engine", "trained"].includes(b.kind);
  return `<div class="bot-card">
    <div class="top"><div><div class="name">${esc(b.name)}</div>
      <span class="tag ${b.kind}">${b.kind}</span>${b.anchor_elo ? '<span class="tag anchor">anchor</span>' : ""}</div>${b.error ? "" : eloBadge(b)}</div>
    ${b.description ? `<div class="desc">${esc(b.description)}</div>` : ""}
    ${b.error ? `<div class="error-box">${esc(b.error)}</div>` : ""}
    ${b.kind === "engine" || b.kind === "trained" ? `<div class="hint">${paramSummary(b.params)}</div>` : ""}
    ${b.kind === "python" ? `<div class="hint">${esc(b.file)}</div>` : ""}
    ${stats}${tac}
    ${b.error ? "" : `<div class="actions">
      <button class="btn small" onclick="quickPlay('${b.id}')">Play</button>
      <button class="btn small" onclick="quickElo('${b.id}')">Elo test</button>
      ${editable ? `<button class="btn small" onclick="openBotEditor('${b.id}')">Edit</button>` : ""}
      ${cloneable ? `<button class="btn small" onclick="cloneBot('${b.id}')">Clone</button>` : ""}
      ${b.kind === "trained" ? `<button class="btn small" onclick="selfPlay('${b.id}')">Self-play train</button>` : ""}
      ${editable ? `<button class="btn small danger" onclick="deleteBot('${b.id}')">Delete</button>` : ""}
    </div>`}
  </div>`;
}

function renderBots() {
  const mine = S.bots.filter((b) => !b.builtin);
  const py = S.bots.filter((b) => b.kind === "python");
  const ladder = S.bots.filter((b) => b.ladder).sort((a, b) => a.est_elo - b.est_elo);
  const built = S.bots.filter((b) => b.builtin && !b.ladder && b.kind !== "python");
  $("#bots-list").innerHTML = `
    <div class="bot-section"><h3>Your bots</h3>${mine.length ? `<div class="bot-grid">${mine.map(botCard).join("")}</div>` :
      '<div class="empty">No bots yet. Train one from real games or create an engine bot.</div>'}</div>
    <div class="bot-section"><h3>Opponent ladder <span class="muted" style="text-transform:none">(characters to play against, beginner to super-GM)</span></h3>
      <div class="bot-grid">${ladder.map(botCard).join("")}</div>
      ${S.stockfish ? "" : '<div class="hint">Ladder levels above 1250 need Stockfish: run <code>./get-stockfish.sh</code> and restart.</div>'}</div>
    <div class="bot-section"><h3>Python bots <span class="muted" style="text-transform:none">(drop .py files in the bots/ folder, then reload)</span></h3>${py.length ? `<div class="bot-grid">${py.map(botCard).join("")}</div>` : '<div class="empty">None found.</div>'}</div>
    <div class="bot-section"><h3>Anchors & engines</h3><div class="bot-grid">${built.map(botCard).join("")}</div></div>`;
}

window.quickPlay = (id) => { showTab("play"); $("#play-bot").value = id; $("#play-new").click(); };
window.quickElo = (id) => { showTab("elo"); $("#elo-bot").value = id; };
window.cloneBot = guard(async (id) => { const b = await api("/api/bots", { body: { clone_of: id, name: `${botName(id)} (copy)` } }); await refresh(); openBotEditor(b.id); });
window.deleteBot = guard(async (id) => {
  if (!confirm(`Delete ${botName(id)}?`)) return;
  await api(`/api/bots/${id}`, { method: "DELETE" });
  toast("Deleted");
  refresh();
});
window.selfPlay = guard(async (id) => {
  const n = prompt("How many self-play games? The bot plays itself and re-tunes its evaluation on the results.", "60");
  if (!n) return;
  const j = await api("/api/selfplay", { body: { bot: id, games: +n } });
  toast("Self-play started");
  S.jobs.unshift(j);
  renderJobsPanel();
});

function closeModal() { $("#modal").hidden = true; }
$("#modal").onclick = (e) => { if (e.target.id === "modal") closeModal(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

window.openBotEditor = function (id) {
  const b = id ? S.bots.find((x) => x.id === id) : null;
  const p = { ...S.defaults, use_book: false, ...(b ? b.params : {}) };
  const trained = b && b.kind === "trained";
  const box = $("#modal-box");
  box.className = "modal-box narrow";
  box.innerHTML = `<h2>${b ? `Edit ${esc(b.name)}` : "New engine bot"}</h2>
    <form class="form" id="bot-form">
      <label>Name <input name="name" value="${esc(b ? b.name : "My engine")}" required></label>
      <label>Description <input name="description" value="${esc(b ? b.description || "" : "")}"></label>
      <div class="row">
        <label>Search depth (plies) <input type="number" name="depth" min="0" max="8" value="${p.depth}"></label>
        <label>Time per move (s) <input type="number" name="time_limit" min="0.05" max="30" step="0.05" value="${p.time_limit}"></label>
      </div>
      <div class="row">
        <label>Randomness (temperature, pawns) <input type="number" name="temperature" min="0" max="3" step="0.05" value="${p.temperature}"></label>
        <label>Blunder rate (0–1) <input type="number" name="blunder_rate" min="0" max="1" step="0.01" value="${p.blunder_rate}"></label>
      </div>
      <div class="row">
        <label>Aggression (−2…2) <input type="number" name="aggression" min="-2" max="2" step="0.1" value="${p.aggression}"></label>
        ${trained ? `<label>Style weight <input type="number" name="style_weight" min="0" max="3" step="0.05" value="${p.style_weight}"></label>` : ""}
      </div>
      ${trained ? `<div class="row"><label class="inline"><input type="checkbox" name="use_book" ${p.use_book ? "checked" : ""}> Use opening book</label>
        <label>Book depth (plies) <input type="number" name="book_plies" min="0" max="40" value="${p.book_plies}"></label></div>` : ""}
      <div class="row">
        <label class="inline"><input type="checkbox" name="qsearch" ${p.qsearch ? "checked" : ""}> Quiescence search</label>
        <label class="inline"><input type="checkbox" name="use_pst" ${p.use_pst ? "checked" : ""} ${trained ? "disabled" : ""}> Positional tables</label>
      </div>
      <p class="hint">Depth 0 = no search (trained bots play purely by learned style). Higher depth = stronger but slower. Randomness makes the bot pick
        sub-optimal moves more often (human-like mistakes); blunder rate plays a completely random move; aggression favours checks, captures and
        attacking the king (negative = cautious). Changing these resets the bot's Elo test.</p>
      <div class="row"><button class="btn primary">${b ? "Save" : "Create"}</button><button type="button" class="btn" onclick="closeModal()">Cancel</button></div>
    </form>`;
  $("#modal").hidden = false;
  $("#bot-form").onsubmit = guard(async (e) => {
    e.preventDefault();
    const f = e.target;
    const params = { depth: +f.depth.value, time_limit: +f.time_limit.value, temperature: +f.temperature.value, qsearch: f.qsearch.checked,
      blunder_rate: +f.blunder_rate.value, aggression: +f.aggression.value };
    if (!trained) params.use_pst = f.use_pst.checked;
    if (trained) Object.assign(params, { style_weight: +f.style_weight.value, use_book: f.use_book.checked, book_plies: +f.book_plies.value });
    const body = { name: f.name.value, description: f.description.value, params };
    if (b) await api(`/api/bots/${b.id}`, { method: "PATCH", body });
    else await api("/api/bots", { body });
    closeModal();
    toast("Saved");
    refresh();
  });
};

// ============================================================ datasets & training
function renderDatasets() {
  const list = $("#datasets-list");
  if (!S.datasets.length) { list.innerHTML = '<div class="empty">No games yet. Export your games as PGN from lichess.org / chess.com, or import by username.</div>'; return; }
  list.innerHTML = S.datasets.map((d) => `<div class="ds">
    <div class="head"><div><b>${esc(d.name)}</b> <span class="tag">${esc(d.source)}</span></div>
      <button class="btn small danger" onclick="deleteDataset('${d.id}')">Delete</button></div>
    <div class="hint">${d.games} games${d.avg_elo ? ` · avg rating ${d.avg_elo}` : ""}</div>
    <div class="chips">${(d.players || []).slice(0, 12).map(([n, c]) => `<span class="chip" title="Train a bot on ${esc(n)}" onclick="pickPlayer('${d.id}', ${esc(JSON.stringify(n))})">${esc(n)} · ${c}</span>`).join("")}</div>
  </div>`).join("");
}

window.deleteDataset = guard(async (id) => {
  if (!confirm("Delete this dataset?")) return;
  await api(`/api/datasets/${id}`, { method: "DELETE" });
  refresh();
});

window.pickPlayer = (dsId, name) => {
  $$("#train-datasets input").forEach((i) => (i.checked = i.value === dsId));
  updatePlayers();
  $("#train-player").value = name;
  if (!$("#train-name").value) $("#train-name").value = `${name} bot`;
  $("#train-name").focus();
};

function renderTrainForm() {
  const cont = $("#train-datasets");
  const checked = new Set($$("input:checked", cont).map((i) => i.value));
  cont.innerHTML = S.datasets.length ? S.datasets.map((d) =>
    `<label><input type="checkbox" value="${d.id}" ${checked.has(d.id) ? "checked" : ""}> ${esc(d.name)} <span class="hint">${d.games} games</span></label>`).join("")
    : '<span class="hint">Add game data first (left).</span>';
  $$("input", cont).forEach((i) => (i.onchange = updatePlayers));
  const pr = $("#train-presets");
  if (!pr.children.length) {
    pr.innerHTML = Object.entries(S.presets).map(([k, label]) =>
      `<label><input type="radio" name="preset" value="${k}" ${k === "balanced" ? "checked" : ""}> <span><b>${k}</b> <span class="hint">${esc(label)}</span></span></label>`).join("");
  }
  updatePlayers();
}

function updatePlayers() {
  const ids = new Set($$("#train-datasets input:checked").map((i) => i.value));
  const counts = {};
  for (const d of S.datasets) if (ids.has(d.id)) for (const [n, c] of d.players || []) counts[n] = (counts[n] || 0) + c;
  const sel = $("#train-player");
  const cur = sel.value;
  const hint = S.datasets.filter((d) => ids.has(d.id) && d.player_hint).map((d) => d.player_hint)[0];
  sel.innerHTML = `<option value="">Everyone (both sides of every game)</option>` +
    Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([n, c]) => `<option value="${esc(n)}">${esc(n)} (${c} games)</option>`).join("");
  const match = [...sel.options].find((o) => o.value && hint && o.value.toLowerCase() === hint.toLowerCase());
  sel.value = counts[cur] ? cur : match ? match.value : "";
}

$("#upload-form").onsubmit = guard(async (e) => {
  e.preventDefault();
  const fd = new FormData();
  for (const f of $("#upload-files").files) fd.append("files", f);
  fd.append("name", $("#upload-name").value);
  const j = await api("/api/datasets", { body: fd });
  e.target.reset();
  trackJob("#import-job", j);
});
$("#fetch-form").onsubmit = guard(async (e) => {
  e.preventDefault();
  const j = await api("/api/datasets/fetch", { body: { site: $("#fetch-site").value, username: $("#fetch-user").value, max_games: +$("#fetch-max").value } });
  trackJob("#import-job", j);
});
$("#train-form").onsubmit = guard(async (e) => {
  e.preventDefault();
  const datasets = $$("#train-datasets input:checked").map((i) => i.value);
  const j = await api("/api/train", { body: {
    name: $("#train-name").value, datasets, player: $("#train-player").value,
    preset: ($("#train-presets input:checked") || {}).value, book_plies: +$("#train-book").value, max_positions: +$("#train-max").value,
  } });
  trackJob("#train-job", j, (j) => j.status === "done" && j.result ? `<div class="row" style="margin-top:8px">
    <button class="btn small primary" onclick="quickPlay('${j.result.bot.id}')">Play it</button>
    <button class="btn small" onclick="quickElo('${j.result.bot.id}')">Test its Elo</button>
    <button class="btn small" onclick="showTab('bots')">See bot</button></div>` : "");
});

// ============================================================ matches & tournaments
const gameLink = (g) => `<a onclick="openReplay('${g.id}')">${esc(botName(g.white))} – ${esc(botName(g.black))}</a>`;

$("#match-form").onsubmit = guard(async (e) => {
  e.preventDefault();
  const a = $("#match-a").value, b = $("#match-b").value;
  const j = await api("/api/match", { body: { a, b, games: +$("#match-games").value } });
  trackJob("#match-job", j, (j) => {
    const s = j.data.score;
    if (!s) return "";
    return `<div class="kpis">
      <div class="kpi"><div class="l">${esc(botName(a))} score</div><div class="v">${s.a} / ${s.n}</div></div>
      <div class="kpi"><div class="l">W / D / L</div><div class="v"><span class="res-w">${s.w}</span> / ${s.d} / <span class="res-l">${s.l}</span></div></div>
      <div class="kpi"><div class="l">Elo difference</div><div class="v">${j.data.elo_diff == null ? (s.a === s.n ? "≫ +400" : s.a === 0 ? "≪ −400" : "—") : (j.data.elo_diff > 0 ? "+" : "") + j.data.elo_diff}</div></div></div>
      <table><tr><th>Game</th><th>Result</th><th>How</th><th class="num">Moves</th></tr>
      ${(j.data.games || []).slice(0, 15).map((g) => `<tr><td>${gameLink(g)}</td><td>${g.result}</td><td class="muted">${esc(g.termination)}</td><td class="num">${Math.ceil(g.plies / 2)}</td></tr>`).join("")}</table>`;
  });
});

$("#tour-form").onsubmit = guard(async (e) => {
  e.preventDefault();
  const bots = $$("#tour-bots input:checked").map((i) => i.value);
  const j = await api("/api/tournament", { body: { bots, games_per_pair: +$("#tour-games").value } });
  trackJob("#tour-job", j, (j) => {
    const st = j.data.standings;
    if (!st) return "";
    const ids = st.map((r) => r.id);
    return `<table style="margin-top:10px"><tr><th>#</th><th>Bot</th><th class="num">Points</th><th class="num">Elo</th></tr>
      ${st.map((r, i) => `<tr><td>${i + 1}</td><td>${esc(botName(r.id))}</td><td class="num">${r.points} / ${r.games}</td><td class="num">${r.elo ?? "—"}${r.se ? ` <span class="muted">±${Math.round(1.96 * r.se)}</span>` : r.anchor ? ' <span class="muted">anchor</span>' : ""}</td></tr>`).join("")}</table>
      <div class="sub">Crosstable</div>
      <div style="overflow:auto"><table class="crosstable"><tr><th></th>${ids.map((_, i) => `<th>${i + 1}</th>`).join("")}</tr>
      ${ids.map((a, i) => `<tr><td style="text-align:left">${i + 1}. ${esc(botName(a))}</td>${ids.map((b) => a === b ? "<td>·</td>" : `<td>${j.data.table[a][b][1] ? `${j.data.table[a][b][0]}/${j.data.table[a][b][1]}` : ""}</td>`).join("")}</tr>`).join("")}
      </table></div>`;
  });
});

// ============================================================ Elo test
function renderAnchors() {
  const anchors = S.bots.filter((b) => b.anchor_elo).sort((a, b) => a.anchor_elo - b.anchor_elo);
  $("#anchors-list").innerHTML = `<table><tr><th>Anchor</th><th class="num">Elo</th></tr>
    ${anchors.map((a) => `<tr><td>${esc(a.name)} <span class="hint" style="display:inline">${esc(a.description || "")}</span></td><td class="num">${a.anchor_elo}</td></tr>`).join("")}</table>`;
  $("#sf-hint").innerHTML = S.stockfish
    ? `Stockfish found (${esc(S.stockfish)}): its UCI_Elo levels serve as well-calibrated anchors.`
    : `Install Stockfish (<code>./get-stockfish.sh</code>) for extra anchors from 1350 to 2500 and the stronger ladder bots. The built-in anchors were calibrated against Stockfish's UCI_Elo levels; override them in <code>data/anchor_overrides.json</code>.`;
}

function eloChart(history) {
  // the first few games are dominated by the prior (huge interval) - start the chart after them
  if (history && history.length > 8) history = history.slice(3);
  if (!history || history.length < 2) return "";
  const W = 640, H = 220, L = 48, R = 12, T = 12, B = 26;
  const xs = history.map((h) => h.games);
  const lo = Math.min(...history.map((h) => h.elo - 1.96 * h.se));
  const hi = Math.max(...history.map((h) => h.elo + 1.96 * h.se));
  const step = hi - lo > 1200 ? 400 : hi - lo > 500 ? 200 : 100;
  const y0 = Math.floor(lo / step) * step, y1 = Math.ceil(hi / step) * step;
  const x = (g) => L + ((g - xs[0]) / Math.max(1, xs[xs.length - 1] - xs[0])) * (W - L - R);
  const y = (v) => T + (1 - (v - y0) / (y1 - y0 || 1)) * (H - T - B);
  let grid = "";
  for (let v = y0; v <= y1; v += step) grid += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
  const band = history.map((h) => `${x(h.games)},${y(h.elo + 1.96 * h.se)}`).join(" ") + " " +
    [...history].reverse().map((h) => `${x(h.games)},${y(h.elo - 1.96 * h.se)}`).join(" ");
  const line = history.map((h) => `${x(h.games)},${y(h.elo)}`).join(" ");
  const last = history[history.length - 1];
  return `<div class="chart" data-history='${esc(JSON.stringify(history))}' data-geom='${JSON.stringify({ W, L, R, x0: xs[0], x1: xs[xs.length - 1], y0, y1, T, B, H })}'>
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Elo estimate by games played">
      <g class="axis">${grid}<text x="${W - R}" y="${H - 6}" text-anchor="end">games played →</text></g>
      <polygon class="band" points="${band}"/><polyline class="line" points="${line}"/>
      <circle class="dot" cx="${x(last.games)}" cy="${y(last.elo)}" r="4.5"/>
      <line class="cross" y1="${T}" y2="${H - B}" x1="-10" x2="-10"/>
    </svg><div class="tooltip" hidden></div></div>`;
}

function wireCharts(root) {
  $$(".chart", root).forEach((c) => {
    const hist = JSON.parse(c.dataset.history), g = JSON.parse(c.dataset.geom);
    const svg = $("svg", c), cross = $(".cross", c), tip = $(".tooltip", c);
    svg.onpointermove = (e) => {
      const r = svg.getBoundingClientRect();
      const vx = ((e.clientX - r.left) / r.width) * g.W;
      const games = g.x0 + ((vx - g.L) / (g.W - g.L - g.R)) * (g.x1 - g.x0);
      const h = hist.reduce((a, b) => (Math.abs(b.games - games) < Math.abs(a.games - games) ? b : a));
      const px = g.L + ((h.games - g.x0) / Math.max(1, g.x1 - g.x0)) * (g.W - g.L - g.R);
      cross.setAttribute("x1", px); cross.setAttribute("x2", px);
      tip.hidden = false;
      tip.innerHTML = `<b>${h.elo}</b> ± ${Math.round(1.96 * h.se)}<br><span class="muted">after ${h.games} games</span>`;
      const left = (px / g.W) * r.width;
      tip.style.left = Math.min(r.width - 130, left + 10) + "px";
      tip.style.top = "8px";
    };
    svg.onpointerleave = () => { tip.hidden = true; cross.setAttribute("x1", -10); cross.setAttribute("x2", -10); };
  });
}

$("#elo-form").onsubmit = guard(async (e) => {
  e.preventDefault();
  const bot = $("#elo-bot").value;
  const j = await api("/api/elotest", { body: { bot, games: +$("#elo-games").value } });
  await trackJob("#elo-job", j, (j) => {
    const d = j.data;
    if (d.elo == null) return "";
    const anchors = (d.anchors || []).filter((a) => a.w + a.d + a.l > 0);
    return `<div class="kpis"><div><div class="muted">${esc(botName(bot))} · estimated Elo</div>
        <div class="big-number">${d.elo} <small>± ${d.ci} (95%)</small></div></div></div>
      ${eloChart(d.history)}
      <table><tr><th>Opponent</th><th class="num">Their Elo</th><th class="num">W / D / L</th><th>Score</th></tr>
      ${anchors.map((a) => { const n = a.w + a.d + a.l, s = (a.w + a.d / 2) / n; return `<tr><td>${esc(a.name)}</td><td class="num">${a.elo}</td>
        <td class="num"><span class="res-w">${a.w}</span> / ${a.d} / <span class="res-l">${a.l}</span></td>
        <td><div class="row"><div class="meter" style="flex:1"><div style="width:${pct(s)}"></div></div><span class="muted" style="width:38px;text-align:right">${pct(s)}</span></div></td></tr>`; }).join("")}
      </table>
      <div class="sub">Recent games</div>
      ${(d.games || []).slice(0, 8).map((g) => `<div>${gameLink(g)} <span class="muted">${g.result}</span></div>`).join("")}`;
  });
});
// re-wire chart hover whenever the elo job re-renders
new MutationObserver(() => wireCharts($("#elo-job"))).observe($("#elo-job"), { childList: true });

$("#tactics-run").onclick = guard(async () => {
  const bot = $("#elo-bot").value;
  const j = await api("/api/tactics", { body: { bot } });
  trackJob("#tactics-job", j, (j) => {
    const st = j.data.stats;
    if (!st) return "";
    const label = { mate1: "Mate in 1", mate2: "Mate in 2" };
    return `<table style="margin-top:8px"><tr><th>Puzzle type</th><th class="num">Solved</th><th>Rate</th></tr>
      ${Object.entries(st).map(([k, v]) => `<tr><td>${label[k] || k}</td><td class="num">${v.solved} / ${v.total}</td>
        <td><div class="row"><div class="meter" style="flex:1"><div style="width:${pct(v.solved / v.total)}"></div></div><span class="muted" style="width:38px;text-align:right">${pct(v.solved / v.total)}</span></div></td></tr>`).join("")}</table>
      <p class="hint">Mate puzzles are mined from your uploaded games (and bot games), each verified by exhaustive search. A depth-3+ search should solve every mate in 2.</p>`;
  });
});

// ============================================================ leaderboard & replays
window.loadLeaderboard = guard(async () => {
  const [lb, games] = await Promise.all([api("/api/leaderboard"), api("/api/games")]);
  $("#lb-table").innerHTML = lb.rows.length ? `<table><tr><th>#</th><th>Player</th><th></th><th class="num">Elo</th><th class="num">95% CI</th><th class="num">Games</th><th class="num">Score</th></tr>
    ${lb.rows.map((r, i) => `<tr><td>${i + 1}</td><td><b>${esc(r.name)}</b></td><td><span class="tag ${r.kind}">${r.kind}</span>${r.anchor ? '<span class="tag anchor">anchor</span>' : ""}</td>
      <td class="num"><b>${r.elo}</b></td><td class="num muted">${r.se ? "± " + Math.round(1.96 * r.se) : "fixed"}</td><td class="num">${r.games}</td>
      <td class="num">${r.games ? pct(r.score / r.games) : "—"}</td></tr>`).join("")}</table>
    <p class="hint">${lb.games} rated games.</p>` : '<div class="empty">No games yet.</div>';
  $("#games-list").innerHTML = games.length ? `<table><tr><th>Game</th><th>Result</th><th>Type</th></tr>
    ${games.slice(0, 60).map((g) => `<tr><td><a onclick="openReplay('${g.id}')">${esc(g.white_name)} – ${esc(g.black_name)}</a></td><td>${g.result}</td><td class="muted">${esc(g.source)}</td></tr>`).join("")}</table>`
    : '<div class="empty">No games yet.</div>';
});

let replay = null;
window.openReplay = guard(async (id) => {
  const g = await api(`/api/games/${id}`);
  const box = $("#modal-box");
  box.className = "modal-box";
  box.innerHTML = `<div class="game-layout compact" style="margin:0">
    <div class="board-wrap"><div id="replay-board"></div></div>
    <div class="side">
      <div class="players"><div class="player"><span class="dot b"></span>${esc(botName(g.black))}</div><div class="player"><span class="dot w"></span>${esc(botName(g.white))}</div></div>
      <div class="status">${g.result} <span class="muted" style="font-weight:400">· ${esc(g.termination)}</span></div>
      ${g.opening ? `<div class="hint">Opening (forced): ${esc(g.opening)}</div>` : ""}
      <div id="replay-moves" class="moves"></div>
      <div class="row wrap"><button class="btn" data-n="first">⏮</button><button class="btn" data-n="prev">◀</button><button class="btn" data-n="next">▶</button><button class="btn" data-n="last">⏭</button>
        <button class="btn" id="replay-flip">Flip</button><button class="btn" id="replay-pgn">Copy PGN</button><button class="btn" onclick="closeModal()">Close</button></div>
      <p class="hint">Arrow keys step through the game.</p>
    </div></div>`;
  $("#modal").hidden = false;
  const board = new Board($("#replay-board"));
  replay = { g, board, i: g.fens.length - 1 };
  const show = () => {
    const i = replay.i;
    board.set({ fen: g.fens[i], last: i > 0 ? g.moves[i - 1] : null });
    renderMoves($("#replay-moves"), g.sans, i - 1, (k) => { replay.i = k + 1; show(); });
  };
  replay.show = show;
  $$("[data-n]", box).forEach((b) => (b.onclick = () => {
    const n = b.dataset.n;
    replay.i = n === "first" ? 0 : n === "last" ? g.fens.length - 1 : Math.max(0, Math.min(g.fens.length - 1, replay.i + (n === "next" ? 1 : -1)));
    show();
  }));
  $("#replay-flip").onclick = () => board.flip();
  $("#replay-pgn").onclick = () => { navigator.clipboard.writeText(g.pgn); toast("PGN copied"); };
  show();
});
document.addEventListener("keydown", (e) => {
  if ($("#modal").hidden || !replay || !$("#replay-board")) return;
  if (e.key === "ArrowLeft") { replay.i = Math.max(0, replay.i - 1); replay.show(); }
  if (e.key === "ArrowRight") { replay.i = Math.min(replay.g.fens.length - 1, replay.i + 1); replay.show(); }
});

// ============================================================ boot
refresh().then(() => {
  const tab = location.hash.slice(1);
  if (tab && $(`#view-${tab}`)) showTab(tab);
}).catch((e) => toast("Can't reach the server: " + e.message, true));
