/* CS Analytics — Tactical War Room Frontend (Vanilla ES6 + 60 FPS Canvas) */

const state = {
  meta: null,
  activeView: "coach",
  map: null,
  matchId: "all",
  team: null,
  side: "Todos",
  buyFilter: "Todos",
  tMin: 0,
  tMax: 30,
  perspective: "meu_time",
  copilotPersona: "professor",
  lang: "pt",

  // Coach data
  coachData: null,
  hoveredCallout: null,

  // Replay data
  rounds: [],
  activeRoundIdx: 0,
  replayData: null,
  replayTime: 0,
  replayPlaying: false,
  replaySpeed: 1.0,
  replayLastTs: null,
  replayLayers: { fov: true, trails: true, pathsAhead: true, names: true, utility: true, killLines: true },
  zoom: { scale: 1, tx: 0, ty: 0, dragging: false, startX: 0, startY: 0 },
  draw: { tool: "pan", color: "#38bdf8", shapes: [], active: null, drag: null, hoveredIdx: -1, hoverMode: null },
  replayRightTab: "video",
  similarCategory: "opening",
  similarFocusSide: "T",
  similarScope: "all",
  similarData: null,
  ghostOverlay: null,
  vod: { mode: null, youtubeId: null, anchorDemoSec: null, anchorVodSec: null, objectUrl: null, lastSyncAt: 0 },
  cs2: { connected: false, autoSync: true, activePlayer: null, mirrorStream: null, split50: false, loadedDemo: null },

  // Dossier data
  dossierData: null,

  // Heatmap data
  heatMode: "positions",
  heatShowPoints: true,
  heatShowThermal: true,
  heatData: null,
  pr: { player: "", atSec: 20, result: "Todos", trails: true, hoverKey: null },

  // Utility data
  utilTypes: new Set(["smoke", "molotov", "flashbang", "he"]),
  utilShowDensity: true,
  utilData: null,
};

const RADAR_SIZE = 1024;
const CANVAS_PX = 768;
const SCALE = CANVAS_PX / RADAR_SIZE;
const radarCache = new Map();

// --- Thermal LUT (256 RGBA entries for silky Gaussian KDE heatmaps) ---
const HEAT_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 4);
  const stops = [
    [0.0, [0, 0, 0, 0]],
    [0.18, [14, 165, 233, 95]],
    [0.45, [56, 189, 248, 145]],
    [0.68, [250, 204, 21, 190]],
    [0.85, [249, 115, 22, 225]],
    [1.0, [244, 63, 94, 245]],
  ];
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0], s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (t >= stops[j][0] && t <= stops[j + 1][0]) {
        s0 = stops[j];
        s1 = stops[j + 1];
        break;
      }
    }
    const f = s1[0] === s0[0] ? 0 : (t - s0[0]) / (s1[0] - s0[0]);
    for (let c = 0; c < 4; c++) {
      lut[i * 4 + c] = Math.round(s0[1][c] + (s1[1][c] - s0[1][c]) * f);
    }
  }
  return lut;
})();

const NADE_STYLE = {
  smoke: { label: "Smoke", color: "#cbd5e1", fill: "rgba(203,213,225,0.45)" },
  molotov: { label: "Molotov", color: "#f97316", fill: "rgba(249,115,22,0.48)" },
  flashbang: { label: "Flashbang", color: "#facc15", fill: "rgba(250,204,21,0.55)" },
  he: { label: "HE Grenade", color: "#ef4444", fill: "rgba(239,68,68,0.52)" },
  decoy: { label: "Decoy", color: "#a855f7", fill: "rgba(168,85,247,0.45)" },
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getRadarImage(url) {
  if (!url) return Promise.resolve(null);
  if (radarCache.has(url)) return radarCache.get(url);
  const p = new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
  radarCache.set(url, p);
  return p;
}

function fmtClock(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const d = Math.floor((sec % 1) * 10);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${d}`;
}

function wrColor(val, good = 55, bad = 45) {
  if (val >= good) return "#10b981";
  if (val <= bad) return "#f43f5e";
  return "#f59e0b";
}

function drawRadarBase(ctx, img, dimAlpha = 0.16) {
  ctx.clearRect(0, 0, CANVAS_PX, CANVAS_PX);
  if (img) {
    ctx.drawImage(img, 0, 0, CANVAS_PX, CANVAS_PX);
    if (dimAlpha > 0) {
      ctx.fillStyle = `rgba(7, 9, 15, ${dimAlpha})`;
      ctx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);
    }
  } else {
    ctx.fillStyle = "#090d16";
    ctx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);
  }
}

function drawGaussianHeatmap(ctx, points, radius = 36, intensity = 0.36) {
  if (!points || points.length === 0) return;
  const off = document.createElement("canvas");
  off.width = CANVAS_PX;
  off.height = CANVAS_PX;
  const octx = off.getContext("2d");

  // Acumula densidade gaussiana no canal alpha
  const stamp = document.createElement("canvas");
  stamp.width = radius * 2;
  stamp.height = radius * 2;
  const sctx = stamp.getContext("2d");
  const grad = sctx.createRadialGradient(radius, radius, 0, radius, radius, radius);
  grad.addColorStop(0, `rgba(0,0,0,${intensity})`);
  grad.addColorStop(0.45, `rgba(0,0,0,${intensity * 0.45})`);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  sctx.fillStyle = grad;
  sctx.fillRect(0, 0, radius * 2, radius * 2);

  for (const pt of points) {
    const x = pt.cx * SCALE;
    const y = pt.cy * SCALE;
    octx.drawImage(stamp, x - radius, y - radius);
  }

  const imgData = octx.getImageData(0, 0, CANVAS_PX, CANVAS_PX);
  const d = imgData.data;
  // Encontra alpha máximo para auto-normalizar mesmo com poucos pontos
  let maxA = 1;
  for (let i = 3; i < d.length; i += 4) {
    if (d[i] > maxA) maxA = d[i];
  }
  const norm = Math.max(maxA, 110);
  for (let i = 0; i < d.length; i += 4) {
    const a = d[i + 3];
    if (a === 0) continue;
    const idx = Math.min(255, Math.round((a / norm) * 255)) * 4;
    d[i] = HEAT_LUT[idx];
    d[i + 1] = HEAT_LUT[idx + 1];
    d[i + 2] = HEAT_LUT[idx + 2];
    d[i + 3] = HEAT_LUT[idx + 3];
  }
  octx.putImageData(imgData, 0, 0);
  ctx.drawImage(off, 0, 0);
}

const UI_I18N = {
  pt: {
    tab_coach: "Coach & Anti-Strat",
    tab_dossier: "Dossiê Pré-Jogo",
    tab_replay: "Replay 2D",
    tab_heatmaps: "Heatmaps",
    tab_utility: "Granadas",
    lbl_match: "Partida",
    lbl_map: "Mapa",
    lbl_team: "Time",
    lbl_side: "Lado",
    lbl_econ: "Economia",
    lbl_window: "Janela",
    lbl_mode: "Modo",
    all: "Todos",
    full_round: "Round Inteiro",
    mode_coach: "O Professor (Meu Time)",
    mode_anti: "Bad FalleN (Anti-Strat)",
    brand_prof: "O PROFESSOR",
    brand_bad: "BAD FALLEN",
    trigger_prof: "Chamar O Professor",
    trigger_bad: "Modo Bad FalleN",
    drawer_prof: "IGLab | O Professor",
    drawer_bad: "IGLab | Modo Bad FalleN",
    persona_prof_btn: "🎓 O Professor",
    persona_bad_btn: "🔥 Modo Bad FalleN",
    welcome_ai: "<b>Presente!</b> Pergunte direto o que quer ver que eu respondo no ponto e ja separo os clipes no <b>Replay 2D</b>.",
    export_pdf: "🖨️ Abrir PDF A4 Paisagem",
    layer_paths_ahead: "Rota Futura",
    sim_tab_kf: "Kill Feed",
    sim_tab_plays: "Jogadas Similares",
    vid_tab: "Vídeo / POV",
    sim_cat_opening: "Abertura",
    sim_cat_execute: "Execução",
    sim_cat_defense: "Defesa",
    sim_cat_retake: "Retake",
    sim_side_t: "Ataque (T)",
    sim_side_ct: "Defesa (CT)",
    sim_scope_all: "Todos",
    sim_scope_same: "Mesmo time",
    sim_scope_other: "Outros times",
    sim_kf_sub: "Clique em um lance para pular (-2s)",
    sim_plays_sub: "Compara jogadas parecidas por categoria tática",
    vid_sub: "Assista o VOD sincronizado ou abra o tick exato no CS2",
    sim_empty: "Nenhuma jogada acima do corte mínimo nesse filtro.",
    sim_no_plant: "Este round não teve plant de C4. Escolha um round com plant para comparar Retakes / Pós-Plant.",
    sim_ghost_on: "👻 Comparar no Mapa",
    sim_ghost_off: "👻 Ocultar Ghost",
    sim_open_round: "▶ Abrir Round",
    sim_won: "Venceu",
    sim_lost: "Perdeu",
    sim_match_pct: "parecida",
    vid_load: "Carregar",
    vid_local: "📂 MP4",
    vid_placeholder: "Carregue o VOD do YouTube ou um arquivo MP4 local para assistir a visao em 1a pessoa sincronizada ao lado do Radar 2D.",
    vid_sync_now: "🔗 Sincronizar com Round",
    vid_cs2_title: "🎮 Abrir POV Exato no CS2 (.dem)",
    vid_copy_full: "📋 Abrir Demo",
    vid_copy_jump: "⏩ Pular Tick",
    vid_cs2_hint: "Cole no console do CS2 (~) para cair direto no POV do jogador neste segundo exato.",
    cs2_offline: "CS2 Offline",
    cs2_online: "CS2 Conectado",
    cs2_connect: "🔌 Conectar CS2",
    cs2_load_demo: "▶ Carregar Demo",
    cs2_mirror_on: "📺 Espelhar CS2",
    cs2_mirror_off: "⏹ Parar Espelho",
    cs2_placeholder: "Clique em \"📺 Espelhar CS2\" e selecione a janela do CS2 para ver o video em 60 FPS lado a lado com o Radar 2D.",
    cs2_players_title: "🎥 Trocar POV dos Jogadores (ou clique no Radar 2D)",
    cs2_autosync: "Auto-Sync",
    cs2_setup_title: "⚙️ Configuracao unica no CS2 (Steam → Propriedades → Inicializacao)",
    vid_alt_summary: "Alternativa: usar YouTube / MP4 local ou copiar comando manual",
    drawer_sub: "Assistente Tático • 100% Privado",
    ctx_coach: (team) => `<b>Modo O Professor (Meu Time):</b> analisando <b>${esc(team)}</b> para corrigir pontos fracos e reforçar o que funciona.`,
    ctx_anti: (team) => `<b>Modo Bad FalleN (Anti-Strat):</b> estudando <b>${esc(team)}</b> como adversário para explorar brechas e montar plano de jogo.`,
    all_matches: (n) => `Todas as partidas (${n})`,
    hm_positions: "Posicionamento (Presença)",
    hm_player_rounds: "Jogador por round",
    hm_deaths: "Mortes sofridas",
    hm_kills: "Abates realizados",
    hm_first_kills: "Primeiro duelo",
    hm_points: "Pontos",
    hm_thermal: "Mapa Térmico",
    hm_bars_title: "Concentração por Callout",
    hm_table_title: "Eventos na Janela",
    pr_player: "Jogador",
    pr_moment: "Momento",
    pr_result: "Resultado",
    pr_won: "Ganhos",
    pr_lost: "Perdidos",
    pr_trails: "Caminho",
    pr_hint: "Cada ponto é um round, com o jogador no segundo escolhido. Verde ganhou, vermelho perdeu, ✕ já tinha morrido. Clique para abrir o round.",
    pr_bars_title: "Posição nesse momento",
    pr_table_title: "Rounds",
    pr_head: ["R", "Lado", "Onde", "Compra", "Resultado"],
    pr_total: (n, alive, t) => `${n} rounds • ${alive} vivo${alive === 1 ? "" : "s"} aos ${t}`,
    pr_dead_at: (s, k) => `Morreu aos ${s}s${k ? ` para ${k}` : ""}`,
    pr_alive: (hp, w) => `Vivo • ${hp} HP${w ? ` • ${w}` : ""}`,
    pr_empty: "Nenhum round com esses filtros.",
    pr_open: "Clique para abrir o round no Replay 2D",
    pr_buy: { pistol: "Pistol", eco: "Eco", force: "Force", full: "Completa" },
  },
  en: {
    tab_coach: "Coach & Anti-Strat",
    tab_dossier: "Pre-Match Sheet",
    tab_replay: "2D Replay",
    tab_heatmaps: "Heatmaps",
    tab_utility: "Utility",
    lbl_match: "Match",
    lbl_map: "Map",
    lbl_team: "Team",
    lbl_side: "Side",
    lbl_econ: "Economy",
    lbl_window: "Window",
    lbl_mode: "Mode",
    all: "All",
    full_round: "Full Round",
    mode_coach: "The Professor (My Team)",
    mode_anti: "Bad FalleN (Anti-Strat)",
    brand_prof: "THE PROFESSOR",
    brand_bad: "BAD FALLEN",
    trigger_prof: "Ask The Professor",
    trigger_bad: "Bad FalleN Mode",
    drawer_prof: "IGLab | The Professor",
    drawer_bad: "IGLab | Bad FalleN Mode",
    persona_prof_btn: "🎓 The Professor",
    persona_bad_btn: "🔥 Bad FalleN Mode",
    welcome_ai: "<b>Presente!</b> Ask straight what you want to see and I will give you the read plus clips in <b>2D Replay</b>.",
    export_pdf: "🖨️ Open A4 Landscape PDF",
    layer_paths_ahead: "Paths Ahead",
    sim_tab_kf: "Kill Feed",
    sim_tab_plays: "Similar Plays",
    vid_tab: "Video / POV",
    sim_cat_opening: "Opening",
    sim_cat_execute: "Execute",
    sim_cat_defense: "Defense",
    sim_cat_retake: "Retake",
    sim_side_t: "T Side",
    sim_side_ct: "CT Side",
    sim_scope_all: "All",
    sim_scope_same: "Same team",
    sim_scope_other: "Other teams",
    sim_kf_sub: "Click any event to jump (-2s)",
    sim_plays_sub: "Matches similar plays by tactical category",
    vid_sub: "Watch synced VOD or jump to exact CS2 demo tick",
    sim_empty: "No plays passed the minimum similarity threshold for this filter.",
    sim_no_plant: "No C4 plant occurred in this round. Pick a planted round to compare Retakes / Post-Plant.",
    sim_ghost_on: "👻 Ghost Overlay",
    sim_ghost_off: "👻 Hide Ghost",
    sim_open_round: "▶ Open Round",
    sim_won: "Won",
    sim_lost: "Lost",
    sim_match_pct: "match",
    vid_load: "Load",
    vid_local: "📂 MP4",
    vid_placeholder: "Load a YouTube VOD URL or a local MP4 video to watch first-person POV synced beside the 2D Radar.",
    vid_sync_now: "🔗 Sync to Current Round",
    vid_cs2_title: "🎮 Open Exact POV in CS2 (.dem)",
    vid_copy_full: "📋 Open Demo",
    vid_copy_jump: "⏩ Jump Tick",
    vid_cs2_hint: "Paste into the CS2 console (~) to jump straight to this player POV at this exact second.",
    cs2_offline: "CS2 Offline",
    cs2_online: "CS2 Connected",
    cs2_connect: "🔌 Connect CS2",
    cs2_load_demo: "▶ Load Demo",
    cs2_mirror_on: "📺 Mirror CS2",
    cs2_mirror_off: "⏹ Stop Mirror",
    cs2_placeholder: "Click \"📺 Mirror CS2\" and pick the CS2 window to watch 60 FPS first-person video right next to the 2D Radar.",
    cs2_players_title: "🎥 Switch Player POV (or click player on 2D Radar)",
    cs2_autosync: "Auto-Sync",
    cs2_setup_title: "⚙️ One-time CS2 setup (Steam → Properties → Launch Options)",
    vid_alt_summary: "Alternative: use YouTube / local MP4 or copy manual console command",
    drawer_sub: "Tactical Assistant • 100% Private",
    ctx_coach: (team) => `<b>The Professor Mode (My Team):</b> reviewing <b>${esc(team)}</b> to fix weaknesses and reinforce core strengths.`,
    ctx_anti: (team) => `<b>Bad FalleN Mode (Anti-Strat):</b> scouting <b>${esc(team)}</b> as opponent to exploit leaks and build a game plan.`,
    all_matches: (n) => `All matches (${n})`,
    hm_positions: "Positioning (Presence)",
    hm_player_rounds: "Player by round",
    hm_deaths: "Deaths",
    hm_kills: "Kills",
    hm_first_kills: "Opening duels",
    hm_points: "Points",
    hm_thermal: "Heat",
    hm_bars_title: "Callout Concentration",
    hm_table_title: "Events in Window",
    pr_player: "Player",
    pr_moment: "Moment",
    pr_result: "Result",
    pr_won: "Won",
    pr_lost: "Lost",
    pr_trails: "Path",
    pr_hint: "Each dot is one round, with the player at the chosen second. Green won, red lost, ✕ was already dead. Click to open the round.",
    pr_bars_title: "Position at this moment",
    pr_table_title: "Rounds",
    pr_head: ["R", "Side", "Where", "Buy", "Result"],
    pr_total: (n, alive, t) => `${n} rounds • ${alive} alive at ${t}`,
    pr_dead_at: (s, k) => `Died at ${s}s${k ? ` to ${k}` : ""}`,
    pr_alive: (hp, w) => `Alive • ${hp} HP${w ? ` • ${w}` : ""}`,
    pr_empty: "No rounds match these filters.",
    pr_open: "Click to open the round in 2D Replay",
    pr_buy: { pistol: "Pistol", eco: "Eco", force: "Force", full: "Full buy" },
  },
};

function applyLanguageUI() {
  const dict = UI_I18N[state.lang] || UI_I18N.pt;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (typeof dict[key] === "string") el.textContent = dict[key];
  });
  const rSub = document.getElementById("replayRightSub");
  if (rSub) {
    rSub.textContent =
      state.replayRightTab === "similar"
        ? dict.sim_plays_sub
        : state.replayRightTab === "video"
        ? dict.vid_sub
        : dict.sim_kf_sub;
  }
  const welcomeEl = document.getElementById("welcomeAiMsg");
  if (welcomeEl && dict.welcome_ai) welcomeEl.innerHTML = dict.welcome_ai;
  document.querySelectorAll("#drawerPersonaPills .pill").forEach((b) => {
    if (b.dataset.persona === "professor" && dict.persona_prof_btn) b.textContent = dict.persona_prof_btn;
    if (b.dataset.persona === "bad_fallen" && dict.persona_bad_btn) b.textContent = dict.persona_bad_btn;
  });
  syncPersonaTheme(state.copilotPersona);
  if (state.similarData) renderSimilarPlays();
  renderMatchSelect();
}

function updateModeContextBar() {
  const dict = UI_I18N[state.lang] || UI_I18N.pt;
  const el = document.getElementById("modeContextText");
  if (!el) return;
  const isAnti = state.perspective === "adversario";
  el.innerHTML = isAnti ? dict.ctx_anti(state.team || "") : dict.ctx_coach(state.team || "");
}

function renderMatchSelect() {
  const sel = document.getElementById("matchSelect");
  if (!sel || !state.meta) return;
  const mObj = currentMapObj();
  const list = mObj.match_list || [];
  const dict = UI_I18N[state.lang] || UI_I18N.pt;

  const opts = [`<option value="all">${esc(dict.all_matches(list.length))}</option>`];
  for (const item of list) {
    opts.push(`<option value="${esc(item.match_id)}">${esc(item.label)} (${item.rounds}R)</option>`);
  }
  sel.innerHTML = opts.join("");
  if (list.length === 1) {
    // Quando há apenas 1 partida no mapa, mostra o nome da partida claramente selecionado
    sel.value = list[0].match_id;
    state.matchId = list[0].match_id;
  } else {
    sel.value = state.matchId;
  }
}

/* ============================================================
   INIT & GLOBAL FILTERS
   ============================================================ */
async function init() {
  const res = await fetch("/api/meta");
  state.meta = await res.json();
  if (!state.meta.maps.length) {
    document.getElementById("dbStatus").textContent = "Sem demos";
    return;
  }

  const totalRounds = state.meta.maps.reduce((acc, m) => acc + m.rounds, 0);
  document.getElementById("dbStatus").textContent =
    `${state.meta.maps.length} mapas • ${totalRounds} rounds`;

  state.map = state.meta.maps[0].map_name;
  state.team = state.meta.maps[0].teams[0] || "Todos";

  renderMapPills();
  renderTeamPills();
  renderMatchSelect();
  applyLanguageUI();
  bindGlobalControls();
  bindDossierControls();
  bindCopilotDrawer();
  bindReplayControls();
  bindHeatmapControls();
  bindUtilityControls();
  bindCanvasTooltips();

  await refreshActiveView();
}

function currentMapObj() {
  return state.meta.maps.find((m) => m.map_name === state.map) || state.meta.maps[0];
}

function renderMapPills() {
  const el = document.getElementById("mapPills");
  el.innerHTML = state.meta.maps
    .map(
      (m) =>
        `<button class="pill ${m.map_name === state.map ? "active" : ""}" data-map="${esc(m.map_name)}">${esc(m.label)}</button>`
    )
    .join("");
  el.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.map = btn.dataset.map;
      const mObj = currentMapObj();
      if (!mObj.teams.includes(state.team)) {
        state.team = mObj.teams[0] || "Todos";
      }
      renderMapPills();
      renderTeamPills();
      state.matchId = "all";
      renderMatchSelect();
      updateModeContextBar();
      state.rounds = [];
      state.activeRoundIdx = 0;
      await refreshActiveView();
    });
  });
}

function renderTeamPills() {
  const mObj = currentMapObj();
  const el = document.getElementById("teamPills");
  el.innerHTML = mObj.teams
    .map(
      (t) =>
        `<button class="pill ${t === state.team ? "active-t" : ""}" data-team="${esc(t)}">${esc(t)}</button>`
    )
    .join("");
  el.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.team = btn.dataset.team;
      renderTeamPills();
      updateModeContextBar();
      await refreshActiveView();
    });
  });
}

function bindGlobalControls() {
  // Navigation tabs
  document.querySelectorAll("#navTabs .nav-tab").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const view = btn.dataset.view;
      if (state.activeView === "replay" && view !== "replay") {
        stopReplay();
      }
      state.activeView = view;
      document.querySelectorAll("#navTabs .nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${view}`));
      await refreshActiveView();
    });
  });

  // Side pills
  document.querySelectorAll("#sidePills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.side = btn.dataset.side;
      document.querySelectorAll("#sidePills .pill").forEach((b) => {
        b.classList.remove("active", "active-t");
        if (b === btn) b.classList.add(state.side === "T" ? "active-t" : "active");
      });
      await refreshActiveView();
    });
  });

  // Match selector
  document.getElementById("matchSelect").addEventListener("change", async (e) => {
    state.matchId = e.target.value;
    state.rounds = [];
    state.activeRoundIdx = 0;
    await refreshActiveView();
  });

  // Language switcher (PT-BR / EN)
  document.querySelectorAll("#langPills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.lang = btn.dataset.lang;
      document.querySelectorAll("#langPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      applyLanguageUI();
      await refreshActiveView();
    });
  });

  // Buy / Economy pills
  document.querySelectorAll("#buyPills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.buyFilter = btn.dataset.buy;
      document.querySelectorAll("#buyPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      await refreshActiveView();
    });
  });

  // Time window pills
  document.querySelectorAll("#windowPills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.tMin = Number(btn.dataset.min);
      state.tMax = Number(btn.dataset.max);
      document.querySelectorAll("#windowPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      await refreshActiveView();
    });
  });

  // Mode pills (O Professor vs Bad FalleN)
  document.querySelectorAll("#modePills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.perspective = btn.dataset.persp;
      const isBad = state.perspective === "adversario";
      syncPersonaTheme(isBad ? "bad_fallen" : "professor");
      document.querySelectorAll("#modePills .pill").forEach((b) => {
        b.classList.remove("active", "active-danger");
        if (b === btn) b.classList.add(isBad ? "active-danger" : "active");
      });
      await refreshActiveView();
    });
  });
}

function syncPersonaTheme(persona) {
  state.copilotPersona = persona;
  const isBad = persona === "bad_fallen";
  state.perspective = isBad ? "adversario" : "meu_time";
  const dict = UI_I18N[state.lang] || UI_I18N.pt;
  const avatarSrc = isBad ? "/static/assets/avatar-bad-fallen.webp?v=3" : "/static/assets/avatar-professor.webp?v=3";
  document.body.classList.toggle("bad-fallen-mode", isBad);
  document.getElementById("brandPersonaTag").textContent = isBad ? dict.brand_bad : dict.brand_prof;
  document.getElementById("triggerLabel").textContent = isBad ? dict.trigger_bad : dict.trigger_prof;
  document.getElementById("triggerAvatar").src = avatarSrc;
  document.getElementById("drawerAvatar").src = avatarSrc;
  document.getElementById("drawerTitle").textContent = isBad ? dict.drawer_bad : dict.drawer_prof;
  document.querySelectorAll("#modePills .pill").forEach((b) => {
    b.classList.remove("active", "active-danger");
    if (b.dataset.persp === state.perspective) b.classList.add(isBad ? "active-danger" : "active");
  });
  document.querySelectorAll("#drawerPersonaPills .pill").forEach((b) => {
    b.classList.remove("active", "active-danger");
    if (b.dataset.persona === persona) {
      b.classList.add(isBad ? "active-danger" : "active");
    }
  });
  updateModeContextBar();
}

async function refreshActiveView() {
  if (state.activeView === "coach") await loadCoachView();
  else if (state.activeView === "dossier") await loadDossierView();
  else if (state.activeView === "replay") await loadReplayView();
  else if (state.activeView === "heatmaps") await loadHeatmapView();
  else if (state.activeView === "utility") await loadUtilityView();
}

/* ============================================================
   VIEW 1.5: DOSSIÊ PRÉ-JOGO (ONE-PAGER + EXPORTAR PDF)
   ============================================================ */
function bindDossierControls() {
  document.getElementById("exportPdfBtn").addEventListener("click", () => {
    const q = new URLSearchParams({
      map_name: state.map,
      team: state.team,
      side: state.side,
      buy_filter: state.buyFilter,
      match_id: state.matchId,
      perspective: state.perspective,
      lang: state.lang,
      theme: "dark",
    });
    window.open(`/dossier/print?${q}`, "_blank");
  });
}

async function loadDossierView() {
  const q = new URLSearchParams({
    map_name: state.map,
    team: state.team,
    side: state.side,
    buy_filter: state.buyFilter,
    match_id: state.matchId,
    perspective: state.perspective,
    lang: state.lang,
  });
  const res = await fetch(`/api/dossier?${q}`);
  state.dossierData = await res.json();
  renderDossier();
}

function renderDossier() {
  const d = state.dossierData;
  if (!d) return;
  const s = d.summary;
  const mapLabel = (s.map_name || "").replace("de_", "").toUpperCase();
  const modeTxt = state.perspective === "adversario" ? "Plano de Anti-Strat" : "Revisão de Coach";

  document.getElementById("dossierTitle").textContent =
    `${state.lang === "en" ? "Pre-Match Sheet" : "Dossie Pre-Jogo"}: ${s.team} | ${mapLabel} (${s.side})`;
  document.getElementById("dossierSub").textContent =
    `${s.match_scope} | ${modeTxt} | ${s.rounds_played} rounds | Site A: ${s.site_a_plants}x (${s.site_a_wr ?? "N/A"}% WR) | Site B: ${s.site_b_plants}x (${s.site_b_wr ?? "N/A"}% WR)`;

  // 1. KPI Strip do One-Pager
  const kpiCards = [
    {
      label: "Gun Rounds WR",
      val: s.gun_wr !== null ? `${s.gun_wr}%` : "—",
      sub: `${s.gun_rounds} rounds armados`,
      pct: s.gun_wr || 0,
      color: wrColor(s.gun_wr || 0, 55, 45),
    },
    {
      label: "Pistol WR",
      val: s.pistol_wr !== null ? `${s.pistol_wr}%` : "—",
      sub: `${s.pistol_rounds} pistol rounds`,
      pct: s.pistol_wr || 0,
      color: wrColor(s.pistol_wr || 0, 50, 49),
    },
    {
      label: "5v4 vs 4v5",
      val: `${s.conv_5v4}% / ${s.conv_4v5}%`,
      sub: "Conversão vantagem / desvantagem",
      pct: s.conv_5v4,
      color: wrColor(s.conv_5v4, 75, 65),
    },
    {
      label: "Dano de Granada / R",
      val: `${s.util_dmg_per_round}`,
      sub: `${s.util_dmg_total} HP total (HE + Molotov)`,
      pct: Math.min(100, s.util_dmg_per_round * 2.5),
      color: wrColor(s.util_dmg_per_round, 25, 12),
    },
    {
      label: "Flashes Efetivas",
      val: `${s.enemies_flashed}`,
      sub: `${s.enemy_blind_sec}s cegando • ${s.teamflashes} teamflashes`,
      pct: Math.min(100, s.enemies_flashed * 3),
      color: s.teamflashes > s.enemies_flashed * 0.4 ? "#f59e0b" : "#10b981",
    },
  ];
  document.getElementById("dossierKpiStrip").innerHTML = kpiCards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">${esc(c.label)}</span>
          <span class="kpi-dot" style="background:${c.color};"></span>
        </div>
        <div class="kpi-val">${esc(c.val)}</div>
        <div class="kpi-sub">${esc(c.sub)}</div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, Math.max(4, c.pct))}%;background:${c.color};"></div></div>
      </div>`
    )
    .join("");

  // 2. Regras Condicionais (Se -> Então)
  const rulesEl = document.getElementById("dossierRules");
  const toneColor = { good: "#10b981", warn: "#f59e0b", danger: "#f43f5e" };
  rulesEl.innerHTML = d.conditional_rules.length
    ? d.conditional_rules
        .map(
          (r) => `
          <div class="rule-card" style="--stripe:${toneColor[r.tone] || "#38bdf8"};">
            <div class="rule-cond">${esc(r.condition)}</div>
            <div class="rule-res">${esc(r.result)}</div>
            <div class="rule-sample">${esc(r.sample)}</div>
          </div>`
        )
        .join("")
    : `<div class="empty-state">Poucos rounds neste filtro para extrair gatilhos condicionais.</div>`;

  // 3. Formação Padrão (Default aos 20s)
  const defEl = document.getElementById("dossierDefaultBars");
  const maxAvg = d.default_setup[0]?.avg_players || 1;
  defEl.innerHTML = d.default_setup.length
    ? d.default_setup
        .map(
          (z) => `
          <div class="bar-row">
            <div class="bar-row-top">
              <span><strong>${esc(z.callout)}</strong></span>
              <span class="mono">${z.avg_players.toFixed(1)} jog/round (${z.rounds_present}/${z.total_rounds})</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, (z.avg_players / Math.max(maxAvg, 2)) * 100)}%;"></div></div>
          </div>`
        )
        .join("")
    : `<div class="empty-state">Sem dados de formação aos 20s.</div>`;

  // 4. Relógio de Granadas (0-35s)
  const ncEl = document.getElementById("dossierNadeClock");
  ncEl.innerHTML = d.nade_clock.length
    ? d.nade_clock
        .map((n) => {
          const st = NADE_STYLE[n.grenade_type] || { label: n.grenade_type, color: "#38bdf8" };
          return `
            <tr>
              <td><strong>${esc(n.callout)}</strong></td>
              <td><span class="nade-dot" style="background:${st.color};"></span>${esc(st.label)}</td>
              <td class="mono">${n.qtd}</td>
              <td class="mono">${n.avg_sec}s</td>
            </tr>`;
        })
        .join("")
    : `<tr><td colspan="4" class="empty-state">Sem granadas nos primeiros 35s.</td></tr>`;

  // 5. Alvos do Mapa & Raio-X Individual (com ADR)
  const tEl = document.getElementById("dossierTargets");
  const mvp = d.mvp_threat;
  const exp = d.most_exposed;
  tEl.innerHTML = (mvp && exp)
    ? `
      <div class="target-box" style="border-left:3px solid #10b981;">
        <div class="target-tag" style="color:#10b981;">${state.perspective === "adversario" ? "🔥 MAIOR AMEAÇA (EVITAR DUELO SECO)" : "⭐ DESTAQUE DO TIME (PILAR)"}</div>
        <div class="target-name">${esc(mvp.player_name)}</div>
        <div class="kpi-sub">ADR <b class="mono">${mvp.adr}</b> • K/D <b class="mono">${mvp.kd}</b> • ${mvp.fk} FK / ${mvp.fd} FD • Dano Granada: ${mvp.ud_r}/R</div>
      </div>
      <div class="target-box" style="border-left:3px solid #f43f5e;">
        <div class="target-tag" style="color:#f43f5e;">${state.perspective === "adversario" ? "🎯 ALVO EXPLORÁVEL (CAÇAR ABERTURA)" : "⚠️ MAIOR EXPOSIÇÃO (DAR SUPORTE)"}</div>
        <div class="target-name">${esc(exp.player_name)}</div>
        <div class="kpi-sub"><b class="mono">${exp.untraded}</b> mortes sem trade • <b class="mono">${exp.fd}</b> first deaths • ADR ${exp.adr}</div>
      </div>`
    : "";

  document.getElementById("dossierRosterTable").innerHTML = d.roster.length
    ? d.roster
        .map(
          (p) => `
          <tr>
            <td><strong>${esc(p.player_name)}</strong></td>
            <td class="mono ${p.adr >= 85 ? "num-pos" : p.adr < 60 ? "num-neg" : ""}">${p.adr.toFixed(1)}</td>
            <td class="mono">${p.kills} / ${p.deaths}</td>
            <td class="mono ${p.kd >= 1.15 ? "num-pos" : p.kd < 0.85 ? "num-neg" : ""}">${p.kd.toFixed(2)}</td>
            <td class="mono">${p.fk} / ${p.fd}</td>
            <td class="mono ${p.untraded >= 6 ? "num-neg" : ""}">${p.untraded}</td>
            <td class="mono">${p.ud_r.toFixed(1)} HP</td>
            <td class="mono num-pos">${p.enemies_flashed} (${p.enemy_blind_sec}s)</td>
            <td class="mono ${p.teamflashes >= 3 ? "num-neg" : ""}">${p.teamflashes}</td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="9" class="empty-state">Sem dados de jogadores.</td></tr>`;
}

/* ============================================================
   VIEW 1: COACH & ANTI-STRAT
   ============================================================ */
async function loadCoachView() {
  const q = new URLSearchParams({
    map_name: state.map,
    team: state.team,
    side: state.side,
    buy_filter: state.buyFilter,
    match_id: state.matchId,
    t_min: state.tMin,
    t_max: state.tMax,
    perspective: state.perspective,
    lang: state.lang,
  });
  const res = await fetch(`/api/coach?${q}`);
  state.coachData = await res.json();
  renderCoachKPIs(state.coachData.kpis);
  renderCoachInsights(state.coachData.insights);
  renderPlayerTable(state.coachData.players);
  renderCalloutTable(state.coachData.callouts);
  await renderCoachRadar();
}

function renderCoachKPIs(k) {
  const cards = [
    {
      label: "Round Win Rate",
      val: `${k.round_wr.toFixed(1)}%`,
      sub: `${k.rounds_won} de ${k.rounds_played} rounds vencidos`,
      pct: k.round_wr,
      color: wrColor(k.round_wr, 55, 45),
    },
    {
      label: "Opening Duel WR",
      val: `${k.opening_wr.toFixed(1)}%`,
      sub: `${k.first_kills} FK • ${k.first_deaths} FD (~${k.avg_fk_sec}s)`,
      pct: k.opening_wr,
      color: wrColor(k.opening_wr, 55, 45),
    },
    {
      label: "Conversão 5v4",
      val: `${k.conv_5v4.toFixed(1)}%`,
      sub: `Após abrir vantagem (${k.first_kills} rounds)`,
      pct: k.conv_5v4,
      color: wrColor(k.conv_5v4, 75, 65),
    },
    {
      label: "Recovery 4v5",
      val: `${k.conv_4v5.toFixed(1)}%`,
      sub: `Viradas após first death (${k.first_deaths} rounds)`,
      pct: k.conv_4v5,
      color: wrColor(k.conv_4v5, 35, 20),
    },
    {
      label: "Trade Rate (≤5s)",
      val: `${k.trade_rate.toFixed(1)}%`,
      sub: "Mortes vingadas em até 5 segundos",
      pct: k.trade_rate,
      color: wrColor(k.trade_rate, 38, 28),
    },
  ];

  document.getElementById("kpiStrip").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">${esc(c.label)}</span>
          <span class="kpi-dot" style="background:${c.color};box-shadow:0 0 8px ${c.color};"></span>
        </div>
        <div class="kpi-val">${esc(c.val)}</div>
        <div class="kpi-sub">${esc(c.sub)}</div>
        <div class="kpi-bar">
          <div class="kpi-bar-fill" style="width:${Math.min(100, Math.max(4, c.pct))}%;background:${c.color};"></div>
        </div>
      </div>`
    )
    .join("");
}

function renderCoachInsights(insights) {
  const sub = document.getElementById("coachModeSubtitle");
  sub.textContent =
    state.perspective === "meu_time"
      ? `Diagnóstico para melhorar ${state.team} (${state.side})`
      : `Plano de anti-strat para punir ${state.team} (${state.side})`;

  const el = document.getElementById("insightList");
  if (!insights.length) {
    el.innerHTML = `<div class="empty-state">Amostra insuficiente nos filtros atuais. Tente "Round Inteiro" ou lado "Todos".</div>`;
    return;
  }

  const theme = {
    critical: { stripe: "#f43f5e", bg: "rgba(244,63,94,0.16)" },
    warning: { stripe: "#f59e0b", bg: "rgba(245,158,11,0.16)" },
    strength: { stripe: "#10b981", bg: "rgba(16,185,129,0.16)" },
  };

  el.innerHTML = insights
    .map((ins) => {
      const t = theme[ins.severity] || theme.warning;
      return `
        <div class="insight-card" style="--stripe:${t.stripe};">
          <div class="insight-head">
            <span class="badge" style="background:${t.bg};color:${t.stripe};">${esc(ins.tag)}</span>
            <span class="metric-chip">${esc(ins.metric)}</span>
          </div>
          <div class="insight-title">${esc(ins.title)}</div>
          <div class="insight-evidence">${esc(ins.evidence)}</div>
          <div class="insight-action"><strong>Ação recomendada:</strong> ${esc(ins.recommendation)}</div>
        </div>`;
    })
    .join("");
}

function renderPlayerTable(players) {
  const body = document.getElementById("playerTableBody");
  if (!players.length) {
    body.innerHTML = `<tr><td colspan="7" class="empty-state">Sem dados de jogadores.</td></tr>`;
    return;
  }
  body.innerHTML = players
    .map((p) => {
      const diffCls = p.opening_diff > 0 ? "num-pos" : p.opening_diff < 0 ? "num-neg" : "";
      const diffTxt = p.opening_diff > 0 ? `+${p.opening_diff}` : `${p.opening_diff}`;
      const kdCls = p.kd >= 1.15 ? "num-pos" : p.kd < 0.85 ? "num-neg" : "";
      return `
        <tr>
          <td><strong>${esc(p.player_name)}</strong></td>
          <td class="mono">${p.kills} / ${p.deaths}</td>
          <td class="mono ${kdCls}">${p.kd.toFixed(2)}</td>
          <td class="mono">${p.first_kills} / ${p.first_deaths}</td>
          <td class="mono ${diffCls}">${diffTxt}</td>
          <td class="mono">${p.untraded_deaths}</td>
          <td><span class="callout-chip">${esc(p.top_callout)}</span></td>
        </tr>`;
    })
    .join("");
}

function renderCalloutTable(callouts) {
  document.getElementById("calloutCountLabel").textContent = `${callouts.length} zonas com atividade`;
  const body = document.getElementById("calloutTableBody");
  if (!callouts.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty-state">Nenhum duelo nesta janela.</td></tr>`;
    return;
  }
  body.innerHTML = callouts
    .map((c) => {
      const wrCls = c.duel_win_rate_pct >= 60 ? "num-pos" : c.duel_win_rate_pct <= 40 ? "num-neg" : "num-mid";
      return `
        <tr>
          <td><strong>${esc(c.callout)}</strong></td>
          <td class="mono">${c.total_duels}</td>
          <td class="mono">${c.kills} / ${c.deaths}</td>
          <td class="mono ${c.first_deaths > 0 ? "num-neg" : ""}">${c.first_deaths}</td>
          <td class="mono ${wrCls}">${c.duel_win_rate_pct.toFixed(0)}%</td>
          <td class="mono">${c.avg_sec.toFixed(1)}s</td>
        </tr>`;
    })
    .join("");
}

async function renderCoachRadar() {
  const canvas = document.getElementById("coachCanvas");
  const ctx = canvas.getContext("2d");
  const img = await getRadarImage(currentMapObj().radar_url);
  drawRadarBase(ctx, img, 0.22);

  const callouts = state.coachData?.callouts || [];
  for (const c of callouts) {
    const x = c.cx * SCALE;
    const y = c.cy * SCALE;
    const r = Math.min(34, Math.max(12, 10 + c.total_duels * 2.6));
    const col = wrColor(c.duel_win_rate_pct, 60, 42);
    const isHov = state.hoveredCallout === c.callout;

    ctx.save();
    // Glow externo
    const g = ctx.createRadialGradient(x, y, 2, x, y, r * 1.65);
    g.addColorStop(0, `${col}66`);
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r * 1.65, 0, Math.PI * 2);
    ctx.fill();

    // Bolha principal
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = `${col}cc`;
    ctx.fill();
    ctx.lineWidth = isHov ? 3 : 1.8;
    ctx.strokeStyle = isHov ? "#ffffff" : "rgba(255,255,255,0.85)";
    ctx.stroke();

    // Número de duelos no centro
    ctx.font = "700 11px JetBrains Mono, monospace";
    ctx.fillStyle = "#050810";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(c.total_duels), x, y);

    // Label do callout
    ctx.font = "600 11px Inter, sans-serif";
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = "rgba(7, 9, 15, 0.92)";
    ctx.strokeText(c.callout, x, y - r - 8);
    ctx.fillStyle = "#f8fafc";
    ctx.fillText(c.callout, x, y - r - 8);
    ctx.restore();
  }
}

/* ============================================================
   VIEW 2: 2D REPLAY (60 FPS + ZOOM/PAN + CLICK-TO-JUMP FEED)
   ============================================================ */
async function loadReplayView() {
  checkCs2Status(false);
  if (!state.rounds.length) {
    const res = await fetch(`/api/rounds?map_name=${encodeURIComponent(state.map)}&match_id=${encodeURIComponent(state.matchId)}`);
    const data = await res.json();
    state.rounds = data.rounds || [];
    renderRoundGrid();
  }
  if (state.rounds.length) {
    await selectReplayRound(state.activeRoundIdx);
  }
}

function renderRoundGrid() {
  const el = document.getElementById("roundGrid");
  el.innerHTML = state.rounds
    .map((r, i) => {
      const winCls = r.winner_side === "CT" ? "win-ct" : "win-t";
      const actCls = i === state.activeRoundIdx ? "active" : "";
      return `<button class="round-chip ${winCls} ${actCls}" data-ridx="${i}">R${String(r.round_num).padStart(2, "0")}</button>`;
    })
    .join("");

  el.querySelectorAll(".round-chip").forEach((btn) => {
    btn.addEventListener("click", () => selectReplayRound(Number(btn.dataset.ridx)));
  });
}

async function selectReplayRound(idx) {
  stopReplay(true);
  state.activeRoundIdx = Math.min(idx, Math.max(0, state.rounds.length - 1));
  renderRoundGrid();

  const r = state.rounds[state.activeRoundIdx];
  if (!r) return;

  const q = new URLSearchParams({
    match_id: r.match_id,
    round_num: r.round_num,
    map_name: state.map,
    lang: state.lang,
  });
  const res = await fetch(`/api/replay?${q}`);
  state.replayData = await res.json();
  state.replayTime = 0;
  state.draw.shapes = [];
  state.draw.active = null;
  setGhostOverlay(null);

  // Atualiza HUD com economia e bomb plant
  const econTag = `${(r.ct_buy_type || "").toUpperCase()} vs ${(r.t_buy_type || "").toUpperCase()}`;
  const plantTag = r.bomb_planted ? ` • 💣 Site ${r.bomb_site} (${r.bomb_plant_sec}s)` : "";
  document.getElementById("hudCtName").textContent = `CT • ${r.ct_team}`;
  document.getElementById("hudTName").textContent = `${r.t_team} • T`;
  document.getElementById("hudRoundMeta").textContent =
    `R${String(r.round_num).padStart(2, "0")} • ${r.winner_side} Win (${r.win_reason}) • ${econTag}${plantTag}`;

  const scrubber = document.getElementById("replayScrubber");
  scrubber.max = state.replayData.maxTime;
  scrubber.value = 0;

  renderTimelineMarkers();
  renderReplayKillFeed();
  populateCs2PovPlayers();
  renderCs2PlayerGrid();
  state._replayImg = await getRadarImage(state.replayData.radarUrl);
  renderReplayFrame();
  loadSimilarPlays();
  // Sincroniza VOD (YouTube / MP4) automaticamente usando o tick continuo do mapa
  syncVodToReplay(true);
  if (state.cs2.connected && state.cs2.autoSync) {
    if (state.cs2.loadedDemo && state.replayData.demoFile && state.cs2.loadedDemo !== state.replayData.demoFile) {
      await loadDemoInCs2(null);
    } else {
      syncCs2Tick(false);
    }
  }
}

function renderCs2PlayerGrid() {
  const el = document.getElementById("cs2PlayerGrid");
  if (!el || !state.replayData) return;
  const t = state.replayTime || 0;
  const players = state.replayData.players || [];
  const cts = players.filter((p) => p.side === "CT").sort((a, b) => a.name.localeCompare(b.name));
  const ts = players.filter((p) => p.side !== "CT").sort((a, b) => a.name.localeCompare(b.name));

  const renderCol = (list, sideCls) =>
    `<div class="cs2-team-col">${list
      .map((p) => {
        const isDead = p.deathTime !== null && t >= p.deathTime;
        const isAct = state.cs2.activePlayer === p.name;
        const badge = isAct ? "🎥" : isDead ? "✕" : "";
        return `<button class="cs2-pbtn ${sideCls} ${isAct ? "active-pov" : ""} ${isDead ? "dead" : ""}" data-cs2player="${esc(p.name)}"><span>${esc(p.name)}</span><span>${badge}</span></button>`;
      })
      .join("")}</div>`;

  el.innerHTML = renderCol(cts, "side-ct") + renderCol(ts, "side-t");
  el.querySelectorAll("[data-cs2player]").forEach((btn) => {
    btn.addEventListener("click", () => specPlayerInCs2(btn.dataset.cs2player));
  });
}

function updateCs2StatusUI(connected, msg = "", isError = false) {
  state.cs2.connected = Boolean(connected);
  const pill = document.getElementById("cs2StatusPill");
  const txt = document.getElementById("cs2StatusText");
  const setup = document.getElementById("cs2SetupBox");
  const hint = document.getElementById("cs2SetupStatusMsg");
  const dict = UI_I18N[state.lang] || UI_I18N.pt;
  if (pill) pill.classList.toggle("online", state.cs2.connected);
  if (txt) txt.textContent = state.cs2.connected ? dict.cs2_online : dict.cs2_offline;
  if (setup) setup.style.display = state.cs2.connected ? "none" : "block";
  if (hint && msg) {
    hint.textContent = msg;
    hint.style.color = isError ? "#fda4af" : "var(--text-muted)";
  }
}

async function checkCs2Status(showFeedback = false) {
  const btn = document.getElementById("cs2ConnectBtn");
  const dict = UI_I18N[state.lang] || UI_I18N.pt;
  if (showFeedback && btn) {
    btn.disabled = true;
    btn.textContent = "⏳ Testando...";
  }
  try {
    const res = await fetch("/api/cs2/status");
    const data = await res.json();
    updateCs2StatusUI(
      data.connected,
      data.connected
        ? ""
        : showFeedback
        ? "Porta 2121 fechada no CS2. No Windows, ative a DLC gratuita 'Counter-Strike 2 Workshop Tools' na Steam e abra o jogo com: -tools -insecure -netconport 2121 -windowed -w 1280 -h 720"
        : "",
      !data.connected && showFeedback
    );
    if (showFeedback && btn) {
      btn.disabled = false;
      btn.textContent = data.connected ? "✓ Conectado" : "✕ Porta 2121 fechada";
      setTimeout(() => {
        btn.textContent = dict.cs2_connect;
      }, 2200);
    }
    return data.connected;
  } catch {
    updateCs2StatusUI(false, showFeedback ? "Erro ao consultar o servidor local do IGLab." : "", true);
    if (showFeedback && btn) {
      btn.disabled = false;
      btn.textContent = dict.cs2_connect;
    }
    return false;
  }
}

async function loadDemoInCs2(btnEl) {
  const demoFile = state.replayData?.demoFile;
  if (!demoFile) return;
  try {
    const res = await fetch("/api/cs2/load-demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ demo_file: demoFile }),
    });
    const data = await res.json();
    updateCs2StatusUI(Boolean(data.connected), data.error || "");
    if (data.ok) {
      state.cs2.loadedDemo = demoFile;
      if (btnEl) {
        const orig = btnEl.textContent;
        btnEl.textContent = "✓ Demo Carregada";
        btnEl.classList.add("ghost-on");
        setTimeout(() => {
          btnEl.textContent = orig;
          btnEl.classList.remove("ghost-on");
        }, 1800);
      }
    }
  } catch {
    updateCs2StatusUI(false);
  }
}

async function setCs2Playback(playing, tickOverride = null) {
  if (!state.cs2.connected) return;
  try {
    const res = await fetch("/api/cs2/playback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ playing, speed: state.replaySpeed, tick: tickOverride }),
    });
    const data = await res.json();
    if (!data.connected) updateCs2StatusUI(false, data.error || "", true);
  } catch {
    updateCs2StatusUI(false);
  }
}

async function syncCs2Tick(playingOverride = null) {
  if (!state.cs2.connected) return;
  try {
    const res = await fetch("/api/cs2/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tick: currentCs2Tick(),
        playing: playingOverride,
        speed: state.replaySpeed,
        player_name: state.cs2.activePlayer,
      }),
    });
    const data = await res.json();
    if (!data.connected) updateCs2StatusUI(false, data.error || "");
  } catch {
    updateCs2StatusUI(false);
  }
}

async function specPlayerInCs2(playerName) {
  state.cs2.activePlayer = playerName;
  const sel = document.getElementById("cs2PovPlayerSelect");
  if (sel) sel.value = playerName;
  renderCs2PlayerGrid();
  renderReplayFrame();
  if (!state.cs2.connected) return;
  try {
    const res = await fetch("/api/cs2/spec", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ player_name: playerName, first_person: true, paused: !state.replayPlaying }),
    });
    const data = await res.json();
    if (!data.connected) updateCs2StatusUI(false, data.error || "");
  } catch {
    updateCs2StatusUI(false);
  }
}

async function sendCs2Camera(mode) {
  if (!state.cs2.connected) {
    await checkCs2Status(true);
    if (!state.cs2.connected) return;
  }
  try {
    await fetch("/api/cs2/camera", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, paused: !state.replayPlaying }),
    });
  } catch {}
}

async function toggleCs2Mirror() {
  const liveVid = document.getElementById("cs2LiveStream");
  const localVid = document.getElementById("vodLocalPlayer");
  const ytFrame = document.getElementById("vodYoutubeFrame");
  const ph = document.getElementById("vodPlaceholder");
  const btn = document.getElementById("cs2MirrorBtn");
  const dict = UI_I18N[state.lang] || UI_I18N.pt;

  if (state.cs2.mirrorStream) {
    state.cs2.mirrorStream.getTracks().forEach((tr) => tr.stop());
    state.cs2.mirrorStream = null;
    if (liveVid) {
      liveVid.srcObject = null;
      liveVid.style.display = "none";
    }
    if (ph) ph.style.display = "block";
    if (btn) {
      btn.textContent = dict.cs2_mirror_on;
      btn.classList.remove("ghost-on");
    }
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 60 } },
      audio: false,
    });
    state.cs2.mirrorStream = stream;
    if (localVid) { localVid.pause(); localVid.style.display = "none"; }
    if (ytFrame) { ytFrame.src = ""; ytFrame.style.display = "none"; }
    if (ph) ph.style.display = "none";
    if (liveVid) {
      liveVid.srcObject = stream;
      liveVid.style.display = "block";
      liveVid.play().catch(() => {});
    }
    if (btn) {
      btn.textContent = dict.cs2_mirror_off;
      btn.classList.add("ghost-on");
    }
    // Ativa layout 50/50 lado a lado automaticamente para destacar o video ao lado do radar
    if (!state.cs2.split50) {
      state.cs2.split50 = true;
      document.getElementById("view-replay")?.classList.add("split-50");
      document.getElementById("cs2SplitBtn")?.classList.add("ghost-on");
    }
    stream.getVideoTracks()[0]?.addEventListener("ended", () => {
      if (state.cs2.mirrorStream) toggleCs2Mirror();
    });
  } catch (err) {
    // Usuario cancelou o seletor de janela
  }
}

function populateCs2PovPlayers() {
  const sel = document.getElementById("cs2PovPlayerSelect");
  if (!sel || !state.replayData) return;
  const players = [...(state.replayData.players || [])].sort((a, b) =>
    a.side === b.side ? a.name.localeCompare(b.name) : a.side === "CT" ? -1 : 1
  );
  sel.innerHTML = players
    .map((p) => `<option value="${esc(p.name)}">[${esc(p.side)}] ${esc(p.name)} (${esc(p.team)})</option>`)
    .join("");
  if (state.cs2.activePlayer && players.some((p) => p.name === state.cs2.activePlayer)) {
    sel.value = state.cs2.activePlayer;
  }
}

function currentCs2Tick() {
  const base = Number(state.replayData?.freezeEndTick || 0);
  return Math.max(0, Math.round(base + (state.replayTime || 0) * 64));
}

function extractYoutubeId(url) {
  if (!url) return null;
  const s = url.trim();
  const patterns = [
    /(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/|youtube\.com\/live\/)([A-Za-z0-9_-]{11})/,
    /^([A-Za-z0-9_-]{11})$/,
  ];
  for (const re of patterns) {
    const m = s.match(re);
    if (m) return m[1];
  }
  return null;
}

function postYtCmd(func, args = []) {
  const frame = document.getElementById("vodYoutubeFrame");
  if (!frame || !frame.contentWindow || state.vod.mode !== "youtube") return;
  frame.contentWindow.postMessage(JSON.stringify({ event: "command", func, args }), "*");
}

function currentDemoAbsSec() {
  const base = Number(state.replayData?.freezeEndTick || 0) / 64.0;
  return base + (state.replayTime || 0);
}

function syncVodToReplay(forceSeek = false) {
  if (state.vod.anchorVodSec === null || state.vod.anchorDemoSec === null || !state.vod.mode) return;
  const target = Math.max(0, state.vod.anchorVodSec + (currentDemoAbsSec() - state.vod.anchorDemoSec));
  if (state.vod.mode === "local") {
    const v = document.getElementById("vodLocalPlayer");
    if (!v || !v.src) return;
    if (forceSeek || Math.abs(v.currentTime - target) > 0.65) {
      v.currentTime = target;
    }
    v.playbackRate = Math.min(4, Math.max(0.5, state.replaySpeed));
    if (state.replayPlaying && v.paused) v.play().catch(() => {});
    else if (!state.replayPlaying && !v.paused) v.pause();
  } else if (state.vod.mode === "youtube" && forceSeek) {
    postYtCmd("seekTo", [target, true]);
    if (state.replayPlaying) postYtCmd("playVideo");
    else postYtCmd("pauseVideo");
  }
}

function updateVodSyncStatus() {
  const el = document.getElementById("vodSyncStatus");
  if (!el) return;
  if (state.vod.anchorVodSec === null) {
    el.textContent = "Off";
    el.style.color = "var(--text-muted)";
  } else {
    const curTarget = Math.max(0, state.vod.anchorVodSec + (currentDemoAbsSec() - state.vod.anchorDemoSec));
    el.textContent = `Sync @ ${fmtClock(curTarget)}`;
    el.style.color = "#10b981";
  }
}

function setGhostOverlay(item) {
  state.ghostOverlay = item;
  const badge = document.getElementById("ghostHudBadge");
  const txt = document.getElementById("ghostHudText");
  if (badge && txt) {
    if (item) {
      badge.style.display = "inline-flex";
      txt.textContent = `👻 Ghost: R${String(item.round_num).padStart(2, "0")} (${item.focus_team} ${item.focus_side}) • ${item.similarity_pct}%`;
    } else {
      badge.style.display = "none";
      txt.textContent = "";
    }
  }
  renderSimilarPlays();
  renderReplayFrame();
}

async function loadSimilarPlays() {
  const r = state.rounds[state.activeRoundIdx];
  if (!r) return;
  // Esconde seletor de lado quando a categoria ja fixa o lado (Execucao = T, Defesa = CT)
  const sidePills = document.getElementById("simSidePills");
  if (sidePills) {
    const fixed = state.similarCategory === "execute" || state.similarCategory === "defense";
    sidePills.style.display = fixed ? "none" : "inline-flex";
  }
  const q = new URLSearchParams({
    map_name: state.map,
    match_id: r.match_id,
    round_num: r.round_num,
    category: state.similarCategory,
    focus_side: state.similarFocusSide,
    scope: state.similarScope,
    top_k: 8,
    lang: state.lang,
  });
  try {
    const res = await fetch(`/api/similar-plays?${q}`);
    state.similarData = await res.json();
  } catch (err) {
    state.similarData = { query: {}, similar: [] };
  }
  renderSimilarPlays();
}

function renderSimilarPlays() {
  const listEl = document.getElementById("similarPlaysList");
  const countEl = document.getElementById("simCountBadge");
  const sumEl = document.getElementById("simSummaryBar");
  if (!listEl) return;
  const dict = UI_I18N[state.lang] || UI_I18N.pt;
  const qMeta = state.similarData?.query || {};
  const items = state.similarData?.similar || [];
  if (countEl) countEl.textContent = String(items.length);

  if (sumEl) {
    if (qMeta.not_applicable_reason === "no_bomb_plant") {
      sumEl.textContent = "";
    } else if (qMeta.min_similarity) {
      const winTxt = Array.isArray(qMeta.window_sec) ? `${qMeta.window_sec[0]}s-${qMeta.window_sec[1]}s` : "";
      const siteTxt = qMeta.category === "retake" && qMeta.bomb_site ? ` • Site ${qMeta.bomb_site}` : "";
      sumEl.innerHTML =
        state.lang === "en"
          ? `<span>${items.length} of ${qMeta.total_evaluated || 0} rounds (>= ${qMeta.min_similarity}%)${esc(siteTxt)}</span><span class="mono">${esc(winTxt)}</span>`
          : `<span>${items.length} de ${qMeta.total_evaluated || 0} rounds (corte >= ${qMeta.min_similarity}%)${esc(siteTxt)}</span><span class="mono">${esc(winTxt)}</span>`;
    } else {
      sumEl.textContent = "";
    }
  }

  if (qMeta.not_applicable_reason === "no_bomb_plant") {
    listEl.innerHTML = `<div class="empty-state">${esc(dict.sim_no_plant)}</div>`;
    return;
  }

  if (!items.length) {
    listEl.innerHTML = `<div class="empty-state">${esc(dict.sim_empty)}</div>`;
    return;
  }

  listEl.innerHTML = items
    .map((it, idx) => {
      const isGhost =
        state.ghostOverlay &&
        state.ghostOverlay.match_id === it.match_id &&
        state.ghostOverlay.round_num === it.round_num;
      const scoreCol = it.similarity_pct >= 80 ? "#10b981" : it.similarity_pct >= 65 ? "#f59e0b" : "#38bdf8";
      const scoreBg = it.similarity_pct >= 80 ? "rgba(16,185,129,0.16)" : it.similarity_pct >= 65 ? "rgba(245,158,11,0.16)" : "rgba(56,189,248,0.16)";
      const resCol = it.focus_won ? "#10b981" : "#f43f5e";
      const resBg = it.focus_won ? "rgba(16,185,129,0.15)" : "rgba(244,63,94,0.15)";
      const resLabel = it.focus_won ? dict.sim_won : dict.sim_lost;
      const buyChip = it.buy_type ? it.buy_type.toUpperCase() : "";
      const plantChip = it.bomb_site ? ` • Site ${it.bomb_site} (${it.bomb_plant_sec}s)` : "";
      const chips = (it.top_callouts || []).map((c) => `<span class="callout-chip">${esc(c)}</span>`).join("");

      return `
        <div class="sim-card ${isGhost ? "ghost-active" : ""}">
          <div class="sim-top">
            <div class="sim-title">R${String(it.round_num).padStart(2, "0")} • ${esc(it.focus_team)} <span style="color:var(--text-muted);font-weight:500;">vs ${esc(it.opponent_team)}</span></div>
            <span class="sim-score" style="color:${scoreCol};background:${scoreBg};">${it.similarity_pct}% ${esc(dict.sim_match_pct)}</span>
          </div>
          <div class="sim-meta">
            <span class="badge" style="color:${resCol};background:${resBg};">${esc(resLabel)} (${esc(it.win_reason)})</span>
            ${buyChip ? `<span class="mono">${esc(buyChip)}</span>` : ""}
            <span>${esc(it.match_label)}${esc(plantChip)}</span>
          </div>
          ${chips ? `<div class="sim-chips">${chips}</div>` : ""}
          <div class="sim-actions">
            <button class="sim-btn ${isGhost ? "ghost-on" : ""}" data-sghost="${idx}">${esc(isGhost ? dict.sim_ghost_off : dict.sim_ghost_on)}</button>
            <button class="sim-btn" data-sopen="${idx}">${esc(dict.sim_open_round)}</button>
          </div>
        </div>`;
    })
    .join("");

  listEl.querySelectorAll("[data-sghost]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const it = items[Number(btn.dataset.sghost)];
      if (!it) return;
      const already =
        state.ghostOverlay &&
        state.ghostOverlay.match_id === it.match_id &&
        state.ghostOverlay.round_num === it.round_num;
      setGhostOverlay(already ? null : it);
    });
  });

  listEl.querySelectorAll("[data-sopen]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const it = items[Number(btn.dataset.sopen)];
      if (!it) return;
      await openSimilarRound(it.match_id, it.round_num);
    });
  });
}

async function openSimilarRound(matchId, roundNum) {
  let idx = state.rounds.findIndex((r) => r.match_id === matchId && Number(r.round_num) === Number(roundNum));
  if (idx < 0) {
    state.matchId = "all";
    const sel = document.getElementById("matchSelect");
    if (sel) sel.value = "all";
    const res = await fetch(`/api/rounds?map_name=${encodeURIComponent(state.map)}&match_id=all`);
    const data = await res.json();
    state.rounds = data.rounds || [];
    renderRoundGrid();
    idx = state.rounds.findIndex((r) => r.match_id === matchId && Number(r.round_num) === Number(roundNum));
  }
  if (idx >= 0) {
    await selectReplayRound(idx);
  }
}

function renderTimelineMarkers() {
  const wrap = document.getElementById("timelineMarkers");
  const kills = state.replayData?.kills || [];
  const bp = state.replayData?.bombPlant;
  const maxT = state.replayData?.maxTime || 1;
  const htmlParts = kills.map((k) => {
    const pct = Math.min(100, Math.max(0, (k.t / maxT) * 100));
    const color = k.attackerSide === "CT" ? "#38bdf8" : "#f59e0b";
    return `<span class="t-marker" style="left:${pct.toFixed(2)}%;background:${color};"></span>`;
  });
  if (bp) {
    const pct = Math.min(100, Math.max(0, (bp.t / maxT) * 100));
    htmlParts.push(`<span class="t-marker" style="left:${pct.toFixed(2)}%;background:#f43f5e;width:4px;" title="C4 Plant Site ${esc(bp.site)}"></span>`);
  }
  wrap.innerHTML = htmlParts.join("");
}

function renderReplayKillFeed() {
  const el = document.getElementById("replayKillFeed");
  const kills = state.replayData?.kills || [];
  if (!kills.length) {
    el.innerHTML = `<div class="empty-state">Nenhum abate neste round.</div>`;
    return;
  }
  el.innerHTML = kills
    .map((k, idx) => {
      const aCls = k.attackerSide === "CT" ? "kf-ct" : "kf-t";
      const vCls = k.victimSide === "CT" ? "kf-ct" : "kf-t";
      return `
        <div class="kf-item" data-kidx="${idx}" data-kt="${k.t}">
          <span class="kf-time">${k.t.toFixed(1)}s</span>
          <div class="kf-body">
            <span class="${aCls}">${esc(k.attacker)}</span>
            <span class="kf-weapon">${esc(k.weapon)}${k.hs ? " 🎯" : ""}</span>
            <span class="${vCls}">${esc(k.victim)}</span>${k.firstKill ? ' <span class="badge" style="background:rgba(56,189,248,0.16);color:#38bdf8;">1ST</span>' : ""}
            <div class="kf-meta">📍 ${esc(k.callout)}</div>
          </div>
        </div>`;
    })
    .join("");

  // Clique em qualquer kill pula 2 segundos antes do duelo e dá Play!
  el.querySelectorAll(".kf-item").forEach((item) => {
    item.addEventListener("click", () => {
      const kt = parseFloat(item.dataset.kt);
      state.replayTime = Math.max(0, kt - 2.0);
      renderReplayFrame();
      syncVodToReplay(true);
      if (state.cs2.connected && state.cs2.autoSync) {
        syncCs2Tick(true);
      }
      if (!state.replayPlaying) startReplay();
    });
  });
}

function updateKillFeedHighlight(t) {
  document.querySelectorAll("#replayKillFeed .kf-item").forEach((item) => {
    const kt = parseFloat(item.dataset.kt);
    item.classList.toggle("future", t < kt);
    item.classList.toggle("recent", t >= kt && t <= kt + 2.5);
  });
}

function samplePlayer(player, t) {
  const pts = player.points;
  if (!pts || !pts.length) return null;
  if (player.deathTime !== null && t >= player.deathTime) return null;
  if (t < pts[0].t - 0.5) return null;
  if (t <= pts[0].t) return { ...pts[0], dx: 0, dy: 0 };
  const last = pts[pts.length - 1];
  if (t >= last.t) return { ...last, dx: 0, dy: 0 };

  let lo = 0, hi = pts.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].t <= t) lo = mid;
    else hi = mid;
  }
  const a = pts[lo], b = pts[hi];
  const dt = b.t - a.t;
  const f = dt > 0 ? Math.max(0, Math.min(1, (t - a.t) / dt)) : 0;
  // Interpolação angular correta (menor arco) para yaw real de mira
  let yawA = a.yaw || 0;
  let yawB = b.yaw || 0;
  let diff = ((yawB - yawA + 540) % 360) - 180;
  return {
    x: a.x + (b.x - a.x) * f,
    y: a.y + (b.y - a.y) * f,
    yaw: yawA + diff * f,
    hp: a.hp,
    bomb: Boolean(a.bomb),
    blind: Boolean(a.blind),
    dx: b.x - a.x,
    dy: b.y - a.y,
  };
}

function renderReplayFrame() {
  const data = state.replayData;
  if (!data) return;
  const canvas = document.getElementById("replayCanvas");
  const ctx = canvas.getContext("2d");
  const t = state.replayTime;

  ctx.save();
  ctx.clearRect(0, 0, CANVAS_PX, CANVAS_PX);
  ctx.translate(state.zoom.tx, state.zoom.ty);
  ctx.scale(state.zoom.scale, state.zoom.scale);

  const imgPromise = radarCache.get(data.radarUrl);
  // Desenha radar sincronamente se já carregado
  ctx.fillStyle = "#06080d";
  ctx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);
  if (state._replayImg) {
    ctx.drawImage(state._replayImg, 0, 0, CANVAS_PX, CANVAS_PX);
    ctx.fillStyle = "rgba(7, 9, 15, 0.14)";
    ctx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);
  } else if (imgPromise) {
    imgPromise.then((im) => {
      state._replayImg = im;
      renderReplayFrame();
    });
  }

  // 1. Utility ativa (duração realista)
  if (state.replayLayers.utility) {
    for (const g of data.grenades) {
      if (t < g.t || t > g.t + g.dur) continue;
      const age = t - g.t;
      const life = age / g.dur;
      const x = g.x * SCALE;
      const y = g.y * SCALE;
      ctx.save();
      if (g.type === "smoke") {
        const a = life < 0.08 ? (life / 0.08) * 0.56 : life > 0.85 ? ((1 - life) / 0.15) * 0.56 : 0.56;
        const rad = 22 + Math.sin(age * 1.4) * 1.2;
        const gr = ctx.createRadialGradient(x, y, 2, x, y, rad);
        gr.addColorStop(0, `rgba(226,232,240,${(a + 0.12).toFixed(3)})`);
        gr.addColorStop(0.7, `rgba(148,163,184,${a.toFixed(3)})`);
        gr.addColorStop(1, "rgba(148,163,184,0)");
        ctx.fillStyle = gr;
        ctx.beginPath();
        ctx.arc(x, y, rad, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = `rgba(226,232,240,${(a * 0.9).toFixed(3)})`;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      } else if (g.type === "molotov") {
        const a = life > 0.8 ? ((1 - life) / 0.2) * 0.58 : 0.58;
        const rad = 18 + Math.sin(age * 10) * 1.8;
        const gr = ctx.createRadialGradient(x, y, 1, x, y, rad);
        gr.addColorStop(0, `rgba(254,215,170,${(a + 0.15).toFixed(3)})`);
        gr.addColorStop(0.55, `rgba(249,115,22,${a.toFixed(3)})`);
        gr.addColorStop(1, "rgba(239,68,68,0)");
        ctx.fillStyle = gr;
        ctx.beginPath();
        ctx.arc(x, y, rad, 0, Math.PI * 2);
        ctx.fill();
      } else if (g.type === "flashbang" || g.type === "he") {
        const a = (1 - life) * 0.9;
        const rad = 6 + life * 18;
        ctx.beginPath();
        ctx.arc(x, y, rad, 0, Math.PI * 2);
        ctx.strokeStyle = g.type === "flashbang" ? `rgba(250,204,21,${a.toFixed(3)})` : `rgba(244,63,94,${a.toFixed(3)})`;
        ctx.lineWidth = 2.2;
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // 2. Rastros suaves (últimos 4.5s)
  if (state.replayLayers.trails) {
    for (const p of data.players) {
      const curr = samplePlayer(p, t);
      if (!curr) continue;
      const trail = [];
      for (const pt of p.points) {
        if (pt.t >= t - 4.5 && pt.t < t) trail.push(pt);
      }
      trail.push(curr);
      if (trail.length < 2) continue;

      ctx.save();
      ctx.lineCap = "round";
      for (let i = 1; i < trail.length; i++) {
        const frac = i / trail.length;
        ctx.beginPath();
        ctx.moveTo(trail[i - 1].x * SCALE, trail[i - 1].y * SCALE);
        ctx.lineTo(trail[i].x * SCALE, trail[i].y * SCALE);
        ctx.strokeStyle =
          p.side === "CT"
            ? `rgba(56, 189, 248, ${(frac * 0.52).toFixed(2)})`
            : `rgba(245, 158, 11, ${(frac * 0.52).toFixed(2)})`;
        ctx.lineWidth = 2.3;
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // 2.5. Rota Futura ("Paths Ahead"): aparece apenas antes do round andar (fade suave entre 0.5s e 2.0s)
  if (state.replayLayers.pathsAhead && t <= 2.0) {
    const fade = t <= 0.5 ? 1.0 : Math.max(0, 1 - (t - 0.5) / 1.5);
    const lookAheadSec = 20.0;
    for (const p of data.players) {
      const curr = samplePlayer(p, t);
      if (!curr) continue;
      const maxT = p.deathTime !== null ? Math.min(t + lookAheadSec, p.deathTime) : t + lookAheadSec;
      const ahead = [{ x: curr.x, y: curr.y }];
      for (const pt of p.points) {
        if (pt.t > t && pt.t <= maxT) ahead.push(pt);
      }
      if (ahead.length < 2) continue;

      ctx.save();
      ctx.globalAlpha = fade;
      ctx.beginPath();
      ctx.moveTo(ahead[0].x * SCALE, ahead[0].y * SCALE);
      for (let i = 1; i < ahead.length; i++) {
        ctx.lineTo(ahead[i].x * SCALE, ahead[i].y * SCALE);
      }
      ctx.strokeStyle = p.side === "CT" ? "rgba(56, 189, 248, 0.55)" : "rgba(245, 158, 11, 0.55)";
      ctx.lineWidth = 1.9;
      ctx.setLineDash([5, 5]);
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.setLineDash([]);

      // Seta discreta no ponto de destino do setup inicial
      const endPt = ahead[ahead.length - 1];
      const prevPt = ahead[ahead.length - 2];
      const ex = endPt.x * SCALE;
      const ey = endPt.y * SCALE;
      const ang = Math.atan2((endPt.y - prevPt.y) * SCALE, (endPt.x - prevPt.x) * SCALE);
      ctx.fillStyle = p.side === "CT" ? "rgba(56, 189, 248, 0.88)" : "rgba(245, 158, 11, 0.88)";
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 7 * Math.cos(ang - 0.5), ey - 7 * Math.sin(ang - 0.5));
      ctx.lineTo(ex - 7 * Math.cos(ang + 0.5), ey - 7 * Math.sin(ang + 0.5));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }

  // 2.7. Ghost Overlay de Jogada Similar (trajetórias em violeta translúcido para comparação direta)
  if (state.ghostOverlay && Array.isArray(state.ghostOverlay.ghost_paths)) {
    for (const gp of state.ghostOverlay.ghost_paths) {
      const pts = gp.points;
      if (!pts || pts.length < 2) continue;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0].x * SCALE, pts[0].y * SCALE);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(pts[i].x * SCALE, pts[i].y * SCALE);
      }
      ctx.strokeStyle = "rgba(192, 132, 252, 0.72)";
      ctx.lineWidth = 2.4;
      ctx.setLineDash([6, 4]);
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.setLineDash([]);

      // Ponto inicial discreto
      ctx.beginPath();
      ctx.arc(pts[0].x * SCALE, pts[0].y * SCALE, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(192, 132, 252, 0.85)";
      ctx.fill();

      // Seta direcional e nome no ponto final
      const endPt = pts[pts.length - 1];
      const prevPt = pts[pts.length - 2];
      const ex = endPt.x * SCALE;
      const ey = endPt.y * SCALE;
      const ang = Math.atan2((endPt.y - prevPt.y) * SCALE, (endPt.x - prevPt.x) * SCALE);
      ctx.fillStyle = "rgba(216, 180, 254, 0.95)";
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 8 * Math.cos(ang - 0.45), ey - 8 * Math.sin(ang - 0.45));
      ctx.lineTo(ex - 8 * Math.cos(ang + 0.45), ey - 8 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();

      if (state.replayLayers.names) {
        ctx.font = "600 9.5px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(7, 9, 15, 0.9)";
        ctx.strokeText(gp.player, ex, ey - 8);
        ctx.fillStyle = "#e9d5ff";
        ctx.fillText(gp.player, ex, ey - 8);
      }
      ctx.restore();
    }
  }

  // 3. Linhas de abate (laser tracer por 1.8s) + Baixas ✖
  for (const k of data.kills) {
    if (t < k.t) continue;
    const vx = k.x * SCALE;
    const vy = k.y * SCALE;

    if (state.replayLayers.killLines && k.ax !== null && t <= k.t + 1.8) {
      const a = 1 - (t - k.t) / 1.8;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(k.ax * SCALE, k.ay * SCALE);
      ctx.lineTo(vx, vy);
      ctx.strokeStyle = k.attackerSide === "CT" ? `rgba(56,189,248,${a.toFixed(2)})` : `rgba(245,158,11,${a.toFixed(2)})`;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.restore();
    }

    const r = 5.2;
    ctx.save();
    ctx.strokeStyle = k.victimSide === "CT" ? "#38bdf8" : "#f59e0b";
    ctx.lineWidth = 2.4;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(vx - r, vy - r);
    ctx.lineTo(vx + r, vy + r);
    ctx.moveTo(vx + r, vy - r);
    ctx.lineTo(vx - r, vy + r);
    ctx.stroke();
    ctx.restore();
  }

  // 3.5. C4 Plantada pulsando no bombsite
  if (data.bombPlant && t >= data.bombPlant.t) {
    const bx = data.bombPlant.x * SCALE;
    const by = data.bombPlant.y * SCALE;
    const pulse = 10 + Math.abs(Math.sin((t - data.bombPlant.t) * 4.5)) * 10;
    ctx.save();
    ctx.beginPath();
    ctx.arc(bx, by, pulse, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(244, 63, 94, 0.85)";
    ctx.lineWidth = 2.2;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(bx, by, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#f43f5e";
    ctx.fill();
    ctx.font = "700 9px JetBrains Mono, monospace";
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("C4", bx, by);
    ctx.restore();
  }

  // 4. Jogadores vivos + Cone de Visão (yaw real) + HP + Blind + C4 Carrier
  let ctAlive = 0, tAlive = 0;
  for (const p of data.players) {
    const pos = samplePlayer(p, t);
    if (!pos) continue;
    if (p.side === "CT") ctAlive++;
    else tAlive++;

    const x = pos.x * SCALE;
    const y = pos.y * SCALE;
    const col = p.side === "CT" ? "#0ea5e9" : "#f59e0b";
    const glow = p.side === "CT" ? "rgba(56,189,248,0.34)" : "rgba(245,158,11,0.34)";

    ctx.save();

    // Cone de visão real (Source 2 yaw -> Canvas radiano com Y invertido)
    if (state.replayLayers.fov && typeof pos.yaw === "number") {
      const rad = (-pos.yaw * Math.PI) / 180;
      const spread = 0.42; // ~24 graus de cada lado
      const coneLen = 30;
      const grad = ctx.createRadialGradient(x, y, 4, x, y, coneLen);
      grad.addColorStop(0, p.side === "CT" ? "rgba(56,189,248,0.42)" : "rgba(245,158,11,0.42)");
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.arc(x, y, coneLen, rad - spread, rad + spread);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(x, y, 11.2, 0, Math.PI * 2);
    ctx.fillStyle = glow;
    ctx.fill();

    ctx.beginPath();
    ctx.arc(x, y, 7.2, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.lineWidth = pos.bomb ? 2.6 : 1.8;
    ctx.strokeStyle = pos.bomb ? "#f43f5e" : "#f8fafc";
    ctx.stroke();

    // Anel violeta destacando o jogador atualmente em POV no CS2
    if (state.cs2.activePlayer && state.cs2.activePlayer === p.name) {
      ctx.beginPath();
      ctx.arc(x, y, 15.5, 0, Math.PI * 2);
      ctx.strokeStyle = "#c084fc";
      ctx.lineWidth = 2.6;
      ctx.stroke();
    }

    // Anel branco quando cegado por flash
    if (pos.blind) {
      ctx.beginPath();
      ctx.arc(x, y, 13.5, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const hpFrac = Math.max(0, Math.min(1, (pos.hp || 100) / 100));
    if (hpFrac < 0.99) {
      ctx.beginPath();
      ctx.arc(x, y, 9.8, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * hpFrac);
      ctx.strokeStyle = hpFrac > 0.4 ? "#10b981" : "#f43f5e";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    if (state.replayLayers.names) {
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.lineWidth = 3.2;
      ctx.strokeStyle = "rgba(7, 9, 15, 0.92)";
      const label = pos.bomb ? `${p.name} [C4]` : p.name;
      ctx.strokeText(label, x, y - 12);
      ctx.fillStyle = p.side === "CT" ? "#e0f2fe" : "#fef3c7";
      ctx.fillText(label, x, y - 12);
    }
    ctx.restore();
  }

  // 5. Anotações da Prancheta Tática (setas, círculos e pincel livre no espaço do radar)
  for (let i = 0; i < state.draw.shapes.length; i++) {
    drawTacticalShape(ctx, state.draw.shapes[i], i === state.draw.hoveredIdx);
  }
  if (state.draw.active) {
    drawTacticalShape(ctx, state.draw.active, true);
  }

  ctx.restore();

  // Atualiza HUD + Scrubber + Kill Feed
  document.getElementById("hudClock").textContent = fmtClock(t);
  document.getElementById("replayScrubber").value = t;
  document.getElementById("hudCtPips").innerHTML = Array.from({ length: 5 }, (_, i) =>
    `<span class="pip ${i < ctAlive ? "alive-ct" : ""}"></span>`
  ).join("");
  document.getElementById("hudTPips").innerHTML = Array.from({ length: 5 }, (_, i) =>
    `<span class="pip ${i < tAlive ? "alive-t" : ""}"></span>`
  ).join("");
  const tickEl = document.getElementById("cs2TickBadge");
  if (tickEl) tickEl.textContent = `Tick ${currentCs2Tick()} • ${fmtClock(t)}`;
  if (state.replayRightTab === "video") {
    // Atualiza estado vivo/morto dos botoes de POV sem recriar DOM a 60fps
    document.querySelectorAll("#cs2PlayerGrid .cs2-pbtn").forEach((btn) => {
      const pl = (data.players || []).find((x) => x.name === btn.dataset.cs2player);
      if (pl) btn.classList.toggle("dead", pl.deathTime !== null && t >= pl.deathTime);
    });
  }
  if (state.vod.mode === "local" && state.vod.anchorVodSec !== null) {
    syncVodToReplay(false);
  }
  updateKillFeedHighlight(t);
}

function replayLoop(ts) {
  if (!state.replayPlaying) {
    state.replayLastTs = null;
    return;
  }
  if (state.replayLastTs !== null) {
    const dt = (ts - state.replayLastTs) / 1000;
    state.replayTime += dt * state.replaySpeed;
    if (state.replayTime >= (state.replayData?.maxTime || 0)) {
      state.replayTime = state.replayData.maxTime;
      stopReplay();
    }
  }
  state.replayLastTs = ts;
  renderReplayFrame();
  if (state.replayPlaying) requestAnimationFrame(replayLoop);
}

function startReplay({ seekCs2 = false } = {}) {
  if (!state.replayData) return;
  const restarted = state.replayTime >= state.replayData.maxTime;
  if (restarted) state.replayTime = 0;
  state.replayPlaying = true;
  document.getElementById("replayPlayBtn").textContent = "⏸ Pause";
  syncVodToReplay(true);
  if (state.cs2.connected && state.cs2.autoSync) {
    if (restarted || seekCs2) {
      // Pula o CS2 para o ponto atual do radar mantendo o POV escolhido
      syncCs2Tick(true);
    } else {
      // Retoma imediatamente sem causar novo pulo
      setCs2Playback(true, null);
    }
  }
  requestAnimationFrame(replayLoop);
}

function stopReplay(silentCs2 = false) {
  state.replayPlaying = false;
  state.replayLastTs = null;
  document.getElementById("replayPlayBtn").textContent = "▶ Play";
  syncVodToReplay(false);
  if (!silentCs2 && state.cs2.connected && state.cs2.autoSync) {
    setCs2Playback(false, null);
  }
  if (state.vod.mode === "youtube" && state.vod.anchorVodSec !== null) postYtCmd("pauseVideo");
}

function drawTacticalShape(ctx, sh, isHighlighted = false) {
  ctx.save();
  const invScale = 1 / Math.max(1, state.zoom.scale * 0.7);
  ctx.strokeStyle = sh.color;
  ctx.fillStyle = sh.color;
  ctx.lineWidth = (isHighlighted ? 3.8 : 3) * invScale;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (sh.type === "pen" && sh.pts.length >= 2) {
    ctx.beginPath();
    ctx.moveTo(sh.pts[0].x, sh.pts[0].y);
    for (let i = 1; i < sh.pts.length; i++) ctx.lineTo(sh.pts[i].x, sh.pts[i].y);
    ctx.stroke();
  } else if (sh.type === "arrow") {
    const dx = sh.x2 - sh.x1;
    const dy = sh.y2 - sh.y1;
    const len = Math.hypot(dx, dy);
    if (len > 4) {
      ctx.beginPath();
      ctx.moveTo(sh.x1, sh.y1);
      ctx.lineTo(sh.x2, sh.y2);
      ctx.stroke();

      const ang = Math.atan2(dy, dx);
      const head = 13 * invScale;
      ctx.beginPath();
      ctx.moveTo(sh.x2, sh.y2);
      ctx.lineTo(sh.x2 - head * Math.cos(ang - 0.45), sh.y2 - head * Math.sin(ang - 0.45));
      ctx.lineTo(sh.x2 - head * Math.cos(ang + 0.45), sh.y2 - head * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();

      if (isHighlighted) {
        for (const pt of [{ x: sh.x1, y: sh.y1 }, { x: sh.x2, y: sh.y2 }]) {
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 5 * invScale, 0, Math.PI * 2);
          ctx.fillStyle = "#ffffff";
          ctx.fill();
          ctx.stroke();
        }
      }
    }
  } else if (sh.type === "circle") {
    const r = Math.hypot(sh.x2 - sh.x1, sh.y2 - sh.y1);
    if (r > 3) {
      ctx.beginPath();
      ctx.arc(sh.x1, sh.y1, r, 0, Math.PI * 2);
      ctx.setLineDash([7 * invScale, 5 * invScale]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = isHighlighted ? 0.22 : 0.14;
      ctx.fill();
      ctx.globalAlpha = 1;

      // Alça discreta no centro para indicar que pode arrastar/mover (e borda para redimensionar)
      ctx.beginPath();
      ctx.arc(sh.x1, sh.y1, (isHighlighted ? 5.5 : 3.5) * invScale, 0, Math.PI * 2);
      ctx.fillStyle = isHighlighted ? "#ffffff" : sh.color;
      ctx.fill();
      if (isHighlighted) {
        ctx.lineWidth = 1.8 * invScale;
        ctx.strokeStyle = "#07090f";
        ctx.stroke();
      }
    }
  }
  ctx.restore();
}

function pointToSegmentDist(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * dx + (py - y1) * dy) / lenSq;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function hitTestShape(wx, wy) {
  const tol = 11 / Math.max(1, state.zoom.scale);
  for (let i = state.draw.shapes.length - 1; i >= 0; i--) {
    const sh = state.draw.shapes[i];
    if (sh.type === "circle") {
      const r = Math.hypot(sh.x2 - sh.x1, sh.y2 - sh.y1);
      const dist = Math.hypot(wx - sh.x1, wy - sh.y1);
      if (Math.abs(dist - r) <= tol) return { idx: i, mode: "resize" };
      if (dist < r) return { idx: i, mode: "move" };
    } else if (sh.type === "arrow") {
      if (Math.hypot(wx - sh.x2, wy - sh.y2) <= tol) return { idx: i, mode: "end" };
      if (Math.hypot(wx - sh.x1, wy - sh.y1) <= tol) return { idx: i, mode: "start" };
      if (pointToSegmentDist(wx, wy, sh.x1, sh.y1, sh.x2, sh.y2) <= tol) return { idx: i, mode: "move" };
    } else if (sh.type === "pen" && sh.pts) {
      for (const pt of sh.pts) {
        if (Math.hypot(wx - pt.x, wy - pt.y) <= tol) return { idx: i, mode: "move" };
      }
    }
  }
  return null;
}

function canvasToWorldPx(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const mx = ((clientX - rect.left) / rect.width) * CANVAS_PX;
  const my = ((clientY - rect.top) / rect.height) * CANVAS_PX;
  return {
    x: (mx - state.zoom.tx) / state.zoom.scale,
    y: (my - state.zoom.ty) / state.zoom.scale,
  };
}

function bindReplayControls() {
  document.getElementById("replayPlayBtn").addEventListener("click", () => {
    if (state.replayPlaying) stopReplay();
    else startReplay();
  });

  document.getElementById("replayResetBtn").addEventListener("click", () => {
    stopReplay(true);
    state.replayTime = 0;
    renderReplayFrame();
    syncVodToReplay(true);
    if (state.cs2.connected && state.cs2.autoSync) syncCs2Tick(false);
  });

  document.getElementById("replayScrubber").addEventListener("input", (e) => {
    state.replayTime = parseFloat(e.target.value);
    renderReplayFrame();
    syncVodToReplay(true);
  });

  document.getElementById("replayScrubber").addEventListener("change", () => {
    if (state.cs2.connected && state.cs2.autoSync) syncCs2Tick(state.replayPlaying);
  });

  document.querySelectorAll("#speedPills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.replaySpeed = parseFloat(btn.dataset.speed);
      document.querySelectorAll("#speedPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.cs2.connected && state.cs2.autoSync) setCs2Playback(state.replayPlaying, null);
    });
  });

  document.querySelectorAll("#layerPills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.layer;
      state.replayLayers[k] = !state.replayLayers[k];
      btn.classList.toggle("active", state.replayLayers[k]);
      renderReplayFrame();
    });
  });

  // Zoom, Pan & Prancheta Tática no Canvas do Replay
  const canvas = document.getElementById("replayCanvas");

  document.querySelectorAll("#drawToolPills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.draw.tool = btn.dataset.dtool;
      document.querySelectorAll("#drawToolPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      canvas.style.cursor = state.draw.tool === "pan" ? "grab" : "crosshair";
    });
  });

  document.querySelectorAll(".color-swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      state.draw.color = sw.dataset.dcolor;
      document.querySelectorAll(".color-swatch").forEach((s) => s.classList.toggle("active", s === sw));
    });
  });

  document.getElementById("drawUndoBtn").addEventListener("click", () => {
    state.draw.shapes.pop();
    renderReplayFrame();
  });

  document.getElementById("drawClearBtn").addEventListener("click", () => {
    state.draw.shapes = [];
    state.draw.active = null;
    renderReplayFrame();
  });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * CANVAS_PX;
    const my = ((e.clientY - rect.top) / rect.height) * CANVAS_PX;
    const factor = e.deltaY < 0 ? 1.18 : 0.85;
    const nextScale = Math.max(1, Math.min(3.5, state.zoom.scale * factor));
    const ratio = nextScale / state.zoom.scale;
    state.zoom.tx = mx - (mx - state.zoom.tx) * ratio;
    state.zoom.ty = my - (my - state.zoom.ty) * ratio;
    state.zoom.scale = nextScale;
    if (nextScale === 1) { state.zoom.tx = 0; state.zoom.ty = 0; }
    renderReplayFrame();
  }, { passive: false });

  canvas.addEventListener("mousedown", (e) => {
    const p = canvasToWorldPx(canvas, e.clientX, e.clientY);
    const hit = hitTestShape(p.x, p.y);

    // Permite mover/redimensionar qualquer forma existente (tanto no modo Navegar quanto ao clicar numa forma já desenhada)
    if (hit && (state.draw.tool === "pan" || state.draw.tool === "circle" || state.draw.tool === "arrow")) {
      state.draw.drag = { idx: hit.idx, mode: hit.mode, lastX: p.x, lastY: p.y };
      state.draw.hoveredIdx = hit.idx;
      renderReplayFrame();
      return;
    }

    if (state.draw.tool !== "pan") {
      if (state.draw.tool === "pen") {
        state.draw.active = { type: "pen", color: state.draw.color, pts: [p] };
      } else {
        state.draw.active = { type: state.draw.tool, color: state.draw.color, x1: p.x, y1: p.y, x2: p.x, y2: p.y };
      }
      renderReplayFrame();
      return;
    }

    // Clique direto sobre qualquer jogador vivo no Radar 2D troca o POV no CS2!
    if (state.replayData && state.replayData.players) {
      const clickRad = 16 / Math.max(1, state.zoom.scale);
      for (const pl of state.replayData.players) {
        const pos = samplePlayer(pl, state.replayTime);
        if (!pos) continue;
        if (Math.hypot(p.x - pos.x * SCALE, p.y - pos.y * SCALE) <= clickRad) {
          specPlayerInCs2(pl.name);
          return;
        }
      }
    }

    if (state.zoom.scale <= 1) return;
    state.zoom.dragging = true;
    state.zoom.startX = e.clientX;
    state.zoom.startY = e.clientY;
  });

  // Botão direito sobre uma forma remove apenas aquela forma
  canvas.addEventListener("contextmenu", (e) => {
    const p = canvasToWorldPx(canvas, e.clientX, e.clientY);
    const hit = hitTestShape(p.x, p.y);
    if (hit) {
      e.preventDefault();
      state.draw.shapes.splice(hit.idx, 1);
      state.draw.hoveredIdx = -1;
      renderReplayFrame();
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (state.draw.drag) {
      const p = canvasToWorldPx(canvas, e.clientX, e.clientY);
      const sh = state.draw.shapes[state.draw.drag.idx];
      if (sh) {
        const dx = p.x - state.draw.drag.lastX;
        const dy = p.y - state.draw.drag.lastY;
        state.draw.drag.lastX = p.x;
        state.draw.drag.lastY = p.y;

        if (state.draw.drag.mode === "move") {
          if (sh.type === "pen") {
            for (const pt of sh.pts) { pt.x += dx; pt.y += dy; }
          } else {
            sh.x1 += dx; sh.y1 += dy; sh.x2 += dx; sh.y2 += dy;
          }
        } else if (state.draw.drag.mode === "resize" || state.draw.drag.mode === "end") {
          sh.x2 = p.x; sh.y2 = p.y;
        } else if (state.draw.drag.mode === "start") {
          sh.x1 = p.x; sh.y1 = p.y;
        }
        renderReplayFrame();
      }
      return;
    }

    if (state.draw.active) {
      const p = canvasToWorldPx(canvas, e.clientX, e.clientY);
      if (state.draw.active.type === "pen") {
        state.draw.active.pts.push(p);
      } else {
        state.draw.active.x2 = p.x;
        state.draw.active.y2 = p.y;
      }
      renderReplayFrame();
      return;
    }

    if (state.zoom.dragging) {
      const rect = canvas.getBoundingClientRect();
      const dx = ((e.clientX - state.zoom.startX) / rect.width) * CANVAS_PX;
      const dy = ((e.clientY - state.zoom.startY) / rect.height) * CANVAS_PX;
      state.zoom.startX = e.clientX;
      state.zoom.startY = e.clientY;
      state.zoom.tx += dx;
      state.zoom.ty += dy;
      renderReplayFrame();
      return;
    }

    // Feedback visual de hover sobre formas existentes (cursor move / resize)
    if (state.activeView === "replay" && state.draw.shapes.length) {
      const rect = canvas.getBoundingClientRect();
      if (e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom) {
        const p = canvasToWorldPx(canvas, e.clientX, e.clientY);
        const hit = hitTestShape(p.x, p.y);
        const nextIdx = hit ? hit.idx : -1;
        if (nextIdx !== state.draw.hoveredIdx) {
          state.draw.hoveredIdx = nextIdx;
          renderReplayFrame();
        }
        if (hit) {
          canvas.style.cursor = hit.mode === "resize" ? "nwse-resize" : "move";
        } else {
          canvas.style.cursor = state.draw.tool === "pan" ? (state.zoom.scale > 1 ? "grab" : "default") : "crosshair";
        }
      }
    }
  });

  window.addEventListener("mouseup", () => {
    if (state.draw.drag) {
      state.draw.drag = null;
      renderReplayFrame();
    }
    if (state.draw.active) {
      const sh = state.draw.active;
      const valid = sh.type === "pen" ? sh.pts.length >= 2 : Math.hypot(sh.x2 - sh.x1, sh.y2 - sh.y1) > 4;
      if (valid) state.draw.shapes.push(sh);
      state.draw.active = null;
      renderReplayFrame();
    }
    state.zoom.dragging = false;
  });

  document.getElementById("resetZoomBtn").addEventListener("click", () => {
    state.zoom = { scale: 1, tx: 0, ty: 0, dragging: false, startX: 0, startY: 0 };
    renderReplayFrame();
  });

  // Abas da coluna direita do Replay 2D (Kill Feed vs Jogadas Similares vs Video / POV)
  document.querySelectorAll("#replayRightTabs .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.rtab;
      state.replayRightTab = tab;
      document.querySelectorAll("#replayRightTabs .pill").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("replayKillFeedPane").style.display = tab === "killfeed" ? "" : "none";
      document.getElementById("replaySimilarPane").style.display = tab === "similar" ? "" : "none";
      document.getElementById("replayVideoPane").style.display = tab === "video" ? "" : "none";
      const dict = UI_I18N[state.lang] || UI_I18N.pt;
      const subEl = document.getElementById("replayRightSub");
      if (subEl) {
        subEl.textContent =
          tab === "similar" ? dict.sim_plays_sub : tab === "video" ? dict.vid_sub : dict.sim_kf_sub;
      }
    });
  });

  document.querySelectorAll("#simCategoryPills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.similarCategory = btn.dataset.scat;
      document.querySelectorAll("#simCategoryPills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      // Ao selecionar Retake, sugere CT por padrao (pode alternar para T Pos-Plant)
      if (state.similarCategory === "retake") {
        state.similarFocusSide = "CT";
        document.querySelectorAll("#simSidePills .pill").forEach((b) =>
          b.classList.toggle("active", b.dataset.sside === "CT")
        );
      }
      loadSimilarPlays();
    });
  });

  document.querySelectorAll("#simSidePills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.similarFocusSide = btn.dataset.sside;
      document.querySelectorAll("#simSidePills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      loadSimilarPlays();
    });
  });

  document.querySelectorAll("#simScopePills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.similarScope = btn.dataset.sscope;
      document.querySelectorAll("#simScopePills .pill").forEach((b) => b.classList.toggle("active", b === btn));
      loadSimilarPlays();
    });
  });

  const ghostClear = document.getElementById("ghostHudClear");
  if (ghostClear) {
    ghostClear.addEventListener("click", () => setGhostOverlay(null));
  }

  // Video / VOD Sync (YouTube + MP4 local) e comando de POV exato no CS2
  const vodLoadBtn = document.getElementById("vodLoadUrlBtn");
  const vodUrlInput = document.getElementById("vodUrlInput");
  const vodFileInput = document.getElementById("vodFileInput");
  const vodLocal = document.getElementById("vodLocalPlayer");
  const vodYt = document.getElementById("vodYoutubeFrame");
  const vodPh = document.getElementById("vodPlaceholder");

  if (vodLoadBtn && vodUrlInput) {
    vodLoadBtn.addEventListener("click", () => {
      const vid = extractYoutubeId(vodUrlInput.value);
      if (!vid) {
        vodUrlInput.style.borderColor = "#f43f5e";
        setTimeout(() => (vodUrlInput.style.borderColor = ""), 1200);
        return;
      }
      state.vod.mode = "youtube";
      state.vod.youtubeId = vid;
      state.vod.anchorDemoSec = null;
      state.vod.anchorVodSec = null;
      vodLocal.pause();
      vodLocal.style.display = "none";
      vodPh.style.display = "none";
      vodYt.style.display = "block";
      vodYt.src = `https://www.youtube.com/embed/${vid}?enablejsapi=1&rel=0`;
      updateVodSyncStatus();
    });
  }

  if (vodFileInput) {
    vodFileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      if (state.vod.objectUrl) URL.revokeObjectURL(state.vod.objectUrl);
      const url = URL.createObjectURL(file);
      state.vod.mode = "local";
      state.vod.objectUrl = url;
      state.vod.anchorDemoSec = null;
      state.vod.anchorVodSec = null;
      vodYt.src = "";
      vodYt.style.display = "none";
      vodPh.style.display = "none";
      vodLocal.src = url;
      vodLocal.style.display = "block";
      updateVodSyncStatus();
    });
  }

  const vodSyncBtn = document.getElementById("vodSyncNowBtn");
  if (vodSyncBtn) {
    vodSyncBtn.addEventListener("click", () => {
      if (state.vod.mode === "local") {
        state.vod.anchorDemoSec = currentDemoAbsSec();
        state.vod.anchorVodSec = vodLocal.currentTime;
        updateVodSyncStatus();
      } else if (state.vod.mode === "youtube") {
        const raw = window.prompt(
          state.lang === "en"
            ? "Enter the YouTube timestamp matching this exact moment (mm:ss or seconds):"
            : "Informe o tempo do YouTube correspondente a este instante (ex: 12:35 ou segundos):",
          "0:00"
        );
        if (!raw) return;
        const parts = raw.trim().split(":").map(Number);
        let secs = 0;
        if (parts.length === 3) secs = parts[0] * 3600 + parts[1] * 60 + parts[2];
        else if (parts.length === 2) secs = parts[0] * 60 + parts[1];
        else secs = Number(parts[0]) || 0;
        state.vod.anchorDemoSec = currentDemoAbsSec();
        state.vod.anchorVodSec = Math.max(0, secs);
        updateVodSyncStatus();
        syncVodToReplay(true);
      }
    });
  }

  document.getElementById("vodNudgeMinus")?.addEventListener("click", () => {
    if (state.vod.anchorVodSec === null) return;
    state.vod.anchorVodSec = Math.max(0, state.vod.anchorVodSec - 1);
    updateVodSyncStatus();
    syncVodToReplay(true);
  });

  document.getElementById("vodNudgePlus")?.addEventListener("click", () => {
    if (state.vod.anchorVodSec === null) return;
    state.vod.anchorVodSec += 1;
    updateVodSyncStatus();
    syncVodToReplay(true);
  });

  async function copyCs2Command(includeDemo, btnEl) {
    const tick = currentCs2Tick();
    const player = document.getElementById("cs2PovPlayerSelect")?.value || "";
    const rawFile = state.replayData?.demoFile || "";
    const demoStem = rawFile.replace(/\.dem$/i, "");
    // spec_mode 2 = primeira pessoa no CS2 (4 e camera livre)
    const specPart = player ? `; spec_mode 2; spec_player "${player}"` : "";
    const cmd = includeDemo
      ? `playdemo "${demoStem}"; demo_gototick ${tick}${specPart}`
      : `demo_gototick ${tick}${specPart}`;
    try {
      await navigator.clipboard.writeText(cmd);
    } catch {
      window.prompt("Comando CS2:", cmd);
    }
    if (btnEl) {
      const orig = btnEl.textContent;
      btnEl.textContent = "✓ Copiado!";
      btnEl.classList.add("ghost-on");
      setTimeout(() => {
        btnEl.textContent = orig;
        btnEl.classList.remove("ghost-on");
      }, 1400);
    }
  }

  document.getElementById("copyCs2FullBtn")?.addEventListener("click", (e) => copyCs2Command(true, e.currentTarget));
  document.getElementById("copyCs2JumpBtn")?.addEventListener("click", (e) => copyCs2Command(false, e.currentTarget));

  // Controles Ao Vivo do CS2 (NetCon + Espelho 60 FPS + Split 50/50)
  document.getElementById("cs2ConnectBtn")?.addEventListener("click", () => checkCs2Status(true));
  document.getElementById("cs2LoadDemoBtn")?.addEventListener("click", (e) => loadDemoInCs2(e.currentTarget));
  document.getElementById("cs2MirrorBtn")?.addEventListener("click", () => toggleCs2Mirror());
  document.getElementById("cs2SplitBtn")?.addEventListener("click", (e) => {
    state.cs2.split50 = !state.cs2.split50;
    document.getElementById("view-replay")?.classList.toggle("split-50", state.cs2.split50);
    e.currentTarget.classList.toggle("ghost-on", state.cs2.split50);
  });
  document.getElementById("cs2AutoSyncChk")?.addEventListener("change", (e) => {
    state.cs2.autoSync = Boolean(e.target.checked);
  });
  document.querySelectorAll("[data-cs2cam]").forEach((btn) => {
    btn.addEventListener("click", () => sendCs2Camera(btn.dataset.cs2cam));
  });
  document.getElementById("cs2ResyncTickBtn")?.addEventListener("click", () => syncCs2Tick(state.replayPlaying));
  document.getElementById("copySteamFlagsBtn")?.addEventListener("click", async (e) => {
    const flags = document.getElementById("cs2FlagsCode")?.textContent?.trim() || "-tools -insecure -netconport 2121 -windowed -w 1280 -h 720";
    try { await navigator.clipboard.writeText(flags); } catch {}
    const btn = e.currentTarget;
    const orig = btn.textContent;
    btn.textContent = "✓ Copiado!";
    setTimeout(() => (btn.textContent = orig), 1400);
  });

  // Checa silenciosamente se o CS2 ja esta aberto na porta 2121 ao abrir a aba Video/POV
  document.querySelectorAll("#replayRightTabs .pill").forEach((btn) => {
    if (btn.dataset.rtab === "video") {
      btn.addEventListener("click", () => checkCs2Status(false));
    }
  });

  // Atalho Espaço para Play/Pause
  window.addEventListener("keydown", (e) => {
    if (state.activeView !== "replay") return;
    if (e.code === "Space" && document.activeElement.tagName !== "INPUT") {
      e.preventDefault();
      if (state.replayPlaying) stopReplay();
      else startReplay();
    }
  });
}

/* ============================================================
   VIEW 3: HEATMAPS (GAUSSIAN KDE ON CANVAS)
   ============================================================ */
function bindHeatmapControls() {
  document.querySelectorAll("#heatModePills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.heatMode = btn.dataset.hmode;
      document.querySelectorAll("#heatModePills .pill").forEach((b) => {
        b.classList.remove("active", "active-danger");
        if (b === btn) b.classList.add(state.heatMode === "deaths" ? "active-danger" : "active");
      });
      await loadHeatmapView();
    });
  });

  bindPlayerRoundsControls();

  document.getElementById("toggleHeatPoints").addEventListener("click", (e) => {
    state.heatShowPoints = !state.heatShowPoints;
    e.target.classList.toggle("active", state.heatShowPoints);
    renderHeatmapCanvas();
  });

  document.getElementById("toggleHeatThermal").addEventListener("click", (e) => {
    state.heatShowThermal = !state.heatShowThermal;
    e.target.classList.toggle("active", state.heatShowThermal);
    renderHeatmapCanvas();
  });
}

async function loadHeatmapView() {
  const isPr = state.heatMode === "player_rounds";
  document.getElementById("playerRoundsControls").hidden = !isPr;
  document.getElementById("heatToggleGroup").style.display = isPr ? "none" : "";
  if (isPr) {
    await loadPlayerRounds();
    return;
  }
  if (state.heatMode === "positions") {
    const q = new URLSearchParams({
      map_name: state.map,
      team: state.team,
      side: state.side,
      buy_filter: state.buyFilter,
      match_id: state.matchId,
      t_min: state.tMin,
      t_max: state.tMax,
      lang: state.lang,
    });
    const res = await fetch(`/api/positions?${q}`);
    state.heatData = await res.json();
    state.heatData.isPositions = true;
  } else {
    const q = new URLSearchParams({
      map_name: state.map,
      team: state.team,
      side: state.side,
      buy_filter: state.buyFilter,
      match_id: state.matchId,
      mode: state.heatMode,
      t_min: state.tMin,
      t_max: state.tMax,
      lang: state.lang,
    });
    const res = await fetch(`/api/kills?${q}`);
    state.heatData = await res.json();
    state.heatData.isPositions = false;
  }
  renderHeatmapSidebar();
  await renderHeatmapCanvas();
}

function renderHeatmapSidebar() {
  const hd = UI_I18N[state.lang] || UI_I18N.pt;
  document.getElementById("heatBarsTitle").textContent = hd.hm_bars_title;
  document.getElementById("heatTableTitle").textContent = hd.hm_table_title;
  document.getElementById("heatEventHead").innerHTML =
    "<tr><th>R</th><th>s</th><th>Callout</th><th>Atacante → Vítima</th><th>Arma</th></tr>";
  const isPos = Boolean(state.heatData?.isPositions);
  const bars = state.heatData?.by_callout || [];
  const nRounds = state.heatData?.rounds_count || 0;

  if (isPos) {
    document.getElementById("heatTotalLabel").textContent =
      `${nRounds} rounds analisados • ${state.tMin}–${state.tMax}s`;
  } else {
    const evs = state.heatData?.events || [];
    document.getElementById("heatTotalLabel").textContent =
      `${evs.length} eventos em ${nRounds} rounds • ${state.tMin}–${state.tMax}s`;
  }

  const maxC = bars[0]?.count || 1;
  document.getElementById("heatCalloutBars").innerHTML = bars.length
    ? bars
        .slice(0, 10)
        .map(
          (b) => `
          <div class="bar-row">
            <div class="bar-row-top">
              <span>${esc(b.callout)}</span>
              <span class="mono">${isPos ? `${b.count}s` : b.count}</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${(b.count / maxC) * 100}%;"></div></div>
          </div>`
        )
        .join("")
    : `<div class="empty-state">Sem eventos nesta janela (${state.tMin}–${state.tMax}s). Tente selecionar "Round Inteiro" no topo.</div>`;

  const tbl = document.getElementById("heatEventTable");
  if (isPos) {
    tbl.innerHTML = `<tr><td colspan="5" class="empty-state">Modo <b>Posicionamento</b>: as barras acima mostram onde o time mais permaneceu somando <b>${nRounds} rounds</b>. Troque para Mortes ou Abates para ver os duelos.</td></tr>`;
    return;
  }

  const evs = state.heatData?.events || [];
  tbl.innerHTML = evs.length
    ? evs
        .map(
          (e) => `
          <tr>
            <td class="mono">${e.round_num}</td>
            <td class="mono">${e.sec}s</td>
            <td><span class="callout-chip">${esc(e.callout)}</span></td>
            <td>
              <span class="${e.attacker_side === "CT" ? "kf-ct" : "kf-t"}">${esc(e.attacker_name)}</span>
              → <span class="${e.victim_side === "CT" ? "kf-ct" : "kf-t"}">${esc(e.victim_name)}</span>
            </td>
            <td class="mono">${esc(e.weapon)}</td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="5" class="empty-state">Nenhum abate entre ${state.tMin}–${state.tMax}s. Clique em "Round Inteiro" no filtro Janela.</td></tr>`;
}

async function renderHeatmapCanvas() {
  const canvas = document.getElementById("heatCanvas");
  const ctx = canvas.getContext("2d");
  const img = await getRadarImage(state.heatData?.radarUrl || currentMapObj().radar_url);
  drawRadarBase(ctx, img, 0.22);

  if (state.heatData?.isPlayerRounds) {
    drawPlayerRounds(ctx);
    return;
  }

  if (state.heatData?.isPositions) {
    const pts = state.heatData?.points || [];
    if (state.heatShowThermal) {
      // Intensidade baixa por ponto para não saturar quando há 2.000+ amostras de presença
      drawGaussianHeatmap(ctx, pts, 24, 0.045);
    }
    return;
  }

  const evs = state.heatData?.events || [];
  if (state.heatShowThermal) {
    drawGaussianHeatmap(ctx, evs, 38, 0.36);
  }
  if (state.heatShowPoints) {
    for (const e of evs) {
      const x = e.cx * SCALE;
      const y = e.cy * SCALE;
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, e.is_first_kill ? 5.5 : 4.2, 0, Math.PI * 2);
      ctx.fillStyle = e.is_first_kill ? "#facc15" : "#f8fafc";
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = "#07090f";
      ctx.stroke();
      ctx.restore();
    }
  }
}

/* ============================================================
   HEATMAPS: JOGADOR POR ROUND (posicao num momento fixo de cada round)
   ============================================================ */
function fmtClock(sec) {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function prKey(r) {
  return `${r.match_id}#${r.round_num}`;
}

function bindPlayerRoundsControls() {
  const slider = document.getElementById("prMoment");
  let timer = null;
  slider.addEventListener("input", () => {
    state.pr.atSec = Number(slider.value);
    document.getElementById("prMomentVal").textContent = fmtClock(state.pr.atSec);
    clearTimeout(timer);
    timer = setTimeout(loadPlayerRounds, 140);
  });

  document.querySelectorAll("#prResultPills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.pr.result = btn.dataset.result;
      document.querySelectorAll("#prResultPills .pill").forEach((b) => {
        b.classList.remove("active", "active-danger");
        if (b === btn) b.classList.add(state.pr.result === "lost" ? "active-danger" : "active");
      });
      await loadPlayerRounds();
    });
  });

  document.getElementById("prToggleTrails").addEventListener("click", (e) => {
    state.pr.trails = !state.pr.trails;
    e.currentTarget.classList.toggle("active", state.pr.trails);
    renderHeatmapCanvas();
  });

  document.getElementById("heatCanvas").addEventListener("click", (e) => {
    if (!state.heatData?.isPlayerRounds) return;
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * CANVAS_PX;
    const my = ((e.clientY - rect.top) / rect.height) * CANVAS_PX;
    let best = null;
    let bestDist = 14;
    for (const r of state.heatData.events || []) {
      const d = Math.hypot(r.cx * SCALE - mx, r.cy * SCALE - my);
      if (d < bestDist) {
        bestDist = d;
        best = r;
      }
    }
    if (best) openPlayerRound(best);
  });
}

async function loadPlayerRounds() {
  const q = new URLSearchParams({
    map_name: state.map,
    team: state.team,
    player: state.pr.player,
    side: state.side,
    buy_filter: state.buyFilter,
    result: state.pr.result,
    match_id: state.matchId,
    at_sec: state.pr.atSec,
    lang: state.lang,
  });
  const res = await fetch(`/api/player-rounds?${q}`);
  const data = await res.json();
  if (state.heatMode !== "player_rounds") return;
  state.pr.player = data.player || "";
  state.pr.hoverKey = null;
  state.heatData = { ...data, events: data.rounds || [], isPlayerRounds: true, isPositions: false };
  renderPlayerRoundsControls();
  renderPlayerRoundsSidebar();
  await renderHeatmapCanvas();
}

function renderPlayerRoundsControls() {
  const d = UI_I18N[state.lang] || UI_I18N.pt;
  const el = document.getElementById("prPlayerPills");
  const players = state.heatData?.players || [];
  el.innerHTML = players
    .map((p) => `<button class="pill ${p === state.pr.player ? "active" : ""}" data-prplayer="${esc(p)}">${esc(p)}</button>`)
    .join("");
  el.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.pr.player = btn.dataset.prplayer;
      await loadPlayerRounds();
    });
  });
  document.getElementById("prMoment").value = state.pr.atSec;
  document.getElementById("prMomentVal").textContent = fmtClock(state.pr.atSec);
  document.getElementById("prHint").textContent = d.pr_hint;
}

function renderPlayerRoundsSidebar() {
  const d = UI_I18N[state.lang] || UI_I18N.pt;
  const rounds = state.heatData?.events || [];
  const alive = rounds.filter((r) => r.alive);
  const bars = state.heatData?.by_callout || [];

  document.getElementById("heatBarsTitle").textContent = `${d.pr_bars_title} (${fmtClock(state.pr.atSec)})`;
  document.getElementById("heatTableTitle").textContent = `${d.pr_table_title} • ${state.pr.player}`;
  document.getElementById("heatTotalLabel").textContent = d.pr_total(rounds.length, alive.length, fmtClock(state.pr.atSec));

  const maxC = bars[0]?.count || 1;
  document.getElementById("heatCalloutBars").innerHTML = bars.length
    ? bars
        .slice(0, 10)
        .map(
          (b) => `
          <div class="bar-row">
            <div class="bar-row-top">
              <span>${esc(b.callout)}</span>
              <span class="mono">${b.count}/${alive.length}</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${(b.count / maxC) * 100}%;"></div></div>
          </div>`
        )
        .join("")
    : `<div class="empty-state">${esc(d.pr_empty)}</div>`;

  document.getElementById("heatEventHead").innerHTML = `<tr>${d.pr_head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr>`;
  const tbl = document.getElementById("heatEventTable");
  tbl.innerHTML = rounds.length
    ? rounds
        .map((r) => {
          const res = r.won ? `<span class="pr-won">${esc(d.pr_won)}</span>` : `<span class="pr-lost">${esc(d.pr_lost)}</span>`;
          const where = r.alive
            ? `<span class="callout-chip">${esc(r.callout)}</span>`
            : `<span class="pr-dead">✕ ${esc(d.pr_dead_at(r.death_sec ?? r.sec, r.killer))}</span>`;
          const buy = (d.pr_buy || {})[r.buy_type] || r.buy_type || "";
          return `
          <tr class="pr-row" data-prkey="${esc(prKey(r))}" title="${esc(d.pr_open)}">
            <td class="mono">${r.round_num}</td>
            <td><span class="${r.side === "CT" ? "kf-ct" : "kf-t"}">${esc(r.side)}</span></td>
            <td>${where}</td>
            <td>${esc(buy)}</td>
            <td>${res}</td>
          </tr>`;
        })
        .join("")
    : `<tr><td colspan="5" class="empty-state">${esc(d.pr_empty)}</td></tr>`;

  tbl.querySelectorAll(".pr-row").forEach((tr) => {
    const r = rounds.find((x) => prKey(x) === tr.dataset.prkey);
    tr.addEventListener("click", () => r && openPlayerRound(r));
    tr.addEventListener("mouseenter", () => {
      state.pr.hoverKey = tr.dataset.prkey;
      renderHeatmapCanvas();
    });
    tr.addEventListener("mouseleave", () => {
      state.pr.hoverKey = null;
      renderHeatmapCanvas();
    });
  });
}

function drawPlayerRounds(ctx) {
  const rounds = state.heatData?.events || [];
  const hover = state.pr.hoverKey;
  const colorOf = (r) => (r.won ? "#22c55e" : "#f43f5e");

  if (state.pr.trails) {
    for (const r of rounds) {
      const pts = r.trail || [];
      if (pts.length < 2) continue;
      const isHover = hover === prKey(r);
      ctx.save();
      ctx.globalAlpha = hover ? (isHover ? 0.95 : 0.08) : 0.3;
      ctx.strokeStyle = colorOf(r);
      ctx.lineWidth = isHover ? 2.6 : 1.5;
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(pts[0][0] * SCALE, pts[0][1] * SCALE);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0] * SCALE, pts[i][1] * SCALE);
      ctx.stroke();
      ctx.restore();
    }
  }

  // Desenha o round em destaque por ultimo para ficar por cima
  const ordered = [...rounds].sort((a, b) => (prKey(a) === hover) - (prKey(b) === hover));
  for (const r of ordered) {
    const x = r.cx * SCALE;
    const y = r.cy * SCALE;
    const isHover = hover === prKey(r);
    ctx.save();
    ctx.globalAlpha = hover && !isHover ? 0.35 : 1;
    if (r.alive) {
      ctx.beginPath();
      ctx.arc(x, y, isHover ? 11 : 9, 0, Math.PI * 2);
      ctx.fillStyle = colorOf(r);
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "#07090f";
      ctx.stroke();
      ctx.fillStyle = "#07090f";
      ctx.font = `700 ${isHover ? 11 : 10}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(r.round_num), x, y + 0.5);
    } else {
      const s = isHover ? 7 : 5.5;
      ctx.strokeStyle = "#07090f";
      ctx.lineWidth = 4.5;
      ctx.beginPath();
      ctx.moveTo(x - s, y - s); ctx.lineTo(x + s, y + s);
      ctx.moveTo(x + s, y - s); ctx.lineTo(x - s, y + s);
      ctx.stroke();
      ctx.strokeStyle = colorOf(r);
      ctx.lineWidth = 2.4;
      ctx.stroke();
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "700 10px Inter, system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(String(r.round_num), x + s + 3, y);
    }
    ctx.restore();
  }
}

function playerRoundTooltip(r) {
  const d = UI_I18N[state.lang] || UI_I18N.pt;
  const status = r.alive ? d.pr_alive(r.health, r.weapon) : d.pr_dead_at(r.death_sec ?? r.sec, r.killer);
  const buy = (d.pr_buy || {})[r.buy_type] || r.buy_type || "";
  return `
    <div style="font-weight:700;margin-bottom:3px;">R${r.round_num} • ${esc(r.callout)}</div>
    <div><span class="${r.side === "CT" ? "kf-ct" : "kf-t"}">${esc(r.side)}</span> • ${esc(buy)} • <span class="${r.won ? "pr-won" : "pr-lost"}">${esc(r.won ? d.pr_won : d.pr_lost)}</span></div>
    <div style="color:#94a3b8;font-size:11px;">${esc(status)}</div>
    <div style="color:#94a3b8;font-size:11px;margin-top:3px;">${esc(d.pr_open)}</div>`;
}

function openPlayerRound(r) {
  // Abre o round no Replay 2D um pouco antes do momento escolhido, com a camera do CS2 no jogador
  const target = r.alive ? state.pr.atSec : (r.death_sec ?? r.sec);
  state.cs2.activePlayer = state.pr.player;
  jumpToClipAction({
    map_name: state.map,
    match_id: r.match_id,
    round_num: r.round_num,
    seek_sec: Math.max(0, target - 3),
    zoom_cx: r.cx,
    zoom_cy: r.cy,
  });
}

/* ============================================================
   VIEW 4: UTILITY LAB
   ============================================================ */
function bindUtilityControls() {
  document.querySelectorAll("#utilTypePills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const t = btn.dataset.utype;
      if (state.utilTypes.has(t)) state.utilTypes.delete(t);
      else state.utilTypes.add(t);
      btn.classList.toggle("active", state.utilTypes.has(t));
      await loadUtilityView();
    });
  });

  document.getElementById("toggleUtilDensity").addEventListener("click", (e) => {
    state.utilShowDensity = !state.utilShowDensity;
    e.target.classList.toggle("active", state.utilShowDensity);
    renderUtilityCanvas();
  });
}

async function loadUtilityView() {
  const q = new URLSearchParams({
    map_name: state.map,
    team: state.team,
    side: state.side,
    buy_filter: state.buyFilter,
    match_id: state.matchId,
    t_min: state.tMin,
    t_max: state.tMax,
    types: Array.from(state.utilTypes).join(","),
    lang: state.lang,
  });
  const res = await fetch(`/api/utility?${q}`);
  state.utilData = await res.json();
  renderUtilitySidebar();
  await renderUtilityCanvas();
}

function renderUtilitySidebar() {
  const evs = state.utilData?.events || [];
  const counts = state.utilData?.counts || {};
  const impact = state.utilData?.impact || { util_dmg: 0, enemies_flashed: 0, enemy_blind_sec: 0, teamflashes: 0 };
  const summary = state.utilData?.summary || [];
  const nRounds = state.utilData?.rounds_count || 0;
  document.getElementById("utilTotalLabel").textContent = `${evs.length} granadas • ${nRounds} rounds • ${state.tMin}–${state.tMax}s`;

  document.getElementById("utilImpactGrid").innerHTML = [
    { label: "Dano HE/Molo", val: `${impact.util_dmg} HP`, color: "#f97316" },
    { label: "Inimigos Cegos", val: `${impact.enemies_flashed}`, color: "#10b981" },
    { label: "Teamflashes", val: `${impact.teamflashes}`, color: impact.teamflashes >= 4 ? "#f43f5e" : "#94a3b8" },
  ]
    .map(
      (c) => `
      <div class="kpi-card" style="padding:10px 11px;">
        <div class="kpi-top" style="margin-bottom:3px;">
          <span class="kpi-label" style="font-size:10px;">${c.label}</span>
          <span class="kpi-dot" style="background:${c.color};"></span>
        </div>
        <div class="kpi-val" style="font-size:17px;">${c.val}</div>
      </div>`
    )
    .join("");

  const types = ["smoke", "molotov", "flashbang", "he"];
  document.getElementById("utilCountsGrid").innerHTML = types
    .map((t) => {
      const st = NADE_STYLE[t];
      return `
        <div class="kpi-card" style="padding:11px 13px;">
          <div class="kpi-top" style="margin-bottom:4px;">
            <span class="kpi-label">${st.label}</span>
            <span class="kpi-dot" style="background:${st.color};"></span>
          </div>
          <div class="kpi-val" style="font-size:20px;">${counts[t] || 0}</div>
        </div>`;
    })
    .join("");

  document.getElementById("utilSummaryTable").innerHTML = summary.length
    ? summary
        .map((r) => {
          const st = NADE_STYLE[r.grenade_type] || { label: r.grenade_type, color: "#38bdf8" };
          return `
            <tr>
              <td><strong>${esc(r.callout)}</strong></td>
              <td><span class="nade-dot" style="background:${st.color};"></span>${esc(st.label)}</td>
              <td class="mono">${r.qtd}</td>
              <td class="mono">${r.avg_sec}s</td>
              <td style="font-size:11px;color:var(--text-secondary);">${esc(r.players)}</td>
            </tr>`;
        })
        .join("")
    : `<tr><td colspan="5" class="empty-state">Nenhuma granada nesta janela.</td></tr>`;
}

async function renderUtilityCanvas() {
  const canvas = document.getElementById("utilCanvas");
  const ctx = canvas.getContext("2d");
  const img = await getRadarImage(state.utilData?.radarUrl || currentMapObj().radar_url);
  drawRadarBase(ctx, img, 0.22);

  const evs = state.utilData?.events || [];
  if (state.utilShowDensity) {
    drawGaussianHeatmap(ctx, evs, 32, 0.26);
  }
  for (const g of evs) {
    const x = g.cx * SCALE;
    const y = g.cy * SCALE;
    const st = NADE_STYLE[g.grenade_type] || { color: "#38bdf8", fill: "rgba(56,189,248,0.4)" };
    ctx.save();
    if (g.grenade_type === "smoke" || g.grenade_type === "molotov") {
      ctx.beginPath();
      ctx.arc(x, y, g.grenade_type === "smoke" ? 13 : 11, 0, Math.PI * 2);
      ctx.fillStyle = st.fill;
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(x, y, 4.6, 0, Math.PI * 2);
    ctx.fillStyle = st.color;
    ctx.fill();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = "#07090f";
    ctx.stroke();
    ctx.restore();
  }
}

/* ============================================================
   CANVAS HOVER TOOLTIPS (COACH, HEATMAP, UTILITY)
   ============================================================ */
function attachPointTooltip(canvasId, tooltipId, getItems, radiusPx, formatHtml, onHoverChange = null) {
  const canvas = document.getElementById(canvasId);
  const tip = document.getElementById(tooltipId);

  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * CANVAS_PX;
    const my = ((e.clientY - rect.top) / rect.height) * CANVAS_PX;

    let best = null;
    let bestDist = radiusPx;
    for (const item of getItems()) {
      const d = Math.hypot(item.cx * SCALE - mx, item.cy * SCALE - my);
      if (d < bestDist) {
        bestDist = d;
        best = item;
      }
    }

    if (best) {
      tip.innerHTML = formatHtml(best);
      tip.style.display = "block";
      const left = Math.min(rect.width - 245, Math.max(10, e.clientX - rect.left + 14));
      const top = Math.min(rect.height - 120, Math.max(10, e.clientY - rect.top - 10));
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
      canvas.style.cursor = "pointer";
      if (onHoverChange) onHoverChange(best);
    } else {
      tip.style.display = "none";
      canvas.style.cursor = "default";
      if (onHoverChange) onHoverChange(null);
    }
  });

  canvas.addEventListener("mouseleave", () => {
    tip.style.display = "none";
    if (onHoverChange) onHoverChange(null);
  });
}

function bindCanvasTooltips() {
  attachPointTooltip(
    "coachCanvas",
    "coachTooltip",
    () => state.coachData?.callouts || [],
    28,
    (c) => `
      <div style="font-weight:700;font-size:13px;margin-bottom:4px;">${esc(c.callout)}</div>
      <div>Duelos: <b class="mono">${c.total_duels}</b> (K: ${c.kills} / D: ${c.deaths})</div>
      <div>Duel WR: <b class="mono">${c.duel_win_rate_pct}%</b> • Round WR: <b class="mono">${c.round_win_rate_pct}%</b></div>
      <div>1st Deaths: <b class="mono">${c.first_deaths}</b> • Sem Trade: <b class="mono">${c.untraded_deaths}</b></div>
      <div style="color:#94a3b8;margin-top:4px;font-size:11px;">Tempo médio: ${c.avg_sec}s • ${esc(c.players)}</div>`,
    (hit) => {
      const name = hit ? hit.callout : null;
      if (state.hoveredCallout !== name) {
        state.hoveredCallout = name;
        renderCoachRadar();
      }
    }
  );

  attachPointTooltip(
    "heatCanvas",
    "heatTooltip",
    () => state.heatData?.events || [],
    14,
    (e) => state.heatData?.isPlayerRounds ? playerRoundTooltip(e) : `
      <div style="font-weight:700;margin-bottom:3px;">R${e.round_num} (${e.sec}s) • ${esc(e.callout)}</div>
      <div><span class="${e.attacker_side === "CT" ? "kf-ct" : "kf-t"}">${esc(e.attacker_name)}</span> → <span class="${e.victim_side === "CT" ? "kf-ct" : "kf-t"}">${esc(e.victim_name)}</span></div>
      <div style="color:#94a3b8;font-size:11px;">Arma: ${esc(e.weapon)}${e.is_headshot ? " • Headshot 🎯" : ""}${e.is_first_kill ? " • First Kill" : ""}</div>`,
    (hit) => {
      if (!state.heatData?.isPlayerRounds) return;
      const key = hit ? prKey(hit) : null;
      if (state.pr.hoverKey !== key) {
        state.pr.hoverKey = key;
        renderHeatmapCanvas();
      }
    }
  );

  attachPointTooltip(
    "utilCanvas",
    "utilTooltip",
    () => state.utilData?.events || [],
    14,
    (g) => `
      <div style="font-weight:700;margin-bottom:3px;">${esc((NADE_STYLE[g.grenade_type] || {}).label || g.grenade_type)} • ${esc(g.callout)}</div>
      <div>R${g.round_num} (${g.sec}s) • ${esc(g.thrower_name)} (${esc(g.thrower_side)})</div>`
  );
}

/* ============================================================
   COPILOT DRAWER (PRESENTE: O PROFESSOR & MODO BAD FALLEN)
   ============================================================ */
function renderSimpleMarkdown(md) {
  const lines = md.split("\n");
  let htmlOut = "";
  let inList = false;
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      if (inList) { htmlOut += "</ul>"; inList = false; }
      continue;
    }
    const fmt = esc(line)
      .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
    if (line.startsWith("- ")) {
      if (!inList) { htmlOut += "<ul>"; inList = true; }
      htmlOut += `<li>${fmt.slice(2)}</li>`;
    } else {
      if (inList) { htmlOut += "</ul>"; inList = false; }
      htmlOut += `<p style="margin-bottom:6px;">${fmt}</p>`;
    }
  }
  if (inList) htmlOut += "</ul>";
  return htmlOut;
}

async function jumpToClipAction(action) {
  // 1. Troca para a aba 2D Replay
  state.activeView = "replay";
  document.querySelectorAll("#navTabs .nav-tab").forEach((b) =>
    b.classList.toggle("active", b.dataset.view === "replay")
  );
  document.querySelectorAll(".view-panel").forEach((p) =>
    p.classList.toggle("active", p.id === "view-replay")
  );

  // 2. Garante que os rounds do mapa estão carregados e seleciona o round exato
  if (!state.rounds.length || state.map !== action.map_name) {
    state.map = action.map_name;
    renderMapPills();
    renderTeamPills();
    const res = await fetch(`/api/rounds?map_name=${encodeURIComponent(state.map)}`);
    const d = await res.json();
    state.rounds = d.rounds || [];
  }
  const rIdx = state.rounds.findIndex(
    (r) => r.match_id === action.match_id && Number(r.round_num) === Number(action.round_num)
  );
  await selectReplayRound(rIdx >= 0 ? rIdx : 0);

  // 3. Posiciona no seek_sec (t - 3s) e aplica zoom automático centrado no callout
  state.replayTime = action.seek_sec || 0;
  if (action.zoom_cx !== null && action.zoom_cy !== null) {
    const zScale = 2.15;
    const px = action.zoom_cx * SCALE;
    const py = action.zoom_cy * SCALE;
    state.zoom.scale = zScale;
    state.zoom.tx = CANVAS_PX / 2 - px * zScale;
    state.zoom.ty = CANVAS_PX / 2 - py * zScale;
  }
  renderReplayFrame();
  // O selectReplayRound levou o CS2 ao inicio do round; aqui ele pula para o momento do lance
  startReplay({ seekCs2: true });
}

async function sendCopilotQuestion(question) {
  const q = question.trim();
  if (!q) return;

  const list = document.getElementById("copilotMessages");
  list.insertAdjacentHTML("beforeend", `<div class="msg msg-user">${esc(q)}</div>`);
  const isBadInit = state.copilotPersona === "bad_fallen";
  const avSrc = isBadInit ? "/static/assets/avatar-bad-fallen.webp?v=3" : "/static/assets/avatar-professor.webp?v=3";
  const loaderId = `loader_${Date.now()}`;
  list.insertAdjacentHTML(
    "beforeend",
    `<div class="msg-ai-wrap">
       <img class="msg-avatar ${isBadInit ? "bad" : ""}" src="${avSrc}" alt="AI" />
       <div class="msg msg-ai ${isBadInit ? "bad" : ""}" style="flex:1;" id="${loaderId}">Analisando a partida...</div>
     </div>`
  );
  list.scrollTop = list.scrollHeight;

  try {
    const res = await fetch("/api/copilot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: q,
        map_name: state.map,
        team: state.team,
        side: state.side,
        buy_filter: state.buyFilter,
        match_id: state.matchId,
        t_min: state.tMin,
        t_max: state.tMax,
        persona: state.copilotPersona,
        lang: state.lang,
      }),
    });
    const data = await res.json();
    const el = document.getElementById(loaderId);
    if (!el) return;

    if (data.persona === "bad_fallen") el.classList.add("bad");

    let clipsHtml = "";
    if (data.ui_actions && data.ui_actions.length) {
      clipsHtml = `<div class="action-clips">${data.ui_actions
        .map((a, idx) => `<button class="clip-btn" data-aidx="${idx}">${esc(a.label)}</button>`)
        .join("")}</div>`;
    }

    const detailsHtml = data.details_md
      ? `<details class="msg-details">
           <summary>Ver detalhes da análise</summary>
           <div class="msg-details-body">
             ${renderSimpleMarkdown(data.details_md)}
           </div>
         </details>`
      : "";

    el.innerHTML = `${renderSimpleMarkdown(data.answer_md)}${clipsHtml}${detailsHtml}`;

    el.querySelectorAll(".clip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = data.ui_actions[Number(btn.dataset.aidx)];
        if (act) jumpToClipAction(act);
      });
    });
  } catch (err) {
    const el = document.getElementById(loaderId);
    if (el) el.textContent = `Erro ao consultar o Copiloto: ${err}`;
  }
  list.scrollTop = list.scrollHeight;
}

function bindCopilotDrawer() {
  const drawer = document.getElementById("copilotDrawer");
  document.getElementById("openCopilotBtn").addEventListener("click", () => {
    drawer.classList.toggle("open");
  });
  document.getElementById("closeCopilotBtn").addEventListener("click", () => {
    drawer.classList.remove("open");
  });

  document.querySelectorAll("#drawerPersonaPills .pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      syncPersonaTheme(btn.dataset.persona);
      await refreshActiveView();
    });
  });

  document.querySelectorAll("#quickPrompts .prompt-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      sendCopilotQuestion(btn.dataset.q);
    });
  });

  document.getElementById("copilotForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("copilotInput");
    const val = input.value;
    input.value = "";
    sendCopilotQuestion(val);
  });
}

init();
