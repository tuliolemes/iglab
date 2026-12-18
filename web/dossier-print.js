/* IGLab — A4 Landscape Scouting Sheet Renderer (330 DPI Offscreen Canvas -> PNG) */

const params = new URLSearchParams(window.location.search);
const sheetState = {
  map_name: params.get("map_name") || "de_inferno",
  team: params.get("team") || "FURIA",
  side: params.get("side") || "Todos",
  buy_filter: params.get("buy_filter") || "Todos",
  match_id: params.get("match_id") || "all",
  perspective: params.get("perspective") || "meu_time",
  lang: params.get("lang") || "pt",
  theme: params.get("theme") || "dark",
};

const PRINT_I18N = {
  pt: {
    rulesTitle: "3 Regras do Jogo",
    rulesSub: "Calls diretas de vestiario",
    radarTitle: "Radar Tatico (Default 20s + Granadas 0-35s)",
    radarSub: "CT vs TR lado a lado",
    ctRadar: "DEFAULT CT (20s)",
    tRadar: "DEFAULT TR (20s)",
    targetsTitle: "Alvos Chave",
    targetsSub: "Quem cacar vs respeitar",
    rosterTitle: "Raio-X do Quinteto",
    rosterSub: "ADR real, abertura e granadas",
    printBtn: "🖨️ Salvar PDF / Imprimir (A4 Paisagem)",
    footerConf: "CONFIDENCIAL • PREPARACAO DE PARTIDA",
    cols: ["Jogador", "Zona", "ADR", "FK-FD", "S/Trade", "Granada/R", "Flashes"],
    gunWr: "Gun Rounds WR",
    pistolWr: "Pistol WR",
    manAdv: "5v4 vs 4v5",
    sitesSplit: "Divisao de Bombsites (Site A vs Site B)",
    huntEnemy: "🎯 CACAR ABERTURA",
    huntOwn: "⚠️ DAR SUPORTE",
    respectEnemy: "🔥 RESPEITAR (EVITAR SECO)",
    respectOwn: "⭐ PILAR DO TIME",
    coachPill: "O PROFESSOR • COACH",
    antiPill: "BAD FALLEN • ANTI-STRAT",
  },
  en: {
    rulesTitle: "3 Game Rules",
    rulesSub: "Actionable match calls",
    radarTitle: "Tactical Radar (20s Default + 0-35s Utility)",
    radarSub: "CT vs T side by side",
    ctRadar: "CT DEFAULT (20s)",
    tRadar: "T DEFAULT (20s)",
    targetsTitle: "Key Targets",
    targetsSub: "Who to hunt vs respect",
    rosterTitle: "Roster Breakdown",
    rosterSub: "Effective ADR, opening diff & utility impact",
    printBtn: "🖨️ Save PDF / Print (A4 Landscape)",
    footerConf: "CONFIDENTIAL • MATCH PREP SHEET",
    cols: ["Player", "Zone", "ADR", "FK-FD", "Untraded", "Util/R", "Flashes"],
    gunWr: "Gun Rounds WR",
    pistolWr: "Pistol WR",
    manAdv: "5v4 vs 4v5",
    sitesSplit: "Bombsite Split (Site A vs Site B)",
    huntEnemy: "🎯 HUNT OPENING",
    huntOwn: "⚠️ NEEDS SUPPORT",
    respectEnemy: "🔥 RESPECT (NO DRY PEEKS)",
    respectOwn: "⭐ CORE PILLAR",
    coachPill: "O PROFESSOR • COACH",
    antiPill: "BAD FALLEN • ANTI-STRAT",
  },
};

function esc(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function loadImage(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

function renderMiniRadarToDataUrl(radarImg, zones, nades, fds, sideColor) {
  const SIZE = 1024;
  const c = document.createElement("canvas");
  c.width = SIZE;
  c.height = SIZE;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#06080d";
  ctx.fillRect(0, 0, SIZE, SIZE);
  if (radarImg) {
    ctx.drawImage(radarImg, 0, 0, SIZE, SIZE);
    ctx.fillStyle = "rgba(6, 9, 15, 0.24)";
    ctx.fillRect(0, 0, SIZE, SIZE);
  }

  // 1. Bolhas de presença aos 20s
  for (const z of zones || []) {
    const x = z.cx;
    const y = z.cy;
    const r = Math.min(54, Math.max(24, 18 + z.avg_players * 17));
    const grad = ctx.createRadialGradient(x, y, 4, x, y, r * 1.9);
    grad.addColorStop(0, `${sideColor}77`);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, r * 1.9, 0, Math.PI * 2);
    ctx.fill();

    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = `${sideColor}dd`;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    ctx.font = "700 22px JetBrains Mono, monospace";
    ctx.fillStyle = "#050810";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(z.avg_players.toFixed(1), x, y);

    ctx.font = "700 20px Inter, sans-serif";
    ctx.lineWidth = 6;
    ctx.strokeStyle = "rgba(5, 8, 16, 0.94)";
    ctx.strokeText(z.callout, x, y - r - 14);
    ctx.fillStyle = "#f8fafc";
    ctx.fillText(z.callout, x, y - r - 14);
  }

  // 2. Top Granadas (0-35s) com timestamp
  const nColors = { smoke: "#cbd5e1", molotov: "#f97316", he: "#ef4444" };
  for (const n of nades || []) {
    const x = n.cx;
    const y = n.cy;
    const col = nColors[n.grenade_type] || "#cbd5e1";
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, 14, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#050810";
    ctx.stroke();

    ctx.font = "700 17px JetBrains Mono, monospace";
    ctx.lineWidth = 5;
    ctx.strokeStyle = "rgba(5, 8, 16, 0.95)";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.strokeText(`${Math.round(n.avg_sec)}s`, x + 18, y);
    ctx.fillStyle = col;
    ctx.fillText(`${Math.round(n.avg_sec)}s`, x + 18, y);
    ctx.restore();
  }

  // 3. First Deaths (✕ vermelho)
  for (const fd of fds || []) {
    const x = fd.cx;
    const y = fd.cy;
    const r = 11;
    ctx.save();
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 5;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x - r, y - r);
    ctx.lineTo(x + r, y + r);
    ctx.moveTo(x + r, y - r);
    ctx.lineTo(x - r, y + r);
    ctx.stroke();
    ctx.restore();
  }

  return c.toDataURL("image/png");
}

function applyToolbarState() {
  document.body.classList.toggle("theme-light", sheetState.theme === "light");
  document.querySelectorAll("#themeToggle .tb-pill").forEach((b) =>
    b.classList.toggle("active", b.dataset.theme === sheetState.theme)
  );
  document.querySelectorAll("#modeToggle .tb-pill").forEach((b) => {
    b.classList.remove("active", "active-danger");
    if (b.dataset.persp === sheetState.perspective) {
      b.classList.add(sheetState.perspective === "adversario" ? "active-danger" : "active");
    }
  });
  document.querySelectorAll("#langToggle .tb-pill").forEach((b) =>
    b.classList.toggle("active", b.dataset.lang === sheetState.lang)
  );
}

async function renderSheet() {
  applyToolbarState();
  const t = PRINT_I18N[sheetState.lang] || PRINT_I18N.pt;

  document.getElementById("printNowBtn").textContent = t.printBtn;
  document.getElementById("lblRulesTitle").textContent = t.rulesTitle;
  document.getElementById("lblRulesSub").textContent = t.rulesSub;
  document.getElementById("lblRadarTitle").textContent = t.radarTitle;
  document.getElementById("lblRadarSub").textContent = t.radarSub;
  document.getElementById("lblCtRadar").textContent = t.ctRadar;
  document.getElementById("lblTRadar").textContent = t.tRadar;
  document.getElementById("lblTargetsTitle").textContent = t.targetsTitle;
  document.getElementById("lblTargetsSub").textContent = t.targetsSub;
  document.getElementById("lblRosterTitle").textContent = t.rosterTitle;
  document.getElementById("lblRosterSub").textContent = t.rosterSub;
  document.getElementById("shFooterConf").textContent = t.footerConf;

  const q = new URLSearchParams({
    map_name: sheetState.map_name,
    team: sheetState.team,
    side: sheetState.side,
    buy_filter: sheetState.buy_filter,
    perspective: sheetState.perspective,
    match_id: sheetState.match_id,
    lang: sheetState.lang,
  });
  const res = await fetch(`/api/dossier?${q}`);
  const d = await res.json();
  const s = d.summary;
  const mapUpper = (s.map_name || "").replace("de_", "").toUpperCase();
  const isEnemy = sheetState.perspective === "adversario";

  // Header
  document.getElementById("shTitle").textContent = `${s.team} | ${mapUpper}`;
  document.getElementById("shSub").textContent = `${s.match_scope} | ${s.rounds_played} rounds`;
  document.getElementById("shBadges").innerHTML = `
    <span class="sh-pill ${isEnemy ? "danger" : "ct"}">${isEnemy ? t.antiPill : t.coachPill}</span>
    <span class="sh-pill">${esc(s.buy_filter === "Todos" ? (sheetState.lang === "en" ? "ALL ROUNDS" : "TODOS OS ROUNDS") : s.buy_filter.toUpperCase())}</span>
    <span class="sh-pill">WR ${s.overall_wr}%</span>
  `;

  // Macro Strip + Visual Site A vs Site B Split Bar
  const totalP = Math.max(1, (s.site_a_plants || 0) + (s.site_b_plants || 0));
  const pctA = Math.round(((s.site_a_plants || 0) / totalP) * 100);
  const pctB = 100 - pctA;

  document.getElementById("shKpis").innerHTML = `
    <div class="kpi-box">
      <div class="kpi-k">${t.gunWr}</div>
      <div class="kpi-v">${s.gun_wr !== null ? `${s.gun_wr}%` : "N/A"}</div>
      <div class="kpi-s">${s.gun_rounds} full buy rounds</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-k">${t.pistolWr}</div>
      <div class="kpi-v">${s.pistol_wr !== null ? `${s.pistol_wr}%` : "N/A"}</div>
      <div class="kpi-s">${s.pistol_rounds} pistol rounds</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-k">${t.manAdv}</div>
      <div class="kpi-v">${s.conv_5v4}% / ${s.conv_4v5}%</div>
      <div class="kpi-s">Util: ${s.util_dmg_per_round} HP/R | ${s.enemies_flashed} flashes</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-k">${t.sitesSplit}</div>
      <div style="display:flex;justify-content:space-between;font-family:'JetBrains Mono',monospace;font-size:8.5pt;font-weight:700;">
        <span style="color:var(--ct);">SITE A: ${pctA}% (${s.site_a_plants}x, ${s.site_a_wr ?? 0}% WR)</span>
        <span style="color:var(--t);">SITE B: ${pctB}% (${s.site_b_plants}x, ${s.site_b_wr ?? 0}% WR)</span>
      </div>
      <div class="split-bar">
        <div class="split-a" style="width:${pctA}%;"></div>
        <div class="split-b" style="width:${pctB}%;"></div>
      </div>
      <div class="kpi-s">Plants: ${s.plants} | Avg plant: ${s.avg_plant_sec ?? "N/A"}s</div>
    </div>
  `;

  // 3 Regras do Jogo
  document.getElementById("shRules").innerHTML = (d.conditional_rules || [])
    .slice(0, 3)
    .map(
      (r, i) => `
      <div class="rule-item ${r.tone || ""}">
        <div class="rule-top">
          <span class="rule-num">0${i + 1}</span>
          <span class="rule-cond">${esc(r.condition)}</span>
        </div>
        <div class="rule-res">${esc(r.result)}</div>
        <div class="rule-call">CALL: ${esc(r.call || r.result)}</div>
      </div>`
    )
    .join("");

  // 2 High-DPI Mini-Radars (1024x1024 Canvas -> PNG <img>)
  const rd = d.radar_data || {};
  const radarImg = await loadImage(rd.radar_url);
  document.getElementById("ctRadarImg").src = renderMiniRadarToDataUrl(
    radarImg,
    rd.ct_default_zones,
    rd.ct_nades,
    rd.ct_first_deaths,
    "#38bdf8"
  );
  document.getElementById("tRadarImg").src = renderMiniRadarToDataUrl(
    radarImg,
    rd.t_default_zones,
    rd.t_nades,
    rd.t_first_deaths,
    "#f59e0b"
  );

  const fmtTop2 = (zones) => (zones || []).slice(0, 2).map((z) => `${z.callout} (${z.avg_players.toFixed(1)})`).join(" | ");
  document.getElementById("ctSetupSummary").textContent = fmtTop2(rd.ct_default_zones);
  document.getElementById("tSetupSummary").textContent = fmtTop2(rd.t_default_zones);

  // Alvos Chave
  const mvp = d.mvp_threat;
  const exp = d.most_exposed;
  document.getElementById("shTargets").innerHTML =
    mvp && exp
      ? `
      <div class="target-card hunt">
        <div class="tc-tag" style="color:var(--danger);">${isEnemy ? t.huntEnemy : t.huntOwn}</div>
        <div class="tc-main">
          <span class="tc-name">${esc(exp.player_name)}</span>
          <span class="tc-zone">${esc(exp.main_callout || "Mid")}</span>
        </div>
        <div class="tc-stats"><b>${exp.untraded}</b> untraded | <b>${exp.fd}</b> first deaths | ADR ${exp.adr}</div>
      </div>
      <div class="target-card">
        <div class="tc-tag" style="color:var(--good);">${isEnemy ? t.respectEnemy : t.respectOwn}</div>
        <div class="tc-main">
          <span class="tc-name">${esc(mvp.player_name)}</span>
          <span class="tc-zone">${esc(mvp.main_callout || "Mid")}</span>
        </div>
        <div class="tc-stats">ADR <b>${mvp.adr}</b> | K/D <b>${mvp.kd}</b> | ${mvp.fk} FK / ${mvp.fd} FD</div>
      </div>`
      : "";

  // Compact 7-Column Roster Table (max 5 rows)
  document.getElementById("shRosterHead").innerHTML = t.cols.map((c) => `<th>${esc(c)}</th>`).join("");
  const maxAdr = Math.max(100, ...(d.roster || []).map((p) => p.adr || 0));
  document.getElementById("shRosterBody").innerHTML = (d.roster || [])
    .slice(0, 5)
    .map((p) => {
      const diffTxt = p.opening_diff > 0 ? `+${p.opening_diff}` : `${p.opening_diff}`;
      const diffCls = p.opening_diff > 0 ? "c-good" : p.opening_diff < 0 ? "c-danger" : "";
      const adrPct = Math.min(100, Math.round((p.adr / maxAdr) * 100));
      const tfBadge = p.teamflashes >= 3 ? `<span class="tf-warn">⚠${p.teamflashes} TF</span>` : "";
      return `
        <tr>
          <td><strong>${esc(p.player_name)}</strong></td>
          <td><span class="zone-pill">${esc(p.main_callout || "Mid")}</span></td>
          <td class="mono adr-cell">
            <span class="adr-bar-bg" style="width:${adrPct}%;"></span>
            <span class="adr-val">${p.adr.toFixed(1)}</span>
          </td>
          <td class="mono ${diffCls}">${diffTxt}</td>
          <td class="mono ${p.untraded >= 6 ? "c-danger" : ""}">${p.untraded}</td>
          <td class="mono">${p.ud_r.toFixed(1)} HP</td>
          <td class="mono">${p.enemies_flashed} (${p.enemy_blind_sec}s)${tfBadge}</td>
        </tr>`;
    })
    .join("");

  const now = new Date();
  document.getElementById("shFooterMeta").textContent =
    `${s.team} | ${mapUpper} | ${now.toLocaleDateString(sheetState.lang === "en" ? "en-US" : "pt-BR")}`;
}

// Toolbar bindings
document.querySelectorAll("#themeToggle .tb-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    sheetState.theme = btn.dataset.theme;
    applyToolbarState();
  });
});

document.querySelectorAll("#modeToggle .tb-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    sheetState.perspective = btn.dataset.persp;
    renderSheet();
  });
});

document.querySelectorAll("#langToggle .tb-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    sheetState.lang = btn.dataset.lang;
    renderSheet();
  });
});

document.getElementById("printNowBtn").addEventListener("click", async () => {
  if (document.fonts && document.fonts.ready) await document.fonts.ready;
  window.print();
});

renderSheet();
