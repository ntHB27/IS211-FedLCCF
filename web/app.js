/* CineFed — Fed-LCCF movie recommendation web client (vanilla JS). */
(() => {
  "use strict";

  // ------------------------------------------------------------------ config
  const STORAGE_KEY = "cinefed-config";
  const servedByServer = location.protocol.startsWith("http") && location.pathname.startsWith("/web");
  const DEFAULTS = {
    server: servedByServer ? location.origin : "http://127.0.0.1:8000",
    store: "http://127.0.0.1:900{id}",
  };
  const CINEMAS = [
    { id: 1, name: "Rạp 1", share: 45, note: "Chi nhánh lớn nhất" },
    { id: 2, name: "Rạp 2", share: 30, note: "Chi nhánh trung bình" },
    { id: 3, name: "Rạp 3", share: 18, note: "Chi nhánh nhỏ" },
    { id: 4, name: "Rạp 4", share: 7, note: "Cold-start · rất ít dữ liệu" },
  ];

  const loadConfig = () => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? { ...DEFAULTS, ...JSON.parse(raw) } : { ...DEFAULTS };
    } catch { return { ...DEFAULTS }; }
  };
  const saveConfig = (cfg) => { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg)); } catch { /* ignore */ } };
  let config = loadConfig();
  const trimUrl = (u) => (u || "").trim().replace(/\/+$/, "");
  const serverUrl = (path) => trimUrl(config.server) + path;
  const storeUrl = (id, path) => trimUrl(config.store.replace("{id}", id)) + path;

  // ------------------------------------------------------------------ helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "style") node.style.cssText = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) if (c != null && c !== false) node.append(c.nodeType ? c : document.createTextNode(String(c)));
    return node;
  };
  const hash = (s) => { let h = 2166136261; for (const ch of s) { h ^= ch.codePointAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };
  const fmt = (n) => Number(n).toLocaleString("vi-VN");

  // ------------------------------------------------------------------ API + inspector
  const inspector = { root: $("#inspector"), toggle: $("#inspector-toggle"), last: $("#inspector-last"), meta: $("#inspector-meta"), json: $("#inspector-json") };
  inspector.toggle.addEventListener("click", () => inspector.root.classList.toggle("open"));
  $("#inspector-close").addEventListener("click", () => inspector.root.classList.remove("open"));

  async function api(url) {
    const t0 = performance.now();
    let res, body, ok = false;
    try {
      res = await fetch(url, { headers: { Accept: "application/json" } });
      body = await res.json().catch(() => null);
      ok = res.ok;
    } catch (err) {
      body = { error: String(err) };
    }
    const ms = Math.round(performance.now() - t0);
    const status = res ? res.status : "ERR";
    inspector.toggle.classList.toggle("ok", ok);
    inspector.toggle.classList.toggle("err", !ok);
    inspector.last.textContent = `GET ${new URL(url).pathname} · ${status} · ${ms}ms`;
    inspector.meta.textContent = `GET ${url}\nstatus ${status} · ${ms} ms`;
    inspector.json.textContent = JSON.stringify(body, null, 2)?.slice(0, 20000) ?? "";
    if (!ok) {
      const detail = body && (body.detail || body.error);
      const e = new Error(detail || `HTTP ${status}`);
      e.status = status; e.url = url;
      throw e;
    }
    return { data: body, ms, url };
  }

  const errorBox = (err, hint) =>
    el("div", { class: "error-box" },
      el("b", {}, "Không gọi được API. "), err.message,
      el("br"), el("small", {}, "URL: ", el("code", {}, err.url || "")),
      hint ? [el("br"), el("small", {}, hint)] : null);

  const skeletons = (n = 8) => el("div", { class: "grid" }, Array.from({ length: n }, () => el("div", { class: "skeleton" })));

  // ------------------------------------------------------------------ movie card
  function poster(movie) {
    const light = 20 + (hash(movie.title || "") % 8);
    const p = el("div", { class: "poster", style: `background: linear-gradient(180deg, hsl(225 12% ${light + 6}%), hsl(225 14% ${light - 6}%));` },
      el("span", { class: "poster-title" }, movie.title),
      el("span", { class: "poster-year" }, movie.year || ""));
    return p;
  }

  function card(movie, opts = {}) {
    const meta = [];
    if (opts.score != null) meta.push(el("span", { class: "score" }, "★ ", opts.score.toFixed(1)));
    if (opts.rating != null) meta.push(el("span", { class: "score" }, "★".repeat(Math.round(opts.rating))));
    if (opts.showCommunity && movie.community != null && movie.community >= 0) meta.push(el("span", { class: "tag" }, `Cụm ${movie.community}`));
    (movie.genres || []).slice(0, opts.genres ?? 2).forEach((g) => meta.push(el("span", { class: "tag" }, g)));
    const node = el("article", { class: "card", title: `${movie.title}${movie.year ? ` (${movie.year})` : ""}` },
      opts.rank ? el("span", { class: "rank" }, `#${opts.rank}`) : null,
      poster(movie),
      el("div", { class: "card-body" },
        el("h4", { class: "card-title" }, movie.title),
        el("div", { class: "card-meta" }, meta),
        opts.similarity != null ? el("div", { class: "simbar", title: `cosine ${opts.similarity}` }, el("span", { style: `width:${Math.max(4, opts.similarity * 100)}%` })) : null));
    if (opts.onClick !== false) node.addEventListener("click", () => openSimilar(movie));
    return node;
  }

  // ------------------------------------------------------------------ tabs
  const views = ["for-you", "similar", "communities", "new-user", "how"];
  const loaded = new Set();
  function showTab(name, push = true) {
    if (!views.includes(name)) name = "for-you";
    document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
    if (push) history.replaceState(null, "", `#${name}`);
    if (!loaded.has(name)) { loaded.add(name); loaders[name]?.(); }
  }
  document.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", (e) => { e.preventDefault(); showTab(b.dataset.tab); }));

  // ------------------------------------------------------------------ server status
  async function refreshStatus() {
    const pill = $("#server-status");
    try {
      const { data } = await api(serverUrl("/api/v1/model/info"));
      pill.className = "status-pill ok";
      pill.lastElementChild.textContent = data.trained ? `Cloud · round ${data.round} · phase ${data.phase}` : "Cloud · chưa huấn luyện";
      $("#stat-round").textContent = data.trained ? data.round : "0";
      $("#stat-comms").textContent = data.num_communities || "–";
      $("#stat-items").textContent = fmt(data.num_items);
    } catch {
      pill.className = "status-pill err";
      pill.lastElementChild.textContent = "Không kết nối được cloud";
    }
  }

  // ------------------------------------------------------------------ FOR YOU
  const forYou = { cinema: null, user: null, users: [] };

  function renderCinemas(infoById = {}) {
    const wrap = $("#cinemas");
    wrap.replaceChildren(...CINEMAS.map((c) => {
      const info = infoById[c.id];
      return el("button", { class: `cinema${forYou.cinema === c.id ? " active" : ""}`, onclick: () => selectCinema(c.id) },
        info === null ? el("span", { class: "badge-off" }, "● offline") : null,
        el("h3", {}, c.name),
        el("div", { class: "cin-sub" }, c.note),
        el("div", { class: "share" }, el("span", { style: `width:${c.share * 2}%` })),
        el("div", { class: "cin-foot" },
          el("span", {}, `${c.share}% dữ liệu`),
          el("span", {}, info ? `${fmt(info.num_customers)} khách` : "")));
    }));
  }

  async function loadCinemas() {
    const infoById = {};
    renderCinemas(infoById);
    await Promise.all(CINEMAS.map(async (c) => {
      try { infoById[c.id] = (await api(storeUrl(c.id, "/store/info"))).data; } catch { infoById[c.id] = null; }
    }));
    renderCinemas(infoById);
    const firstOnline = CINEMAS.find((c) => infoById[c.id]);
    if (!forYou.cinema && firstOnline) selectCinema(firstOnline.id);
  }

  async function selectCinema(id) {
    forYou.cinema = id;
    forYou.user = null;
    document.querySelectorAll(".cinema").forEach((b, i) => b.classList.toggle("active", CINEMAS[i].id === id));
    const chips = $("#customer-chips");
    chips.replaceChildren(el("span", { class: "chip" }, "Đang tải khách…"));
    try {
      const { data } = await api(storeUrl(id, "/store/users?limit=200"));
      forYou.users = data.users;
      chips.replaceChildren(...data.users.slice(0, 10).map((u) =>
        el("button", { class: "chip", "data-user": u.user_id, onclick: () => selectUser(u.user_id) }, `Khách #${u.user_id}`, el("small", {}, `${u.num_ratings} phim`))));
      selectUser(data.users[0].user_id);
    } catch (err) {
      chips.replaceChildren();
      $("#for-you-body").replaceWith(el("div", { id: "for-you-body" }, errorBox(err,
        `Store API của Rạp ${id} chưa chạy. Bật bằng: python -m client_ml.store_api --client-id ${id} --db-path data/client_${id}.db`)));
    }
  }

  async function selectUser(userId) {
    if (!forYou.cinema) return;
    forYou.user = userId;
    document.querySelectorAll("#customer-chips .chip").forEach((c) => c.classList.toggle("active", Number(c.dataset.user) === userId));
    const body = el("div", { id: "for-you-body" }, skeletons(6));
    $("#for-you-body").replaceWith(body);
    const id = forYou.cinema;
    try {
      const [hist, rec] = await Promise.all([
        api(storeUrl(id, `/store/users/${userId}/history?limit=14`)),
        api(storeUrl(id, `/store/recommend/${userId}?k=18`)),
      ]);
      body.replaceChildren(
        el("div", { class: "privacy-banner" },
          el("span", {}, "Tính tại ", el("b", {}, `Rạp ${id}`), " bằng ma trận U riêng. Server trên cloud không thấy khách này."),
          el("code", {}, `GET ${rec.url}`),
          el("span", { class: "ms" }, `${rec.ms} ms`)),
        el("div", { class: "row-title" }, el("h3", {}, `Khách #${userId} đã thích`), el("span", {}, `${hist.data.total} phim đã đánh giá`)),
        el("div", { class: "strip" }, hist.data.results.map((m) => card(m, { rating: m.rating, genres: 1 }))),
        el("div", { class: "row-title" }, el("h3", {}, "Gợi ý dành riêng cho bạn"), el("span", {}, "Điểm dự đoán = U·Vᵀ (thang 1–5)")),
        el("div", { class: "grid" }, rec.data.results.map((m, i) => card(m, { score: m.predicted_rating, rank: i + 1 }))));
    } catch (err) {
      body.replaceChildren(errorBox(err, err.status === 503 ? "Rạp chưa có model: hãy chạy client_agent đủ số round trước." : null));
    }
  }

  $("#customer-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const v = Number($("#customer-input").value);
    if (Number.isInteger(v) && v >= 0) selectUser(v);
  });
  $("#random-customer").addEventListener("click", () => {
    if (!forYou.users.length) return;
    const u = forYou.users[Math.floor(Math.random() * forYou.users.length)].user_id;
    $("#customer-input").value = u;
    selectUser(u);
  });

  // ------------------------------------------------------------------ SIMILAR
  const searchInput = $("#search-input");
  const suggest = $("#suggest");
  let searchTimer = null, suggestItems = [], hl = -1;

  function closeSuggest() { suggest.classList.remove("open"); hl = -1; }
  function renderSuggest() {
    suggest.replaceChildren(...suggestItems.map((m, i) =>
      el("button", { class: i === hl ? "hl" : "", onmousedown: (e) => { e.preventDefault(); pickSuggest(i); } },
        el("span", {}, m.title), el("small", {}, [m.year, (m.genres || [])[0]].filter(Boolean).join(" · ")))));
    suggest.classList.toggle("open", suggestItems.length > 0);
  }
  function pickSuggest(i) { const m = suggestItems[i]; if (!m) return; searchInput.value = m.title; closeSuggest(); openSimilar(m); }

  searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const q = searchInput.value.trim();
    if (q.length < 2) { suggestItems = []; renderSuggest(); return; }
    searchTimer = setTimeout(async () => {
      try { suggestItems = (await api(serverUrl(`/api/v1/model/items?q=${encodeURIComponent(q)}&limit=8`))).data.results; hl = -1; renderSuggest(); } catch { /* inspector shows it */ }
    }, 180);
  });
  searchInput.addEventListener("keydown", (e) => {
    if (!suggest.classList.contains("open")) return;
    if (e.key === "ArrowDown") { hl = (hl + 1) % suggestItems.length; renderSuggest(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { hl = (hl - 1 + suggestItems.length) % suggestItems.length; renderSuggest(); e.preventDefault(); }
    else if (e.key === "Enter") { pickSuggest(Math.max(hl, 0)); e.preventDefault(); }
    else if (e.key === "Escape") closeSuggest();
  });
  searchInput.addEventListener("blur", () => setTimeout(closeSuggest, 120));

  const QUICK = [[49, "Star Wars"], [0, "Toy Story"], [99, "Fargo"], [312, "Titanic"], [126, "The Godfather"], [97, "Silence of the Lambs"]];
  function loadSimilar() {
    $("#quick-picks").replaceChildren(el("span", { class: "chip", style: "cursor:default" }, "Thử nhanh:"),
      ...QUICK.map(([id, t]) => el("button", { class: "chip", onclick: () => openSimilar({ item_id: id, title: t }) }, t)));
    if (!$("#similar-body").childElementCount) openSimilar({ item_id: 49, title: "Star Wars" }, false);
  }

  async function openSimilar(movie, switchTab = true) {
    if (switchTab) showTab("similar");
    loaded.add("similar");
    if (!$("#quick-picks").childElementCount) loadSimilar();
    const body = $("#similar-body");
    body.replaceChildren(skeletons(8));
    try {
      const { data, ms, url } = await api(serverUrl(`/api/v1/model/items/${movie.item_id}/similar?k=18`));
      const m = data.item;
      body.replaceChildren(
        el("div", { class: "feature" },
          card(m, { onClick: false, genres: 3 }),
          el("div", {},
            el("p", { class: "eyebrow", style: "margin:0 0 8px" }, "Vì bạn đang xem"),
            el("h3", {}, m.title),
            el("p", {}, [m.year, (m.genres || []).join(", ")].filter(Boolean).join(" · ")),
            el("p", {}, `Cụm Leiden ${m.community ?? "–"} · ${fmt(m.popularity ?? 0)} lượt đánh giá trên 4 rạp`),
            el("p", {}, el("code", {}, `GET ${url}`), ` · ${ms} ms · model round ${data.round}`))),
        el("div", { class: "row-title" }, el("h3", {}, "Có thể bạn cũng thích"), el("span", {}, "Sắp theo độ tương đồng cosine trên V")),
        el("div", { class: "grid" }, data.results.map((r, i) => card(r, { similarity: r.similarity, rank: i + 1 }))));
      window.scrollTo({ top: $("#view-similar").offsetTop - 90, behavior: "smooth" });
    } catch (err) {
      body.replaceChildren(errorBox(err, err.status === 503 ? "Server chưa có model, hãy chạy huấn luyện federated." : null));
    }
  }

  // ------------------------------------------------------------------ COMMUNITIES
  async function loadCommunities() {
    const body = $("#communities-body");
    body.replaceChildren(skeletons(4));
    try {
      const { data } = await api(serverUrl("/api/v1/model/communities?top=12"));
      const total = data.communities.reduce((s, c) => s + c.size, 0);
      body.replaceChildren(...data.communities.map((c) =>
        el("div", { class: "comm-card" },
          el("div", { class: "comm-head" },
            el("h3", {}, `Cụm ${c.community}`),
            el("span", { class: "comm-size" }, `${fmt(c.size)} phim · ${Math.round((c.size / total) * 100)}% danh mục · ${fmt(c.total_interactions)} lượt xem`)),
          el("div", { class: "genre-bars" }, c.top_genres.map((g) => el("span", {}, `${g.genre} · ${g.count}`))),
          el("div", { class: "strip" }, c.items.map((m) => card(m, { genres: 1 }))))));
    } catch (err) {
      body.replaceChildren(errorBox(err, err.status === 409 ? "Leiden chạy sau round 5. Hãy huấn luyện đủ số round." : null));
    }
  }

  // ------------------------------------------------------------------ NEW USER
  async function loadNewUser() {
    const body = $("#new-user-body");
    body.replaceChildren(skeletons(8));
    try {
      const { data, ms, url } = await api(serverUrl("/api/v1/model/popular?k=18&diverse=true"));
      body.replaceChildren(
        el("div", { class: "privacy-banner" },
          el("span", {}, "Tính trên cloud, chỉ cần V, cụm Leiden và số lượt xem tổng hợp. Không cần thông tin cá nhân."),
          el("code", {}, `GET ${url}`), el("span", { class: "ms" }, `${ms} ms`)),
        el("div", { class: "grid" }, data.results.map((m, i) => card(m, { rank: i + 1 }))));
    } catch (err) { body.replaceChildren(errorBox(err)); }
  }

  // ------------------------------------------------------------------ HOW
  function loadHow() {
    const rows = [
      ["GET", "/api/v1/model/info", "Trạng thái model (round, phase, số cụm)", "cloud"],
      ["GET", "/api/v1/model/items?q=", "Tìm phim theo tên", "cloud"],
      ["GET", "/api/v1/model/items/{id}/similar", "Phim tương tự (cosine trên V)", "cloud"],
      ["GET", "/api/v1/model/communities", "Các cụm phim Leiden", "cloud"],
      ["GET", "/api/v1/model/popular", "Gợi ý cho khách mới (cold-start)", "cloud"],
      ["GET", "/store/info", "Thông tin rạp", "store"],
      ["GET", "/store/users/{id}/history", "Lịch sử đánh giá của khách", "store"],
      ["GET", "/store/recommend/{id}", "Gợi ý cá nhân (U·Vᵀ)", "store"],
    ];
    $("#api-table").replaceChildren(
      el("div", { class: "api-row" }, el("span", {}, "Method"), el("span", {}, "Endpoint"), el("span", {}, "Chức năng"), el("span", {}, "Chạy ở")),
      ...rows.map(([m, p, d, w]) => el("div", { class: "api-row" },
        el("span", { class: "m" }, m), el("code", {}, p), el("span", {}, d),
        el("span", { class: `where ${w}` }, w === "cloud" ? "Azure server" : "Tại rạp"))));
  }

  const loaders = { "for-you": loadCinemas, similar: loadSimilar, communities: loadCommunities, "new-user": loadNewUser, how: loadHow };

  // ------------------------------------------------------------------ settings
  const dialog = $("#settings");
  $("#open-settings").addEventListener("click", () => {
    $("#cfg-server").value = config.server;
    $("#cfg-store").value = config.store;
    dialog.showModal();
  });
  $("#cfg-reset").addEventListener("click", () => { $("#cfg-server").value = DEFAULTS.server; $("#cfg-store").value = DEFAULTS.store; });
  dialog.addEventListener("close", () => {
    if (dialog.returnValue !== "save") return;
    config = { server: trimUrl($("#cfg-server").value) || DEFAULTS.server, store: $("#cfg-store").value.trim() || DEFAULTS.store };
    saveConfig(config);
    loaded.clear();
    forYou.cinema = null;
    refreshStatus();
    showTab((location.hash || "#for-you").slice(1), false);
  });

  // ------------------------------------------------------------------ boot
  refreshStatus();
  showTab((location.hash || "#for-you").slice(1), false);
})();
