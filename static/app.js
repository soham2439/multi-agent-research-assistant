"use strict";

const $ = (selector) => document.querySelector(selector);
const main = $("#main");
const modal = $("#modal");
const drawer = $("#drawer");
const sidebar = $("#sidebar");
const narrow = matchMedia("(max-width: 840px)");

const suggestions = [
  ["answer", "How does BERT perform on SQuAD?"],
  ["image", "Compare ImageNet top-1 accuracy for ResNet and EfficientNet"],
  ["translate", "What BLEU scores did the Transformer achieve on WMT 2014?"],
  ["alert", "What ImageNet error did the ResNet ensemble report?"],
];
const sources = {local: "Local library", live: "Live arXiv"};
const statuses = {
  supported: "Citation matched",
  needs_review: "Needs review",
  accepted: "Accepted by reviewer",
  rejected: "Rejected by reviewer",
};

// Only values marked by this template tag can become HTML. Treat even paper
// titles, author-supplied abstracts and model-generated quotes as untrusted.
class Markup {
  constructor(value) { this.value = value; }
}
function escape(value) {
  if (value instanceof Markup) return value.value;
  if (Array.isArray(value)) return value.map(escape).join("");
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);
}
function html(strings, ...parts) {
  return new Markup(strings.reduce((s, fragment, i) => s + fragment + escape(parts[i]), ""));
}
function draw(element, template) {
  element.innerHTML = escape(template);
}
function icon(name) {
  return html`<svg aria-hidden="true"><use href="/static/icons.svg#${name}"></use></svg>`;
}
function safeURL(url) {
  try {
    const parsed = new URL(url);
    return parsed.origin === "https://arxiv.org" ? parsed.href : "";
  } catch { return ""; }
}
function createSession() {
  const key = "folio.session";
  // crypto.randomUUID is unavailable on plain HTTP from a LAN address.
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  const id = `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  try {
    const saved = localStorage.getItem(key);
    if (saved && /^[a-f0-9-]{36}$/i.test(saved)) return saved;
    localStorage.setItem(key, id);
  } catch {
    notify("Browser storage unavailable. History will last only for this page.");
  }
  return id;
}
let toastTimer;
function notify(message) {
  clearTimeout(toastTimer);
  $("#toast").textContent = message;
  toastTimer = setTimeout(() => { $("#toast").textContent = ""; }, 5200);
}
const sessionID = createSession();
let health;
let historyError = "";
const pageSize = 30;
let more = false;
let runs = [];
let current = null;
let activeTab = "findings";
let pending = null;
let routeSequence = 0;
let pendingOnly = false;
const drafts = new Map();
const endpoint = (id) => "/runs/" + encodeURIComponent(id);
const hashFor = (id, tab = "findings") => "#run/" + encodeURIComponent(id) + "/" + tab;
const formatDate = (date) => new Date(date).toLocaleString(undefined, {
  month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit",
});

async function api(path, method = "GET", body) {
  const headers = {"X-Session-ID": sessionID};
  if (body) headers["Content-Type"] = "application/json";
  let response;
  try {
    response = await fetch("/api" + path, {
      method, headers, body: JSON.stringify(body), cache: "no-store",
      signal: AbortSignal.timeout(method === "POST" ? 300000 : 30000),
    });
  } catch (error) {
    if (error.name === "TimeoutError") throw new Error("Request timed out. Refresh history before retrying.");
    throw new Error("Could not reach the research service. Check your connection and try again.");
  }
  if (response.status === 204) return;
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) {
    const detail = result?.detail;
    if (Array.isArray(detail)) throw new Error(detail.map((item) => item.msg).join(". "));
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status}). Please retry.`);
  }
  return result;
}

async function checkHealth() {
  try { health = await api("/health"); } catch { health = null; }
  $("#status").className = health?.status === "ok" ? "online" : "offline";
  $("#connection").textContent = health?.status === "ok" ? "System online" : "Service offline";
}
function renderHistory() {
  const needle = $("#filter").value.trim().toLowerCase();
  const history = $("#history");
  const filtered = runs.filter((run) => run.query.toLowerCase().includes(needle));
  $("#more").hidden = !more;
  if (historyError) {
    draw(history, html`<p>${historyError}</p><button data-action="retry">Retry</button>`);
  } else if (!filtered.length) {
    draw(history, needle ? html`<p>No matches in loaded history.</p>` : html`
      <div class="empty-history">${icon("time")}<p>Your research will appear here.</p></div>`);
  } else {
    const today = new Date().setHours(0, 0, 0, 0);
    const groups = new Map();
    for (const run of filtered) {
      const date = new Date(run.created_at);
      const label = date >= today ? "Today" : date.toLocaleDateString(undefined, {
        day: "numeric", month: "short", year: "numeric",
      });
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(html`
        <a href="${hashFor(run.id)}" aria-current="${run.id === current?.id ? "page" : "false"}" title="${run.query}">
          ${icon(run.parent_id ? "reply" : "paper")}<span>${run.query}</span>
        </a>`);
    }
    draw(history, html`${[...groups].map(([date, items]) => html`<h3>${date}</h3>${items}`)}`);
  }
}
async function loadHistory(append = false) {
  $("#more").disabled = true;
  try {
    const page = await api(`/runs?limit=${pageSize}&offset=${append ? runs.length : 0}`);
    const seen = new Set(runs.map(run => run.id));
    runs = append ? [...runs,...page.filter(run => !seen.has(run.id))] : page;
    more = page.length === pageSize;
    historyError = "";
  } catch (error) {
    if (append) notify(error.message);
    else historyError = error.message;
  }
  $("#more").disabled = false;
  renderHistory();
}

// A decorative, projected surface, separate from retrieved benchmark data.
function landscape() {
  const point = (x, z) => {
    const hill = (cx, cz, spread) => Math.exp(-((x - cx) ** 2 + (z - cz) ** 2) / spread);
    const h = 92 * hill(.53, .5, .048) + 52 * hill(.19, .22, .035)
      + 35 * hill(.86, .3, .04) - 22 * hill(.48, .1, .04);
    return [(x * 273 + z * 105 + 1).toFixed(1), (120 + 62 * z - 42 * x - h).toFixed(1)];
  };
  const samples = (n, fn) => Array.from({length: n + 1}, (_, i) => fn(i / n));
  const rows = samples(27, z => samples(76, x => point(x,z).join(",")).join(" "));
  const columns = samples(28, x => samples(60, z => point(x,z).join(",")).join(" "));
  return html`
    <svg class="landscape" viewBox="0 0 382 185" aria-hidden="true">
      <defs>
        <linearGradient id="mesh" x2="100%" y2="0%">
          <stop stop-color="#227466" stop-opacity=".2"/>
          <stop offset=".55" stop-color="#196654" stop-opacity=".82"/>
          <stop offset="1" stop-color="#227466" stop-opacity=".24"/>
        </linearGradient>
      </defs>
      <path class="mesh" d="${rows.map(row => "M" + row).join(" ")}"/>
      <path class="mesh depth" d="${columns.map(col => "M" + col).join(" ")}"/>
      ${[[.17,.28],[.54,.5],[.85,.32]].map(coords => {
        const [x, y] = point(...coords);
        return html`<path class="guide" d="M${x},${y}V${Number(y) + 72}"/>
          <circle cx="${x}" cy="${y}" r="4"/>`;
      })}
    </svg>`;
}
const illustration = landscape();
function sourceName(source) {
  return html`${icon(source === "live" ? "globe" : "library")}${sources[source]}`;
}
function composer() {
  const key = current?.id ?? "";
  const draft = drafts.get(key);
  const source = draft?.source || current?.source || "local";
  const prompt = current ? "Ask a follow-up question…" : "What would you like to investigate?";
  return html`
    <form id="composer">
      <div class="composer">
        <textarea name="query" id="query" aria-label="${prompt}" placeholder="${prompt}" rows="${current ? 1 : 2}"
          maxlength="500" minlength="2" required>${draft?.query || ""}</textarea>
        <div class="composer-tools">
          <div class="source">${icon(source === "live" ? "globe" : "library")}
            <select id="source" name="source" aria-label="Paper source">
              ${Object.entries(sources).map(([id, label]) => id === source
                ? html`<option selected value="${id}">${label}</option>`
                : html`<option value="${id}">${label}</option>`)}
            </select>
            ${icon("down")}
          </div>
          <span id="count" hidden></span>
          <button class="primary" type="submit" title="Ctrl or ⌘ + Enter">
            ${current ? "Follow up" : "Research"}${icon("arrow")}
          </button>
        </div>
      </div>
      <p class="hint" id="live-note" hidden>Live search sends search terms to arXiv.</p>
      <p class="hint" id="progress" role="status"></p>
      <p class="error" role="alert"></p>
    </form>`;
}
function renderHome() {
  draw(main, html`
    <section class="home">
      <div class="intro">
        ${illustration}
        <p class="eyebrow">Multi-agent research assistant</p>
        <h1>Ask the literature<span>.</span></h1>
        <p class="lede">Find benchmark results and check the evidence behind each claim.</p>
      </div>
      ${composer()}
      <div class="examples">
        <h2>Try a question</h2>
        ${suggestions.map(([symbol, query], index) => html`
          <button data-action="example" data-index="${index}">
            <span class="topic">${icon(symbol)}</span>
            <span>${query}</span>${icon("external")}
          </button>`)}
      </div>
    </section>`);
}
function claimStatus(claim) {
  const symbol = {needs_review: "alert", rejected: "x"}[claim.status] || "check";
  return html`<span class="badge ${claim.status}">${icon(symbol)}${statuses[claim.status]}</span>`;
}
function renderClaim(claim, index) {
  const sourceIndex = current.papers.findIndex((paper) => paper.id === claim.paper_id);
  const paper = current.papers[sourceIndex];
  const excerpt = !paper?.abstract.includes(claim.quote) ? "Unmatched excerpt"
    : current.source === "local" ? "Evidence note" : "Abstract excerpt";
  return html`
    <article class="claim" id="claim-${index}">
      <div class="claim-head">
        <h3>${claim.model}</h3>
        ${claimStatus(claim)}
      </div>
      <p class="metric"><strong>${claim.value}</strong> ${claim.metric} <span>on ${claim.dataset}</span></p>
      ${claim.quote && html`<blockquote><span>${excerpt}</span>${claim.quote}</blockquote>`}
      ${paper ? html`
        <a class="citation" href="${hashFor(current.id, "papers")}/${sourceIndex}">
          <span>[${sourceIndex + 1}]</span> ${paper.title} ${icon("chevron")}
        </a>` : html`<p class="error">Citation unavailable</p>`}
      <div class="assessment">
        ${claim.reason && html`<p>${claim.reason}</p>`}
        ${claim.note && html`<p><strong>Review note</strong> ${claim.note}</p>`}
        ${claim.status === "needs_review" ? html`
          <button class="secondary" data-action="review" data-index="${index}">Review claim</button>` : ""}
      </div>
    </article>`;
}
function linkedSummary() {
  return current.summary.split(/(\[\d+\])/g).map(chunk => {
    const match = chunk.match(/^\[(\d+)\]$/);
    const i = match && Number(match[1]) - 1;
    if (!match || !current.papers[i]) return chunk;
    return html`<a href="${hashFor(current.id, "papers")}/${i}" aria-label="Paper ${i + 1}">${chunk}</a>`;
  });
}
function comparisons() {
  // Keep the scale explicit. Never merge results from separate papers or
  // compare numbers reported for different tasks, metrics or evaluation sets.
  const groups = new Map();
  current.claims.forEach((claim, index) => {
    if (!["supported","accepted"].includes(claim.status)) return;
    if (!claim.metric.includes("(%)") || claim.value < 0 || claim.value > 100) return;
    const key = JSON.stringify([claim.paper_id,claim.dataset,claim.metric]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push({claim,index});
  });
  return [...groups.values()].filter(group => group.length > 1).map(group => {
    const {metric,dataset} = group[0].claim;
    return html`
      <figure class="comparison">
        <figcaption>${dataset} · ${metric}</figcaption>
        ${group.sort((a,b) => b.claim.value - a.claim.value).map(({claim, index}) => html`
          <button data-action="jump" data-index="${index}" aria-label="See evidence for ${claim.model}, ${claim.value}%">
            <span>${claim.model}</span>
            <svg viewBox="0 0 100 3" preserveAspectRatio="none" aria-hidden="true">
              <rect width="${claim.value}" height="3"></rect>
            </svg>
            <strong>${claim.value}%</strong> ${icon("chevron")}
          </button>`)}
      </figure>`;
  });
}
function findings() {
  const count = current.claims.filter(claim => claim.status === "needs_review").length;
  if (!count) pendingOnly = false;
  return html`
    <h2 class="sr-only">Findings</h2>
    <p class="summary">${linkedSummary()}</p>
    ${pendingOnly ? "" : comparisons()}
    ${count ? html`
      <label class="pending-only">
        <input type="checkbox" id="filter-pending" ${pendingOnly ? "checked" : ""}>
        Only show claims awaiting review (${count})
      </label>` : ""}
    ${current.claims.map((claim, i) => pendingOnly && claim.status !== "needs_review" ? "" : renderClaim(claim,i))}
    ${!current.claims.length ? html`
      <p class="muted">Try a specific model, dataset and metric in your next question. You can also change the paper source.</p>` : ""}
  `;
}
function papers() {
  return html`
    <h2 class="sr-only">Papers</h2>
    ${!current.papers.length ? html`<p class="muted">No matching papers were found.</p>` : ""}
    ${current.papers.map((paper, i) => {
      const url = safeURL(paper.url);
      return html`
        <article id="paper-${i}" class="paper" tabindex="-1">
          <h3><span>[${i + 1}]</span> ${paper.title}</h3>
          <p class="muted">${[paper.authors.join(", "),paper.year].filter(Boolean).join(" · ")}</p>
          <p>${paper.abstract}</p>
          ${url ? html`<a class="citation" href="${url}" target="_blank" rel="noopener noreferrer">
            Open paper ${icon("external")}<span class="sr-only">in a new tab</span>
          </a>` : ""}
        </article>`;
    })}
  `;
}
function log() {
  return html`
    <h2>Research plan</h2>
    <ol class="plan">${current.plan.map(task => html`<li>${task}</li>`)}</ol>
    <h2>Agent activity</h2>
    <ol class="timeline">
      ${current.steps.map(step => html`
        <li><h3>${step.agent}</h3><strong>${step.action}</strong><p>${step.detail}</p></li>`)}
    </ol>`;
}
const tabs = {
  findings: ["Findings", findings],
  papers: ["Papers", papers],
  log: ["Research log", log],
};
function renderRun() {
  const parent = current.parent_id && runs.find(run => run.id === current.parent_id);
  const counts = {findings: current.claims.length, papers: current.papers.length, log: current.steps.length};
  draw(main, html`
    <section class="run">
      <div class="run-tools">
        <span>${sourceName(current.source)}</span>
        <time datetime="${current.created_at}">${formatDate(current.created_at)}</time>
        <div>
          <button class="secondary" data-action="copy" aria-label="Copy results" title="Copy results">${icon("copy")}<span>Copy results</span></button>
          <button class="icon-only" data-action="download" aria-label="Download run as JSON" title="Download run as JSON">${icon("download")}</button>
          <button class="icon-only" data-action="delete" aria-label="Delete research" title="Delete research">${icon("trash")}</button>
        </div>
      </div>
      ${current.parent_id ? html`<a class="parent" href="${hashFor(current.parent_id)}">${icon("reply")} Follow-up to ${parent?.query || "previous research"}</a>` : ""}
      <h1>${current.query}</h1>
      <nav class="sections" aria-label="Research sections">
        ${Object.entries(tabs).map(([id, [label]]) => html`
          <a href="${hashFor(current.id, id)}" aria-current="${activeTab === id ? "page" : "false"}">
            ${label}<span>${counts[id]}</span>
          </a>`)}
      </nav>
      <div id="section">${tabs[activeTab][1]()}</div>
      ${composer()}
    </section>`);
}
function updateComposer() {
  const form = $("#composer");
  if (!form) return;
  const query = $("#query");
  $("#live-note").hidden = $("#source").value !== "live";
  draw($(".source svg"), html`<use href="/static/icons.svg#${$("#source").value === "live" ? "globe" : "library"}"></use>`);
  $("#count").hidden = query.value.length < 400;
  $("#count").textContent = query.value.length + "/500";
  form.querySelector("button").disabled = !!pending;
  draw($("#progress"), pending ? html`<span class="spinner"></span>Research in progress…` : "");
  if (current && query.value.length) query.rows = Math.min(4, 1 + Math.floor(query.value.length / 70) + query.value.split("\n").length - 1);
  else query.rows = current ? 1 : 2;
}
function rememberDraft() {
  const query = $("#query");
  query.setCustomValidity("");
  $("#composer .error").textContent = "";
  drafts.set(current?.id || "", {source: $("#source").value, query: query.value});
  updateComposer();
}
async function showRoute(initial = false) {
  const seq = ++routeSequence;
  closeDrawer();
  if (modal.open) modal.close();
  const [kind, encoded, section, index] = location.hash.slice(1).split("/");
  const lastID = current?.id;
  activeTab = Object.hasOwn(tabs,section) ? section : "findings";
  const runPage = kind === "run" && encoded;
  $("#location").textContent = runPage ? "Research" : "New research";
  if (runPage) {
    try {
      const id = decodeURIComponent(encoded);
      let run = current?.id === id ? current : runs.find(item => item.id === id);
      if (!run) {
        draw(main, html`<p role="status" class="muted">Loading research…</p>`);
        run = await api(endpoint(id));
      }
      if (seq !== routeSequence) return;
      current = run;
      if (lastID !== id) pendingOnly = false;
      renderRun();
    } catch (error) {
      if (seq !== routeSequence) return;
      current = null;
      draw(main, html`<section class="home"><h1>Research unavailable</h1>
        <p class="error" role="alert">${error.message}</p>
        <button data-action="new" class="secondary">Start new research</button></section>`);
    }
  } else {
    current = null;
    renderHome();
  }
  document.title = (current?.query || "Research workspace") + " · Folio";
  updateComposer();
  renderHistory();
  const paper = activeTab === "papers" && /^\d+$/.test(index) && $("#paper-" + index);
  if (paper) {
    paper.focus({preventScroll:true});
    paper.scrollIntoView({block:"start"});
  } else {
    window.scrollTo(0,0);
    if (!initial) {
      if (current && current.id === lastID) $(".sections [aria-current=page]").focus({preventScroll:true});
      else main.focus({preventScroll:true});
    }
  }
}
async function research() {
  if (pending) return;
  const query = $("#query").value.trim();
  if (query.length < 2) {
    $("#query").setCustomValidity("Enter at least two characters.");
    $("#query").reportValidity();
    return;
  }
  const key = current?.id || "";
  const source = $("#source").value;
  pending = {query, source};
  if (current) pending.parent_id = current.id;
  $("#composer .error").textContent = "";
  updateComposer();
  try {
    const run = await api("/runs","POST",pending);
    runs = [run,...runs.filter(item => item.id !== run.id)];
    $("#filter").value = "";
    historyError = "";
    const saved = drafts.get(key);
    const changed = saved && (saved.query.trim() !== query || saved.source !== source);
    if (!changed) drafts.delete(key);
    renderHistory();
    if ((current?.id || "") === key && !changed) location.hash = hashFor(run.id);
    else notify("Your results are ready in History.");
  } catch (error) {
    if ((current?.id || "") === key && $("#composer")) $("#composer .error").textContent = error.message;
    else notify(error.message);
  } finally {
    pending = null;
    updateComposer();
  }
}

function openModal(title, body) {
  draw(modal, html`
    <div class="modal-title">
      <h2 id="modal-title">${title}</h2>
      <button class="icon-only" data-action="close" aria-label="Close dialog">${icon("x")}</button>
    </div>
    ${body}`);
  modal.showModal();
}
function showStatus() {
  openModal("System status", html`
    <p>${health?.status === "ok" ? "The research service is online." : "The research service is unavailable."}</p>
    ${health && html`<dl>
      <dt>Extraction</dt><dd>${health.model}</dd>
      <dt>Memory</dt><dd>${health.memory}</dd>
      <dt>Sources</dt><dd>${health.sources.join(", ")}</dd>
    </dl>`}
    <button class="secondary" data-action="retry">Refresh</button>`);
}
function showHelp() {
  openModal("How Folio works", html`
    <h3>Ask a specific question</h3>
    <p>Include a model, dataset or metric. Press Ctrl + Enter or ⌘ + Enter to submit. Use a follow-up to build on an earlier question.</p>
    <h3>Choose a source</h3>
    <p>The local library uses curated paper notes. Live search sends search terms to arXiv and looks for evidence in paper abstracts.</p>
    <h3>Check the evidence</h3>
    <p>Open a citation to read the matching paper. A citation match checks the extracted result against the evidence. Confirm the experimental setup and units in the original before citing.</p>
    <p>Review flagged claims individually. Copy results includes matched and accepted findings with references. Download the full run as JSON to keep the plan, search steps and review decisions.</p>
    <h3>Manage your history</h3>
    <p>Runs are stored by the service. This browser keeps a session identifier for accessing them. Use the trash button on a result to delete it.</p>`);
}
function showReview(index) {
  const claim = current.claims[index];
  const paper = current.papers.find(item => item.id === claim.paper_id);
  const url = safeURL(paper?.url);
  openModal("Review claim", html`
    <h3>${claim.model} · ${claim.dataset}</h3>
    <p>${claim.metric} · ${claim.value}</p>
    <p>${claim.reason}</p>
    ${url ? html`<a class="citation" href="${url}" target="_blank" rel="noopener noreferrer">
      Check original paper ${icon("external")}<span class="sr-only">in a new tab</span></a>` : ""}
    <form id="review" data-index="${index}">
      <label for="note">Explain your decision</label>
      <textarea required maxlength="1000" id="note" rows="3" placeholder="Which evidence supports or contradicts this result?"></textarea>
      <p class="hint">Your decision is final for this run.</p>
      <p class="error" role="alert"></p>
      <div class="actions">
        <button class="secondary" name="decision" value="rejected">Reject</button>
        <button class="primary" name="decision" value="accepted">Accept</button>
      </div>
    </form>`);
}
function showDelete() {
  openModal("Delete this research?", html`
    <p>${current.query}</p>
    <p>This removes the run and its review notes. You cannot undo this action.</p>
    <form id="delete">
      <p class="error" role="alert"></p>
      <div class="actions">
        <button type="button" class="secondary" data-action="close">Cancel</button>
        <button class="primary">Delete</button>
      </div>
    </form>`);
}
async function confirmAction(form, submitter) {
  if (!submitter || submitter.disabled) return;
  const review = form.id === "review";
  const run = current;
  const index = Number(form.dataset.index);
  const note = $("#note")?.value.trim();
  const errorField = form.querySelector(".error");
  if (review && !note) {
    errorField.textContent = "Please explain your decision.";
    $("#note").focus();
    return;
  }
  const buttons = modal.querySelectorAll("button");
  buttons.forEach(button => { button.disabled = true; });
  if (review) $("#note").readOnly = true;
  errorField.textContent = "";
  const path = endpoint(run.id);
  try {
    if (review) {
      const updated = await api(path + "/review", "POST", {
        claim_id: run.claims[index].id, decision: submitter.value, note,
      });
      runs = runs.map(item => item.id === run.id ? updated : item);
      if (current?.id === run.id) {
        current = updated;
        $(".sections a:last-child span").textContent = current.steps.length;
        if (activeTab === "findings") {
          draw($("#section"),findings());
          const target = $("#claim-" + index) || $("#section");
          target.tabIndex = -1;
          target.focus();
        }
      }
      notify("Review saved.");
    } else {
      await api(path,"DELETE");
      runs = runs.filter(item => item.id !== run.id);
      drafts.delete(run.id);
      if (current?.id === run.id) location.hash = "";
      notify("Research deleted.");
    }
    if (form.isConnected) modal.close();
    renderHistory();
  } catch (error) {
    if (form.isConnected && modal.open) errorField.textContent = error.message;
    else notify(error.message);
  } finally {
    buttons.forEach(button => { button.disabled = false; });
    if (review) form.querySelector("textarea").readOnly = false;
  }
}
async function copyResults() {
  const lines = [current.query];
  const included = current.claims.filter(claim => ["supported","accepted"].includes(claim.status));
  if (!included.length) {
    notify("No matched or accepted results to copy.");
    return;
  }
  const references = new Map();
  for (const claim of included) {
    const index = current.papers.findIndex(item => item.id === claim.paper_id);
    const paper = current.papers[index];
    if (!paper) continue;
    const reference = "[" + (index + 1) + "]";
    lines.push(`${claim.model} on ${claim.dataset} · ${claim.metric} ${claim.value} ${reference} (${statuses[claim.status]})`);
    references.set(reference, [reference,paper.authors.join(", "),paper.title,paper.year,safeURL(paper.url)].filter(Boolean).join(" "));
  }
  if (!references.size) return notify("No results with available citations.");
  const text = [...lines,"",...references.values()].join("\n");
  try {
    await navigator.clipboard.writeText(text);
    notify("Matched and accepted results copied with citations.");
  } catch {
    openModal("Copy results", html`<textarea aria-label="Results with citations" readonly rows="9">${text}</textarea>`);
    modal.querySelector("textarea").select();
  }
}
function downloadRun() {
  const data = new Blob([JSON.stringify(current, null, 2)], {type: "application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(data);
  link.download = "folio-" + current.id + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

function setSidebar() {
  sidebar.hidden = narrow.matches;
  $("#toggle").setAttribute("aria-expanded", String(!sidebar.hidden));
  if (drawer.open) drawer.close();
}
function closeDrawer() {
  if (drawer.open) drawer.close();
}
function toggleSidebar() {
  if (narrow.matches) {
    drawer.append(sidebar);
    sidebar.hidden = false;
    drawer.showModal();
  } else sidebar.hidden = !sidebar.hidden;
  $("#toggle").setAttribute("aria-expanded", String(!sidebar.hidden));
}
drawer.addEventListener("close", () => {
  drawer.before(sidebar);
  setSidebar();
});
$("#toggle").addEventListener("click", toggleSidebar);
$("#close-drawer").addEventListener("click", closeDrawer);
narrow.addEventListener("change", setSidebar);
setSidebar();

document.addEventListener("input", (event) => {
  if (event.target.id === "filter") renderHistory();
  else if (event.target.closest("#composer")) rememberDraft();
});
document.addEventListener("change", (event) => {
  if (event.target.id === "filter-pending") {
    pendingOnly = event.target.checked;
    draw($("#section"), findings());
    $("#filter-pending").focus({preventScroll:true});
  }
});
document.addEventListener("keydown", (event) => {
  if (event.target.id === "query" && (event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    $("#composer").requestSubmit();
  }
});
document.addEventListener("submit", (event) => {
  event.preventDefault();
  if (event.target.id === "composer") research();
  else confirmAction(event.target, event.submitter);
});
document.addEventListener("click", async (event) => {
  if (event.target.closest(".skip")) {
    event.preventDefault();
    main.focus();
    return;
  }
  if (event.target === drawer) closeDrawer();
  if (event.target.closest("#history a")) closeDrawer();
  const button = event.target.closest("[data-action]");
  if (!button) return;
  switch (button.dataset.action) {
    case "new":
      closeDrawer();
      drafts.delete("");
      if (location.hash) location.hash = "";
      else { await showRoute(); $("#query").focus(); }
      break;
    case "example":
      $("#query").value = suggestions[Number(button.dataset.index)][1];
      rememberDraft();
      $("#query").focus();
      break;
    case "search": {
      const input = $("#filter");
      input.hidden = !input.hidden;
      button.setAttribute("aria-expanded", String(!input.hidden));
      if (!input.hidden) input.focus();
      else { input.value = ""; renderHistory(); }
      break;
    }
    case "close": modal.close(); break;
    case "status": showStatus(); break;
    case "help": closeDrawer(); showHelp(); break;
    case "review": showReview(Number(button.dataset.index)); break;
    case "jump": {
      const target = $("#claim-" + button.dataset.index);
      target.tabIndex = -1;
      target.focus({preventScroll:true});
      target.scrollIntoView({block:"start"});
      break;
    }
    case "more": await loadHistory(true); break;
    case "delete": showDelete(); break;
    case "copy": copyResults(); break;
    case "download": downloadRun(); break;
    case "retry":
      button.disabled = true;
      await Promise.all([checkHealth(),loadHistory()]);
      if (button.isConnected && modal.open) showStatus();
      break;
  }
});
window.addEventListener("hashchange", () => showRoute());
checkHealth();
if (location.hash.startsWith("#run/")) {
  draw(main, html`<p role="status" class="muted">Loading research…</p>`);
  loadHistory().then(() => { if (!routeSequence) showRoute(true); });
} else {
  showRoute(true);
  loadHistory();
}
