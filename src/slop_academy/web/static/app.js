// Slop Academy: submit jobs, stream their progress over SSE, and wire up the result views.
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

async function postJSON(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || data.detail || `request failed (${res.status})`);
  return data;
}

function describe(e) {
  const d = e.data || {};
  switch (e.type) {
    case "queued": return `Waiting in line (${d.position} ahead${d.behind ? `: ${d.behind}` : ""})`;
    case "running": return "Started";
    case "cancelling": return "Cancelling after the current step";
    case "warning": return `Warning: ${d.message}`;
    case "engine": return d.engine ? `Running ${d.engine}` : null;
    case "column": return `${d.engine} finished`;
    case "progress":
      if (d.event === "engine.step") return `${d.engine}: ${d.step.replaceAll("_", " ")}`;
      if (d.event === "retrieval") return `Retrieved ${d.hits} chunks in ${d.ms} ms`;
      if (d.event === "guard") return `Guard ${d.check} (${d.stage}): ${d.status}`;
      if (d.event.startsWith("screener.")) return `Screener: ${d.event.slice(9).replaceAll("_", " ")}${d.topic ? ` (${d.topic})` : ""}`;
      return d.event;
    default: return null;
  }
}

// Follow one job: calls onEvent for every event, resolves with the final status payload.
function follow(jobId, onEvent) {
  return new Promise((resolve) => {
    const es = new EventSource(`/api/jobs/${jobId}/events`);
    const types = ["queued", "running", "cancelling", "warning", "engine", "column", "progress", "status"];
    for (const t of types) {
      es.addEventListener(t, (msg) => {
        const data = JSON.parse(msg.data);
        onEvent({ type: t, data });
        if (t === "status") { es.close(); resolve(data); }
      });
    }
    es.onerror = async () => {
      if (es.readyState !== EventSource.CLOSED) return; // the browser retries on its own
      const res = await fetch(`/api/jobs/${jobId}`);
      resolve(res.ok ? await res.json() : { status: "failed", error: "lost contact with the server" });
    };
  });
}

function progressView(container, jobId) {
  container.innerHTML = `<div class="sheet"><div class="answer-head"><span class="state cancelled" data-live-state>working</span><span class="spacer"></span><button class="btn quiet" type="button" data-cancel>Cancel</button></div><ol class="progress-log" data-log></ol></div>`;
  $("[data-cancel]", container).addEventListener("click", () => postJSON(`/api/jobs/${jobId}/cancel`, {}).catch(() => {}));
  const log = $("[data-log]", container);
  return (e) => {
    const text = describe(e);
    if (!text) return;
    const li = document.createElement("li");
    li.textContent = text;
    log.append(li);
  };
}

function failureHTML(status) {
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const title = status.status === "cancelled" ? "Cancelled." : status.status === "timeout" ? "Timed out." : "This did not work.";
  return `<div class="callout block" role="alert"><strong>${title}</strong> ${esc(status.error || "")}${status.fix ? `<div class="fix small">Fix it with:<pre><code>${esc(status.fix)}</code></pre></div>` : ""}</div>`;
}

// Tabs follow the ARIA tabs pattern: one Tab stop for the whole list, arrow keys (and Home/End)
// move between tabs and show their panel straight away.
function wireTabs(root) {
  const tabs = $$("[data-tab]", root);
  const select = (tab) => {
    tabs.forEach((t) => {
      t.setAttribute("aria-selected", String(t === tab));
      t.tabIndex = t === tab ? 0 : -1;
    });
    $$("[data-panel]", root).forEach((p) => { p.hidden = p.dataset.panel !== tab.dataset.tab; });
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (ev) => {
      const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[ev.key];
      if (to === undefined) return;
      ev.preventDefault();
      const next = tabs[(to + tabs.length) % tabs.length];
      select(next);
      next.focus();
    });
  });
}

function wireCitations(root, openFirst = true) {
  $$("button.cite[data-cite]", root).forEach((btn) => {
    const card = document.getElementById(btn.getAttribute("aria-controls"));
    if (!card) return;
    const show = (open) => {
      $$("button.cite[data-cite]", root).forEach((b) => b.setAttribute("aria-expanded", "false"));
      $$(".source-card", root).forEach((c) => { c.hidden = true; });
      if (!open) return;
      btn.setAttribute("aria-expanded", "true");
      card.hidden = false;
      const mark = $("mark", card);
      if (mark) { const box = mark.closest(".chunk-text"); box.scrollTop = Math.max(0, mark.offsetTop - box.offsetTop - 40); }
    };
    btn.addEventListener("click", () => show(true));
    btn.addEventListener("mouseenter", () => show(true));
  });
  // Escape closes the open source and puts the focus back on its chip.
  if (!root.dataset.escWired) {
    root.dataset.escWired = "1";
    root.addEventListener("keydown", (ev) => {
      if (ev.key !== "Escape") return;
      const open = $('button.cite[aria-expanded="true"]', root);
      if (!open) return;
      ev.preventDefault();
      open.setAttribute("aria-expanded", "false");
      const card = document.getElementById(open.getAttribute("aria-controls"));
      if (card) card.hidden = true;
      open.focus();
    });
  }
  const first = $("button.cite[data-cite]", root);
  if (first && openFirst) first.click();
}

function fill(html) {
  const tpl = document.createElement("div");
  tpl.innerHTML = html;
  const slot = (name) => { const t = $(`template[data-slot="${name}"]`, tpl); return t ? t.innerHTML : null; };
  return { result: slot("result"), inspector: slot("inspector") };
}

// --- Study ------------------------------------------------------------------------------------
function initStudy() {
  const form = $("#ask-form");
  if (!form) return;
  const q = $("#question", form);
  const resultBox = $("#result");
  const inspector = $("#inspector");
  const grow = () => { q.style.height = "auto"; q.style.height = `${q.scrollHeight}px`; };
  q.addEventListener("input", grow);
  q.focus();
  q.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); form.requestSubmit(); }
  });
  document.addEventListener("keydown", (ev) => {
    const inText = ["TEXTAREA", "INPUT"].includes(document.activeElement?.tagName) && document.activeElement.type !== "radio";
    if (!/^[1-9]$/.test(ev.key) || (inText && !ev.altKey)) return;
    const radio = $(`input[name="engine"][data-key="${ev.key}"]`, form);
    if (radio) { ev.preventDefault(); radio.checked = true; }
  });
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const question = q.value.trim();
    if (!question) return;
    const engine = $('input[name="engine"]:checked', form).value;
    const submit = $("button[type=submit]", form);
    submit.disabled = true;
    try {
      const job = await postJSON("/api/ask", { question, engine });
      const onEvent = progressView(resultBox, job.id);
      const status = await follow(job.id, onEvent);
      if (status.status === "done" && status.html) {
        const parts = fill(status.html);
        resultBox.innerHTML = parts.result;
        inspector.innerHTML = parts.inspector;
        wireTabs(inspector);
        wireCitations(resultBox);
      } else {
        resultBox.innerHTML = failureHTML(status);
      }
    } catch (err) {
      resultBox.innerHTML = failureHTML({ status: "failed", error: err.message });
    } finally {
      submit.disabled = false;
      q.focus();
    }
  });
}

// --- Compare ----------------------------------------------------------------------------------
function initCompare() {
  const form = $("#compare-form");
  if (!form) return;
  const q = $("#question", form);
  const grid = $("#compare-grid");
  q.focus();
  q.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); form.requestSubmit(); }
  });
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const question = q.value.trim();
    const engines = $$('input[name="engines"]:checked', form).map((i) => i.value);
    if (!question || !engines.length) return;
    const submit = $("button[type=submit]", form);
    submit.disabled = true;
    try {
      const job = await postJSON("/api/compare", { question, engines });
      grid.innerHTML = job.engines.map((e) => `<section class="sheet column pending" data-engine="${e}"><h2>${e}</h2><p class="small">Waiting</p></section>`).join("");
      const status = await follow(job.id, (e) => {
        if (e.type === "engine" && e.data.engine) {
          const col = $(`[data-engine="${e.data.engine}"] p`, grid);
          if (col) col.textContent = "Running now";
        }
        if (e.type === "column") {
          const col = $(`[data-engine="${e.data.engine}"]`, grid);
          if (col) col.outerHTML = e.data.html;
        }
      });
      if (status.status === "done" && status.html) grid.innerHTML = status.html;
      else grid.insertAdjacentHTML("afterbegin", failureHTML(status));
    } catch (err) {
      grid.innerHTML = failureHTML({ status: "failed", error: err.message });
    } finally {
      submit.disabled = false;
    }
  });
}

// --- Screener ---------------------------------------------------------------------------------
function initScreener() {
  $$("[data-feedback]").forEach((card) => wireCitations(card, false));
  const start = $("#start-form");
  if (start) {
    start.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const questions = Number($('input[name="questions"]:checked', start).value);
      const data = await postJSON("/api/screener/sessions", { questions }).catch((err) => ({ error: err.message }));
      if (data.session_id) window.location = `/screener/${data.session_id}`;
    });
  }
  const pending = $("[data-running-job]");
  const box = $("#screener-progress");
  const watch = async (jobId) => {
    const onEvent = progressView(box, jobId);
    const status = await follow(jobId, onEvent);
    if (status.status === "done") window.location.reload();
    else box.innerHTML = failureHTML(status);
  };
  if (pending) watch(pending.dataset.runningJob);
  const kick = $("[data-start-session]");
  if (kick) {
    kick.addEventListener("click", async () => {
      const data = await postJSON(`/api/screener/sessions/${kick.dataset.startSession}/start`, {});
      watch(data.job.id);
    });
  }
  const form = $("#answer-form");
  if (!form) return;
  const ta = $("textarea", form);
  ta.focus();
  ta.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); form.requestSubmit(); }
  });
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const text = ta.value.trim();
    if (!text) return;
    $("button[type=submit]", form).disabled = true;
    try {
      const data = await postJSON(`/api/screener/sessions/${form.dataset.session}/answer`, { text });
      form.hidden = true;
      box.focus(); // the form is gone: keep keyboard users next to the grading progress
      watch(data.job.id);
    } catch (err) {
      box.innerHTML = failureHTML({ status: "failed", error: err.message });
      $("button[type=submit]", form).disabled = false;
    }
  });
}

// Experiments: hovering or focusing a run in one chart lights the same run in every chart of
// its card and in the table, with a tooltip; the whole column is a link to the run.
function initExperiments() {
  const tip = $(".xtip");
  if (!tip) return;
  let lit = [];
  const clear = () => { lit.forEach((el) => el.classList.remove("on")); lit = []; tip.hidden = true; };
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !tip.hidden) clear(); });
  const light = (group, i) => {
    clear();
    lit = $$(`[data-i="${i}"]`, group);
    lit.forEach((el) => el.classList.add("on"));
  };
  const show = (pt) => {
    const d = pt.dataset;
    tip.replaceChildren();
    const head = document.createElement("div");
    const value = document.createElement("strong");
    value.textContent = d.v;
    head.append(value, " ");
    if (d.ci) { const ci = document.createElement("span"); ci.className = "xtip-ci"; ci.textContent = d.ci; head.append(ci); }
    const what = document.createElement("div");
    what.textContent = `${d.m}, ${d.n} cases`;
    const name = document.createElement("div");
    name.textContent = `${d.name} (${d.date})`;
    tip.append(head, what, name);
    tip.hidden = false;
    const r = $("circle", pt).getBoundingClientRect();
    const w = tip.offsetWidth;
    const left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), document.documentElement.clientWidth - w - 8);
    tip.style.left = `${left + window.scrollX}px`;
    // Below the point, clear of the chart's caption; above it when the window ends first.
    const below = r.bottom + 12;
    const top = below + tip.offsetHeight > document.documentElement.clientHeight ? r.top - tip.offsetHeight - 12 : below;
    tip.style.top = `${top + window.scrollY}px`;
  };
  for (const group of $$(".xgroup")) {
    for (const chart of $$(".xchart svg", group)) {
      const at = (i) => $(`.pt[data-i="${i}"]`, chart);
      chart.addEventListener("pointerover", (ev) => {
        const el = ev.target.closest("[data-i]");
        if (!el) return;
        light(group, el.dataset.i);
        const pt = at(el.dataset.i);
        if (pt) show(pt);
      });
      chart.addEventListener("pointerleave", clear);
      chart.addEventListener("click", (ev) => {
        const col = ev.target.closest(".col");
        const pt = col && (at(col.dataset.i) || $(`.pt[data-i="${col.dataset.i}"]`, group));
        if (pt) window.location.href = pt.getAttribute("href");
      });
      chart.addEventListener("focusin", (ev) => {
        const pt = ev.target.closest(".pt");
        if (pt) { light(group, pt.dataset.i); show(pt); }
      });
      chart.addEventListener("focusout", clear);
    }
    for (const row of $$("tbody tr[data-i]", group)) {
      row.addEventListener("pointerenter", () => light(group, row.dataset.i));
      row.addEventListener("pointerleave", clear);
    }
  }
}

// A table wider than its card scrolls sideways; make that box reachable and named for
// keyboard and screen-reader users, and only when it actually scrolls.
function markScrollers() {
  for (const box of $$(".scroll-x")) {
    if (box.scrollWidth > box.clientWidth + 1) {
      const heading = $("h2, h3", box);
      box.tabIndex = 0;
      box.setAttribute("role", "region");
      box.setAttribute("aria-label", heading ? heading.textContent.trim() : "Table");
    } else if (box.getAttribute("role") === "region") {
      box.removeAttribute("tabindex");
      box.removeAttribute("role");
      box.removeAttribute("aria-label");
    }
  }
}

// The queue badge is polled every few seconds; only swap it when it changed, so screen
// readers announce real changes instead of "Model idle" over and over.
document.addEventListener("htmx:beforeSwap", (ev) => {
  const target = ev.detail.target;
  if (target.matches(".rail .status") && target.innerHTML.trim() === ev.detail.serverResponse.trim()) {
    ev.detail.shouldSwap = false;
  }
});
document.addEventListener("htmx:afterSwap", markScrollers);

document.addEventListener("DOMContentLoaded", () => {
  markScrollers();
  window.addEventListener("resize", markScrollers);
  document.addEventListener("toggle", markScrollers, true); // tables inside <details>
  initStudy();
  initCompare();
  initScreener();
  initExperiments();
  $$("[data-tabs]").forEach(wireTabs);
});
