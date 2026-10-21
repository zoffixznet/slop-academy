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
    const types = ["queued", "running", "cancelling", "warning", "engine", "column", "progress", "token", "status"];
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
  container.innerHTML = `<div class="sheet"><div class="answer-head"><span class="state cancelled" data-live-state>working</span><span class="small" data-draft-note hidden>Draft: the citation and guard checks run once it is complete</span><span class="spacer"></span><button class="btn quiet" type="button" data-cancel>Cancel</button></div><div class="answer-text draft" data-draft hidden></div><ol class="progress-log" data-log></ol></div>`;
  $("[data-cancel]", container).addEventListener("click", () => postJSON(`/api/jobs/${jobId}/cancel`, {}).catch(() => {}));
  const log = $("[data-log]", container);
  const draft = $("[data-draft]", container);
  const note = $("[data-draft-note]", container);
  const state = $("[data-live-state]", container);
  return (e) => {
    if (e.type === "token") {
      // The answer as the model writes it. It stays a draft until the checks pass on the
      // complete text; the final status event replaces the whole sheet with the checked result.
      draft.hidden = note.hidden = false;
      draft.textContent += e.data.text;
      state.textContent = "writing";
      return;
    }
    const text = describe(e);
    if (!text) return;
    if (e.type === "progress" && e.data.event === "engine.step" && e.data.step === "generate_retry") {
      // The draft failed its checks and the engine is starting over.
      draft.textContent = "";
      draft.hidden = note.hidden = true;
      state.textContent = "retrying";
    }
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

function wireTabs(root) {
  const tabs = $$("[data-tab]", root);
  tabs.forEach((tab) => tab.addEventListener("click", () => {
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
    $$("[data-panel]", root).forEach((p) => { p.hidden = p.dataset.panel !== tab.dataset.tab; });
  }));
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
      watch(data.job.id);
    } catch (err) {
      box.innerHTML = failureHTML({ status: "failed", error: err.message });
      $("button[type=submit]", form).disabled = false;
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initStudy();
  initCompare();
  initScreener();
  $$("[data-tabs]").forEach(wireTabs);
});
