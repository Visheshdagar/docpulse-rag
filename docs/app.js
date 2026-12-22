const STOP_WORDS = new Set([
  "a","an","and","are","as","at","be","by","can","do","does","for","from","how",
  "i","if","in","into","is","it","its","of","on","or","our","should","that",
  "the","their","them","this","to","we","what","when","where","which","who","why","will","with"
]);

function tokenize(text) {
  const matches = text.toLowerCase().match(/[a-z0-9]+(?:[-_][a-z0-9]+)*/g) || [];
  const tokens = [];
  for (const raw of matches) {
    const parts = [raw];
    if (raw.includes("-") || raw.includes("_")) {
      for (const p of raw.split(/[-_]/)) {
        if (p.length > 1) parts.push(p);
      }
    }
    for (const t of parts) {
      if (!STOP_WORDS.has(t) && t.length > 1) tokens.push(t);
    }
  }
  return tokens;
}

class ClientRetriever {
  constructor(chunks, rrfK = 60) {
    this.chunks = chunks;
    this.rrfK = rrfK;
    this.k1 = 1.5;
    this.b = 0.75;
    this.tfs = [];
    this.df = new Map();
    this.lengths = [];

    for (const c of chunks) {
      const toks = tokenize(`${c.doc_title} ${c.section} ${c.text}`);
      const tf = new Map();
      for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
      this.tfs.push(tf);
      this.lengths.push(toks.length);
      for (const t of tf.keys()) this.df.set(t, (this.df.get(t) || 0) + 1);
    }

    const n = chunks.length || 1;
    this.avgLen = this.lengths.reduce((a, b) => a + b, 0) / n;
    this.idf = new Map();
    for (const [term, df] of this.df.entries()) {
      this.idf.set(term, Math.log((n + 1) / (df + 1)) + 1.0);
    }

    this.vectors = this.tfs.map((tf) => {
      const vec = new Map();
      let sq = 0;
      for (const [term, count] of tf.entries()) {
        const w = (1 + Math.log(count)) * this.idf.get(term);
        vec.set(term, w);
        sq += w * w;
      }
      const norm = Math.sqrt(sq) || 1;
      for (const [term, w] of vec.entries()) vec.set(term, w / norm);
      return vec;
    });
  }

  search(query, topK = 3, mode = "hybrid") {
    const start = performance.now();
    const qToks = tokenize(query);
    const n = this.chunks.length;

    // BM25
    const bm25 = new Array(n).fill(0);
    for (const term of qToks) {
      const df = this.df.get(term) || 0;
      if (!df) continue;
      const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
      for (let i = 0; i < n; i++) {
        const freq = this.tfs[i].get(term) || 0;
        if (!freq) continue;
        const dl = this.lengths[i];
        const denom = freq + this.k1 * (1 - this.b + this.b * (dl / (this.avgLen || 1)));
        bm25[i] += idf * ((freq * (this.k1 + 1)) / denom);
      }
    }

    // TF-IDF cosine
    const qTf = new Map();
    for (const t of qToks) qTf.set(t, (qTf.get(t) || 0) + 1);
    const qVec = new Map();
    let qSq = 0;
    for (const [term, count] of qTf.entries()) {
      if (!this.idf.has(term)) continue;
      const w = (1 + Math.log(count)) * this.idf.get(term);
      qVec.set(term, w);
      qSq += w * w;
    }
    const qNorm = Math.sqrt(qSq);
    const vecScores = new Array(n).fill(0);
    if (qNorm > 0) {
      for (const [term, w] of qVec.entries()) qVec.set(term, w / qNorm);
      for (let i = 0; i < n; i++) {
        let dot = 0;
        for (const [term, w] of qVec.entries()) dot += w * (this.vectors[i].get(term) || 0);
        vecScores[i] = dot;
      }
    }

    const idxList = Array.from({ length: n }, (_, i) => i);
    const bm25Ranks = new Map();
    [...idxList].sort((a, b) => bm25[b] - bm25[a]).forEach((idx, r) => bm25Ranks.set(idx, r + 1));
    const vecRanks = new Map();
    [...idxList].sort((a, b) => vecScores[b] - vecScores[a]).forEach((idx, r) => vecRanks.set(idx, r + 1));

    const rrf = idxList.map((i) =>
      (bm25[i] > 0 ? 1 / (this.rrfK + bm25Ranks.get(i)) : 0) +
      (vecScores[i] > 0 ? 1 / (this.rrfK + vecRanks.get(i)) : 0)
    );

    const primary = mode === "bm25" ? bm25 : mode === "vector" ? vecScores : rrf;
    const ranked = idxList
      .sort((a, b) => (primary[b] - primary[a]) || (vecScores[b] - vecScores[a]) || (bm25[b] - bm25[a]))
      .slice(0, topK)
      .map((idx, i) => ({
        ...this.chunks[idx],
        rank: i + 1,
        score: primary[idx],
        bm25_score: bm25[idx],
        vector_score: vecScores[idx],
        rrf_score: rrf[idx],
      }));

    const latencyMs = performance.now() - start;
    return { ranked, latencyMs };
  }
}

function synthesizeAnswer(question, ranked) {
  if (!ranked.length || (ranked[0].bm25_score <= 0 && ranked[0].vector_score < 0.08)) {
    return {
      abstained: true,
      confidence: 0,
      answer: "I do not have enough grounded evidence in the indexed documents to answer confidently. Try rephrasing with engineering handbook terms.",
    };
  }
  const qToks = new Set(tokenize(question));
  const candidates = [];
  ranked.forEach((chunk, idx) => {
    const markerIdx = idx + 1;
    const sentences = chunk.text.split(/(?<=[.!?])\s+/).filter((s) => s.trim().length >= 20);
    for (const s of sentences) {
      const sToks = tokenize(s);
      if (!sToks.length) continue;
      const overlap = sToks.filter((t) => qToks.has(t)).length;
      if (overlap === 0 && markerIdx > 1) continue;
      const score = overlap / Math.max(1, Math.sqrt(qToks.size)) + 1 / (markerIdx + 0.5) + chunk.vector_score;
      candidates.push({ score, text: s.trim(), marker: `[S${markerIdx}]` });
    }
  });
  candidates.sort((a, b) => b.score - a.score);
  const picked = [];
  const seen = new Set();
  for (const c of candidates) {
    const norm = c.text.toLowerCase();
    if (seen.has(norm)) continue;
    seen.add(norm);
    picked.push(`${c.text} ${c.marker}`);
    if (picked.length >= 3) break;
  }
  const confidence = Math.min(1, Math.max(...ranked.map((c) => c.vector_score)) * 1.35 + (ranked[0].bm25_score > 1 ? 0.15 : 0));
  return {
    abstained: false,
    confidence,
    answer: picked.length ? picked.join(" ") : `${ranked[0].text.slice(0, 300)} [S1]`,
  };
}

let state = { mode: "hybrid", retriever: null, bundle: null };

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function renderQuery() {
  const input = document.getElementById("query-input");
  const topK = parseInt(document.getElementById("topk-select").value, 10);
  const q = input.value.trim();
  if (!q || !state.retriever) return;

  const { ranked, latencyMs } = state.retriever.search(q, topK, state.mode);
  const { abstained, confidence, answer } = synthesizeAnswer(q, ranked);

  document.getElementById("mode-indicator").textContent = state.mode;
  document.getElementById("latency-badge").textContent = `Latency: ${latencyMs.toFixed(2)} ms`;
  const confBadge = document.getElementById("confidence-badge");
  confBadge.textContent = abstained ? "Abstained (Low Evidence)" : `Confidence: ${(confidence * 100).toFixed(0)}%`;
  confBadge.className = abstained ? "badge badge-warn" : "badge";

  document.getElementById("answer-text").textContent = answer;

  const citEl = document.getElementById("citations-list");
  citEl.innerHTML = abstained
    ? ""
    : ranked
        .map(
          (c, i) => `
      <div class="citation-item">
        <div class="cit-head">
          <span><span class="cit-marker">[S${i + 1}]</span> ${escapeHtml(c.doc_title)} — ${escapeHtml(c.section)}</span>
          <span class="cit-marker">${c.score.toFixed(4)}</span>
        </div>
        <p class="cit-excerpt">${escapeHtml(c.text.slice(0, 190))}${c.text.length > 190 ? "..." : ""}</p>
      </div>`
        )
        .join("");

  const chunksEl = document.getElementById("chunks-list");
  chunksEl.innerHTML = ranked
    .map(
      (c) => `
    <div class="chunk-card">
      <div class="chunk-head">
        <div>
          <div class="chunk-title">#${c.rank} · ${escapeHtml(c.doc_title)}</div>
          <div class="chunk-section">${escapeHtml(c.section)} · ${escapeHtml(c.chunk_id)}</div>
        </div>
      </div>
      <p class="chunk-text">${escapeHtml(c.text)}</p>
      <div class="score-pills">
        <span class="score-pill ${state.mode === "hybrid" ? "primary" : ""}">RRF ${c.rrf_score.toFixed(4)}</span>
        <span class="score-pill ${state.mode === "bm25" ? "primary" : ""}">BM25 ${c.bm25_score.toFixed(3)}</span>
        <span class="score-pill ${state.mode === "vector" ? "primary" : ""}">Vec ${c.vector_score.toFixed(3)}</span>
      </div>
    </div>`
    )
    .join("");
}

async function init() {
  const res = await fetch("data/demo_bundle.json");
  const bundle = await res.json();
  state.bundle = bundle;
  state.retriever = new ClientRetriever(bundle.chunks, bundle.stats.rrf_k || 60);

  document.getElementById("stats-row").innerHTML = `
    <div class="stat-chip"><strong>${bundle.stats.document_count}</strong>documents</div>
    <div class="stat-chip"><strong>${bundle.stats.chunk_count}</strong>chunks</div>
    <div class="stat-chip"><strong>${bundle.stats.vocabulary_size}</strong>terms</div>
    <div class="stat-chip"><strong>k=${bundle.stats.rrf_k}</strong>RRF constant</div>
  `;

  document.getElementById("sample-chips").innerHTML = bundle.sample_questions
    .map((q) => `<button class="sample-chip" type="button">${escapeHtml(q)}</button>`)
    .join("");

  document.querySelectorAll(".sample-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("query-input").value = btn.textContent;
      renderQuery();
    });
  });

  document.getElementById("benchmark-body").innerHTML = bundle.benchmarks
    .map(
      (b) => `
    <tr>
      <td><strong>${escapeHtml(b.mode.toUpperCase())}</strong></td>
      <td class="mono">${(b.recall_at_1 * 100).toFixed(1)}%</td>
      <td class="mono">${(b.recall_at_k * 100).toFixed(1)}%</td>
      <td class="mono">${b.mrr.toFixed(4)}</td>
      <td class="mono">${(b.avg_keyword_coverage * 100).toFixed(1)}%</td>
      <td class="mono">${b.avg_latency_ms.toFixed(3)} ms</td>
    </tr>`
    )
    .join("");

  document.getElementById("docs-grid").innerHTML = bundle.documents
    .map(
      (d) => `
    <div class="doc-item">
      <h3>${escapeHtml(d.title)}</h3>
      <p>${escapeHtml(d.doc_id)}.md · ${d.chunk_count} chunks · ${d.word_count} words</p>
    </div>`
    )
    .join("");

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
      renderQuery();
    });
  });

  document.getElementById("topk-select").addEventListener("change", renderQuery);
  document.getElementById("ask-btn").addEventListener("click", renderQuery);
  document.getElementById("query-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") renderQuery();
  });

  if (bundle.sample_questions.length) {
    document.getElementById("query-input").value = bundle.sample_questions[0];
    renderQuery();
  }
}

init();
