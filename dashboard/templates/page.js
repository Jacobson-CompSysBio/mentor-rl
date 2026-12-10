// Tabs and the Versions, Question types, Tools, and Data sources panels.
// Uses compare.js and charts.js, which render.py places before this file.

// Rates the dashboard shows when a gate report has them (dashboard/gates.py HEADLINE).
const METRICS = {
  structured_answer_accuracy: "Structured answer accuracy", status_exact: "status exact", result_exact: "result exact",
  continuation_decision_exact: "decision exact", exact_tool_argument: "tool argument exact", structured_json_valid: "valid JSON",
  // S2 reports.
  structured_accuracy: "Structured accuracy", status_accuracy: "status", result_accuracy: "result",
  continuation_decision_accuracy: "decision", provenance_accuracy: "provenance",
  blocked_reason_presence_accuracy: "blocker presence", exact_tool_calls: "exact tool calls", valid_trajectory: "valid trajectory",
};
const NORMALIZES = {
  trim_spaces: "trims spaces", ignore_case: "ignores case", strip_numeric_version_suffix: "strips a numeric `.N` version suffix",
};

function select(name, options, chosen) {
  return `<select name="${name}">` + options.map(([value, text]) =>
    `<option value="${esc(value)}"${value === chosen ? " selected" : ""}>${esc(text)}</option>`).join("") + "</select>";
}

function verdict(gate) {
  return gate.passed === true ? "passed" : gate.passed === false ? "failed" : "no verdict";
}

// ---- Versions tab ----

function changelogView(data, shown) {
  // Every version, newest first, with its stated change, description, and gate results.
  const rows = data.versions.slice().reverse().map((v) => {
    const gate = v.gate
      ? `<span class="${v.gate.passed ? "ok" : "bad"}">${verdict(v.gate)}</span> <span class="mono small muted">${esc(v.gate.run)}</span>` +
        (v.vs_previous && v.vs_previous.reasons.length
          ? `<br><span class="small muted">vs ${esc(v.vs_previous.version)}: ${esc(v.vs_previous.reasons.join("; "))}</span>` : "")
      : '<span class="muted">no gate run</span>';
    const summary = v.summary ? inline(v.summary) : '<span class="muted">no summary yet</span>';
    const change = v.description ? `<details><summary>${summary}</summary><p>${inline(v.description)}</p></details>` : summary;
    const rates = shown.map((name) => `<td class="num">${!(v.gate && name in v.gate.metrics) ? "—"
      : rate(v.gate.metrics[name]) + (v.gate.rows ? `<br><span class="se">± ${points(stderr(v.gate.metrics[name], v.gate.rows))}</span>` : "")}</td>`).join("");
    const splitRows = v.splits?.rows && Object.entries(v.splits.rows)
      .map(([split, rows]) => `${number(rows)} ${esc(split)}`).join(" · ");
    const corpus = v.gold.length ? `${number(v.gold.length)} gold traces`
      : splitRows ? `${v.corpus_kind === "candidate" ? "Candidate · " : ""}${splitRows}`
        : '<span class="muted">not on disk</span>';
    return `<tr><td><b>${esc(v.version)}</b>${v.version === data.current ? ' <span class="small muted">current</span>' : ""}</td>` +
      `<td>${change}</td><td>${corpus}</td>` +
      `<td>${gate}</td>${rates}</tr>`;
  }).join("");
  return `<h2>Versions <span class="count">${data.versions.length}</span></h2>` +
    '<p class="muted small">Open a change to read the longer description from <code>dashboard/descriptions</code>.</p>' +
    '<div class="table-wrap"><table class="changelog"><thead><tr><th>Version</th><th>Change</th><th>Corpus</th><th>Gate</th>' +
    shown.map((name) => `<th class="num">${METRICS[name]}</th>`).join("") + `</tr></thead><tbody>${rows}</tbody></table></div>`;
}

function versionsView(data, metric) {
  // A column per version for one gate rate, with the gate's pass mark, then the changelog.
  const metrics = Object.keys(METRICS).filter((name) => data.versions.some((v) => v.gate && name in v.gate.metrics));
  let html = "";
  const chosen = metrics.includes(metric) ? metric : metrics[0];
  if (chosen) {
    // The pass mark of the newest version whose gate sets one for this rate.
    const marked = data.versions.slice().reverse().find((v) => v.gate && chosen in v.gate.thresholds);
    const threshold = marked && {
      value: marked.gate.thresholds[chosen],
      label: `${marked.gate.profile || `${marked.version} gate`} ${rate(marked.gate.thresholds[chosen])}`,
    };
    const items = data.versions.map((v) => {
      const value = v.gate && chosen in v.gate.metrics ? v.gate.metrics[chosen] : null;
      const rows = value === null ? null : v.gate.rows;
      const tip = value === null ? `${v.version}: ${v.gate ? "this report has no such rate" : "no gate run"}`
        : `${v.version}: ${withSE(value, rows)}${rows ? ` of ${number(rows)} rows` : ""}\n${verdict(v.gate)} · ${v.gate.run}\n` +
          `${v.gate.profile || "no profile"} · history ${v.gate.history_policy}`;
      return { label: v.version, value, se: value === null ? null : stderr(value, rows), tip };
    });
    html += `<h2>${METRICS[chosen]} by version</h2>` +
      (metrics.length > 1 ? `<p class="controls"><label>Rate ${select("metric", metrics.map((m) => [m, METRICS[m]]), chosen)}</label></p>` : "") +
      columnChart({ items, threshold, label: `${METRICS[chosen]} by version` }) +
      '<p class="muted small">Each column is the version\'s pinned gate run. Runs do not all compare directly; the table notes where they differ. ' +
      "± is one standard error, √(p(1−p)/n), over the run's test rows; over tens of thousands of rows it is a fraction of a point, " +
      "so the whiskers can be too short to see. It covers which rows the panel drew, not differences between training runs.</p>";
  }
  return html + changelogView(data, metrics);
}

// ---- Question types tab ----

function typeOrder(x, y) {
  return x.localeCompare(y, "en", { numeric: true });
}

const BIN_WIDTHS = [["0.01", "1%"], ["0.02", "2%"], ["0.05", "5%"], ["0.1", "10%"]];
const types = (n) => `${number(n)} type${n === 1 ? "" : "s"}`;

function distributionView(v, compareTo, valueOf, metric, threshold, width) {
  // A histogram of one version's per-type rates from 0 to 100%, with another
  // version's as a step line, a summary line per version, and a table view.
  const scored = (x) => Object.keys(x.gate.groups.rows).sort(typeOrder)
    .map((name) => ({ name, value: valueOf(x, name) })).filter((item) => item.value !== null);
  const items = scored(v), others = compareTo ? scored(compareTo) : null;
  const mine = binRates(items, width), theirs = others && binRates(others, width);
  const pct = (x) => `${Math.round(x * 100)}%`;
  const range = (b, i) => (i === mine.length - 1 ? `${pct(b.lo)} to 100%` : `${pct(b.lo)} to under ${pct(b.hi)}`);
  const bins = mine.map((b, i) => {
    const compare = theirs ? theirs[i].items.length : null;
    const listed = b.items.slice(0, 8).map((item) => `${item.name} ${rate(item.value)}`);
    const tip = `${range(b, i)}\n${v.version}: ${types(b.items.length)}` +
      (theirs ? `\n${compareTo.version}: ${types(compare)}` : "") +
      (listed.length ? `\n\n${listed.join("\n")}${b.items.length > 8 ? `\n… and ${b.items.length - 8} more` : ""}` : "");
    return { lo: b.lo, hi: b.hi, count: b.items.length, compare, tip };
  });
  const spread = (x, list) => {
    const values = list.map((item) => item.value).sort((a, b) => a - b);
    if (!values.length) return `<b>${esc(x.version)}</b>: no type has this rate`;
    const half = Math.floor(values.length / 2);
    const median = values.length % 2 ? values[half] : (values[half - 1] + values[half]) / 2;
    const unscored = Object.keys(x.gate.groups.rows).length - values.length;
    return `<b>${esc(x.version)}</b>: ${types(values.length)} · median ${rate(median)} · lowest ${rate(values[0])} · ` +
      `${number(values.filter((value) => value === 1).length)} at 100%` +
      (threshold ? ` · ${number(values.filter((value) => value < threshold.value).length)} below ${rate(threshold.value)}` : "") +
      (unscored ? ` · ${types(unscored)} without this rate` : "");
  };
  return '<h3 class="sub">Spread across question types</h3>' +
    `<p class="controls"><label>Bin width ${select("bins", BIN_WIDTHS, String(width))}</label></p>` +
    `<p class="spread">${spread(v, items)}</p>` + (compareTo ? `<p class="spread">${spread(compareTo, others)}</p>` : "") +
    histogram({ bins, threshold, label: `How ${METRICS[metric]} spreads across question types`,
      series: { value: v.version, compare: compareTo && compareTo.version, unit: "question types per bin" } }) +
    '<details class="table-view"><summary>Show as table</summary><div class="table-wrap"><table>' +
    `<thead><tr><th>${esc(METRICS[metric])}</th><th class="num">${esc(v.version)} types</th>` +
    (compareTo ? `<th class="num">${esc(compareTo.version)} types</th>` : "") + "</tr></thead><tbody>" +
    bins.map((b, i) => `<tr><td>${range(b, i)}</td><td class="num">${number(b.count)}</td>` +
      (compareTo ? `<td class="num">${number(b.compare)}</td>` : "") + "</tr>").join("") +
    "</tbody></table></div></details>";
}

function typesView(data, state) {
  // Accuracy by question type for one version, with another as dots, then every type described.
  // Per-type rates also get a histogram of how they spread.
  const gated = data.versions.filter((v) => v.gate && Object.keys(v.gate.groups.rows).length);
  let html = "";
  if (gated.length) {
    const v = gated.find((x) => x.version === state.version) || gated.find((x) => x.version === data.current) || gated[gated.length - 1];
    const earlier = gated.filter((x) => data.versions.indexOf(x) < data.versions.indexOf(v));
    // Compare with the nearest earlier evaluated version, else the newest later one.
    const compareTo = state.compare === "none" ? null
      : gated.find((x) => x.version === state.compare && x !== v) || earlier[earlier.length - 1] ||
        gated.filter((x) => x !== v).pop() || null;
    const rowsOf = (x) => x.gate.groups.rows;
    const metrics = Object.keys(METRICS).filter((m) => Object.values(rowsOf(v)).some((r) => m in r.rates));
    const metric = metrics.includes(state.metric) ? state.metric : metrics[0];
    const byType = v.gate.groups.by === "question type";
    const names = Object.keys(rowsOf(v)).sort(typeOrder);
    const families = {};
    for (const name of names) {
      const family = byType ? familyOf(name) : data.stage;
      (families[family] = families[family] || []).push(name);
    }
    const valueOf = (x, name) => (x && rowsOf(x)[name] && metric in rowsOf(x)[name].rates ? rowsOf(x)[name].rates[metric] : null);
    const rowsIn = (x, name) => (x && rowsOf(x)[name] ? rowsOf(x)[name].total : null);
    const shown = (x, name) => (valueOf(x, name) === null ? "—" : withSE(valueOf(x, name), rowsIn(x, name)));
    // A change always runs from the older of the two versions to the newer one.
    const [older, newer] = compareTo && data.versions.indexOf(compareTo) > data.versions.indexOf(v) ? [v, compareTo] : [compareTo, v];
    const moved = (name) => (valueOf(older, name) === null || valueOf(newer, name) === null ? null
      : change(valueOf(older, name), rowsIn(older, name), valueOf(newer, name), rowsIn(newer, name)));
    const groups = Object.entries(families).map(([family, members]) => ({
      title: byType ? `${family} ${(data.families[family] || {}).title || ""}` : `${data.stage} question families`,
      rows: members.map((name) => {
        const value = valueOf(v, name), compare = valueOf(compareTo, name), total = rowsIn(v, name);
        const sublabel = byType ? v.names[name] || "" : (data.families[name] || {}).title || "";
        const step = compareTo && moved(name) ? `\n${older.version} → ${newer.version}: ${moved(name)} pts` : "";
        const tip = `${name} ${sublabel}\n${v.version}: ${shown(v, name)}${total ? ` of ${number(total)} rows` : ""}` +
          (compareTo ? `\n${compareTo.version}: ${shown(compareTo, name)}${step}` : "");
        return { label: name, sublabel, value, se: value === null ? null : stderr(value, total), compare, tip, name };
      }),
    }));
    const threshold = metric in v.gate.thresholds
      ? { value: v.gate.thresholds[metric], label: `${v.gate.profile || "gate"} ${rate(v.gate.thresholds[metric])} (overall)` } : null;
    html += `<h2>${METRICS[metric]} by ${v.gate.groups.by}</h2>` +
      '<p class="controls">' +
      `<label>Version ${select("version", gated.map((x) => [x.version, x.version]), v.version)}</label> ` +
      `<label>Compare with ${select("compare", [["none", "none"], ...gated.filter((x) => x !== v).map((x) => [x.version, x.version])], compareTo ? compareTo.version : "none")}</label> ` +
      (metrics.length > 1 ? `<label>Rate ${select("metric", metrics.map((m) => [m, METRICS[m]]), metric)}</label>` : "") + "</p>" +
      (byType ? distributionView(v, compareTo, valueOf, metric, threshold,
        BIN_WIDTHS.some(([w]) => w === state.bins) ? Number(state.bins) : 0.05) +
        '<h3 class="sub">Each question type</h3>' : "") +
      barRows({ groups, threshold, series: { value: v.version, compare: compareTo && compareTo.version },
        label: `${METRICS[metric]} by ${v.gate.groups.by}` }) +
      '<p class="muted small">Whiskers and ± give one standard error, √(p(1−p)/n), over the ' +
      `${byType ? "type" : "family"}'s test rows. It reflects which rows the panel drew, not how much a retrained model would differ, ` +
      "and it is 0 at 0% and 100%, which understates the uncertainty of a rate over few rows.</p>" +
      (threshold ? `<p class="muted small">The gate applies its pass mark to the overall rate; per-${byType ? "type" : "family"} rates are diagnostics.</p>` : "") +
      '<details class="table-view"><summary>Show as table</summary><div class="table-wrap"><table>' +
      `<thead><tr><th>${byType ? "Type" : "Family"}</th><th>Name</th><th class="num">${esc(v.version)} ± SE</th>` +
      (compareTo ? `<th class="num">${esc(compareTo.version)} ± SE</th>` +
        `<th class="num">${esc(older.version)} → ${esc(newer.version)}, pts ± SE</th>` : "") + "</tr></thead><tbody>" +
      groups.flatMap((g) => g.rows).map((r) => `<tr><td class="mono">${esc(r.label)}</td><td>${esc(r.sublabel)}</td>` +
        `<td class="num">${shown(v, r.name)}</td>` +
        (compareTo ? `<td class="num">${shown(compareTo, r.name)}</td><td class="num">${moved(r.name) || "—"}</td>` : "") +
        "</tr>").join("") + "</tbody></table></div></details>";
  } else {
    html += '<p class="muted">No version of this stage has a gate run yet, so there are no accuracies to chart.</p>';
  }
  return html + catalogView(data);
}

// ---- Models tab ----

const modelName = (m) => `${m.model} ${m.method}`;
const structuredRate = (pair) => (pair ? pair[0] / pair[1] : null);

function wandbLink(path) {
  // entity/project/run-id, as the registry pins it, links to the run's W&B page.
  const parts = (path || "").split("/");
  return parts.length === 3
    ? `<a href="https://wandb.ai/${parts.map(encodeURIComponent).join("/").replace(/\/([^/]+)$/, "/runs/$1")}" ` +
      `target="_blank" rel="noopener">${esc(parts[2])}</a>` : '<span class="muted">—</span>';
}

function modelsView(data, state) {
  // For one corpus version, every model the registry lists as trained on it:
  // structured accuracy on the version's panel as a dot with its standard
  // error, the change from the version's reference model, then accuracy by
  // question type for one model with another as a lighter dot.
  const listed = [...new Set(data.models.map((m) => m.version))];
  const version = listed.includes(state.version) ? state.version
    : listed.includes(data.current) ? data.current : listed[listed.length - 1];
  const runs = data.models.filter((m) => m.version === version);
  const scored = runs.filter((m) => m.gate && m.gate.structured);
  const reference = scored[0] || null;
  const overall = (m) => (m.gate ? m.gate.structured : null);
  const shownRate = (pair) => (pair ? withSE(pair[0] / pair[1], pair[1]) : "—");
  const marked = scored.find((m) => ["structured_answer_accuracy", "structured_accuracy"].some((k) => k in m.gate.thresholds));
  const markKey = marked && ["structured_answer_accuracy", "structured_accuracy"].find((k) => k in marked.gate.thresholds);
  const threshold = marked && { value: marked.gate.thresholds[markKey],
    label: `${marked.gate.profile || "gate"} ${rate(marked.gate.thresholds[markKey])}` };
  const status = (m) => (!m.gate ? "pending" : `${m.gate.split} · ${verdict(m.gate)}`);
  const tipOf = (m) => `${modelName(m)} on ${data.stage} ${version}\n` + (m.gate
    ? `${shownRate(overall(m))}${overall(m) ? ` of ${number(overall(m)[1])} ${m.gate.split} rows` : ""}\n` +
      `${verdict(m.gate)} · ${m.gate.run}\n${m.gate.profile || "no profile"} · history ${m.gate.history_policy}` +
      (m.reasons.length ? `\nnot directly comparable with ${m.reference}: ${m.reasons.join("; ")}` : "")
    : "no finished evaluation yet") + (m.note ? `\n${m.note}` : "");
  const groups = [{ title: `${data.stage} ${version}`, note: `${number(scored.length)} of ${number(runs.length)} models scored`,
    rows: runs.map((m) => {
      const pair = overall(m);
      return { label: m.model, sublabel: `${m.method} · ${status(m)}`, value: structuredRate(pair),
        se: pair ? stderr(pair[0] / pair[1], pair[1]) : null, tip: tipOf(m) };
    }) }];
  const versionRecord = data.versions.find((v) => v.version === version);
  let html = `<h2>Model runs for ${esc(data.stage)} ${esc(version)}</h2>` +
    (listed.length > 1 ? `<p class="controls"><label>Corpus version ${select("version", listed.map((x) => [x, x]), version)}</label></p>` : "") +
    (versionRecord && versionRecord.summary ? `<p class="muted small">${esc(version)}: ${inline(versionRecord.summary)}</p>` : "") +
    barRows({ groups, threshold, series: { value: "structured accuracy" }, label: `Structured accuracy by model on ${data.stage} ${version}` }) +
    '<div class="table-wrap"><table class="changelog"><thead><tr><th>Model</th><th>Method</th><th>Run</th>' +
    '<th class="num">Structured accuracy ± SE</th>' +
    (reference ? `<th class="num">vs ${esc(modelName(reference))}, pts ± SE</th>` : "") +
    "<th>Gate</th><th>W&amp;B</th><th>Notes</th></tr></thead><tbody>" +
    runs.map((m) => {
      const pair = overall(m);
      // A change is shown only between runs that compare directly.
      const moved = !(pair && reference && m !== reference) ? "—"
        : m.reasons.length ? '<span class="muted">not comparable</span>' : pairChange(reference.gate.structured, pair);
      const notes = [m.note ? esc(m.note) : "", m.reasons.length
        ? `<span class="warn">Not directly comparable with ${esc(m.reference)}: ${esc(m.reasons.join("; "))}.</span>` : ""]
        .filter(Boolean).join("<br>");
      return `<tr><td><b>${esc(m.model)}</b></td><td>${esc(m.method)}</td>` +
        `<td>${m.gate ? `<span class="mono small">${esc(m.gate.run)}</span><br><span class="small muted">${esc(m.gate.split)} panel</span>`
          : '<span class="muted">pending</span>'}</td>` +
        `<td class="num">${pair ? headline(pair[0] / pair[1], pair[1]) : "—"}</td>` +
        (reference ? `<td class="num">${m === reference ? '<span class="muted">reference</span>' : moved}</td>` : "") +
        `<td>${m.gate ? `<span class="${m.gate.passed ? "ok" : "bad"}">${verdict(m.gate)}</span>` : '<span class="muted">—</span>'}</td>` +
        `<td>${wandbLink(m.wandb)}</td><td class="small">${notes}</td></tr>`;
    }).join("") + "</tbody></table></div>" +
    '<p class="muted small">Structured accuracy leaves out free-text summaries and explanations. ' +
    "± is one standard error, √(p(1−p)/n), over the run's panel rows; it covers which rows the panel drew, " +
    "not differences between training runs, and it is 0 at 0% and 100%. The change from the reference uses the " +
    "unpaired error of a difference; both runs score the same rows, so the true error is somewhat smaller.</p>";
  if (!scored.length) return html;

  // Accuracy by question type (by question family in S0) for one model, with another as a lighter dot.
  const model = scored.find((m) => modelName(m) === state.model) || scored[scored.length - 1];
  const others = scored.filter((m) => m !== model);
  const compareTo = state.compare === "none" ? null
    : others.find((m) => modelName(m) === state.compare) || (model === reference ? others[0] : reference) || null;
  const byType = model.gate.groups.by === "question type";
  const pairOf = (m, name) => (m && m.gate.structured_groups[name]) || null;
  const names = Object.keys(model.gate.structured_groups).filter((name) => pairOf(model, name)).sort(typeOrder);
  const families = {};
  for (const name of names) (families[byType ? familyOf(name) : data.stage] = families[byType ? familyOf(name) : data.stage] || []).push(name);
  const typeGroups = Object.entries(families).map(([family, members]) => ({
    title: byType ? `${family} ${(data.families[family] || {}).title || ""}` : `${data.stage} question families`,
    rows: members.map((name) => {
      const mine = pairOf(model, name), theirs = pairOf(compareTo, name);
      const sublabel = byType ? (versionRecord && versionRecord.names[name]) || "" : (data.families[name] || {}).title || "";
      const step = theirs ? `\n${modelName(model)} − ${modelName(compareTo)}: ${pairChange(theirs, mine)} pts` : "";
      return { label: name, sublabel, value: structuredRate(mine), se: stderr(mine[0] / mine[1], mine[1]),
        compare: structuredRate(theirs),
        tip: `${name} ${sublabel}\n${modelName(model)}: ${shownRate(mine)} of ${number(mine[1])} rows` +
          (compareTo ? `\n${modelName(compareTo)}: ${shownRate(theirs)}${step}` : "") };
    }),
  }));
  const options = scored.map((m) => [modelName(m), modelName(m)]);
  html += `<h2>Structured accuracy by ${model.gate.groups.by}</h2>` +
    `<p class="controls"><label>Model ${select("model", options, modelName(model))}</label> ` +
    `<label>Compare with ${select("compare", [["none", "none"], ...options.filter(([name]) => name !== modelName(model))],
      compareTo ? modelName(compareTo) : "none")}</label></p>` +
    (compareTo && compareTo.reasons.concat(model.reasons).length
      ? `<p class="warn small">These two runs do not compare directly: ${esc([...new Set(compareTo.reasons.concat(model.reasons))].join("; "))}.</p>` : "") +
    barRows({ groups: typeGroups, threshold, series: { value: modelName(model), compare: compareTo && modelName(compareTo) },
      label: `Structured accuracy by ${model.gate.groups.by}, ${modelName(model)}` }) +
    (threshold ? '<p class="muted small">The gate applies its pass mark to the overall rate; per-type rates are diagnostics.</p>' : "") +
    '<details class="table-view"><summary>Show every model as a table</summary><div class="table-wrap"><table>' +
    `<thead><tr><th>${byType ? "Type" : "Family"}</th>` +
    scored.map((m) => `<th class="num">${esc(modelName(m))} ± SE</th>`).join("") + "</tr></thead><tbody>" +
    names.map((name) => `<tr><td class="mono">${esc(name)}</td>` +
      scored.map((m) => `<td class="num">${shownRate(pairOf(m, name))}</td>`).join("") + "</tr>").join("") +
    "</tbody></table></div></details>";
  return html;
}

function catalogView(data) {
  // Every question family and type, with its description, rows, and gold outcomes in one version.
  const hasCatalog = (v) => v.gold.length || Object.keys(v.splits?.types || {}).length;
  const v = data.versions.find((x) => x.version === data.current && hasCatalog(x)) ||
    data.versions.slice().reverse().find(hasCatalog);
  const outcomes = {};
  if (v) for (const g of v.gold) (outcomes[g.type] = outcomes[g.type] || []).push(g.outcome);
  const types = [...new Set([...Object.keys(data.type_text), ...Object.keys(outcomes),
    ...Object.keys((v && v.splits && v.splits.types) || {})])].sort(typeOrder);
  const families = Object.keys(data.families).filter((f) => /^S\d/.test(f));
  for (const type of types) if (!families.includes(familyOf(type))) families.push(familyOf(type));
  families.sort(typeOrder);
  const split = (type) => (v && v.splits && v.splits.types[type]) || null;
  return `<h2>Question types${v ? ` <span class="count">in ${esc(v.version)}</span>` : ""}</h2>` +
    '<p class="muted small">Descriptions come from <code>dashboard/descriptions</code>; rows and outcomes come from the data.</p>' +
    (v?.gold.length ? `<p class="downloads">Download ${esc(v.version)} ${downloadButtons(v, "gold", v.gold.length)}</p>` : "") +
    families.map((family) => {
      const info = data.families[family] || {};
      const members = types.filter((t) => familyOf(t) === family);
      return `<section class="family"><h3>${esc(family)} ${esc(info.title || "")}</h3>` +
        (info.description ? `<p class="type-text">${inline(info.description)}</p>` : "") +
        (members.length ? members.map((type) => {
          const counts = split(type);
          const rows = counts ? SPLITS.map((s) => `${s} ${counts[s] === undefined ? "—" : number(counts[s])}`).join(" · ") : "";
          return `<div class="catalog-type"><div><span class="mono">${esc(type)}</span> <span class="name">${esc(v?.names?.[type] || "")}</span></div>` +
            (data.type_text[type] ? `<p class="type-text">${inline(data.type_text[type])}</p>` : "") +
            (rows || outcomes[type] ? `<p class="meta small">${rows}${rows && outcomes[type] ? "<br>" : ""}` +
              (outcomes[type] ? `gold outcomes: ${esc(outcomes[type].join("; "))}` : "") + "</p>" : "") + "</div>";
        }).join("") : '<p class="muted small">No rows yet.</p>') + "</section>";
    }).join("");
}

// ---- Tools tab ----

function toolsView(data) {
  // The tools offered to the model, written up like a package's API reference.
  const t = data.tools;
  if (!t.tools.length && !t.other.length) return '<p class="muted">No tool definitions found for this stage.</p>';
  const params = (list) => (list.length
    ? '<table class="params"><thead><tr><th>Parameter</th><th>Type</th><th></th><th>Notes</th></tr></thead><tbody>' +
      list.map((p) => `<tr><td><code>${esc(p.name)}</code></td><td>${esc(p.type)}</td>` +
        `<td class="small muted">${p.required ? "required" : "optional"}</td><td>${p.notes.map(inline).join("; ")}</td></tr>`).join("") +
      "</tbody></table>" : '<p class="muted small">No parameters.</p>');
  const returns = (map) => (Object.keys(map).length
    ? '<table class="params"><thead><tr><th>Status</th><th>Result fields</th></tr></thead><tbody>' +
      Object.entries(map).map(([status, fields]) => `<tr><td><code>${esc(status)}</code></td>` +
        `<td>${(Array.isArray(fields) ? fields : Object.keys(fields)).map((f) => `<code>${esc(f)}</code>`).join(", ")}</td></tr>`).join("") +
      "</tbody></table>" : "");
  const signature = (tool) => `${tool.name}(${tool.parameters.map((p) => `${p.name}: ${p.type}${p.required ? "" : " = None"}`).join(", ")})`;
  const doc = (tool) => {
    const text = t.text[tool.name] || tool.description;
    const facts = [];
    if (tool.normalizes.length) facts.push(`Input handling: ${tool.normalizes.map((n) => inline(NORMALIZES[n] || n.replace(/_/g, " "))).join(", ")}.`);
    if (tool.canonical_format) facts.push(`Canonical format: <code>${esc(tool.canonical_format)}</code>.`);
    if (tool.candidate_details) facts.push(`Each candidate's details: ${Object.entries(tool.candidate_details).map(([k, kind]) => `<code>${esc(k)}</code> (${esc(kind)})`).join(", ")}.`);
    if (tool.provenance_channel) facts.push(`Provenance channel: <code>${esc(tool.provenance_channel)}</code>.`);
    return `<section class="tooldoc" id="tool-${slug(tool.name)}"><h3><code>${esc(signature(tool))}</code></h3>` +
      (tool.families ? `<p class="small muted">Offered in ${esc(tool.families.join(", "))}.</p>` : "") +
      (text ? `<p>${inline(text)}</p>` : "") + "<h4>Parameters</h4>" + params(tool.parameters) +
      (Object.keys(tool.returns).length ? `<h4>Returns</h4>${returns(tool.returns)}` : "") +
      (facts.length ? `<p class="small">${facts.join("<br>")}</p>` : "") + "</section>";
  };
  return `<h2>Tools <span class="count">${t.tools.length}</span></h2>` +
    `<p class="muted small">The tool definitions in ${esc(t.version || "the current version")}'s rows, with result fields from the stage contract.` +
    (t.differs_in.length ? ` They differ in ${esc(t.differs_in.join(", "))}; the Compare tab shows how.` : " Every version on disk offers the same definitions.") + "</p>" +
    (t.text._all ? `<p>${inline(t.text._all)}</p>` : "") +
    '<nav class="chips">' + t.tools.map((tool) => `<a href="#tool-${slug(tool.name)}">${esc(tool.name)}</a>`).join("") + "</nav>" +
    t.tools.map(doc).join("") +
    (t.error_result ? '<section class="tooldoc"><h3>Errors</h3><p>Any tool can fail with a transport error. The result then has ' +
      `${(t.error_result.keys || []).map((k) => `<code>${esc(k)}</code>`).join(", ")}, with <code>status</code> <code>${esc(t.error_result.status)}</code> and <code>provenance</code> null.</p></section>` : "") +
    (t.other.length ? "<h2>Defined but not offered</h2>" + t.other.map((tool) =>
      `<section class="tooldoc"><h3><code>${esc(signature(tool))}</code></h3><p>${esc(tool.note)}</p>` +
      (Object.keys(tool.returns).length ? `<h4>Returns</h4>${returns(tool.returns)}` : "") + "</section>").join("") : "");
}

// ---- Raw data sources tab ----

function sourcesView(data) {
  // Every file the stage contracts pin: path, SHA-256, and the facts recorded beside it.
  const s = data.sources;
  if (!s || !s.pins.length) return '<p class="muted">This stage has no contract with pinned sources.</p>';
  const label = (name) => esc(name.replace(/_/g, " ").replace(/\./g, " › "));
  const sha = (value) => (value ? `<code title="${esc(value)}">${esc(value.slice(0, 12))}…</code>` : '<span class="muted">—</span>');
  const facts = (map) => Object.entries(map).map(([k, value]) => `${esc(k.replace(/_/g, " "))}: ${esc(typeof value === "number" ? number(value) : value)}`).join("<br>");
  return `<h2>Raw data sources <span class="count">${s.pins.length}</span></h2>` +
    `<p class="muted small">Pinned in ${s.files.map((file) => `<code>${esc(file)}</code>`).join(", ")}. Hover a hash to see all of it.</p>` +
    '<div class="table-wrap"><table class="sources"><thead><tr><th>Source</th><th>Path</th><th>SHA-256</th><th>Details</th></tr></thead><tbody>' +
    s.pins.map((pin) => `<tr><td>${label(pin.name)}</td><td><code>${esc(pin.path)}</code></td><td>${sha(pin.sha256)}</td>` +
      `<td class="small">${facts(pin.facts)}</td></tr>`).join("") + "</tbody></table></div>";
}

// ---- Wiring ----

function setHash(hash) {
  // Put the current view in the address bar so it can be linked. A page opened
  // from disk (file://) may refuse with a SecurityError; the view changes anyway.
  try {
    history.replaceState(null, "", hash);
  } catch (error) {
    // Nothing to do: only the address bar stays as it was.
  }
}

function wireTooltips() {
  // One tooltip for every [data-tip] element, on hover and on keyboard focus.
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  document.body.appendChild(tip);
  const place = (el, x, y) => {
    tip.textContent = el.dataset.tip;
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(x + 14, window.innerWidth - box.width - 8)}px`;
    tip.style.top = `${Math.min(y + 14, window.innerHeight - box.height - 8)}px`;
  };
  document.addEventListener("pointermove", (event) => {
    const el = event.target.closest && event.target.closest("[data-tip]");
    if (el) place(el, event.clientX, event.clientY); else tip.hidden = true;
  });
  document.addEventListener("focusin", (event) => {
    const el = event.target.closest && event.target.closest("[data-tip]");
    if (el) { const box = el.getBoundingClientRect(); place(el, box.left, box.bottom); }
  });
  document.addEventListener("focusout", () => { tip.hidden = true; });
}

function start() {
  const data = JSON.parse(document.getElementById("dashboard-data").textContent);
  const versions = data.available;
  const byName = Object.fromEntries(data.versions.map((v) => [v.version, v]));
  const out = document.getElementById("pair");
  const panel = (tab) => document.getElementById(`tab-${tab}`);
  const tabs = [...document.querySelectorAll("[data-tab]")];
  // The address the Compare tab links to: the version pair it shows, once there is one.
  let compareHash = location.pathname + location.search;

  function showTab(tab) {
    for (const button of tabs) button.setAttribute("aria-selected", String(button.dataset.tab === tab));
    for (const button of tabs) panel(button.dataset.tab).hidden = button.dataset.tab !== tab;
  }
  for (const button of tabs) {
    button.addEventListener("click", () => {
      showTab(button.dataset.tab);
      setHash(button.dataset.tab === "compare" ? compareHash : `#${button.dataset.tab}`);
    });
  }

  panel("versions").innerHTML = versionsView(data);
  panel("versions").addEventListener("change", (event) => {
    if (event.target.name === "metric") panel("versions").innerHTML = versionsView(data, event.target.value);
  });
  const typesState = {};
  panel("types").innerHTML = typesView(data, typesState);
  panel("types").addEventListener("change", (event) => {
    typesState[event.target.name] = event.target.value;
    panel("types").innerHTML = typesView(data, typesState);
  });
  if (data.models.length) {
    const modelsState = {};
    panel("models").innerHTML = modelsView(data, modelsState);
    panel("models").addEventListener("change", (event) => {
      // A new version starts from its own reference model.
      if (event.target.name === "version") { delete modelsState.model; delete modelsState.compare; }
      modelsState[event.target.name] = event.target.value;
      panel("models").innerHTML = modelsView(data, modelsState);
    });
  }
  panel("tools").innerHTML = toolsView(data);
  panel("sources").innerHTML = sourcesView(data);
  if (data.failures) wireFailures(data, panel("failures"));
  wireTooltips();

  // Download buttons name their version and format, and for changed traces their pair and side.
  // In a claude.ai artifact they appear only once the downloads capability answers.
  const status = document.getElementById("save-status");
  if (hosted) {
    document.body.classList.add("saves-pending");
    window.claude.use("downloads").catch(() => null).then((api) => {
      downloadsApi = api;
      document.body.classList.remove("saves-pending");
      document.body.classList.toggle("saves-off", !api);
    });
  }
  document.addEventListener("click", (event) => {
    const button = event.target.closest && event.target.closest("button[data-what]");
    if (!button) return;
    const { version, what, format, pair: key, side } = button.dataset;
    const v = byName[version];
    const items = what === "gold" ? v.gold.map((g) => ({ type: g.type, outcome: g.outcome, row_id: g.row_id }))
      : data.pairs[key].traces.filter((t) => t.state !== "identical" && t[side])
        .map((t) => ({ type: t.type, outcome: t.outcome, row_id: t[side], state: t.state }));
    const name = `${data.stage}_${key ? `${slug(key)}.` : ""}${version}.${what}`;
    const heading = what === "gold" ? `${data.stage} ${version} gold traces`
      : `${data.stage} ${data.pairs[key].old} → ${data.pairs[key].new}: changed gold traces in ${version}`;
    if (format === "md") save(`${name}.md`, tracesMarkdown(data, v, items, heading), status);
    else save(`${name}.json`, rowsJson(items.map((item) => fullRow(v, item.row_id))), status);
  });

  // "expand all" and "collapse all" open or close the traces of one question type, or of the whole list.
  document.addEventListener("click", (event) => {
    const button = event.target.closest && event.target.closest("button[data-open]");
    if (!button) return;
    const scope = button.closest(button.dataset.scope === "type" ? "article" : ".type-list");
    for (const details of scope.querySelectorAll("details.trace")) details.open = button.dataset.open === "1";
  });

  // Update the prompts control even when an individual disclosure is toggled.
  out.addEventListener("toggle", (event) => {
    const entries = event.target.parentElement;
    if (!entries || entries.id !== "shared-prompts") return;
    const button = entries.closest(".shared-view").querySelector(".shared-toggle");
    button.textContent = entries.querySelector("details:not([open])") ? "Expand all" : "Collapse all";
  }, true);
  out.addEventListener("click", (event) => {
    const button = event.target.closest(".shared-toggle");
    if (!button) return;
    const entries = button.closest(".shared-view").querySelector("#shared-prompts");
    const open = Boolean(entries.querySelector("details:not([open])"));
    for (const details of entries.children) details.open = open;
    button.textContent = open ? "Collapse all" : "Expand all";
  });

  // Ordering by accuracy needs a version whose gate scores each question type.
  const order = document.getElementById("order-types");
  document.getElementById("order-control").hidden = !accuracyBasis(...data.versions);

  let show = null;
  if (data.default) {
    const form = document.getElementById("versions");
    const showUnchanged = document.getElementById("show-unchanged");
    let current = data.default;
    show = (old, next, scrollTo) => {
      const key = `${old}_${next}`, a = byName[old], b = byName[next], pair = data.pairs[key];
      current = [old, next];
      compareHash = `#${slug(key)}`;
      form.elements.old.value = old;
      form.elements.new.value = next;
      document.title = `${data.stage} ${old} → ${next}`;
      for (const [side, v] of [["old", a], ["new", b]]) {
        const changedRows = pair.traces.filter((t) => t.state !== "identical" && t[side]).length;
        document.getElementById(`downloads-${side}`).innerHTML = `Download ${esc(v.version)}<br>` +
          `${downloadButtons(v, "changed", changedRows, key, side)}<br>${downloadButtons(v, "gold", v.gold.length)}`;
      }
      out.innerHTML = pairView(data, a, b, pair, showUnchanged.checked, order.value);
      if (scrollTo) document.getElementById(scrollTo)?.scrollIntoView();
    };
    form.addEventListener("change", (event) => {
      let a = versions.indexOf(form.elements.old.value), b = versions.indexOf(form.elements.new.value);
      if (a >= b) {
        if (event.target.name === "old") { b = a + 1; } else { a = b - 1; }
      }
      setHash(`#${slug(`${versions[a]}_${versions[b]}`)}`);
      show(versions[a], versions[b]);
    });
    showUnchanged.addEventListener("change", () => show(...current));
    order.addEventListener("change", () => show(...current));
    show(...current);
  } else if (versions.length) {
    const only = byName[versions[versions.length - 1]];
    out.innerHTML = versionView(data, only, order.value);
    order.addEventListener("change", () => { out.innerHTML = versionView(data, only, order.value); });
  } else {
    out.innerHTML = data.versions.some((v) => v.splits?.rows)
      ? '<p class="muted">See the Versions and Question types tabs for published corpus counts.</p>'
      : '<p class="muted">No corpus of this stage is on disk yet.</p>';
  }

  // Links name a tab (#versions), a pair (#v9-v10), a question type in a pair or
  // version (#v9-v10--s1-3-8), or a tool (#tool-get-edge): letters, digits, and
  // hyphens only, so they survive being shared.
  function fromHash() {
    const hash = decodeURIComponent(location.hash.slice(1));
    const pair = Object.values(data.pairs).find((p) => slug(`${p.old}_${p.new}`) === hash.split("--")[0]);
    if (tabs.some((button) => button.dataset.tab === hash)) {
      showTab(hash);
    } else if (pair && show) {
      showTab("compare");
      show(pair.old, pair.new, hash.includes("--") ? hash : null);
    } else if (hash.startsWith("tool-")) {
      showTab("tools");
      document.getElementById(hash)?.scrollIntoView();
    } else if (hash.startsWith("failures--") && data.failures) {
      // A failing case: #failures--s2-1-28 opens it.
      showTab("failures");
      const item = document.getElementById(hash);
      if (item) { item.open = true; item.scrollIntoView(); }
    } else if (hash.includes("--")) {
      showTab("compare");
      document.getElementById(hash)?.scrollIntoView();
    }
  }
  window.addEventListener("hashchange", fromHash);
  showTab("compare");
  fromHash();
}

if (typeof module !== "undefined") {
  module.exports = {
    accuracyBasis, anchor, barRows, binRates, blocks, caseBody, catalogView, change, changelogView, columnChart, diffOps,
    distributionView, failedCases, headline, histogram, modelsView, stderr, wandbLink, withSE,
    failuresView, fullRow, pairView, pretty, rowsJson, sharedView, slug, sortByAccuracy, sourcesView, splitsView,
    toolText, toolsView, tracesMarkdown, turnRows, typesView, versionView, versionsView, wordDiff,
  };
} else {
  start();
}
