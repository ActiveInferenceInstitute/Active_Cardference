const byId = (id) => document.getElementById(id);
const svgNamespace = "http://www.w3.org/2000/svg";
const sliceSize = 12;
const modelNames = {
  kuhn: "Kuhn poker", leduc: "Leduc poker", blackjack: "Blackjack", baccarat: "Baccarat",
  draw5: "Five-card Draw", holdem: "Texas Hold’em", hanabi: "Hanabi",
  hearts: "Hearts", klondike: "Klondike", uno: "UNO",
};

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function svgElement(tag, attributes, text = "") {
  const node = document.createElementNS(svgNamespace, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text) node.textContent = text;
  return node;
}

function textValue(value) {
  if (value === null || value === undefined) return "Unavailable";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function shortNumber(value) {
  return Number.isFinite(value) ? Number(value.toPrecision(5)).toString() : textValue(value);
}

function choices(select, entries, selected) {
  select.replaceChildren(...entries.map(([value, label]) => {
    const option = element("option", label);
    option.value = value;
    return option;
  }));
  if (selected !== undefined) select.value = selected;
}

function labeledSelect(id, label, entries, selected, update) {
  const field = element("label", label);
  const input = element("select");
  input.id = id;
  choices(input, entries, selected);
  input.addEventListener("change", () => update(Number(input.value)));
  field.append(input);
  return field;
}

function facts(entries) {
  const list = element("dl", "", "lab-facts");
  for (const [label, value] of entries) {
    if (value === null || value === undefined || value === "") continue;
    const content = element("dd");
    content.append(value instanceof Node ? value : textValue(value));
    list.append(element("dt", label), content);
  }
  return list;
}

function disclosure(title, ...content) {
  const details = element("details");
  details.append(element("summary", title), ...content);
  return details;
}

function jsonBlock(value) {
  const pre = element("pre", "", "lab-raw");
  pre.append(element("code", JSON.stringify(value, null, 2)));
  return pre;
}

function table(caption, headings, rows, className = "") {
  const grid = element("table", "", "lab-data-table " + className);
  if (caption) grid.append(element("caption", caption));
  const head = element("thead");
  const top = element("tr");
  for (const heading of headings) {
    const cell = element("th", heading);
    cell.scope = "col";
    top.append(cell);
  }
  head.append(top);
  const body = element("tbody");
  for (const row of rows) {
    const line = element("tr");
    for (const [index, value] of row.entries()) {
      const cell = element(index ? "td" : "th");
      if (!index) cell.scope = "row";
      cell.append(value instanceof Node ? value : textValue(value));
      line.append(cell);
    }
    body.append(line);
  }
  grid.append(head, body);
  return grid;
}

function tableRegion(grid, label) {
  const region = element("div", "", "lab-table-scroll");
  region.tabIndex = 0;
  region.setAttribute("role", "region");
  region.setAttribute("aria-label", label);
  region.append(grid);
  return region;
}

async function getJSON(path) {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) throw new Error("The local server could not load this view.");
  return response.json();
}

function status(id, message = "", failed = false) {
  const line = byId(id);
  line.textContent = message;
  line.toggleAttribute("data-error", failed);
}

const tabs = [...document.querySelectorAll("[role=tab][data-view]")];
let activeView = "play";

function showView(view) {
  activeView = view;
  for (const tab of tabs) {
    const selected = tab.dataset.view === view;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    byId(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  byId("skip-view").href = "#" + view + "-view";
  if (view === "models") void loadModelCatalog();
  if (view === "methods") void loadEvidence();
}

function viewFromHash(moveFocus = false) {
  const anchor = location.hash.slice(1);
  const aliases = { "table-panel": "play", "benchmark-methods": "methods" };
  const prefix = anchor.split("/", 1)[0];
  const view = ["methods", "models"].includes(prefix) ? prefix
    : (aliases[anchor] ?? (anchor.replace(/-view$/, "") || "play"));
  if (tabs.some((tab) => tab.dataset.view === view) && view !== activeView) {
    showView(view);
    if (moveFocus) byId(view + "-view").focus();
  }
  if (view === "methods" && selectReportFromHash()) renderReport();
  if (view === "models" && selectModelFromHash()) void loadModel();
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => {
    showView(tab.dataset.view);
    if (location.hash !== "#" + activeView) location.hash = activeView;
  });
  tab.addEventListener("keydown", (event) => {
    const destinations = {
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      ArrowRight: (index + 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    };
    if (!Object.hasOwn(destinations, event.key)) return;
    event.preventDefault();
    for (const item of tabs) item.tabIndex = -1;
    const next = tabs[destinations[event.key]];
    next.tabIndex = 0;
    next.focus();
  });
}
window.addEventListener("hashchange", () => viewFromHash(true));

const modelSelect = byId("model-select");
const tensorSelect = byId("tensor-select");
let modelCatalog = null;
let loadingCatalog = false;
let modelVersion = 0;
let tensorVersion = 0;
let model = null;
let tensor = null;
let slice = null;

function selectModelFromHash() {
  const anchor = location.hash;
  const id = anchor.slice("#models/".length);
  if (!anchor.startsWith("#models/") || modelSelect.value === id ||
      !modelCatalog?.some((entry) => entry.id === id)) return false;
  modelSelect.value = id;
  return true;
}

async function loadModelCatalog() {
  if (modelCatalog || loadingCatalog) return;
  loadingCatalog = true;
  byId("model-retry").hidden = true;
  status("model-status", "Loading model catalog…");
  try {
    const payload = await getJSON("/api/models");
    if (!Array.isArray(payload.models) || !payload.models.length) {
      status("model-status", "No inspectable GNN models are available.");
      return;
    }
    modelCatalog = payload.models;
    choices(modelSelect, modelCatalog.map((item) => [
      item.id, `${item.title ?? item.id}${item.profile === "research" ? " · Research" : ""}`,
    ]));
    selectModelFromHash();
    modelSelect.disabled = false;
    await loadModel();
  } catch {
    status("model-status", "Unable to load the model catalog.", true);
    byId("model-retry").hidden = false;
  } finally {
    loadingCatalog = false;
  }
}

function modelPath() {
  return "/api/models/" + encodeURIComponent(modelSelect.value);
}

function tensorPath() {
  return modelPath() + "/tensors/" + encodeURIComponent(tensorSelect.value);
}

function dimensions(items) {
  const entries = Array.isArray(items) ? items : [];
  return facts(entries.map((item) => {
    const values = item.labels ?? item.values ?? [];
    const size = item.size ?? item.dimension ?? values.length;
    const name = item.name ?? item.id ?? "Dimension";
    return [name, size + (values.length ? " · " + values.map(textValue).join(", ") : "")];
  }));
}

function renderModel(detail) {
  const reader = detail.runtime_parser;
  byId("model-title").textContent = modelNames[detail.game] ?? detail.title ?? detail.id;
  byId("model-description").textContent = detail.profile === "play"
    ? `${detail.title}. Forecast categories represent ordinal decision-value cues.`
    : (detail.title ?? "Executable GNN model");
  const jointSize = detail.factors.reduce((size, factor) => size * factor.size, 1);
  const fixedByFamily = new Map();
  for (const tensor of detail.tensors) {
    const cells = tensor.shape.reduce((size, length) => size * length, 1);
    fixedByFamily.set(tensor.family, (fixedByFamily.get(tensor.family) ?? 0) + cells);
  }
  byId("model-identity").replaceChildren(facts([
    ["Game", detail.game],
    ["Deck", detail.deck],
    ["Supported seat", detail.profile === "play" ? "Any configured seat" : detail.focal_seat],
    ["Nominal joint states", jointSize.toLocaleString("en-US")],
    ["Planning horizon", detail.policy_len],
    ["Document reader", reader && `${reader.distribution} ${reader.version}`],
    ["Inspection renderer", detail.renderer],
    ["Scalars fitted during training", detail.parameter_inventory?.trainable_parameters],
    ["Scalars updated during evaluation", detail.parameter_inventory?.runtime_trainable_parameters],
    ["Fixed model tensor cells", detail.parameter_inventory?.fixed_tensor_cells],
    ...Array.from(fixedByFamily, ([family, cells]) =>
      [family + " fixed cells", cells.toLocaleString("en-US")]),
    ["Inference updates", "Posterior beliefs and decision history"],
    ["Declared preference scale (β)", detail.declared_beta],
    ["Renderer policy precision (γ)", detail.renderer_settings?.gamma],
  ]));
  const dimensionList = byId("dimension-values");
  dimensionList.replaceChildren();
  for (const [title, items] of [
    ["State factors", detail.factors], ["Observation modalities", detail.modalities],
    ["Controls", detail.controls],
  ]) {
    const heading = element("h3", title);
    dimensionList.append(heading, dimensions(items));
  }
  byId("model-dimensions").hidden = false;

  const document = detail.document ?? {};
  const source = byId("model-source");
  source.replaceChildren(facts([
    ["GNN document", document.path],
    ["Document SHA-256", document.sha256],
    ["Source", document.source],
    ["Reader commit", reader?.commit],
    ["Upstream conformance", "Separate source-checkout gate: ./run.sh gnn"],
    ["Initialization", detail.has_conditioned_prior ? "Observation-conditioned prior available" : "Uses base D"],
  ]));
  if (detail.annotation) source.append(disclosure("Model annotation", element("p", detail.annotation)));
  if (detail.learning_variants) {
    const rows = [["Learn A", "a"], ["Learn B", "b"], ["Learn A + B", "ab"]]
      .map(([label, mode]) => {
        const counts = detail.learning_variants[mode];
        return [label, counts.fixed_tensor_cells, counts.learnable_tensor_cells, counts.learnable_dof];
      });
    source.append(disclosure("Learning capacity of this play model",
      element("p", "Learnable cells are positive entries in eligible probability columns. "
        + "Each normalized column loses one degree of freedom. The tensor inspector shows the "
        + "shipped starting model. Benchmark checkpoints freeze their learned values.", "hint"),
      tableRegion(table("A and B variants", ["Variant", "Fixed tensor cells", "Learnable cells",
        "Independent degrees of freedom"], rows), "GNN learning capacity")));
  }
  const prediction = detail.prior_predictive;
  if (prediction?.modalities?.length) {
    const rows = prediction.modalities.map((modality) => [
      modality.name, modality.support, modality.entropy_bits,
      modality.labels.map((label, index) =>
        label + " = " + textValue(modality.probabilities[index])).join(" · "),
    ]);
    source.append(disclosure("Base-prior predictions",
      element("p", prediction.description + " This is a model prediction before observing a hand."),
      tableRegion(table("Observation marginals under base D",
        ["Modality", "Support", "Entropy (bits)", "Probabilities"], rows), "Base-prior predictions")));
  }
  for (const [label, data] of [
    ["Runtime parser", reader], ["Upstream conformance pin", detail.parser_pin],
    ["GNN bindings", detail.bindings],
    ["Derivation metadata", detail.metadata], ["Renderer settings", detail.renderer_settings],
  ]) {
    if (data && Object.keys(data).length) source.append(disclosure(label, jsonBlock(data)));
  }
  if (detail.policy_table?.length) {
    source.append(disclosure("Policy index order",
      facts([["Control axes", detail.policy_control_order?.join(", ")]]),
      jsonBlock(detail.policy_table)));
  }
}

async function loadModel() {
  const generation = ++modelVersion;
  ++tensorVersion;
  model = null;
  tensor = null;
  byId("model-identity").replaceChildren();
  byId("model-dimensions").hidden = true;
  byId("model-inspector").hidden = true;
  byId("model-retry").hidden = true;
  status("model-status", "Loading model and tensor descriptions…");
  try {
    const detail = await getJSON(modelPath());
    if (generation !== modelVersion) return;
    model = detail;
    renderModel(detail);
    status("model-status");
    byId("model-inspector").hidden = false;
    choices(tensorSelect, detail.tensors.map((entry) => [entry.id, entry.label ?? entry.id]));
    if (!detail.tensors.length) {
      tensorSelect.disabled = true;
      status("tensor-status", "This model has no inspectable tensors.");
      return;
    }
    tensorSelect.disabled = false;
    await loadTensor();
  } catch {
    if (generation !== modelVersion) return;
    byId("model-inspector").hidden = true;
    status("model-status", "Unable to load this model.", true);
    byId("model-retry").hidden = false;
  }
}

const tensorSemantics = {
  A: "Each cell gives the likelihood of an observation given the selected hidden state indices.",
  B: "Each cell gives the probability of a next state given current state and control indices.",
  C: "These are log preferences. Larger values favor observations in policy evaluation.",
  D: "These entries are the model’s raw initial state prior. Decision-time beliefs can use " +
    "conditioned initialization, observations, and prior actions.",
  E: "These entries give the model’s prior over the displayed policy order.",
};

function renderTensorFacts(value) {
  const norm = value.normalization ?? {};
  const declared = value.declared ?? {};
  const axis = value.axes[norm.axis];
  const statusLabel = norm.valid === true ? "Passed" : norm.valid === false ? "Failed" : null;
  const normalization = facts([
    ["Runtime source", value.source],
    ["Check", norm.kind === "log-preferences" ? "Finite log preferences" : "Probability normalization"],
    ["Result", statusLabel],
    ["Normalized axis", axis?.name],
    ["Conditioning slices checked", norm.checked_slices],
    ["Largest absolute deviation from a unit sum", norm.max_abs_error],
    ["Minimum", norm.minimum],
    ["Maximum", norm.maximum],
    ["Finite values", norm.finite === undefined ? null : norm.finite ? "Yes" : "No"],
    ["Runtime value SHA-256", value.sha256],
    ["Hash byte encoding", value.byte_encoding],
    ["Declared source", declared.source],
    ["Declared shape", declared.shape?.join(" × ")],
  ]);
  const target = byId("tensor-facts");
  target.replaceChildren(normalization);
  if (declared.values !== null && declared.values !== undefined) {
    target.append(disclosure("Values parsed from the declaration", jsonBlock(declared.values)));
  }
}

async function loadTensor() {
  if (!model || !tensorSelect.value) return;
  const generation = ++tensorVersion;
  const path = tensorPath();
  tensor = null;
  byId("tensor-inspector").hidden = true;
  byId("tensor-retry").hidden = true;
  byId("tensor-export").replaceChildren();
  status("tensor-status", "Loading tensor values…");
  try {
    const value = await getJSON(path);
    if (generation !== tensorVersion) return;
    if (!Array.isArray(value.shape) || !value.shape.length || !Array.isArray(value.axes)
      || value.axes.length !== value.shape.length
      || value.shape.some((size) => !Number.isSafeInteger(size) || size < 1)) {
      throw new Error("Invalid tensor dimensions");
    }
    tensor = value;
    slice = { row: 0, col: value.shape.length > 1 ? 1 : null, fixed: value.shape.map(() => 0),
      rowPage: 0, colPage: 0 };
    byId("tensor-heading").textContent = value.label ?? value.id;
    byId("tensor-shape").textContent = value.shape.join(" × ");
    byId("tensor-description").textContent =
      [value.description, tensorSemantics[value.family]].filter(Boolean).join(" ");
    const download = element("a", "Download tensor JSON", "lab-link");
    download.href = path;
    download.download = model.id + "-" + value.id + ".json";
    byId("tensor-export").replaceChildren(download);
    renderTensorFacts(value);
    renderSliceControls();
    status("tensor-status");
    byId("tensor-inspector").hidden = false;
  } catch {
    if (generation !== tensorVersion) return;
    status("tensor-status", "Unable to display this tensor.", true);
    byId("tensor-retry").hidden = false;
  }
}

function axisName(index) {
  return tensor.axes[index].name ?? tensor.axes[index].id ?? "Axis " + index;
}

function axisLabel(axis, index) {
  return tensor.axes[axis].labels?.[index] ?? "Index " + index;
}

function selectAxis(kind, axis, focusId) {
  const other = kind === "row" ? "col" : "row";
  if (slice[other] === axis) slice[other] = slice[kind];
  slice[kind] = axis;
  slice.rowPage = 0;
  slice.colPage = 0;
  renderSliceControls();
  byId(focusId)?.focus({ preventScroll: true });
}

function renderSliceControls() {
  const target = byId("tensor-controls");
  const pages = byId("tensor-paging");
  target.replaceChildren();
  pages.replaceChildren();
  if (tensor.shape.length > 1) {
    const axes = tensor.axes.map((_, index) => [index, axisName(index)]);
    target.append(
      labeledSelect("row-axis", "Rows", axes, slice.row, (axis) => selectAxis("row", axis, "row-axis")),
      labeledSelect("col-axis", "Columns", axes, slice.col, (axis) => selectAxis("col", axis, "col-axis")),
    );
  }
  for (const [index, size] of tensor.shape.entries()) {
    if (index === slice.row || index === slice.col) continue;
    const values = Array.from({ length: size }, (_, value) => [value, axisLabel(index, value)]);
    target.append(labeledSelect("fixed-" + index, "Fix " + axisName(index),
      values, slice.fixed[index], (value) => {
        slice.fixed[index] = value;
        renderSlice();
      }));
  }
  for (const [label, key, axis] of [
    ["Row page", "rowPage", slice.row], ["Column page", "colPage", slice.col],
  ]) {
    if (axis === null || tensor.shape[axis] <= sliceSize) continue;
    const count = tensor.shape[axis];
    const ranges = Array.from({ length: Math.ceil(count / sliceSize) }, (_, page) => [
      page, "Indices " + (page * sliceSize) + "–" + (Math.min(count, (page + 1) * sliceSize) - 1),
    ]);
    pages.append(labeledSelect(key, label, ranges, slice[key], (value) => {
      slice[key] = value;
      renderSlice();
    }));
  }
  renderSlice();
}

function pageIndices(axis, page) {
  if (axis === null) return [0];
  const start = page * sliceSize;
  const count = Math.min(tensor.shape[axis] - start, sliceSize);
  return Array.from({ length: count }, (_, index) => start + index);
}

function readCell(row, col) {
  const indices = [...slice.fixed];
  indices[slice.row] = row;
  if (slice.col !== null) indices[slice.col] = col;
  const value = indices.reduce((part, index) => part?.[index], tensor.values);
  if (!Number.isFinite(value)) throw new Error("Missing numeric tensor value");
  return value;
}

function color(name) {
  const hex = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
}

function scaleFor(value) {
  if (value.normalization?.kind !== "log-preferences" && value.family !== "C") return [0, 1];
  const lo = value.normalization?.minimum ?? 0;
  const hi = value.normalization?.maximum ?? 0;
  return [Math.min(0, lo), Math.max(0, hi)];
}

function interpolateColor(from, to, fraction) {
  const position = Math.min(1, Math.max(0, fraction));
  return "rgb(" + from.map((channel, index) =>
    Math.round(channel + (to[index] - channel) * position)).join(",") + ")";
}

function heatmapColors(scale) {
  const base = color("--felt-deep");
  const low = color("--muted");
  const high = color("--accent");
  return (value) => value < 0
    ? interpolateColor(base, low, scale[0] ? value / scale[0] : 0)
    : interpolateColor(base, high, scale[1] ? value / scale[1] : 0);
}

function heatmap(rows, cols, values, rowName, colName, colorFor) {
  const cell = 28;
  const left = 42;
  const top = 26;
  const width = left + cols.length * cell + 10;
  const height = top + rows.length * cell + 10;
  const graph = svgElement("svg", {
    viewBox: "0 0 " + width + " " + height,
    class: "lab-heatmap",
    width: width * 1.5,
    height: height * 1.5,
    role: "img",
    "aria-label": rowName + " by " + colName + " tensor heatmap",
    "aria-describedby": "heatmap-caption",
  });
  for (const [r, row] of rows.entries()) {
    graph.append(svgElement("text", { x: left - 7, y: top + r * cell + 18,
      "font-size": 12, "text-anchor": "end" }, String(row)));
  }
  for (const [c, col] of cols.entries()) {
    const label = slice.col === null ? "Value" : String(col);
    graph.append(svgElement("text", { x: left + c * cell + cell / 2, y: top - 9,
      "font-size": 12, "text-anchor": "middle" }, label));
  }
  for (const [r, row] of rows.entries()) {
    for (const [c, col] of cols.entries()) {
      const value = values[r][c];
      const block = svgElement("rect", { x: left + c * cell, y: top + r * cell,
        width: cell - 2, height: cell - 2, rx: 2, fill: colorFor(value) });
      const colLabel = slice.col === null ? "Value" : axisLabel(slice.col, col);
      block.append(svgElement("title", {},
        axisLabel(slice.row, row) + " · " + colLabel + " · " + textValue(value)));
      graph.append(block);
    }
  }
  return graph;
}

function legend(values, colorFor) {
  const items = element("span", "", "lab-legend");
  for (const value of new Set(values)) {
    const chip = element("span");
    const key = svgElement("svg", { viewBox: "0 0 14 14", "aria-hidden": "true" });
    key.append(svgElement("rect", { width: 14, height: 14, rx: 2, fill: colorFor(value) }));
    chip.append(key, textValue(value));
    items.append(chip);
  }
  return items;
}

function renderSlice() {
  const rows = pageIndices(slice.row, slice.rowPage);
  const cols = pageIndices(slice.col, slice.colPage);
  const values = rows.map((row) => cols.map((col) => readCell(row, col)));
  const rowName = axisName(slice.row);
  const colName = slice.col === null ? "Value" : axisName(slice.col);
  const fixed = tensor.axes.flatMap((_, index) => (
    index === slice.row || index === slice.col
      ? [] : [axisName(index) + " = " + axisLabel(index, slice.fixed[index])]
  ));
  const range = rowName + " indices " + rows[0] + "–" + rows.at(-1)
    + (slice.col === null ? "" : " · " + colName + " indices " + cols[0] + "–" + cols.at(-1));
  status("matrix-range", [range, ...fixed].join(" · "));
  const scale = scaleFor(tensor);
  const colorFor = heatmapColors(scale);
  byId("tensor-heatmap").replaceChildren(heatmap(rows, cols, values, rowName, colName, colorFor));
  const description = element("p", "Rows " + rowName + " · Columns " + colName
    + ". Axis indices correspond to the labels in the exact table.");
  const scaleLabel = tensor.normalization?.kind === "log-preferences" || tensor.family === "C"
    ? "Log-preference scale" : "Probability scale";
  byId("heatmap-caption").replaceChildren(description, element("p", scaleLabel),
    legend([scale[0], 0, scale[1]], colorFor));
  const columns = cols.map((col) => slice.col === null ? "Value" : axisLabel(slice.col, col));
  const body = rows.map((row, index) => [axisLabel(slice.row, row), ...values[index]]);
  byId("tensor-table").replaceChildren(
    table([tensor.id, range, ...fixed].join(" · "), [rowName, ...columns], body, "lab-matrix")
  );
}

modelSelect.addEventListener("change", () => {
  history.replaceState(null, "", "#models/" + modelSelect.value);
  void loadModel();
});
tensorSelect.addEventListener("change", loadTensor);
byId("model-retry").addEventListener("click", () => {
  if (modelCatalog) void loadModel();
  else void loadModelCatalog();
});
byId("tensor-retry").addEventListener("click", loadTensor);

const reportSelect = byId("report-select");
let evidence = null;
let loadingEvidence = false;

function selectReportFromHash() {
  const anchor = location.hash.slice("#methods/".length);
  if (!location.hash.startsWith("#methods/") ||
      !evidence?.reports.some((report) => report.id === anchor)) return false;
  reportSelect.value = anchor;
  return true;
}

async function loadEvidence() {
  if (evidence || loadingEvidence) return;
  loadingEvidence = true;
  byId("evidence-retry").hidden = true;
  status("evidence-status", "Loading packaged validation records…");
  try {
    const payload = await getJSON("/api/evidence");
    if (!Array.isArray(payload.reports) || !payload.reports.length) {
      status("evidence-status", "No validation records are available.");
      return;
    }
    evidence = payload;
    choices(reportSelect, evidence.reports.map((report) => [report.id, report.title]));
    reportSelect.disabled = false;
    selectReportFromHash();
    renderReport();
    renderMethods(evidence.benchmark);
    status("evidence-status");
    byId("evidence-content").hidden = false;
    if (location.hash === "#benchmark-methods") byId("benchmark-methods").scrollIntoView();
  } catch {
    evidence = null;
    reportSelect.disabled = true;
    byId("evidence-content").hidden = true;
    status("evidence-status", "Unable to load the validation records.", true);
    byId("evidence-retry").hidden = false;
  } finally {
    loadingEvidence = false;
  }
}

function unitValue(value, unit) {
  const number = Number.isSafeInteger(value) ? value.toLocaleString("en-US") : shortNumber(value);
  return number + (unit ? " " + unit : "");
}

function measurementName(measurement) {
  const name = element("div", "", "lab-measure");
  name.append(element("strong", measurement.label), element("p", measurement.kind, "hint"));
  return name;
}

function measurementScope(measurement) {
  const scope = element("div", measurement.estimand);
  if (measurement.note) scope.append(element("p", measurement.note, "hint"));
  const reference = measurement.reference;
  if (reference) {
    const point = reference.value === null || reference.value === undefined
      ? "" : " · " + unitValue(reference.value, measurement.unit);
    const bounds = reference.lower === null || reference.lower === undefined
      || reference.upper === null || reference.upper === undefined
      ? "" : " · " + unitValue(reference.lower, "") + " to "
        + unitValue(reference.upper, measurement.unit);
    scope.append(element("p", (reference.label ?? "Reference") + point + bounds, "hint"));
  }
  return scope;
}

function measurementUncertainty(measurement) {
  const sample = measurement.sample;
  const interval = measurement.uncertainty;
  const label = sample ? sample.size.toLocaleString("en-US") + " " + sample.unit : (
    measurement.kind === "exact" ? "Exact calculation" : "Sample size unavailable"
  );
  const content = element("div", label, "lab-sampling");
  if (interval) {
    if (interval.lower !== null && interval.lower !== undefined
      && interval.upper !== null && interval.upper !== undefined) {
      const confidence = Number.isFinite(interval.confidence)
        ? shortNumber(interval.confidence * 100) + "% interval · " : "Interval · ";
      content.append(element("p", confidence + unitValue(interval.lower, "") + " to "
        + unitValue(interval.upper, measurement.unit), "hint"));
    }
    if (interval.standard_error !== null && interval.standard_error !== undefined) {
      content.append(element("p",
        "SE " + unitValue(interval.standard_error, measurement.unit), "hint"));
    }
    if (interval.method) content.append(element("p", interval.method, "hint"));
  } else if (measurement.kind !== "exact") {
    content.append(element("p", "No sampling interval recorded.", "hint"));
  }
  return content;
}

function renderReport() {
  const report = evidence.reports.find((entry) => entry.id === reportSelect.value);
  if (!report) return;
  const target = byId("validation-report");
  const header = element("header", "", "lab-heading");
  header.append(element("p", "Packaged validation record", "eyebrow"),
    element("h2", report.title), element("p", report.description, "hint"));
  const design = report.robustness?.summary;
  if (design) {
    header.append(facts([
      ["Training", `${design.training_seeds} independent seeds per game with `
        + `${design.training_episodes_per_game} episodes per seed`],
      ["Held-out study", `${design.evaluation_deals} deals per configuration across `
        + `${design.focal_configurations} game and seat configurations`],
      ["Engine episodes", design.total_episodes.toLocaleString("en-US")],
    ]));
  }
  const learning = report.learning_study;
  if (learning) {
    header.append(facts([
      ["Training", `${learning.training_seed_count} independent seeds per configuration`],
      ["Checkpoint budgets (episodes)", learning.checkpoints.join(", ")],
      ["Held-out deals per configuration", learning.deals],
      ["Peer policy", `${learning.peer.replaceAll("-", " ")} · temperature ${learning.peer_temperature}`],
      ["Seat rotation", learning.seat_rotation],
      ["Game and seat configurations", learning.configurations],
      ["Held-out engine episodes", learning.heldout_episodes],
    ]));
  }
  const measurements = element("section", "", "lab-panel");
  const profiles = element("section", "", "lab-panel");
  const grouped = ["strategy_tournament_smoke", "benchmark_study", "policy_cost_study",
    "strategy_robustness", "gnn_learning_study"]
    .includes(report.id);
  const showMeasurements = (plot) => {
    const visible = grouped ? report.measurements.filter((row) => row.id.startsWith(plot.id + ":"))
      : report.measurements;
    const rows = visible.map((measurement) => [
      measurementName(measurement), unitValue(measurement.value, measurement.unit),
      measurementScope(measurement), measurementUncertainty(measurement),
    ]);
    measurements.replaceChildren(tableRegion(table("Reported quantities",
      ["Measurement", "Value", "Estimand and scope", "Sampling and uncertainty"], rows),
    "Validation measurements"));
    const models = report.model_profiles?.[plot?.model_scope];
    profiles.hidden = !models?.length;
    if (models?.length) {
      renderModelProfiles(models, profiles);
      const proof = report.robustness?.provenance?.[plot.model_scope];
      if (proof) {
        profiles.append(disclosure("Selected configuration evidence", facts([
          ["Reproduce this configuration", element("code", proof.command)],
          ["Ordered deal blocks SHA-256", proof.ordered_blocks_sha256],
          ["Raw file SHA-256", proof.raw_file_sha256],
          ["Game declaration SHA-256", proof.game_declaration_sha256],
          ["Seed domains", proof.seed_domains], ["Runtime", proof.environment],
        ])));
      }
    }
  };
  target.replaceChildren(header);
  if (grouped) {
    target.append(reportPlots(report, showMeasurements), profiles, measurements);
  } else {
    showMeasurements();
    target.append(measurements);
    if (report.plots?.length) target.append(reportPlots(report));
  }
  if (report.checks?.length) {
    const checks = element("ul", "", "lab-checks");
    for (const check of report.checks) {
      const result = check.passed === true ? "Passed" : check.passed === false ? "Failed" : "Unavailable";
      checks.append(element("li", result + " · " + check.rule));
    }
    target.append(disclosure("Acceptance checks", checks));
  }
  const source = report.source ?? {};
  const study = report.study_provenance ?? {};
  target.append(disclosure("Source and reproduction", facts([
    ["Record", source.path],
    ["SHA-256", source.sha256],
    ["Seed for sampled or diagnostic entries", source.seed],
    ["Bit generator", source.bit_generator],
    ["Tournament command", report.tournament_command ? element("code", report.tournament_command) : null],
    ["Benchmark command", report.study_command ? element("code", report.study_command) : null],
    ["Raw benchmark receipt SHA-256", study.raw_receipt_sha256],
    ["Benchmark source base", study.source_base],
    ["Benchmark CPU", study.cpu],
    ["Benchmark Python", study.python],
    ["Benchmark NumPy", study.numpy],
    ["Rebuild command", source.command ? element("code", source.command) : null],
  ])));
}

function renderModelProfiles(models, target) {
  const learning = models.some((model) => Object.hasOwn(model, "learnable_tensor_cells"));
  const counts = models.map((model) => [model.name,
    learning ? model.stored_tensor_cells : model.trainable_parameters,
    ...(learning ? [model.learnable_tensor_cells, model.learnable_degrees_of_freedom,
      model.fixed_tensor_cells, model.runtime_trainable_parameters]
      : [model.runtime_trainable_parameters, model.fixed_tensor_cells])]);
  const details = models.map((model) => {
    const { checkpoints, ...provenance } = model.provenance;
    const source = facts([
      ["Model type", model.kind?.replaceAll("_", " ")], ["Count scope", model.scope],
      ["Action temperature", model.temperature],
      ...Object.entries(provenance).map(([key, value]) => [key.replaceAll("_", " "), value]),
    ]);
    const parts = source.childElementCount ? [source] : [];
    const arrays = Array.isArray(model.parameters) ? model.parameters : [];
    if (arrays.length) {
      const hasFamilyCounts = arrays.some((array) => Object.hasOwn(array, "learnable_tensor_cells"));
      const rows = arrays.map((array) => [array.name,
        (array.shapes ?? [array.shape]).map((shape) => shape.join(" × ")).join("; "),
        array.elements, array.dtype, array.bytes, ...(hasFamilyCounts
          ? [array.fixed_tensor_cells, array.learnable_tensor_cells, array.learnable_dof] : [])]);
      const headers = ["Array or family", "Shapes", "Scalars", "Type", "Bytes",
        ...(hasFamilyCounts ? ["Fixed cells", "Learnable cells", "Independent degrees"] : [])];
      parts.push(tableRegion(table("Parameter arrays", headers, rows), "Parameter arrays"));
    }
    if (checkpoints?.length) {
      const rows = checkpoints.map((checkpoint) => [checkpoint.training_seed,
        checkpoint.training_episodes, checkpoint.training_updates,
        checkpoint.checkpoint_sha256, checkpoint.weights_sha256]);
      parts.push(tableRegion(table("Frozen neural checkpoints", ["Training seed", "Episodes",
        "Updates", "Checkpoint SHA-256", "Weights SHA-256"], rows), "Neural checkpoint provenance"));
    }
    return parts.length ? [disclosure(model.name, ...parts)] : [];
  }).flat();
  const headers = learning
    ? ["Policy", "Stored tensor cells", "Learnable tensor cells",
      "Independent degrees of freedom", "Fixed tensor cells", "Updated during evaluation"]
    : ["Policy", "Fitted during training", "Updated during evaluation", "Fixed tensor cells"];
  const explanation = learning
    ? "GNN learning covers supported A and B cells. A probability column with k supported cells "
      + "has k − 1 independent degrees of freedom. Neural RL counts weight and bias scalars. "
      + "The inventory covers deployed arrays. All checkpoints are frozen during held-out evaluation."
    : "Fitted scalars count learned weights and biases. GNN tensor cells describe fixed "
      + "generative arrays. The count excludes hand-authored rule constants.";
  const contents = [element("p", explanation, "hint"), tableRegion(table(
    "Model inventories for this configuration", headers, counts), "Model parameter counts"),
    ...details];
  if (learning) target.replaceChildren(element("h3", "Model parameters and provenance"), ...contents);
  else target.replaceChildren(disclosure("Model parameters and provenance", ...contents));
}

function reportPlots(report, selectPlot = () => {}) {
  const section = element("section", "", "lab-section lab-plot");
  section.append(element("h3", "Plots from this record"));
  const output = element("div");
  const picker = element("label", "Plot", "lab-plot-picker");
  const select = element("select");
  const groups = new Map();
  for (const plot of report.plots) {
    const option = element("option", plot.title);
    option.value = plot.id;
    if (!plot.group) {
      select.append(option);
      continue;
    }
    if (!groups.has(plot.group)) {
      const group = element("optgroup");
      group.label = plot.group;
      groups.set(plot.group, group);
      select.append(group);
    }
    groups.get(plot.group).append(option);
  }
  picker.append(select);
  const update = () => {
    const plot = report.plots.find((candidate) => candidate.id === select.value);
    if (plot) {
      renderPlot(plot, output);
      selectPlot(plot);
    }
  };
  select.addEventListener("change", update);
  section.append(picker, output);
  update();
  return section;
}

function plotMarker(index, x, y, color) {
  if (index % 4 === 1) {
    return svgElement("rect", { x: x - 3, y: y - 3, width: 6, height: 6, fill: color });
  }
  if (index % 4 === 2) {
    return svgElement("path", { d: `M ${x} ${y - 4} l 4 7 h -8 Z`, fill: color });
  }
  if (index % 4 === 3) {
    return svgElement("path", { d: `M ${x} ${y - 4} l 4 4 l -4 4 l -4 -4 Z`, fill: color });
  }
  return svgElement("circle", { cx: x, cy: y, r: 3.3, fill: color });
}

function plotLegend(series, colors, bar) {
  const items = element("span", "", "lab-legend");
  for (const [index, item] of series.entries()) {
    const chip = element("span");
    const key = svgElement("svg", { viewBox: "0 0 14 14", "aria-hidden": "true" });
    key.append(bar ? svgElement("rect", { width: 14, height: 14, rx: 2, fill: colors[index] })
      : plotMarker(index, 7, 7, colors[index]));
    chip.append(key, item.label);
    items.append(chip);
  }
  return items;
}

function renderPlot(plot, output) {
  const points = plot.series.flatMap((series) => series.points);
  if (!points.length) {
    output.replaceChildren(element("p", "No plotted values in this record.", "lab-status"));
    return;
  }
  const left = 66, right = 586, top = 20, bottom = 226;
  const bar = plot.kind === "bar";
  const intervals = plot.kind === "interval" || (plot.kind === "line"
    && points.some((point) => Number.isFinite(point.low) && Number.isFinite(point.high)));
  const categories = [...new Set(points.map((point) => point.x))];
  const numeric = !bar && categories.every(Number.isFinite);
  const svg = svgElement("svg", { viewBox: numeric ? "0 0 600 275" : "0 0 600 260", role: "img",
    "aria-label": plot.title + " · " + plot.x_label + " by " + plot.y_label });
  const loX = numeric ? Math.min(...categories) : 0;
  const hiX = numeric ? Math.max(...categories) : categories.length;
  const x = (value) => {
    const offset = numeric
      ? hiX === loX ? 0.5 : (value - loX) / (hiX - loX)
      : (categories.indexOf(value) + 0.5) / categories.length;
    return left + offset * (right - left);
  };
  const ys = points.flatMap((point) => [point.y, point.low, point.high].filter(Number.isFinite));
  if (Number.isFinite(plot.reference_y)) ys.push(plot.reference_y);
  const lower = bar ? Math.min(0, ...ys) : Math.min(...ys);
  const upper = bar ? Math.max(0, ...ys) : Math.max(...ys);
  const hi = upper === lower ? upper + 1 : upper;
  const y = (value) => bottom - (value - lower) * (bottom - top) / (hi - lower);
  const ticks = bar && plot.unit === "count" && Number.isInteger(hi - lower) && hi - lower <= 6
    ? Array.from({ length: hi - lower + 1 }, (_, index) => lower + index)
    : Array.from({ length: 5 }, (_, index) => lower + (hi - lower) * index / 4);
  for (const value of ticks) {
    const row = y(value);
    svg.append(svgElement("line", { x1: left, y1: row, x2: right, y2: row,
      stroke: "var(--hairline)", "stroke-width": 0.7 }));
    svg.append(svgElement("text", { x: left - 7, y: row + 4, "text-anchor": "end", "font-size": 11 },
      shortNumber(value)));
  }
  if (Number.isFinite(plot.reference_y)) {
    const row = y(plot.reference_y);
    svg.append(svgElement("line", { x1: left, y1: row, x2: right, y2: row,
      stroke: "var(--muted)", "stroke-dasharray": "4 4", "stroke-width": 1 }));
  }
  const sorted = numeric ? [...categories].sort((a, b) => a - b) : categories;
  const every = Math.ceil(sorted.length / 6);
  for (const [index, value] of sorted.entries()) {
    if (index % every && index !== sorted.length - 1) continue;
    svg.append(svgElement("text", { x: x(value), y: bottom + 17, "text-anchor": "middle",
      "font-size": 11 }, String(value)));
  }
  if (numeric) {
    svg.append(svgElement("text", { x: (left + right) / 2, y: bottom + 36,
      "text-anchor": "middle", "font-size": 12 }, plot.x_label));
  }
  const palette = ["var(--accent)", "var(--muted)", "var(--paper)", "#a6ddd0", "#f3acb7"];
  const colors = plot.series.map((_, index) => palette[index % palette.length]);
  for (const [index, series] of plot.series.entries()) {
    if (plot.kind === "line") {
      svg.append(svgElement("polyline", {
        points: series.points.map((point) => x(point.x) + "," + y(point.y)).join(" "),
        fill: "none", stroke: colors[index], "stroke-width": 2,
      }));
    }
    for (const point of series.points) {
      const pointY = y(point.y);
      const width = Math.min(48, (right - left) / (categories.length * (plot.series.length + 1)));
      const offset = plot.dodge && !numeric ? (index - (plot.series.length - 1) / 2) * width : 0;
      const pointX = x(point.x) + offset;
      if (intervals && Number.isFinite(point.low) && Number.isFinite(point.high)) {
        const top = y(point.high), bottom = y(point.low);
        svg.append(svgElement("path", {
          d: `M ${pointX} ${top} V ${bottom} M ${pointX - 4} ${top} h 8 M ${pointX - 4} ${bottom} h 8`,
          fill: "none", stroke: colors[index], "stroke-width": 1.5,
        }));
      }
      const shape = bar ? svgElement("rect", {
        x: pointX + width * (index - plot.series.length / 2),
        y: Math.min(pointY, y(0)), width, height: Math.max(1, Math.abs(pointY - y(0))),
        fill: colors[index],
      }) : plotMarker(index, pointX, pointY, colors[index]);
      shape.append(svgElement("title", {}, [series.label, point.label, textValue(point.x),
        unitValue(point.y, plot.unit)].filter(Boolean).join(" · ")));
      svg.append(shape);
    }
  }
  const figure = element("figure", "", "lab-figure");
  const caption = element("figcaption");
  caption.append(element("p", plot.x_label + " · " + plot.y_label
    + (plot.unit ? " (" + plot.unit + ")" : "")),
  plotLegend(plot.series, colors, bar));
  if (plot.note) caption.append(element("p", plot.note));
  figure.append(svg, caption);
  const labeled = points.some((point) => point.label);
  const rows = plot.series.flatMap((series) => series.points.map((point) => [
    series.label, ...(labeled ? [point.label ?? ""] : []), point.x, unitValue(point.y, plot.unit),
    ...(intervals ? [unitValue(point.low, plot.unit), unitValue(point.high, plot.unit)] : []),
  ]));
  const headers = ["Series", ...(labeled ? ["Pool or checkpoint"] : []), plot.x_label, plot.y_label];
  if (intervals) headers.push("Interval lower", "Interval upper");
  output.replaceChildren(figure, disclosure("Exact plotted values",
    tableRegion(table(plot.title, headers, rows), "Plot values")));
}

function renderMethods(benchmark) {
  const target = byId("benchmark-content");
  if (!benchmark) {
    target.replaceChildren(element("p", "No benchmark methods are available."));
    return;
  }
  target.replaceChildren(element("p", benchmark.summary), facts([
    ["Estimand", benchmark.estimand],
    ["Resampling unit", benchmark.resampling_unit],
  ]));
  for (const method of benchmark.methods ?? []) {
    const section = element("section", "", "lab-method");
    section.append(element("h3", method.title), element("p", method.summary),
      facts((method.terms ?? []).map((term) => [term.symbol, term.meaning])));
    target.append(section);
  }
  if (benchmark.notes?.length) {
    const notes = element("ul", "", "lab-checks");
    for (const note of benchmark.notes) notes.append(element("li", note));
    target.append(disclosure("Method notes", notes));
  }
}

reportSelect.addEventListener("change", () => {
  history.replaceState(null, "", "#methods/" + reportSelect.value);
  renderReport();
});
byId("evidence-retry").addEventListener("click", loadEvidence);
viewFromHash();
