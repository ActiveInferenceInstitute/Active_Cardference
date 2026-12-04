"use strict";

const element = (id) => document.getElementById(id);
const setup = element("setup-form");
const gameSelect = element("game");
const strategySelect = element("strategy");
const advisorSelect = element("advisor");
const playersSelect = element("players");
const humanSelect = element("human-seat");
const peerSeats = element("peer-seats");
const customLineup = element("custom-lineup");
const deal = element("deal");
const retry = element("retry-catalog");
const setupError = element("setup-error");
const actionError = element("action-error");
const moves = element("moves");
const decision = element("decision-title");
const status = element("decision-status");
const playerHand = element("your-hand");

const boardSizes = new Map([["holdem", 5], ["leduc", 1]]);
const suits = new Map([
  ["s", ["♠", "spades"]], ["c", ["♣", "clubs"]],
  ["h", ["♥", "hearts"]], ["d", ["♦", "diamonds"]],
]);
const ranks = new Map([["A", "Ace"], ["K", "King"], ["Q", "Queen"], ["J", "Jack"], ["T", "Ten"]]);
const featuredGames = ["holdem", "draw5", "leduc", "kuhn"];
const colors = new Map([
  ["red", "R"], ["yellow", "Y"], ["green", "G"], ["blue", "B"],
  ["white", "W"], ["wild", "★"],
]);
const modeDetails = {
  solo: "Solo table · play your move or apply the GNN recommendation.",
  automatic: "Automatic battles · choose how quickly to advance.",
};
const seatNouns = {
  cooperative: "Partner", "shared-dealer": "Other player", "shared-coup": "Other bettor",
};

let catalog = null;
let current = null;
let busy = false;
const discards = new Set();

function title(text) {
  return String(text).replaceAll("_", " ").replace(/\b\w/g, (part) => part.toUpperCase());
}

function node(tag, text = "", className = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  item.className = className;
  return item;
}

function option(id, label) {
  const item = node("option", label);
  item.value = id;
  return item;
}

function selectedGame() {
  return catalog?.games.find((game) => game.name === gameSelect.value);
}

function updateSetup() {
  const game = selectedGame();
  if (!game) return;
  const hasPeers = game.strategies.length > 0;
  const counts = Array.from({ length: game.players_max - game.players_min + 1 },
    (_, index) => game.players_min + index);
  playersSelect.replaceChildren(...counts.map((count) => option(count, count)));
  playersSelect.value = game.players_default;
  playersSelect.disabled = counts.length === 1;
  element("lineup").hidden = game.mode === "solo";
  element("strategy-settings").hidden = !hasPeers;
  element("mode-detail").textContent = modeDetails[game.mode] ?? "";
  element("mode-detail").hidden = hasPeers;
  element("game-detail").textContent = `${game.variant} · ${game.deck}. ${game.summary}`;
  element("strategy-label").textContent = `${seatNouns[game.mode] ?? "Opponent"} strategy`;
  customLineup.open = false;
  deal.textContent = current ? "Deal new table" : "Deal table";
  updateSeats(false);
  const previousAdvisor = advisorSelect.value;
  advisorSelect.replaceChildren(...game.advisors.map((id) => option(id, strategyLabel(id))));
  if (game.advisors.includes(previousAdvisor)) advisorSelect.value = previousAdvisor;
  element("advisor-settings").hidden = !game.advisors.length;
  updateAdvisor();
  if (!current) {
    element("table-title").textContent = game.label;
    element("table-variant").textContent = game.variant;
    element("board-row").hidden = !boardSizes.has(game.name);
    element("opponent-row").hidden = !featuredGames.includes(game.name);
    element("your-row").hidden = !featuredGames.includes(game.name);
    showCards("board", [], boardSizes.get(game.name) ?? 0, "slot");
  }
}

function updateSeats(preserve = true) {
  const count = Number(playersSelect.value);
  const previous = preserve ? Number(humanSelect.value) : 0;
  humanSelect.replaceChildren(...Array.from({ length: count },
    (_, index) => option(index, `Seat ${index + 1}`)));
  humanSelect.value = Math.min(previous, count - 1);
  updateStrategyOptions(preserve);
}

function updateStrategyOptions(preserve = true) {
  const game = selectedGame();
  const choices = game.strategies;
  const previous = preserve ? strategySelect.value : "";
  strategySelect.replaceChildren(...choices.map((id) => option(id, strategyLabel(id))));
  if (choices.includes(previous)) strategySelect.value = previous;
  else if (choices.includes("gnn")) strategySelect.value = "gnn";
  updateStrategy();
}

function updateStrategy() {
  element("strategy-detail").textContent = catalog?.strategies.find(
    (strategy) => strategy.id === strategySelect.value,
  )?.description ?? "";
  renderPeers();
}

function updateAdvisor() {
  const id = advisorSelect.value;
  const strategy = catalog?.strategies.find((strategy) => strategy.id === id);
  const carry = id.startsWith("gnn-learn-")
    ? " Keep the game, seat, advisor, and peer lineup to carry learning into the next deal." : "";
  element("advisor-detail").textContent = (strategy?.description ?? "") + carry;
}

function renderPeers() {
  const game = selectedGame();
  const human = Number(humanSelect.value);
  const peers = [];
  if (game.strategies.length) {
    for (let seat = 0; seat < Number(playersSelect.value); seat += 1) {
      if (seat === human) continue;
      const label = node("label", `Seat ${seat + 1}`);
      const select = node("select");
      select.id = `peer-${seat}`;
      label.htmlFor = select.id;
      select.replaceChildren(...game.strategies.map((id) => option(id, strategyLabel(id))));
      select.value = strategySelect.value;
      peers.push(label, select);
    }
  }
  peerSeats.replaceChildren(...peers);
}

function strategyLabel(id) {
  return catalog.strategies.find((strategy) => strategy.id === id)?.label ?? id;
}

function renderDecks() {
  const rows = [];
  for (const deck of catalog.decks) {
    rows.push(node("dt", `${deck.recipe} · ${deck.n_instances} cards`));
    const games = catalog.games.filter((game) => game.deck === deck.recipe);
    const links = node("dd", "", "deck-games");
    for (const game of games) {
      if (game.interactive) {
        links.append(move(game.label, () => {
          gameSelect.value = game.name;
          updateSetup();
          gameSelect.focus();
        }));
      } else {
        links.append(node("span", game.label + " (scaffold)"));
      }
    }
    if (!games.length) links.textContent = "No declared game";
    rows.push(links);
  }
  element("deck-list").replaceChildren(...rows);
}

async function request(path, payload) {
  const options = payload ? {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  } : {};
  const response = await fetch(path, { ...options, signal: AbortSignal.timeout(15000) });
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error ?? "The table could not process that request.");
    error.table = data.table;
    throw error;
  }
  return data;
}

async function loadCatalog() {
  retry.hidden = true;
  setupError.textContent = "";
  try {
    catalog = await request("/api/catalog");
    const rank = (game) => {
      const index = featuredGames.indexOf(game.name);
      return index === -1 ? featuredGames.length : index;
    };
    const games = catalog.games.filter((game) => game.interactive)
      .sort((left, right) => rank(left) - rank(right) || left.label.localeCompare(right.label));
    gameSelect.replaceChildren(...games.map((game) => option(game.name, game.label)));
    gameSelect.disabled = games.length === 0;
    strategySelect.disabled = gameSelect.disabled;
    deal.disabled = gameSelect.disabled;
    if (!games.length) throw new Error("No playable games are installed.");
    updateSetup();
    renderDecks();
  } catch (error) {
    retry.hidden = false;
    setupError.textContent = error instanceof TypeError
      ? "The local server is unavailable. Start it, then reload the catalog."
      : error.message;
  }
}

function card(item, placeholder, index, selectable) {
  const container = node("li");
  if (!item) {
    const surface = node("span", "", `card ${placeholder}`);
    surface.setAttribute("aria-hidden", "true");
    container.append(surface);
    return container;
  }
  const surface = node(selectable ? "button" : "span", "", "card");
  const color = item.color?.toLowerCase();
  const [symbol, suit] = suits.get(item.suit) ?? [colors.get(color) ?? "", ""];
  const rank = ranks.get(item.rank) ?? item.rank;
  const label = suit ? `${rank} of ${suit}` : [color, rank].filter(Boolean).join(" ");
  if (item.suit === "h" || item.suit === "d") surface.classList.add("red");
  if (colors.has(color)) surface.classList.add("color-card", `color-${color}`);
  if (!selectable) surface.setAttribute("role", "img");
  surface.setAttribute("aria-label", label);
  const value = new Map([["skip", "⦸"], ["reverse", "↺"], ["draw2", "+2"],
    ["wild", "★"], ["wild4", "+4"]]).get(item.rank);
  const face = node("span", value ?? (item.rank === "T" ? "10" : item.rank));
  face.setAttribute("aria-hidden", "true");
  const pip = node("span", symbol, "suit");
  pip.setAttribute("aria-hidden", "true");
  surface.append(face, pip);
  if (selectable) {
    surface.type = "button";
    surface.setAttribute("aria-pressed", String(discards.has(index)));
    surface.addEventListener("click", () => {
      if (busy) return;
      if (discards.has(index)) discards.delete(index);
      else discards.add(index);
      surface.setAttribute("aria-pressed", String(discards.has(index)));
      drawButtonText();
    });
  }
  container.append(surface);
  return container;
}

function showCards(id, cards, placeholders = 0, style = "back", selectable = false) {
  const row = element(id);
  const items = cards.map((item, index) => card(item, style, index, selectable));
  for (let index = 0; index < placeholders; index += 1) {
    items.push(card(null, style, index, false));
  }
  row.replaceChildren(...items);
}

function drawMask() {
  return [...discards].reduce((mask, index) => mask | (1 << index), 0);
}

function drawButtonText() {
  const submit = element("draw-submit");
  if (!submit) return;
  const count = discards.size;
  submit.textContent = count ? `Draw ${count} card${count === 1 ? "" : "s"}` : "Stand pat";
  submit.disabled = busy || !current.legal.includes(drawMask());
}

function move(label, run, primary = false) {
  const button = node("button", label, primary ? "primary" : "");
  button.type = "button";
  button.addEventListener("click", run);
  return button;
}

function renderMoves(draw) {
  moves.replaceChildren();
  if (current.finished) {
    moves.append(move("Deal next table", () => setup.requestSubmit(), true));
    return;
  }
  if (draw) {
    const button = move("Stand pat", () => act(drawMask()), true);
    button.id = "draw-submit";
    moves.append(button);
    drawButtonText();
    return;
  }
  if (current.automatic) {
    moves.append(move("Next battle", () => act("advance"), true),
      move("Advance 20 battles", () => act("advance", 20)));
    return;
  }
  for (const action of current.legal) {
    moves.append(move(current.action_labels[String(action)] ?? title(action), () => act(action)));
  }
}

function renderZones() {
  const zones = element("table-zones");
  const facts = element("table-facts");
  zones.replaceChildren(...current.panels.map((panel) => {
    const section = node("section", "", "table-zone");
    const row = node("ul", "", "cards");
    row.setAttribute("aria-label", `${panel.title} cards`);
    for (let index = 0; index < panel.hidden; index += 1) row.append(card(null, "back", index, false));
    for (const item of panel.cards) row.append(card(item, "back", 0, false));
    section.append(node("h3", panel.title), row, node("p", panel.detail, "table-note"));
    return section;
  }));
  facts.replaceChildren(...current.facts.map(({ label, value, reading, maximum }) => {
    const metric = node("div", "", "table-fact");
    metric.append(node("span", label), node("strong", maximum ? `${value} / ${maximum}` : value));
    if (maximum) {
      const meter = node("meter");
      meter.min = 0;
      meter.max = maximum;
      meter.value = reading;
      meter.setAttribute("aria-label", label);
      metric.append(meter);
    }
    return metric;
  }));
  zones.hidden = !current.panels.length;
  facts.hidden = !current.facts.length;
  zones.classList.toggle("solitaire", current.mode === "solo");
}


function probabilityText(value) {
  return new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 }).format(value);
}

function beliefBar(label, value, kind) {
  const meter = node("meter", "", kind);
  meter.min = 0;
  meter.max = 1;
  meter.value = value;
  meter.setAttribute("aria-label", label + " " + kind);
  return meter;
}

function renderBeliefs() {
  const analysis = current.analysis;
  element("live-inference").hidden = !analysis;
  if (!analysis) return;
  const chosen = analysis.candidates.find((row) =>
    row.policy === analysis.selected_policy && row.action === analysis.selected_action);
  const trained = current.advisor_training_deals;
  const moved = current.advisor_parameter_change;
  const movement = moved
    ? Object.entries(moved).filter(([, value]) => value !== null)
      .map(([family, value]) => `${family.toUpperCase()} ${value.toFixed(3)}`).join(", ")
    : "";
  const trainingNote = trained === null ? "" : ` Local training deals completed ${trained}.`
    + (movement ? ` Total absolute change from the declared arrays: ${movement}.` : "");
  element("belief-context").textContent = `${strategyLabel(current.advisor)} · Your seat · `
    + `Decision ${analysis.decision} · ${title(analysis.phase)}. `
    + `Prior source: ${analysis.prior_source}.${trainingNote} Opponent beliefs stay private.`;
  element("belief-inputs").textContent = analysis.observations
    .map(({ name, evidence }) => `${name} · ${evidence}`).join(" / ");
  element("belief-factors").replaceChildren(...analysis.factors.map((factor) => {
    const section = node("section", "", "belief-factor");
    section.append(node("h4", factor.name));
    for (const [index, label] of factor.labels.entries()) {
      const before = factor.prior[index];
      const after = factor.posterior[index];
      const row = node("div", "", "belief-row");
      row.append(node("span", label), beliefBar(label, before, "prior"),
        node("small", probabilityText(before)), beliefBar(label, after, "posterior"),
        node("small", probabilityText(after)));
      section.append(row);
    }
    return section;
  }));
  element("belief-action").textContent = analysis.applied_action
    ? `Played ${analysis.applied_action}. GNN recommendation was ${chosen?.label}.`
    : `GNN recommends ${chosen?.label}.`;
  const apply = element("belief-apply");
  apply.hidden = current.finished || !chosen;
  apply.disabled = busy;
  element("belief-model").href = "#models/" + encodeURIComponent(analysis.model_id);
  const table = node("table", "", "lab-data-table");
  const top = node("tr");
  const head = node("thead");
  const body = node("tbody");
  for (const title of ["Action", "Policy", "−G", "Model posterior", "Legal posterior"]) {
    const cell = node("th", title);
    cell.scope = "col";
    top.append(cell);
  }
  head.append(top);
  for (const row of [...analysis.candidates].sort((left, right) => right.probability - left.probability)) {
    const line = node("tr");
    const label = node("th", row.label);
    label.scope = "row";
    line.append(label, node("td", row.policy),
      node("td", Number(row.negative_efe.toPrecision(6)).toString()),
      node("td", probabilityText(row.probability)), node("td", probabilityText(row.legal_probability)));
    body.append(line);
  }
  table.append(head, body);
  element("belief-policy-table").replaceChildren(table);
  element("belief-history").hidden = !current.analysis_choices.length;
  element("belief-choices").replaceChildren(...current.analysis_choices.map((choice) =>
    node("li", `Decision ${choice.decision} · ${choice.label} · Policy ${choice.policy}`)));
}

function renderTable() {
  const game = catalog.games.find((item) => item.name === current.game);
  const draw = current.game === "draw5" && current.phase === "draw" && !current.finished;
  const capacity = boardSizes.get(current.game) ?? 0;
  element("table-title").textContent = game.label;
  element("table-variant").textContent = `${game.variant} · ${current.players} ${current.players === 1 ? "seat" : "seats"}`;
  const poker = featuredGames.includes(current.game);
  element("phase").textContent = current.finished ? "Table complete" : title(current.phase ?? "");
  element("opponent-row").hidden = !poker;
  element("your-row").hidden = !poker && !current.hand.length;
  const peer = strategyLabel(current.roster[1 - current.seat] ?? current.strategy);
  element("opponent-note").textContent = current.opponent.length
    ? `${peer} · Revealed at showdown` : `${peer} · Cards face down`;
  const lineup = current.roster.map((id, index) =>
    `Seat ${index + 1} · ${id ? strategyLabel(id) : "You"}`);
  element("active-roster").textContent = current.mode === "automatic" ? "" : lineup.join(" / ");
  element("player-note").textContent = `Seat ${current.seat + 1}${
    current.button === current.seat ? " · Dealer button" : ""
  }`;
  element("board-row").hidden = capacity === 0;
  showCards("board", current.board, Math.max(0, capacity - current.board.length), "slot");
  showCards("opponent-hand", current.opponent, current.opponent.length ? 0 : current.hand.length);
  showCards("your-hand", current.hand, 0, "back", draw);
  renderZones();
  renderBeliefs();

  const hasPot = current.contributions.length > 0;
  element("pot").hidden = !hasPot;
  element("pot-value").textContent = hasPot
    ? `${current.contributions.reduce((sum, paid) => sum + paid, 0)} chips` : "";
  element("history").replaceChildren(...(current.timeline.length
    ? current.timeline : ["No public moves yet."]).map((entry) => node("li", entry)));

  if (current.finished) {
    decision.textContent = "Result";
    const chips = Math.abs(current.payoff);
    const unit = chips === 1 ? "chip" : "chips";
    status.textContent = current.result_text || (current.payoff === 0 ? "You broke even."
      : `You ${current.payoff > 0 ? "won" : "lost"} ${chips} ${unit}.`);
  } else {
    decision.textContent = current.automatic ? "Battle pacing" : draw ? "Draw cards" : "Your turn";
    status.textContent = current.automatic ? "The piles resolve each battle automatically."
      : draw ? "Select cards to replace, or stand pat."
      : current.to_call > 0 ? `${current.to_call} to call.` : "Choose an enabled move.";
  }
  renderMoves(draw);
  deal.textContent = "Deal new table";
  deal.classList.remove("primary");
}

function setBusy(value) {
  busy = value;
  deal.disabled = busy || gameSelect.disabled;
  element("belief-apply").disabled = busy;
  for (const button of [...moves.querySelectorAll("button"), ...playerHand.querySelectorAll("button")]) {
    button.disabled = busy;
  }
  drawButtonText();
}

async function mutate(path, payload, errorTarget) {
  if (busy) return;
  setupError.textContent = "";
  actionError.textContent = "";
  setBusy(true);
  let updated = false;
  try {
    current = await request(path, payload);
    discards.clear();
    renderTable();
    updated = true;
  } catch (error) {
    if (error.table?.id === current?.id && error.table) {
      current = error.table;
      discards.clear();
      renderTable();
      updated = true;
    }
    errorTarget.textContent = error instanceof TypeError
      ? "The local server did not respond. Check the server and try again."
      : error.message;
  } finally {
    setBusy(false);
  }
  if (updated && path === "/api/start") element("table-panel").focus();
  else if (updated) decision.focus({ preventScroll: true });
}

function act(action, steps = 1) {
  mutate("/api/act", { id: current.id, revision: current.revision, action, steps }, actionError);
}

setup.addEventListener("submit", (event) => {
  event.preventDefault();
  const players = Number(playersSelect.value);
  const seat = Number(humanSelect.value);
  const strategy = strategySelect.value || "none";
  const roster = strategy !== "none"
    ? Array.from({ length: players }, (_, index) => element(`peer-${index}`)?.value ?? null)
    : null;
  mutate("/api/start", {
    game: gameSelect.value, strategy, players, seat, roster,
    advisor: advisorSelect.value || "gnn", replaces: current?.id ?? null,
  }, setupError);
});

element("belief-apply").addEventListener("click", () => {
  if (current?.analysis && !current.finished) act(current.analysis.selected_action);
});
gameSelect.addEventListener("change", updateSetup);
playersSelect.addEventListener("change", () => updateSeats());
humanSelect.addEventListener("change", () => updateStrategyOptions());
strategySelect.addEventListener("change", updateStrategy);
advisorSelect.addEventListener("change", updateAdvisor);
retry.addEventListener("click", loadCatalog);
loadCatalog();
