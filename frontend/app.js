const api = async (path) => {
  try {
    const r = await fetch(path);
    const text = await r.text();
    // try to parse JSON; if parsing fails, return empty object and show error
    try {
      const data = text ? JSON.parse(text) : {};
      if (!r.ok) {
        // attach status text if present
        if (data && data.error) showError(data.error);
        else showError(`${path} returned ${r.status}`);
      }
      return data;
    } catch (e) {
      showError(`Invalid JSON from ${path}`);
      return {};
    }
  } catch (e) {
    showError(`Network error: ${e.message}`);
    return {};
  }
};

// keptCounts[v] = how many dice of face value v the user has chosen to keep (index 1..6)
let keptCounts = [0, 0, 0, 0, 0, 0, 0];
let lastState = null;
let lastAllowed = null;
let lastPreview = null;
let highlightedCategories = {};
let lastPrediction = null; // Track the last predicted action for highlighting

// Track current selected environment so UI can adapt to env2 (Discrete) vs env (MultiDiscrete)
let currentEnv = "env2"; // Single supported environment: env2 (Discrete action space)

// show non-modal error messages in a banner at the top of the page
function showError(msg, ttl = 5000) {
  if (!msg) return;
  let banner = document.getElementById("error-banner");
  if (!banner) {
    banner = document.createElement("div");
    banner.id = "error-banner";
    // minimal inline styling so no HTML change required
    banner.style.cssText =
      "position:fixed;top:0;left:0;right:0;padding:8px;background:#ffdddd;color:#900;text-align:center;z-index:1000;font-weight:600;";
    document.body.appendChild(banner);
  }
  // make banner visible and set message
  banner.style.display = "block";
  banner.textContent = msg;
  // clear any previous timeout
  if (banner._timeout) {
    clearTimeout(banner._timeout);
    banner._timeout = null;
  }
  // auto-hide after ttl ms - fully hide element (display:none)
  banner._timeout = setTimeout(() => {
    banner.textContent = "";
    banner.style.display = "none";
    banner._timeout = null;
  }, ttl);
}

function clearError() {
  const b = document.getElementById("error-banner");
  if (b) {
    if (b._timeout) {
      clearTimeout(b._timeout);
      b._timeout = null;
    }
    b.textContent = "";
    b.style.display = "none";
  }
}

// history now comes from backend action_history

// Compute concrete keep positions (boolean array) from current dice and keptCounts.
function computeKeepPositions(dice, keptCounts) {
  const counts = keptCounts.slice(); // copy so we don't mutate global
  return dice.map((v) => {
    if (!v) return false;
    if (counts[v] > 0) {
      counts[v]--;
      return true;
    }
    return false;
  });
}

async function reset() {
  await fetch("/api/reset", { method: "POST" });
  // clear value-based keeps as well
  keptCounts = [0, 0, 0, 0, 0, 0, 0];
  await refresh();
}

async function roll() {
  console.log("roll: start");
  const res = await fetch("/api/roll", {
    method: "POST",
    headers: { "content-type": "application/json" },
    // translate kept value counts into concrete positions to send to backend
    body: JSON.stringify({ keep: computeKeepPositions(lastState ? lastState.dice : [], keptCounts) }),
  });
  const data = await res.json();
  console.log("roll: got data", data);
  // If backend reports an error, show it in the banner but still refresh so action_history (including invalid attempts) appears immediately
  if (data.error) {
    showError(data.error);
    await refresh();
    return;
  }
  // If backend accepted the request but marked it invalid, notify in-banner and refresh so history updates immediately
  if (data.info && data.info.invalid_action) {
    showError(`Invalid action: ${data.info.invalid_action}`);
    await refresh();
    return;
  }
  // update lastState
  lastState.dice = data.dice;
  lastState.roll_count = data.roll_count;
  console.log("roll: updated lastState", lastState.dice, lastState.roll_count);
  // render dice
  renderDice(lastState);
  console.log("roll: rendered dice");
  // fetch prediction
  console.log("roll: fetching prediction");
  await fetchAndApplyPrediction();
  console.log("roll: applied prediction");
  // render scorecards
  renderScorecards(lastState);
  console.log("roll: rendered scorecards");
  // refresh with skip
  await refresh(true);
  console.log("roll: refreshed");
}

function toggleKeep(i) {
  if (!lastState) return;
  const val = lastState.dice[i];
  if (!val) return;
  // determine whether this position is currently considered kept
  const positions = computeKeepPositions(lastState.dice, keptCounts);
  if (positions[i]) {
    // unkeep one instance of this value
    keptCounts[val] = Math.max(0, (keptCounts[val] || 0) - 1);
  } else {
    // keep one more instance of this value
    keptCounts[val] = (keptCounts[val] || 0) + 1;
  }
  renderDice(lastState);
}

function onSelectChoose(category) {
  fetch("/api/choose", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ category }),
  })
    .then((r) => r.json())
    .then((data) => {
      if (data.error) showError(data.error);
      refresh();
    });
}

async function score(scorecard, category) {
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ scorecard, category }),
  });
  const data = await res.json();
  // If backend reports an error, show it in the banner and refresh so action_history (including invalid attempts) appears immediately
  if (data.error) {
    showError(data.error);
    await refresh();
    return;
  }

  // If backend accepted the request but marked it invalid (info.invalid_action), do not clear keeps
  if (data.info && data.info.invalid_action) {
    // show invalid reason non-modally
    showError(`Invalid action: ${data.info.invalid_action}`);
    await refresh();
    return;
  }

  // Clear any remembered value-based keeps when a score is applied successfully
  keptCounts = [0, 0, 0, 0, 0, 0, 0];
  clearError();
  await refresh();
}

async function fetchAllowed() {
  const resp = await api("/api/allowed");
  // server2 returns { allowed_actions: [ { scorecard_name, category_name, ... }, ... ] }
  const map = {};
  if (resp && resp.allowed_actions && Array.isArray(resp.allowed_actions)) {
    for (const a of resp.allowed_actions) {
      const sc = a.scorecard_name || a.scorecard || null;
      const cat = a.category_name || a.category || null;
      if (!sc || !cat) continue;
      if (!map[sc]) map[sc] = [];
      map[sc].push(cat);
    }
  }
  lastAllowed = map;
}

async function fetchPreview() {
  const resp = await api("/api/preview");
  lastPreview = resp;
}

// call once on load
window.addEventListener("load", () => {
  // existing init will populate models; also populate env selector
  // fetchEnvs();
});

// wire up select button
// const envSelectBtn = document.getElementById("env-select-btn");
// if (envSelectBtn) {
//   envSelectBtn.addEventListener("click", async () => {
//     const sel = document.getElementById("env-select");
//     if (!sel) return;
//     const name = sel.value;
//     try {
//       const res = await fetch("/api/envs/select", {
//         method: "POST",
//         headers: { "content-type": "application/json" },
//         body: JSON.stringify({ name }),
//       });
//       const data = await res.json();
//       if (data.error) {
//         showError(data.error);
//       } else {
//         await refresh();
//         await fetchEnvs();
//       }
//     } catch (e) {
//       showError("Failed to switch environment: " + e.message);
//     }
//   });
// }

async function refresh(skipPrediction = false) {
  console.log("refresh: start, skipPrediction =", skipPrediction);
  // frontend uses single canonical env2, fetch state directly

  let state = {};
  try {
    state = await api("/api/state");
    console.log("refresh: fetched state", state.dice, state.roll_count);
  } catch (e) {
    showError(`Failed to fetch state: ${e.message}`);
    state = {};
  }
  // prefer the freshly fetched state, fall back to lastState so UI doesn't blank
  if (!state || Object.keys(state).length === 0) {
    state = lastState || {};
  }
  lastState = state;
  // normalize scorecards shape to ensure rendering works even if backend returns obs.scorecards only
  try {
    ensureScorecardsShape(lastState);
  } catch (e) {
    console.error("Failed to normalize scorecards shape", e);
  }
  await fetchAllowed();
  await fetchPreview();
  // clear remembered value-keeps at the start of a new turn (roll_count 0)
  if (state && state.roll_count === 0) {
    keptCounts = [0, 0, 0, 0, 0, 0, 0];
  }
  render(state);
  console.log("refresh: rendered");

  if (!skipPrediction) {
    console.log("refresh: fetching prediction");
    // Fetch and apply model prediction + roll suggestion in a single helper
    if (state && state.is_jamb_agent) {
      // Use JambAgent prediction for JambAgent models
      await fetchAndApplyJambAgentPrediction();
    } else {
      // Use regular prediction for other models
      await fetchAndApplyPrediction();
    }
    console.log("refresh: applied prediction");
  } else {
    console.log("refresh: skipped prediction");
  }
}

// Fetch prediction from backend and apply to UI. Keeps previous suggestion when prediction is missing.
async function fetchAndApplyPrediction() {
  console.log("fetchAndApplyPrediction: start");
  let pred = null;
  try {
    pred = await api("/api/predict");
    console.log("fetchAndApplyPrediction: got pred", pred);
  } catch (e) {
    console.error("fetchAndApplyPrediction: error fetching prediction", e);
    return;
  }

  if (pred && pred.error) {
    console.log("fetchAndApplyPrediction: got error, retrying", pred.error);
    try {
      pred = await api("/api/predict");
      console.log("fetchAndApplyPrediction: retry got pred", pred);
    } catch (e) {
      console.error("fetchAndApplyPrediction: error on retry", e);
      return;
    }
  }

  // show raw model prediction JSON in the prediction pane (for debugging)
  const rawEl = document.getElementById("model-predict-json");
  if (rawEl) rawEl.textContent = pred && Object.keys(pred).length ? JSON.stringify(pred, null, 2) : "-";

  // if we have a real prediction object, apply it and replace suggestions
  if (pred && Object.keys(pred).length && !pred.error) {
    console.log("fetchAndApplyPrediction: applying suggestion");
    const suggestionText = applyModelSuggestion(pred) || "";
    if (suggestionText) {
      const topEl = document.getElementById("model-suggestion-top");
      if (topEl) topEl.textContent = suggestionText;
    }

    // Store the predicted action for highlighting in probabilities
    lastPrediction = pred.prediction;

    // Display action probabilities if available
    if (pred.action_probabilities && Array.isArray(pred.action_probabilities)) {
      displayActionProbabilities(pred.action_probabilities);
    }

    // Display dice keep suggestions if available
    if (pred.dice_keep && typeof pred.dice_keep === "object") {
      displayDiceKeepSuggestions(pred.dice_keep);
    }

    // If possible, request roll suggestion for the decoded category
    try {
      const catIdx = decodeCategoryFromPrediction(pred);
      if (catIdx !== null && !Number.isNaN(catIdx)) {
        // Prefer any roll suggestion embedded in the prediction response
        let diceKeepFromPred = null;
        if (Array.isArray(pred.dice_keep)) diceKeepFromPred = pred.dice_keep;
        else if (pred.decoded && Array.isArray(pred.decoded.dice_keep)) diceKeepFromPred = pred.decoded.dice_keep;
        else if (pred.decoded_action && Array.isArray(pred.decoded_action.dice_keep))
          diceKeepFromPred = pred.decoded_action.dice_keep;

        if (diceKeepFromPred) {
          console.log("fetchAndApplyPrediction: using dice_keep from prediction", diceKeepFromPred);
          applyRollSuggestion(diceKeepFromPred, catIdx);
        } else {
          applyRollSuggestion(null, catIdx);
        }
      }
    } catch (e) {
      console.error("fetchAndApplyPrediction: error fetching roll suggestion", e);
    }
  } else {
    console.log("fetchAndApplyPrediction: no valid prediction after retry, leaving previous suggestion intact");
  }
}

// Fetch JambAgent prediction from backend and apply to UI
async function fetchAndApplyJambAgentPrediction() {
  // For now, JambAgent uses the same prediction endpoint as regular models
  await fetchAndApplyPrediction();
}

// Display dice keep suggestions in the UI
function displayDiceKeepSuggestions(diceKeepData) {
  const container = document.getElementById("dice-keep-content");
  if (!container) return;

  if (!diceKeepData || !diceKeepData.top_5 || !Array.isArray(diceKeepData.top_5)) {
    container.innerHTML = "<p>No dice keep suggestions available</p>";
    return;
  }

  container.innerHTML = ""; // Clear existing content

  // Add top 5 options (first one is already the best)
  diceKeepData.top_5.forEach((option, index) => {
    const optionDiv = document.createElement("div");
    optionDiv.className = "dice-keep-option";

    if (option.keep && Array.isArray(option.keep)) {
      const keepPattern = option.keep.map((k) => (k ? "1" : "0")).join(" ");
      const expectedValue = option.expected_reward ? option.expected_reward.toFixed(1) : "0.0";
      optionDiv.textContent = `${keepPattern} → ${expectedValue}`;
    }

    container.appendChild(optionDiv);
  });
}

// Store action probabilities for display on scorecards
let actionProbabilities = [];

// Display action probabilities in the UI
function displayActionProbabilities(probabilities) {
  const container = document.getElementById("action-probabilities-content");
  if (!container) return;

  if (!probabilities || !Array.isArray(probabilities) || probabilities.length === 0) {
    container.innerHTML = "<p>No action probabilities available</p>";
    actionProbabilities = [];
    return;
  }

  // Store probabilities for use in scorecard rendering
  actionProbabilities = probabilities;

  container.innerHTML = ""; // Clear existing content

  // Create a table to display probabilities
  const table = document.createElement("table");
  table.style.width = "100%";
  table.style.borderCollapse = "collapse";
  table.style.fontSize = "12px";

  // Add header
  const headerRow = document.createElement("tr");
  const actionHeader = document.createElement("th");
  actionHeader.textContent = "Action";
  actionHeader.style.textAlign = "left";
  actionHeader.style.padding = "4px";
  actionHeader.style.borderBottom = "1px solid #ddd";

  const probHeader = document.createElement("th");
  probHeader.textContent = "Probability";
  probHeader.style.textAlign = "right";
  probHeader.style.padding = "4px";
  probHeader.style.borderBottom = "1px solid #ddd";

  headerRow.appendChild(actionHeader);
  headerRow.appendChild(probHeader);
  table.appendChild(headerRow);

  // Add probability rows (show top 10 most probable actions)
  const topProbabilities = probabilities
    .map((prob, index) => ({ prob, index }))
    .sort((a, b) => b.prob.probability - a.prob.probability)
    .slice(0, 10);

  topProbabilities.forEach(({ prob, index }) => {
    const row = document.createElement("tr");

    const actionCell = document.createElement("td");
    actionCell.textContent = prob.decoded_action
      ? `${prob.decoded_action[0]} - ${prob.decoded_action[1]}`
      : `Action ${prob.action_index}`;
    actionCell.style.padding = "2px 4px";
    actionCell.style.borderBottom = "1px solid #eee";

    const probCell = document.createElement("td");
    probCell.textContent = (prob.probability * 100).toFixed(1) + "%";
    probCell.style.textAlign = "right";
    probCell.style.padding = "2px 4px";
    probCell.style.borderBottom = "1px solid #eee";

    // Highlight the predicted action
    if (prob.action_index === lastPrediction) {
      row.style.backgroundColor = "#fff3cd";
      row.style.fontWeight = "bold";
    }

    row.appendChild(actionCell);
    row.appendChild(probCell);
    table.appendChild(row);
  });

  container.appendChild(table);

  // Re-render scorecards to show probabilities
  if (lastState) {
    renderScorecards(lastState);
  }
}

// Try to decode a category_idx integer from various possible prediction shapes
function decodeCategoryFromPrediction(pred) {
  if (!pred) return null;
  // prefer decoded_action.category_idx
  if (pred.decoded_action && typeof pred.decoded_action.category_idx === "number")
    return pred.decoded_action.category_idx;
  // some backends return action_int which for env2 is the scorecat index
  if (typeof pred.action_int === "number") return pred.action_int % CATEGORY_ORDER.length;
  // prediction array might be a single int or contain scorecat at index 2/3 depending on format
  if (Array.isArray(pred.prediction)) {
    // if single-number array
    if (pred.prediction.length === 1 && typeof pred.prediction[0] === "number") return pred.prediction[0];
    // legacy: [atype, dice_idx, scorecat_index, ...]
    if (pred.prediction.length >= 3 && typeof pred.prediction[2] === "number") return pred.prediction[2];
    if (pred.prediction.length >= 4 && typeof pred.prediction[3] === "number") return pred.prediction[3];
  }
  // if decoded exists as array like ['choose','min',3,7]
  if (Array.isArray(pred.decoded) && pred.decoded.length >= 4 && typeof pred.decoded[3] === "number")
    return pred.decoded[3];
  return null;
}

// Apply model prediction to the UI and return a concise human-friendly suggestion string.
// This function will NOT clear the top suggestion when pred is null or empty — caller decides when to overwrite.
function applyModelSuggestion(pred) {
  // Simple, server-driven suggestion renderer: server2.py already decodes the action.
  console.log("applyModelSuggestion: pred.decoded =", pred.decoded);
  if (!pred || Object.keys(pred).length === 0) return "";

  // clear previous UI hints
  clearModelSuggestions();

  // Try to use the server-provided decoded array/tuple. Expected form: [scorecard_name, category_name, scorecard_idx, category_idx]
  let sc_name = null;
  let cat_name = null;
  if (Array.isArray(pred.decoded) && pred.decoded.length >= 2) {
    sc_name = pred.decoded[0];
    cat_name = pred.decoded[1];
    console.log("applyModelSuggestion: sc_name =", sc_name, "cat_name =", cat_name);
  } else if (pred.decoded_action && typeof pred.decoded_action === "object") {
    sc_name = pred.decoded_action.scorecard_name || pred.decoded_action.scorecard || null;
    cat_name = pred.decoded_action.category_name || pred.decoded_action.category || null;
    console.log("applyModelSuggestion: from decoded_action, sc_name =", sc_name, "cat_name =", cat_name);
  }

  // Build suggestion text — server always returns a SCORE suggestion for env2
  if (sc_name && cat_name) {
    let suggestion = `Model suggests: SCORE '${cat_name}' on '${sc_name}'`;

    // Add dice to keep if provided
    if (Array.isArray(pred.dice_keep)) {
      const keepIndices = pred.dice_keep.map((keep, idx) => (keep ? idx + 1 : null)).filter(Boolean);
      if (keepIndices.length > 0) {
        suggestion += ` (keep dice: ${keepIndices.join(", ")})`;
      }
    }

    // Add specialist info if available
    if (pred.model_meta && pred.model_meta.selected_specialist) {
      suggestion += ` (via ${pred.model_meta.selected_specialist})`;
    }

    // Highlight in UI
    try {
      highlightScorecardCategory(sc_name, cat_name);
    } catch (e) {
      console.warn("highlightScorecardCategory failed", e);
    }

    // Highlight dice to keep if provided
    if (Array.isArray(pred.dice_keep)) {
      highlightDiceToKeep(pred.dice_keep);
    }

    // Add specialists vote indicators if available
    if (pred.specialists_predictions) {
      // Compute specialists_votes from specialists_predictions
      const specialists_votes = {};
      Object.keys(pred.specialists_predictions).forEach((specialist_name) => {
        const pred_data = pred.specialists_predictions[specialist_name];
        if (pred_data.scorecard && pred_data.category) {
          const key = `${pred_data.scorecard}_${pred_data.category}`;
          if (!specialists_votes[key]) {
            specialists_votes[key] = { count: 0, specialists: [] };
          }
          specialists_votes[key].count++;
          specialists_votes[key].specialists.push(specialist_name);
        }
      });
      addSpecialistsVoteIndicators(specialists_votes);

      // Display specialists predictions below the suggestion
      const container = document.getElementById("model-prediction");
      if (container) {
        let specialistsDiv = document.getElementById("specialists-predictions");
        if (!specialistsDiv) {
          specialistsDiv = document.createElement("div");
          specialistsDiv.id = "specialists-predictions";
          specialistsDiv.style.marginTop = "10px";
          container.appendChild(specialistsDiv);
        }
        specialistsDiv.innerHTML = "<h4>Specialists Predictions:</h4><ul>";
        Object.keys(pred.specialists_predictions).forEach((specialist_name) => {
          const pred_data = pred.specialists_predictions[specialist_name];
          if (pred_data.scorecard && pred_data.category) {
            specialistsDiv.innerHTML += `<li>${specialist_name}: ${pred_data.scorecard} - ${pred_data.category}</li>`;
          } else if (pred_data.error) {
            specialistsDiv.innerHTML += `<li>${specialist_name}: Error - ${pred_data.error}</li>`;
          }
        });
        specialistsDiv.innerHTML += "</ul>";
      }
    }

    // show textual suggestion above model JSON
    const container = document.getElementById("model-prediction");
    if (container) {
      let txt = document.getElementById("model-suggest-text");
      if (!txt) {
        txt = document.createElement("div");
        txt.id = "model-suggest-text";
        txt.style.fontWeight = "700";
        txt.style.marginBottom = "6px";
        container.insertBefore(txt, container.firstChild.nextSibling);
      }
      txt.textContent = suggestion;
    }

    console.log("applyModelSuggestion: returning suggestion", suggestion);
    return suggestion;
  }

  // If we don't have decoded info, do nothing (leave previous suggestion intact)
  console.log("applyModelSuggestion: no decoded suggestion available");
  return "";
}

// Normalize scorecards shape so frontend rendering is robust to different backend shapes
function ensureScorecardsShape(state) {
  if (!state) return;
  if (state.scorecards && Object.keys(state.scorecards).length > 0) return;
  const obs = state.observation;
  if (!obs || !obs.scorecards) return;
  // obs.scorecards is expected to be a 2D array [num_scorecards][num_categories]
  const sc_map = {};
  for (let sc_idx = 0; sc_idx < SCORECARD_ORDER.length; sc_idx++) {
    const sc_name = SCORECARD_ORDER[sc_idx];
    const row = obs.scorecards[sc_idx] || [];
    const sc_vals = {};
    for (let cat_idx = 0; cat_idx < CATEGORY_ORDER.length; cat_idx++) {
      const cat = CATEGORY_ORDER[cat_idx];
      const v = row[cat_idx];
      // legacy uses -1 to indicate empty
      sc_vals[cat] = v === undefined || v === null || v === -1 ? null : v;
    }
    // leave sums as null (backend may not provide)
    sc_vals["sum1"] = null;
    sc_vals["sum2"] = null;
    sc_vals["sum3"] = null;
    sc_map[sc_name] = sc_vals;
  }
  state.scorecards = sc_map;
}

// Clear any previous model suggestion highlights
function clearModelSuggestions() {
  // clear dice suggestions
  const diceEls = document.querySelectorAll("#dice .die");
  diceEls.forEach((d) => d.classList.remove("suggested"));
  // clear roll suggestion highlights
  diceEls.forEach((d) => d.classList.remove("suggested-roll"));
  // clear dice to keep highlights
  diceEls.forEach((d) => d.classList.remove("suggested-keep"));
  // clear scorecard suggestions
  const rows = document.querySelectorAll("#scorecards .score");
  rows.forEach((r) => r.classList.remove("model-suggest"));
  highlightedCategories = {};
  // clear specialists vote indicators
  clearSpecialistsVoteIndicators();
  // clear textual suggestion in the model-prediction area
  const textEl = document.getElementById("model-suggest-text");
  if (textEl) textEl.textContent = "";
  // clear the top-of-page model suggestion
  const topEl = document.getElementById("model-suggestion-top");
  if (topEl) topEl.textContent = "";
  // clear specialists predictions display
  const specialistsDiv = document.getElementById("specialists-predictions");
  if (specialistsDiv) specialistsDiv.innerHTML = "";
  // clear action probabilities
  actionProbabilities = [];
}

function clearSpecialistsVoteIndicators() {
  // remove all existing vote indicator bubbles
  const bubbles = document.querySelectorAll(".vote-bubble");
  bubbles.forEach((b) => b.remove());
}

function addSpecialistsVoteIndicators(specialistsVotes) {
  if (!specialistsVotes) return;

  // for each scorecard category that has votes
  Object.keys(specialistsVotes).forEach((category) => {
    const voteData = specialistsVotes[category];
    if (voteData.count > 0) {
      // find the scorecard row for this category
      const scorecardRow = findScorecardRowByKey(category);
      if (scorecardRow) {
        // create vote bubble
        const bubble = document.createElement("div");
        bubble.className = "vote-bubble";
        bubble.textContent = voteData.count;

        // add hover tooltip with specialist details
        const specialistsList = voteData.specialists.join(", ");
        bubble.title = `Voted by: ${specialistsList}`;

        // position the bubble relative to the scorecard row
        scorecardRow.style.position = "relative";
        bubble.style.position = "absolute";
        bubble.style.top = "-6px";
        bubble.style.right = "-6px";
        bubble.style.backgroundColor = "#007bff";
        bubble.style.color = "white";
        bubble.style.borderRadius = "50%";
        bubble.style.width = "18px";
        bubble.style.height = "18px";
        bubble.style.display = "flex";
        bubble.style.alignItems = "center";
        bubble.style.justifyContent = "center";
        bubble.style.fontSize = "10px";
        bubble.style.fontWeight = "bold";
        bubble.style.zIndex = "10";
        bubble.style.border = "2px solid white";
        bubble.style.boxShadow = "0 2px 4px rgba(0, 0, 0, 0.2)";

        scorecardRow.appendChild(bubble);
      }
    }
  });
}

function findScorecardRow(category) {
  // find the scorecard row element for a given category
  const scorecards = document.querySelectorAll("#scorecards .scorecard");
  for (let scorecard of scorecards) {
    const rows = scorecard.querySelectorAll(".score");
    for (let row of rows) {
      const categoryName = row.querySelector(".name")?.textContent?.trim();
      if (categoryName && matchesCategory(categoryName, category)) {
        return row;
      }
    }
  }
  return null;
}

function findScorecardRowByKey(key) {
  // Parse the key format: "scorecardName_categoryName"
  const parts = key.split("_");
  if (parts.length !== 2) return null;

  const scorecardName = parts[0];
  const categoryName = parts[1];

  // Find the scorecard
  const scorecards = document.querySelectorAll("#scorecards .scorecard");
  for (let scorecard of scorecards) {
    const titleEl = scorecard.querySelector(".title");
    if (titleEl && titleEl.textContent.trim().toLowerCase() === scorecardName.toLowerCase()) {
      // Found the scorecard, now find the category row
      const rows = scorecard.querySelectorAll(".score");
      for (let row of rows) {
        const categoryEl = row.querySelector(".name");
        if (categoryEl) {
          let rowText = categoryEl.textContent.trim();
          let searchText = categoryName;

          if (rowText.toLowerCase() === searchText.toLowerCase()) {
            return row;
          }
        }
      }
    }
  }
  return null;
}

function matchesCategory(displayName, targetCategory) {
  // case-insensitive comparison
  const display = displayName.toLowerCase().trim();
  const target = targetCategory.toLowerCase().trim();

  // direct match
  if (display === target) return true;

  return false;
}

// Helper: highlight a specific scorecard/category pair in the UI
function highlightScorecardCategory(scorecard_name, category_name) {
  console.log("highlightScorecardCategory: called with", scorecard_name, category_name);
  // clear any previous highlights first
  const allRows = document.querySelectorAll("#scorecards .score");
  allRows.forEach((r) => r.classList.remove("model-suggest"));
  highlightedCategories = {};
  if (!scorecard_name || !category_name) {
    console.log("highlightScorecardCategory: missing name or category");
    return;
  }

  // set
  highlightedCategories[scorecard_name + "-" + category_name] = true;
  console.log("highlightScorecardCategory: set highlightedCategories", highlightedCategories);

  // scorecard titles are rendered as uppercase; compare case-insensitively
  const scards = document.querySelectorAll("#scorecards .scorecard");
  console.log("highlightScorecardCategory: found", scards.length, "scorecards");
  for (const sc of scards) {
    const titleEl = sc.querySelector(".title");
    if (!titleEl) continue;
    console.log(
      "highlightScorecardCategory: checking scorecard",
      titleEl.textContent.trim().toLowerCase(),
      "vs",
      String(scorecard_name).toLowerCase()
    );
    if (titleEl.textContent.trim().toLowerCase() === String(scorecard_name).toLowerCase()) {
      const scoreRows = sc.querySelectorAll(".score");
      console.log("highlightScorecardCategory: found scorecard, checking", scoreRows.length, "rows");
      for (const r of scoreRows) {
        const nameEl = r.querySelector(".name");
        if (nameEl) {
          console.log("highlightScorecardCategory: row name:", nameEl.textContent, "vs category_name:", category_name);
        } else {
          console.log("highlightScorecardCategory: row has no .name element");
        }
      }
      for (const r of scoreRows) {
        const nameEl = r.querySelector(".name");
        if (nameEl) {
          let rowText = nameEl.textContent;
          let searchText = category_name;

          console.log("highlightScorecardCategory: comparing", rowText, "vs", searchText);
          if (rowText.toLowerCase() === searchText.toLowerCase()) {
            console.log("highlightScorecardCategory: found row, adding class");
            r.classList.add("model-suggest");
            // ensure it is visible to the user
            r.scrollIntoView({ block: "nearest", inline: "nearest" });
            return;
          }
        }
      }
    }
  }
  console.log("highlightScorecardCategory: did not find matching row");
}

// Highlight dice positions suggested by env.get_roll_suggestion and show short text
function applyRollSuggestion(keep, category_idx) {
  // clear previous
  clearRollSuggestions();
  if (!Array.isArray(keep)) return;
  const diceEls = document.querySelectorAll("#dice .die");
  for (let i = 0; i < diceEls.length && i < keep.length; i++) {
    if (keep[i]) diceEls[i].classList.add("suggested-roll");
  }
  const rollEl = document.getElementById("roll-suggestion-top");
  if (rollEl) {
    if (category_idx !== null && category_idx !== undefined) {
      rollEl.textContent = `Roll suggestion for cat ${category_idx}: keep ${JSON.stringify(keep)}`;
    } else {
      rollEl.textContent = `Roll suggestion: keep ${JSON.stringify(keep)}`;
    }
  }
}

function clearSpecialistVotingHighlights() {
  // Clear any specialist voting highlights (placeholder for future implementation)
  const rows = document.querySelectorAll("#scorecards .score");
  rows.forEach((r) => r.classList.remove("specialist-vote"));
}

// Highlight dice to keep from model prediction
function highlightDiceToKeep(keep) {
  // clear previous
  clearDiceToKeep();
  if (!Array.isArray(keep)) return;
  const diceEls = document.querySelectorAll("#dice .die");
  for (let i = 0; i < diceEls.length && i < keep.length; i++) {
    if (keep[i]) diceEls[i].classList.add("suggested-keep");
  }
}

function clearDiceToKeep() {
  const diceEls = document.querySelectorAll("#dice .die");
  diceEls.forEach((d) => d.classList.remove("suggested-keep"));
}

function clearRollSuggestions() {
  const diceEls = document.querySelectorAll("#dice .die");
  diceEls.forEach((d) => d.classList.remove("suggested-roll"));
}

// Find probability for a specific scorecard and category
function findProbabilityForAction(scorecardName, categoryName) {
  if (!actionProbabilities || !Array.isArray(actionProbabilities)) {
    return null;
  }

  // Look for a probability entry that matches this scorecard and category
  for (const prob of actionProbabilities) {
    if (
      prob.decoded_action &&
      prob.decoded_action.length >= 2 &&
      prob.decoded_action[0] === scorecardName &&
      prob.decoded_action[1] === categoryName
    ) {
      return prob;
    }
  }

  return null;
}

// Hard-coded category order matching game/categories.py
const CATEGORY_ORDER = [
  "ones",
  "twos",
  "threes",
  "fours",
  "fives",
  "sixes",
  "max",
  "min",
  "triple",
  "full_house",
  "ladder",
  "poker",
  "jamb",
];

// Fixed scorecard display order: up, down, free, choose
const SCORECARD_ORDER = ["down", "up", "free", "choose"];

function renderDice(state) {
  const diceDiv = document.getElementById("dice");
  const existingDice = diceDiv.querySelectorAll(".die");
  if (!state) return;
  // compute which positions should be shown as kept based on value counts
  const positionsKept = computeKeepPositions(state.dice, keptCounts);
  if (existingDice.length === state.dice.length) {
    // update existing
    state.dice.forEach((v, i) => {
      const d = existingDice[i];
      d.textContent = v || "-";
      d.className = "die" + (positionsKept[i] ? " kept" : "");
      // preserve suggested-keep
      if (d.classList.contains("suggested-keep")) d.classList.add("suggested-keep");
      // preserve suggested-roll
      if (d.classList.contains("suggested-roll")) d.classList.add("suggested-roll");
      // preserve suggested
      if (d.classList.contains("suggested")) d.classList.add("suggested");
    });
  } else {
    // clear and re-create
    diceDiv.innerHTML = "";
    state.dice.forEach((v, i) => {
      const d = document.createElement("div");
      d.className = "die" + (positionsKept[i] ? " kept" : "");
      d.textContent = v || "-";
      d.onclick = () => toggleKeep(i);
      diceDiv.appendChild(d);
    });
  }
  document.getElementById("roll-count").textContent = "Roll: " + state.roll_count;
}

function renderScorecards(state) {
  const scDiv = document.getElementById("scorecards");
  scDiv.innerHTML = "";
  const allowed = lastAllowed || {};

  // clear per-scorecard totals container
  const totalsDiv = document.getElementById("scorecard-totals");
  totalsDiv.innerHTML = "";

  // set total score at top if backend provides total (or compute)
  const totalScoreEl = document.getElementById("total-score");
  let totalScore = null;
  if (state.scorecards) {
    // compute total by summing each scorecard's sum1/2/3 when present
    totalScore = 0;
    for (const name of Object.keys(state.scorecards)) {
      const sc = state.scorecards[name];
      const s1 = sc.sum1 || 0;
      const s2 = sc.sum2 || 0;
      const s3 = sc.sum3 || 0;
      totalScore += s1 + s2 + s3;
    }
  }
  totalScoreEl.textContent = `Total: ${totalScore !== null ? totalScore : 0}`;

  // (sums are provided by the backend on each scorecard as sc.sum1 / sc.sum2 / sc.sum3)

  // Render in fixed order
  for (const name of SCORECARD_ORDER) {
    const sc = state.scorecards[name];
    if (!sc) continue;

    const el = document.createElement("div");
    el.className = "scorecard";
    const title = document.createElement("div");
    title.className = "title";
    title.textContent = name.toUpperCase();
    el.appendChild(title);

    // Always show all categories in the fixed order; use allowed to determine clickability
    const categoriesToRender = CATEGORY_ORDER.slice();

    if (categoriesToRender.length === 0) {
      const note = document.createElement("div");
      note.textContent = state.roll_count > 1 ? "No categories available to score now" : "No categories";
      note.style.fontStyle = "italic";
      el.appendChild(note);
    }

    // read sums provided by the backend (may be null/undefined if not present)
    const sum1 = sc.sum1;
    const sum2 = sc.sum2;
    const sum3 = sc.sum3;

    for (const cat of categoriesToRender) {
      const obj = sc[cat];
      const row = document.createElement("div");
      // mark clickable if allowed now
      const allowedFor = lastAllowed && lastAllowed[name] ? lastAllowed[name] : [];
      const allowedNow = allowedFor.includes(cat);
      const classes = ["score"];
      if (allowedNow) classes.push("clickable");
      else classes.push("disabled");
      if (obj !== null) classes.push("scored");
      // highlight chosen category in choose scorecard
      const chosen = lastState && lastState.chosen && lastState.chosen[name];
      if (chosen && chosen === cat) classes.push("chosen");
      if (highlightedCategories[name + "-" + cat]) {
        classes.push("model-suggest");
        console.log("renderScorecards: added model-suggest to", name, cat, "classes:", classes);
      }
      row.className = classes.join(" ");
      const n = document.createElement("div");
      n.className = "name";
      n.textContent = cat;
      const v = document.createElement("div");
      v.className = "val";
      // Always show stored score if present. For unscored categories, show preview in parentheses if available.
      const previewVal = lastPreview && lastPreview[name] ? lastPreview[name][cat] : null;
      if (obj === null) {
        // Only show preview if this category is allowed right now; otherwise show '-'
        v.textContent = allowedNow && previewVal !== null ? `(${previewVal})` : "-";
      } else {
        v.textContent = obj;
      }

      row.appendChild(n);
      row.appendChild(v);

      // Add probability display if available
      const probData = findProbabilityForAction(name, cat);
      if (probData) {
        const probDiv = document.createElement("div");
        probDiv.className = "probability";
        probDiv.textContent = `${(probData.probability * 100).toFixed(1)}%`;
        probDiv.style.fontSize = "10px";
        probDiv.style.color = "#666";
        probDiv.style.fontWeight = "bold";
        probDiv.style.marginLeft = "8px";
        probDiv.title = `Probability: ${(probData.probability * 100).toFixed(2)}%`;
        row.appendChild(probDiv);
      }

      // Always allow attempting to score unscored categories — frontend will send the action regardless
      row.onclick = () => score(name, cat);
      if (!allowedNow) {
        // visually mark as an attempted-but-not-allowed action
        row.className = classes.join(" ") + " attempted";
      }

      el.appendChild(row);

      // insert sum1 after sixes
      if (cat === "sixes") {
        const sumRow = document.createElement("div");
        sumRow.className = "score sum-row";
        const n2 = document.createElement("div");
        n2.className = "name";
        n2.textContent = "Σ";
        const v2 = document.createElement("div");
        v2.className = "val";
        v2.textContent = sum1 !== null && sum1 !== undefined ? `${sum1}` : "-";
        sumRow.appendChild(n2);
        sumRow.appendChild(v2);
        el.appendChild(sumRow);
      }

      // insert sum2 after min
      if (cat === "min") {
        const sumRow = document.createElement("div");
        sumRow.className = "score sum-row";
        const n2 = document.createElement("div");
        n2.className = "name";
        n2.textContent = "Σ";
        const v2 = document.createElement("div");
        v2.className = "val";
        v2.textContent = sum2 !== null && sum2 !== undefined ? `${sum2}` : "-";
        sumRow.appendChild(n2);
        sumRow.appendChild(v2);
        el.appendChild(sumRow);
      }
    }

    // append sum3 at bottom of the scorecard
    const totalRow = document.createElement("div");
    totalRow.className = "score total-row";
    const tn = document.createElement("div");
    tn.className = "name";
    tn.textContent = "Σ";
    const tv = document.createElement("div");
    tv.className = "val";
    tv.textContent = sum3 !== null && sum3 !== undefined ? `${sum3}` : "-";
    totalRow.appendChild(tn);
    totalRow.appendChild(tv);
    el.appendChild(totalRow);

    scDiv.appendChild(el);
  }

  // populate per-scorecard totals in same fixed order
  for (const name of SCORECARD_ORDER) {
    const sc = state.scorecards[name];
    if (!sc) continue;
    const box = document.createElement("div");
    box.className = "scorecard-total";
    const s1 = sc.sum1 || 0;
    const s2 = sc.sum2 || 0;
    const s3 = sc.sum3 || 0;
    box.textContent = name.toUpperCase() + ": " + (s1 + s2 + s3);
    totalsDiv.appendChild(box);
  }

  // render action history below (coming from backend)
  const historyDiv = document.getElementById("history-list");
  historyDiv.innerHTML = "";
  const history = state.action_history || [];
  if (history.length === 0) {
    historyDiv.textContent = "No actions yet";
  } else {
    const ul = document.createElement("ul");
    for (const item of history.slice().reverse()) {
      const li = document.createElement("li");
      const date = new Date(item.when || Date.now()).toLocaleTimeString();
      // show both int action and decoded components
      const comp = item.components || {};
      li.textContent = `${date} — action ${item.action}: type=${comp.action_type}, dice=[${(comp.dice_keep || []).join(
        ","
      )}], sc=${comp.scorecard_idx}, cat=${comp.category_idx}`;
      if (item.info && item.info.invalid_action) {
        li.textContent += ` — INVALID: ${item.info.invalid_action}`;
      } else if (item.reward !== undefined) {
        li.textContent += ` — reward=${item.reward}`;
      }
      ul.appendChild(li);
    }
    historyDiv.appendChild(ul);
  }

  // show observation JSON
  const obsEl = document.getElementById("obs-json");
  obsEl.textContent = formatObservation(state.observation);

  // show action masks if present
  const masksEl = document.getElementById("masks-json");
  if (state.action_masks !== undefined) {
    masksEl.textContent = formatMasks(state.action_masks, state.action_space);
  } else {
    masksEl.textContent = "-";
  }
}

// Add missing render function used throughout the app
function render(state) {
  renderDice(state);
  renderScorecards(state);
  // ensure observation and masks are always updated even if renderScorecards doesn't
  const obsEl = document.getElementById("obs-json");
  if (obsEl) obsEl.textContent = formatObservation(state.observation);
  const masksEl = document.getElementById("masks-json");
  if (masksEl) {
    masksEl.textContent = state.action_masks !== undefined ? formatMasks(state.action_masks, state.action_space) : "-";
  }

  // Show/hide save scoreboard button based on game completion
  const saveBtn = document.getElementById("save-scoreboard");
  if (saveBtn) {
    const isDone = state && state.done;
    console.log("Game done status:", isDone, "State:", state); // Debug log
    saveBtn.style.display = isDone ? "inline-block" : "none";
  }

  // model selector populate
  try {
    // Handle Regular Models
    const regularModelsDiv = document.getElementById("regular-models");
    const regularMs = document.getElementById("regular-model-select");
    if (regularModelsDiv && regularMs) {
      const models = state.models || [];
      if (models.length > 0) {
        regularModelsDiv.style.display = "block";
        regularMs.innerHTML = "";
        const emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.textContent = "-- none --";
        regularMs.appendChild(emptyOpt);
        for (const m of models) {
          const o = document.createElement("option");
          const name = typeof m === "string" ? m : m.name || m.id || m.model || "";
          o.value = name;
          o.textContent = name;
          if (state.selected_model && state.selected_model === name && !state.is_jamb_agent) {
            o.selected = true;
          }
          regularMs.appendChild(o);
        }
      } else {
        regularModelsDiv.style.display = "none";
      }
    }

    // Handle JambAgent Models
    const jambAgentModelsDiv = document.getElementById("jamb-agent-models");
    const jambAgentMs = document.getElementById("jamb-agent-model-select");
    if (jambAgentModelsDiv && jambAgentMs) {
      const jambAgentModels = state.jamb_agent_models || [];
      if (jambAgentModels.length > 0) {
        jambAgentModelsDiv.style.display = "block";
        jambAgentMs.innerHTML = "";
        const emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.textContent = "-- none --";
        jambAgentMs.appendChild(emptyOpt);
        for (const m of jambAgentModels) {
          const o = document.createElement("option");
          const name = m.id || m.name || "";
          o.value = name;
          o.textContent = m.name || name;
          if (state.selected_model && state.selected_model === name && state.is_jamb_agent) {
            o.selected = true;
          }
          jambAgentMs.appendChild(o);
        }
      } else {
        jambAgentModelsDiv.style.display = "none";
      }
    }

    // Add event handlers for model selection
    setupModelSelectionHandlers();
  } catch (e) {
    console.error("Failed to populate models", e);
  }
}

// Setup event handlers for all model selectors
function setupModelSelectionHandlers() {
  // Regular Models
  const regularMs = document.getElementById("regular-model-select");
  const regularMsBtn = document.getElementById("regular-model-select-btn");

  if (regularMs) {
    regularMs.onchange = async function () {
      const val = regularMs.value;
      console.log("regular-model-select: user selected", val);
      await selectModel(val);
    };
  }

  if (regularMsBtn) {
    regularMsBtn.onclick = () => {
      console.log("regular-model-select-btn clicked");
      if (regularMs && regularMs.onchange) regularMs.onchange();
    };
  }

  // JambAgent Models
  const jambAgentMs = document.getElementById("jamb-agent-model-select");
  const jambAgentMsBtn = document.getElementById("jamb-agent-model-select-btn");

  if (jambAgentMs) {
    jambAgentMs.onchange = async function () {
      const val = jambAgentMs.value;
      console.log("jamb-agent-model-select: user selected", val);
      await selectModel(val);
    };
  }

  if (jambAgentMsBtn) {
    jambAgentMsBtn.onclick = () => {
      console.log("jamb-agent-model-select-btn clicked");
      if (jambAgentMs && jambAgentMs.onchange) jambAgentMs.onchange();
    };
  }
}

// Unified model selection function
async function selectModel(modelName) {
  if (!modelName) return;

  try {
    // Check if this is a JambAgent model
    const jambAgentModels = lastState?.jamb_agent_models || [];
    const isJambAgent = jambAgentModels.some((m) => (m.id || m.name) === modelName);
    if (isJambAgent) {
      return await selectJambAgentModel(modelName);
    }

    // Regular model selection
    const res = await fetch("/api/models/select", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: modelName }),
    });
    const data = await res.json();
    console.log("/api/models/select response:", data);
    if (data && data.error) showError(data.error);
  } catch (e) {
    console.error("Failed to select model:", e);
    showError("Failed to select model: " + e.message);
  }
  // refresh UI after attempting to select
  await refresh();
}

// JambAgent model selection
async function selectJambAgentModel(modelName) {
  try {
    const res = await fetch("/api/jamb_agent/select", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: modelName }),
    });
    const data = await res.json();
    console.log("/api/jamb_agent/select response:", data);
    if (data && data.error) showError(data.error);
    else if (data && data.is_jamb_agent) {
      showError(`JambAgent model selected: ${modelName}`, 2000);
    }
  } catch (e) {
    console.error("Failed to select JambAgent model:", e);
    showError("Failed to select JambAgent model: " + e.message);
  }
}

function formatMasks(masks, action_space) {
  if (!masks) return "-";
  try {
    const lines = [];
    lines.push(`Action space: ${JSON.stringify(action_space)}`);

    // Helper to pretty-print a single submask
    const renderSub = (label, sub) => {
      try {
        const arr = Array.from(sub);
        const allowed = arr.filter(Boolean).length;
        return `mask[${label}]: allowed=${allowed}/${arr.length} values=${JSON.stringify(arr)}`;
      } catch (e) {
        // Fallback to JSON stringify
        try {
          return `mask[${label}]: ${JSON.stringify(sub)}`;
        } catch (ee) {
          return `mask[${label}]: <unprintable>`;
        }
      }
    };

    // If it's an array/tuple-like sequence, enumerate all parts
    if (Array.isArray(masks)) {
      masks.forEach((sub, idx) => {
        lines.push(renderSub(idx, sub));
      });
      return lines.join("\n");
    }

    // If it's a dict-like mapping, sort keys (numeric keys first) and enumerate
    if (masks && typeof masks === "object") {
      const keys = Object.keys(masks || {});
      keys.sort((a, b) => {
        const ai = Number(a);
        const bi = Number(b);
        if (!Number.isNaN(ai) && !Number.isNaN(bi)) return ai - bi;
        return String(a).localeCompare(String(b));
      });
      for (const k of keys) {
        lines.push(renderSub(k, masks[k]));
      }
      return lines.join("\n");
    }

    // Otherwise treat masks as a single submask
    lines.push(renderSub("0", masks));
    return lines.join("\n");
  } catch (e) {
    return JSON.stringify(masks);
  }
}

function formatObservation(obs) {
  if (!obs) return "-";
  const parts = [];

  // Iterate over all keys in the observation so changes to the obs schema are automatically shown
  for (const key of Object.keys(obs)) {
    const val = obs[key];

    // Null/undefined
    if (val === null || val === undefined) {
      parts.push(`${key}: ${val}`);
      continue;
    }

    // Arrays: print nicely. If it's a 2D array (array of arrays) print each row on its own indented line
    if (Array.isArray(val)) {
      if (val.length > 0 && Array.isArray(val[0])) {
        parts.push(`${key}:`);
        for (const row of val) {
          try {
            parts.push(`  ${JSON.stringify(row)}`);
          } catch (e) {
            parts.push(`  ${String(row)}`);
          }
        }
      } else {
        // simple 1D array
        try {
          parts.push(`${key}: ${JSON.stringify(val)}`);
        } catch (e) {
          parts.push(`${key}: ${String(val)}`);
        }
      }
      continue;
    }

    // Objects: stringify (fall back to a marker if not printable)
    if (typeof val === "object") {
      try {
        parts.push(`${key}: ${JSON.stringify(val)}`);
      } catch (e) {
        parts.push(`${key}: <unprintable object>`);
      }
      continue;
    }

    // Primitives
    parts.push(`${key}: ${String(val)}`);
  }

  return parts.join("\n");
}

document.getElementById("reset").onclick = reset;
document.getElementById("roll").onclick = roll;

let devMode = false;

// wire dev toggle after DOM ready
window.addEventListener("load", () => {
  const devSections = document.querySelectorAll(".dev-only");

  const devBtn = document.getElementById("dev-toggle");
  if (devBtn) {
    devBtn.onclick = () => {
      devMode = !devMode;
      devBtn.textContent = devMode ? "Dev: ON" : "Dev: OFF";
      // Toggle visibility of dev sections
      devSections.forEach((el) => {
        if (devMode) {
          el.classList.remove("dev-only");
        } else {
          el.classList.add("dev-only");
        }
      });
      // re-render to show clickable states if necessary
      render(lastState);
    };
  }

  // Wire save scoreboard button
  const saveBtn = document.getElementById("save-scoreboard");
  if (saveBtn) {
    saveBtn.onclick = async () => {
      try {
        const res = await fetch("/api/save_scoreboard", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({}),
        });
        const data = await res.json();
        if (data.error) {
          showError(data.error);
        } else {
          showError(`Scoreboard saved to ${data.filename} (Total: ${data.total_score})`, 3000);
        }
      } catch (e) {
        showError("Failed to save scoreboard: " + e.message);
      }
    };
  }
});

refresh();
