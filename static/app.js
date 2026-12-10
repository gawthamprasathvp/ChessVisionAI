(() => {
  const PIECE_GLYPHS = {
    0: "",
    1: "♙", 2: "♘", 3: "♗", 4: "♖", 5: "♕", 6: "♔",
    7: "♟", 8: "♞", 9: "♝", 10: "♜", 11: "♛", 12: "♚",
  };

  let currentResult = null;
  let selectedIdx = null;
  let lastUploadFile = null;
  let lastSampleFilename = null;

  const healthBadge = document.getElementById("healthBadge");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const browseBtn = document.getElementById("browseBtn");
  const autoAlignToggle = document.getElementById("autoAlignToggle");
  const confSlider = document.getElementById("confSlider");
  const marginSlider = document.getElementById("marginSlider");
  const confVal = document.getElementById("confVal");
  const marginVal = document.getElementById("marginVal");
  const samplesList = document.getElementById("samplesList");
  const errorBanner = document.getElementById("errorBanner");
  const previewBox = document.getElementById("previewBox");
  const imageMeta = document.getElementById("imageMeta");
  const chessboardEl = document.getElementById("chessboard");
  const uncertainBadge = document.getElementById("uncertainBadge");
  const fenOutput = document.getElementById("fenOutput");
  const gtCompare = document.getElementById("gtCompare");
  const whiteCount = document.getElementById("whiteCount");
  const blackCount = document.getElementById("blackCount");
  const meanConf = document.getElementById("meanConf");
  const latencyMs = document.getElementById("latencyMs");
  const validationBox = document.getElementById("validationBox");
  const lichessLink = document.getElementById("lichessLink");
  const chesscomLink = document.getElementById("chesscomLink");
  const copyFenBtn = document.getElementById("copyFenBtn");
  const downloadJsonBtn = document.getElementById("downloadJsonBtn");
  const selectedSquareLabel = document.getElementById("selectedSquareLabel");
  const squareDetails = document.getElementById("squareDetails");
  const piecePalette = document.getElementById("piecePalette");

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.model_available) {
        let label = "Model Ready";
        if (data.evaluation_summary && data.evaluation_summary.test) {
          const t = data.evaluation_summary.test;
          label += ` • Square Acc ${(t.square_accuracy * 100).toFixed(2)}% • FEN Exact ${t.fen_exact_match_pct.toFixed(1)}%`;
        }
        healthBadge.textContent = label;
        healthBadge.className = "health-badge ok";
      } else {
        healthBadge.textContent = "No trained model found (run scripts/run_phase1.py)";
        healthBadge.className = "health-badge error";
      }
    } catch (err) {
      healthBadge.textContent = "Server health check failed";
      healthBadge.className = "health-badge error";
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      samplesList.innerHTML = "";
      if (!data.samples || data.samples.length === 0) {
        samplesList.innerHTML = '<span class="muted">No local sample boards found.</span>';
        return;
      }
      data.samples.forEach((sample, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-chip";
        btn.textContent = `Board #${idx + 1}`;
        btn.title = sample.ground_truth_fen;
        btn.addEventListener("click", () => predictSample(sample.filename));
        samplesList.appendChild(btn);
      });
    } catch {
      samplesList.innerHTML = '<span class="muted">Could not load samples.</span>';
    }
  }

  async function predictFile(file) {
    clearError();
    lastUploadFile = file;
    lastSampleFilename = null;
    const form = new FormData();
    form.append("image", file);
    form.append("confidence_threshold", confSlider.value);
    form.append("margin_threshold", marginSlider.value);
    form.append("auto_align", autoAlignToggle.checked ? "true" : "false");

    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Prediction failed");
      return;
    }
    renderPrediction(data, file.name);
  }

  async function predictSample(filename) {
    clearError();
    lastSampleFilename = filename;
    lastUploadFile = null;
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sample_filename: filename,
        confidence_threshold: parseFloat(confSlider.value),
        margin_threshold: parseFloat(marginSlider.value),
        auto_align: autoAlignToggle.checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Prediction failed");
      return;
    }
    renderPrediction(data, filename);
  }

  function renderPrediction(data, labelName) {
    currentResult = data;
    selectedIdx = null;

    if (data.preview_data_url) {
      previewBox.innerHTML = `<img src="${data.preview_data_url}" alt="Uploaded chessboard" />`;
    }
    const alignMethod = data.alignment ? data.alignment.method : "direct";
    const orig = data.alignment && data.alignment.original_size ? data.alignment.original_size.join("×") : "";
    imageMeta.textContent = `${labelName} (${orig}, ${alignMethod})`;

    renderBoard();
    updateSummaryFields();
    squareDetails.innerHTML = '<p class="muted">Click any square on the reconstructed board to inspect probabilities or override.</p>';
    piecePalette.classList.add("hidden");
    selectedSquareLabel.textContent = "Select a square";
  }

  function renderBoard() {
    if (!currentResult) return;
    chessboardEl.innerHTML = "";
    const files = "abcdefgh";
    const ranks = "87654321";

    currentResult.squares.forEach((sq, idx) => {
      const r = Math.floor(idx / 8);
      const c = idx % 8;
      const cell = document.createElement("div");
      cell.className = "sq " + ((r + c) % 2 === 0 ? "light" : "dark");
      if (sq.is_uncertain) cell.classList.add("uncertain");
      if (sq.overridden) cell.classList.add("overridden");
      if (idx === selectedIdx) cell.classList.add("selected");
      cell.title = `${sq.square}: ${sq.display_name} (${(sq.confidence * 100).toFixed(1)}%)`;

      if (c === 0) {
        const rankSpan = document.createElement("span");
        rankSpan.className = "sq-coord-rank";
        rankSpan.textContent = ranks[r];
        cell.appendChild(rankSpan);
      }
      if (r === 7) {
        const fileSpan = document.createElement("span");
        fileSpan.className = "sq-coord-file";
        fileSpan.textContent = files[c];
        cell.appendChild(fileSpan);
      }

      if (sq.class_id !== 0) {
        const pieceSpan = document.createElement("span");
        const colorCls = sq.class_id <= 6 ? "white" : "black";
        pieceSpan.className = `piece-glyph ${colorCls}`;
        pieceSpan.textContent = PIECE_GLYPHS[sq.class_id] || "";
        cell.appendChild(pieceSpan);
      }

      cell.addEventListener("click", () => selectSquare(idx));
      chessboardEl.appendChild(cell);
    });
  }

  function updateSummaryFields() {
    if (!currentResult) return;
    const fen = currentResult.piece_placement_fen;
    fenOutput.value = fen;
    copyFenBtn.disabled = false;
    downloadJsonBtn.disabled = false;

    whiteCount.textContent = currentResult.counts.white_pieces;
    blackCount.textContent = currentResult.counts.black_pieces;
    meanConf.textContent = `${(currentResult.confidence_summary.mean_confidence * 100).toFixed(2)}%`;
    latencyMs.textContent = `${currentResult.timing_ms.total_board_prediction_ms.toFixed(1)} ms`;

    if (currentResult.uncertain_count === 0) {
      uncertainBadge.textContent = "All 64 squares confident";
      uncertainBadge.className = "badge ok";
    } else {
      uncertainBadge.textContent = `${currentResult.uncertain_count} uncertain square(s)`;
      uncertainBadge.className = "badge warn";
    }

    const cv = currentResult.chess_validation;
    if (cv.chess_rules_plausible) {
      validationBox.textContent = `Valid chess structure • White kings: ${cv.white_kings}, Black kings: ${cv.black_kings}, No back-rank pawns`;
    } else {
      validationBox.textContent = `Chess-rule warning • White kings: ${cv.white_kings}, Black kings: ${cv.black_kings}, Back-rank pawns: ${cv.pawns_on_back_ranks}`;
    }

    if (currentResult.ground_truth_fen) {
      gtCompare.classList.remove("hidden");
      const exact = fen === currentResult.ground_truth_fen;
      gtCompare.className = "gt-compare " + (exact ? "match" : "mismatch");
      gtCompare.textContent = exact
        ? `Exact match with ground-truth FEN (${currentResult.ground_truth_fen})`
        : `Ground truth: ${currentResult.ground_truth_fen} | Predicted: ${fen}`;
    } else {
      gtCompare.classList.add("hidden");
    }

    lichessLink.href = `https://lichess.org/editor/${fen}`;
    chesscomLink.href = `https://www.chess.com/analysis?fen=${fen}`;
    lichessLink.classList.remove("disabled");
    chesscomLink.classList.remove("disabled");
  }

  function selectSquare(idx) {
    selectedIdx = idx;
    renderBoard();
    const sq = currentResult.squares[idx];
    selectedSquareLabel.textContent = `${sq.square.toUpperCase()} • ${sq.display_name}`;

    const reasonsHtml = sq.is_uncertain
      ? `<p style="color:#f0c96d"><strong>Flagged uncertain:</strong> ${sq.uncertainty_reasons.join(", ")}</p>`
      : `<p style="color:#7ee787"><strong>Confident prediction</strong></p>`;

    const topkItems = sq.top_k
      .map(
        (cand) =>
          `<li class="topk-item"><span>${PIECE_GLYPHS[cand.class_id] || "·"} ${cand.display_name}</span><strong>${(cand.probability * 100).toFixed(2)}%</strong></li>`
      )
      .join("");

    squareDetails.innerHTML = `
      ${reasonsHtml}
      <p>Confidence: <strong>${(sq.confidence * 100).toFixed(2)}%</strong> | Margin: <strong>${(sq.margin * 100).toFixed(2)}%</strong> | Entropy: <strong>${sq.entropy.toFixed(4)}</strong></p>
      <ul class="topk-list">${topkItems}</ul>
    `;

    piecePalette.innerHTML = "";
    piecePalette.classList.remove("hidden");
    window.CHESSVISION_CLASSES.forEach((cls) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "palette-btn" + (cls.id === sq.class_id ? " active" : "");
      btn.innerHTML = `<span>${PIECE_GLYPHS[cls.id] || "·"}</span><span>${cls.display_name}</span>`;
      btn.addEventListener("click", () => applySquareOverride(sq.square, idx, cls.id));
      piecePalette.appendChild(btn);
    });
  }

  async function applySquareOverride(squareName, idx, classId) {
    if (!currentResult) return;
    const res = await fetch("/api/correct", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        labels: currentResult.labels,
        corrections: { [squareName]: classId },
      }),
    });
    const updated = await res.json();
    if (!res.ok) {
      showError(updated.error || "Correction failed");
      return;
    }

    currentResult.labels = updated.labels;
    currentResult.piece_placement_fen = updated.piece_placement_fen;
    currentResult.counts = updated.counts;
    currentResult.chess_validation = updated.chess_validation;
    currentResult.board_matrix = updated.board_matrix;

    const clsMeta = window.CHESSVISION_CLASSES[classId];
    const sq = currentResult.squares[idx];
    sq.class_id = classId;
    sq.class_name = clsMeta.name;
    sq.display_name = clsMeta.display_name;
    sq.fen_symbol = clsMeta.fen_symbol;
    sq.is_uncertain = false;
    sq.uncertainty_reasons = [];
    sq.overridden = true;
    currentResult.uncertain_count = currentResult.squares.filter((s) => s.is_uncertain).length;

    renderBoard();
    updateSummaryFields();
    selectSquare(idx);
  }

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) predictFile(fileInput.files[0]);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) predictFile(e.dataTransfer.files[0]);
  });

  confSlider.addEventListener("input", () => {
    confVal.textContent = parseFloat(confSlider.value).toFixed(2);
  });
  marginSlider.addEventListener("input", () => {
    marginVal.textContent = parseFloat(marginSlider.value).toFixed(2);
  });
  [confSlider, marginSlider, autoAlignToggle].forEach((el) => {
    el.addEventListener("change", () => {
      if (lastUploadFile) predictFile(lastUploadFile);
      else if (lastSampleFilename) predictSample(lastSampleFilename);
    });
  });

  copyFenBtn.addEventListener("click", async () => {
    if (!fenOutput.value) return;
    await navigator.clipboard.writeText(fenOutput.value);
    copyFenBtn.textContent = "Copied!";
    setTimeout(() => { copyFenBtn.textContent = "Copy FEN"; }, 1200);
  });

  downloadJsonBtn.addEventListener("click", () => {
    if (!currentResult) return;
    const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "chessvision_prediction.json";
    a.click();
    URL.revokeObjectURL(url);
  });

  refreshHealth();
  loadSamples();
})();
