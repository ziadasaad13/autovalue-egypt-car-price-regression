const PRESETS = {
  sunny: { make: "Nissan", model: "Sunny", year: 2022, mileage: 65000, city: "Cairo", color: "Red", auto: true },
  sportage: { make: "Kia", model: "Sportage", year: 2021, mileage: 70000, city: "Giza", color: "Black", auto: true },
  corolla: { make: "Toyota", model: "Corolla", year: 2018, mileage: 120000, city: "Alexandria", color: "Silver", auto: true },
  mercedes: { make: "Mercedes", model: "C 180", year: 2020, mileage: 55000, city: "Cairo", color: "Black", auto: true },
  verna: { make: "Hyundai", model: "Verna", year: 2014, mileage: 190000, city: "Cairo", color: "White", auto: false },
};

const LUXURY_MAKES = new Set([
  "Mercedes", "BMW", "Porsche", "Audi", "Lexus", "Land Rover", "Jaguar", "Volvo", "Maserati",
]);
const SUV_KEYWORDS = [
  "sportage", "tucson", "tiguan", "cayenne", "range rover", "qashqai", "kuga",
  "x3", "x5", "glc", "g class", "captiva", "ix35", "kadjar", "duster", "compass",
  "grand cherokee", "pajero", "fortuner", "cx", "rav", "cr-v", "x-trail",
  "3008", "5008", "2008", "tiggo", "kodiaq", "zs", "rush", "juke", "ecosport",
  "terios", "crv", "rx", "lx", "x1", "x4", "x6", "q3", "q5", "q7", "glk", "gla",
];
const HATCHBACK_KEYWORDS = [
  "picanto", "swift", "alto", "ibiza", "golf", "punto", "yaris", "i10", "spark",
  "sandero", "clio", "208", "308", "corsa", "fabia", "leon", "march", "tiida",
  "getz", "i20", "uno", "panda", "polo", "a1", "a3", "116", "118",
];
const FAMILY_KEYWORDS = ["carens", "matrix", "ertiga", "avanza", "innova", "touran", "zafira", "jogger"];

let metaCache = null;
let galleryItems = [];
let ridgeModel = null;
let staticMode = false;
let activeSegment = "all";
let searchQuery = "";
let showAllGallery = false;

function fmtNum(n) {
  return Number(n).toLocaleString("en-US");
}

function classifySegmentLocal(make, model) {
  const m = String(model).trim().toLowerCase();
  if (SUV_KEYWORDS.some((kw) => m.includes(kw))) return "فئة SUV وكروس أوفر";
  if (LUXURY_MAKES.has(String(make).trim())) return "فئة سيارات فاخرة";
  if (FAMILY_KEYWORDS.some((kw) => m.includes(kw))) return "فئة عائلية";
  if (HATCHBACK_KEYWORDS.some((kw) => m.includes(kw))) return "فئة هاتشباك";
  return "فئة سيدان";
}

function predictStaticRidge(payload) {
  const m = ridgeModel;
  const refYear = m.reference_year || 2024;
  const year = Number(payload.year);
  const mileage = Math.max(0, Number(payload.mileage_km));
  const carAge = Math.max(0, refYear - year);
  const make = String(payload.make).trim();
  const model = String(payload.model).trim();
  const city = String(payload.city).trim();
  const color = String(payload.color).trim();

  const numMap = {
    Year: year,
    Car_Age: carAge,
    Mileage_KM: mileage,
    Log_Mileage: Math.log1p(mileage),
    KM_Per_Year: mileage / (carAge + 1.0),
    Is_Zero_KM: mileage <= 1000 ? 1 : 0,
    Options_Count: payload.automatic + payload.ac + payload.power_steering + payload.remote_control,
    Automatic_Transmission: payload.automatic,
    Air_Conditioner: payload.ac,
    Power_Steering: payload.power_steering,
    Remote_Control: payload.remote_control,
  };

  const x1 = m.num_cols.map((c, i) => (numMap[c] - m.scaler1_mean[i]) / m.scaler1_scale[i]);
  const polyVals = m.poly_powers.map((pw) => {
    let prod = 1.0;
    for (let i = 0; i < pw.length; i++) {
      if (pw[i] === 1) prod *= x1[i];
      else if (pw[i] === 2) prod *= x1[i] * x1[i];
      else if (pw[i] > 2) prod *= Math.pow(x1[i], pw[i]);
    }
    return prod;
  });

  let score = m.intercept;
  for (let i = 0; i < polyVals.length; i++) {
    const x2 = (polyVals[i] - m.scaler2_mean[i]) / m.scaler2_scale[i];
    score += x2 * m.num_weights[i];
  }

  const makeModel = `${make} | ${model}`;
  const catMap = {
    Make: make,
    Model: model,
    Make_Model: makeModel,
    Make_Era: `${make} | ${Math.floor(year / 5) * 5}`,
    Model_Era: `${makeModel} | ${Math.floor(year / 3) * 3}`,
    City: city,
    Color: color,
  };

  for (const col of m.cat_cols) {
    const key = `${col}_${catMap[col]}`;
    const infreq = `${col}_infrequent_sklearn`;
    if (Object.prototype.hasOwnProperty.call(m.cat_weights, key)) {
      score += m.cat_weights[key];
    } else if (Object.prototype.hasOwnProperty.call(m.cat_weights, infreq)) {
      score += m.cat_weights[infreq];
    }
  }

  const pred = Math.max(0, Math.round(Math.expm1(score)));
  const marketKey = `${make}|${model}`;
  const lookup =
    (metaCache &&
      metaCache.market_lookup &&
      (metaCache.market_lookup[marketKey] || metaCache.market_lookup[makeModel])) ||
    null;
  return {
    predicted_price_egp: pred,
    price_range_low: Math.round((pred * 0.88) / 100) * 100,
    price_range_high: Math.round((pred * 1.12) / 100) * 100,
    segment_label: classifySegmentLocal(make, model),
    market_count: lookup ? lookup[0] : 0,
    market_median_egp: lookup ? lookup[1] : null,
  };
}

function setSelectOptions(selectEl, items, preferred) {
  selectEl.innerHTML = "";
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    selectEl.appendChild(opt);
  }
  if (preferred && items.includes(preferred)) {
    selectEl.value = preferred;
  }
}

function populateModels(make, preferredModel = null) {
  const modelEl = document.getElementById("model");
  const models = (metaCache && metaCache.make_models[make]) || [];
  setSelectOptions(modelEl, models, preferredModel || models[0]);
}

function showError(msg) {
  const el = document.getElementById("form-error");
  if (!msg) {
    el.style.display = "none";
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.style.display = "block";
}

function renderSelectedOptions(payload) {
  const wrap = document.getElementById("result-options");
  const opts = [
    { label: payload.automatic ? "أوتوماتيك" : "مانيوال", on: true },
    { label: "تكييف", on: Boolean(payload.ac) },
    { label: "باور ستيرنج", on: Boolean(payload.power_steering) },
    { label: "ريموت كنترول", on: Boolean(payload.remote_control) },
  ];
  wrap.innerHTML = opts
    .map((o) => `<span class="opt-tag ${o.on ? "on" : ""}">${o.on ? "✓" : "✕"} ${o.label}</span>`)
    .join("");
}

async function runPrediction() {
  showError("");
  const submitBtn = document.getElementById("predict-submit");
  const payload = {
    make: document.getElementById("make").value,
    model: document.getElementById("model").value,
    year: Number(document.getElementById("year").value),
    mileage_km: Number(document.getElementById("mileage").value),
    city: document.getElementById("city").value,
    color: document.getElementById("color").value,
    automatic: document.getElementById("automatic").checked ? 1 : 0,
    ac: document.getElementById("ac").checked ? 1 : 0,
    power_steering: document.getElementById("power_steering").checked ? 1 : 0,
    remote_control: document.getElementById("remote_control").checked ? 1 : 0,
  };

  if (payload.mileage_km < 0 || payload.mileage_km > 1500000 || Number.isNaN(payload.mileage_km)) {
    showError("يرجى إدخال عدد كيلومترات صحيح بين 0 و 1,500,000 كم.");
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "جاري حساب السعر...";

  try {
    let data;
    if (staticMode) {
      data = predictStaticRidge(payload);
    } else {
      const res = await fetch("api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "تعذر حساب السعر.");
      }
    }

    document.getElementById("result-segment-badge").textContent = data.segment_label;
    document.getElementById("result-car-title").textContent = `${payload.make} ${payload.model} (${payload.year})`;
    const transLabel = payload.automatic ? "أوتوماتيك" : "مانيوال";
    document.getElementById("result-car-meta").textContent =
      `${fmtNum(payload.mileage_km)} كم • ${transLabel} • ${payload.city} • ${payload.color}`;

    document.getElementById("predicted-price").textContent = fmtNum(data.predicted_price_egp);
    document.getElementById("price-range").textContent =
      `${fmtNum(data.price_range_low)} - ${fmtNum(data.price_range_high)}`;

    document.getElementById("market-median").innerHTML =
      data.market_median_egp ? `<span class="num">${fmtNum(data.market_median_egp)}</span> ج.م` : "غير متوفر";
    document.getElementById("market-count").innerHTML =
      data.market_count ? `<span class="num">${fmtNum(data.market_count)}</span> إعلان` : "موديل نادر";
    renderSelectedOptions(payload);
  } catch (err) {
    showError(err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "احسب السعر التقديري الآن";
  }
}

function renderComparisonTable(rows) {
  const tbody = document.getElementById("models-tbody");
  tbody.innerHTML = "";
  rows.forEach((row, idx) => {
    const tr = document.createElement("tr");
    if (idx === 0) tr.classList.add("winner-row");
    const winnerBadge = idx === 0 ? `<span class="badge-winner">الأفضل</span>` : "";
    const trainR2 = row.Train_R2 !== undefined ? Number(row.Train_R2).toFixed(4) : "—";
    const logR2 = row.Test_Log_R2 !== undefined ? Number(row.Test_Log_R2).toFixed(4) : "—";
    const mdape = row.Test_MdAPE_Pct !== undefined ? `${Number(row.Test_MdAPE_Pct).toFixed(2)}%` : "—";
    tr.innerHTML = `
      <td><strong>${row.Model}</strong>${winnerBadge}</td>
      <td class="num">${Number(row.CV_R2_Mean).toFixed(4)} ± ${Number(row.CV_R2_Std).toFixed(3)}</td>
      <td class="num">${trainR2}</td>
      <td class="num"><strong>${Number(row.Test_R2).toFixed(4)}</strong></td>
      <td class="num">${logR2}</td>
      <td class="num">${fmtNum(row.Test_MAE_EGP)} ج.م</td>
      <td class="num">${fmtNum(row.Test_RMSE_EGP)} ج.م</td>
      <td class="num">${mdape}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderGallery() {
  const grid = document.getElementById("gallery-grid");
  const toggleBtn = document.getElementById("toggle-gallery-btn");
  grid.innerHTML = "";

  const filtered = galleryItems.filter((item) => {
    const matchesSeg = activeSegment === "all" || item.segment.includes(activeSegment);
    const q = searchQuery.trim().toLowerCase();
    const matchesText =
      !q ||
      item.make.toLowerCase().includes(q) ||
      item.model.toLowerCase().includes(q);
    return matchesSeg && matchesText;
  });

  const limit = showAllGallery ? filtered.length : 12;
  const visible = filtered.slice(0, limit);

  if (filtered.length > 12) {
    toggleBtn.style.display = "inline-flex";
    toggleBtn.textContent = showAllGallery
      ? "عرض أقل"
      : `عرض كل الموديلات (${filtered.length})`;
  } else {
    toggleBtn.style.display = "none";
  }

  for (const item of visible) {
    const card = document.createElement("article");
    card.className = "car-card";
    const yearsRange =
      item.min_year === item.max_year
        ? `${item.min_year}`
        : `${item.min_year} - ${item.max_year}`;
    card.innerHTML = `
      <div class="car-card-body">
        <div>
          <div class="car-card-head">
            <span class="car-card-tag">${item.segment}</span>
            <span class="car-card-years num">${yearsRange}</span>
          </div>
          <h3 class="car-card-title">${item.make} ${item.model}</h3>
          <p class="car-card-text">
            الوسيط السعري: <span class="num">${fmtNum(item.median_price_egp)}</span> ج.م •
            <span class="num">${fmtNum(item.listings_count)}</span> إعلان
          </p>
        </div>
        <button type="button" class="btn btn-outline btn-sm gallery-try-btn">تسعير هذه السيارة</button>
      </div>
    `;
    card.querySelector(".gallery-try-btn").addEventListener("click", () => {
      applyPreset(item.preset);
      document.getElementById("predictor").scrollIntoView({ behavior: "smooth" });
    });
    grid.appendChild(card);
  }
}

function applyPreset(p) {
  const makeEl = document.getElementById("make");
  if (metaCache && metaCache.makes.includes(p.make)) {
    makeEl.value = p.make;
    populateModels(p.make, p.model);
  }
  document.getElementById("year").value = p.year;
  document.getElementById("year-display").textContent = p.year;
  document.getElementById("mileage").value = p.mileage;
  document.getElementById("mileage-display").textContent = `${fmtNum(p.mileage)} km`;
  if (metaCache && metaCache.cities.includes(p.city)) {
    document.getElementById("city").value = p.city;
  }
  if (metaCache && metaCache.colors.includes(p.color)) {
    document.getElementById("color").value = p.color;
  }
  document.getElementById("automatic").checked = Boolean(p.auto);
  document.getElementById("ac").checked = true;
  document.getElementById("power_steering").checked = true;
  document.getElementById("remote_control").checked = true;
  runPrediction();
}

async function loadAppData() {
  const forceStatic =
    window.location.hostname.endsWith("github.io") || window.location.protocol === "file:";
  if (!forceStatic) {
    try {
      const metaRes = await fetch("api/metadata");
      const ct = metaRes.headers.get("content-type") || "";
      if (metaRes.ok && ct.includes("application/json")) {
        metaCache = await metaRes.json();
        const galRes = await fetch("api/gallery");
        const galData = await galRes.json();
        galleryItems = galData.items || [];
        staticMode = false;
        return;
      }
    } catch {
      // Fall through to static GitHub Pages mode
    }
  }
  staticMode = true;
  const [metaRes, galRes, modelRes] = await Promise.all([
    fetch("static/data/metadata.json"),
    fetch("static/data/gallery.json"),
    fetch("static/data/ridge_model.json"),
  ]);
  metaCache = await metaRes.json();
  const galData = await galRes.json();
  galleryItems = galData.items || [];
  ridgeModel = await modelRes.json();
}

async function initApp() {
  await loadAppData();

  document.getElementById("kpi-rows").textContent = fmtNum(metaCache.stats.clean_rows);
  document.getElementById("kpi-cats").textContent = `${metaCache.stats.makes_count} / ${metaCache.stats.models_count}`;
  const r2Val = Number(metaCache.artifact.test_r2).toFixed(4);
  const logR2Val = metaCache.artifact.test_log_r2 ? Number(metaCache.artifact.test_log_r2).toFixed(4) : "0.9024";
  document.getElementById("kpi-r2").textContent = r2Val;
  document.getElementById("kpi-logr2").textContent = logR2Val;
  document.getElementById("nav-accuracy").textContent = `R² ${r2Val} | Log R² ${logR2Val}`;

  if (galleryItems.length > 0) {
    document.getElementById("gallery-subtitle").textContent =
      `أشهر ${galleryItems.length} موديلاً في السوق المصري مصنفة بالاسم والفئة وإحصائيات الأسعار — اضغط على أي سيارة لتجربة تسعيرها مباشرة.`;
  }

  const yearEl = document.getElementById("year");
  yearEl.min = metaCache.stats.min_year;
  yearEl.max = metaCache.stats.max_year;

  setSelectOptions(document.getElementById("make"), metaCache.makes, "Nissan");
  populateModels("Nissan", "Sunny");
  setSelectOptions(document.getElementById("city"), metaCache.cities, "Cairo");
  setSelectOptions(document.getElementById("color"), metaCache.colors, "Silver");

  renderComparisonTable(metaCache.comparison || []);
  renderGallery();
  await runPrediction();
}

document.addEventListener("DOMContentLoaded", () => {
  initApp().catch((err) => showError(err.message));

  document.getElementById("make").addEventListener("change", (e) => {
    populateModels(e.target.value);
  });

  document.getElementById("year").addEventListener("input", (e) => {
    document.getElementById("year-display").textContent = e.target.value;
  });

  document.getElementById("mileage").addEventListener("input", (e) => {
    const val = Number(e.target.value || 0);
    document.getElementById("mileage-display").textContent = `${fmtNum(val)} km`;
  });

  document.querySelectorAll(".km-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const km = Number(btn.dataset.km);
      document.getElementById("mileage").value = km;
      document.getElementById("mileage-display").textContent = `${fmtNum(km)} km`;
    });
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const preset = PRESETS[btn.dataset.preset];
      if (preset) applyPreset(preset);
    });
  });

  document.getElementById("predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  document.querySelectorAll("#segment-filters [data-segment]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#segment-filters [data-segment]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeSegment = btn.dataset.segment;
      showAllGallery = false;
      renderGallery();
    });
  });

  document.getElementById("gallery-search").addEventListener("input", (e) => {
    searchQuery = e.target.value;
    showAllGallery = false;
    renderGallery();
  });

  document.getElementById("toggle-gallery-btn").addEventListener("click", () => {
    showAllGallery = !showAllGallery;
    renderGallery();
  });

  // Plot zoom modal
  const modal = document.getElementById("img-modal");
  const modalImg = document.getElementById("modal-img");
  document.querySelectorAll(".zoomable-plot").forEach((img) => {
    img.addEventListener("click", () => {
      modalImg.src = img.src;
      modal.classList.add("open");
      modal.setAttribute("aria-hidden", "false");
    });
  });
  modal.addEventListener("click", () => {
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
  });
});
