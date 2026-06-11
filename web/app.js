const form = document.querySelector("#recommendation-form");
const userIdInput = document.querySelector("#user-id");
const modelInput = document.querySelector("#model");
const topNInput = document.querySelector("#top-n");
const statusMessage = document.querySelector("#status-message");
const resultsList = document.querySelector("#results-list");
const resultChip = document.querySelector("#result-chip");
const loader = document.querySelector("#loader");
const submitButton = form.querySelector("button[type='submit']");

const metricElements = {
  svd: document.querySelector("#svd-rmse"),
  pmf: document.querySelector("#pmf-rmse"),
  improvement: document.querySelector("#improvement"),
};

async function fetchJson(url) {
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Request failed.");
  }
  return payload;
}

function setLoading(isLoading) {
  loader.classList.toggle("active", isLoading);
  submitButton.disabled = isLoading;
  submitButton.querySelector("span").textContent = isLoading
    ? "Генерация..."
    : "Сгенерировать рекомендации";
}

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

function formatGenres(genres) {
  return String(genres).split("|").join(" · ");
}

function renderRecommendations(payload) {
  resultChip.textContent = `${payload.model} · Пользователь ${payload.user_id}`;
  resultsList.innerHTML = "";

  payload.recommendations.forEach((movie, index) => {
    const row = document.createElement("article");
    const rank = document.createElement("div");
    const movieInfo = document.createElement("div");
    const title = document.createElement("div");
    const genres = document.createElement("div");
    const score = document.createElement("div");
    const rating = document.createElement("strong");
    const label = document.createElement("span");

    row.className = "result-row";
    row.style.animationDelay = `${index * 45}ms`;
    rank.className = "rank";
    rank.textContent = `#${movie.rank}`;
    movieInfo.className = "movie-info";
    title.className = "movie-title";
    title.textContent = movie.title;
    genres.className = "genres";
    genres.textContent = formatGenres(movie.genres);
    score.className = "score";
    rating.textContent = Number(movie.predicted_rating).toFixed(3);
    label.textContent = "рейтинг";

    movieInfo.append(title, genres);
    score.append(rating, label);
    row.append(rank, movieInfo, score);
    resultsList.appendChild(row);
  });
}

async function loadMetrics() {
  try {
    const metrics = await fetchJson("/api/metrics");
    metricElements.svd.textContent = Number(metrics.SVD_RMSE).toFixed(4);
    metricElements.pmf.textContent = Number(metrics.PMF_RMSE).toFixed(4);
    metricElements.improvement.textContent =
      `${Number(metrics["PMF_vs_SVD_improvement_%"]).toFixed(2)}%`;
  } catch (error) {
    metricElements.svd.textContent = "n/a";
    metricElements.pmf.textContent = "n/a";
    metricElements.improvement.textContent = "n/a";
  }
}

async function generateRecommendations(event) {
  event?.preventDefault();
  const query = new URLSearchParams({
    user_id: userIdInput.value,
    model: modelInput.value,
    top_n: topNInput.value,
  });

  setLoading(true);
  setStatus("Модель оценивает фильмы для выбранного пользователя...");
  resultsList.innerHTML = "";

  try {
    const payload = await fetchJson(`/api/recommendations?${query.toString()}`);
    renderRecommendations(payload);
    setStatus(`Сгенерировано рекомендаций: ${payload.recommendations.length}.`);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    setLoading(false);
  }
}

form.addEventListener("submit", generateRecommendations);

loadMetrics();
generateRecommendations();
