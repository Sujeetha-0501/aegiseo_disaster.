/** API client for Agentic Disaster Assessment backend. */

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

export function fetchScenarios() {
  return requestJson("/api/scenarios");
}

export function runAssessment(payload) {
  return requestJson("/api/assessment", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function computeGeoreference(payload) {
  return requestJson("/api/georeference", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
