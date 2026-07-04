const API_BASE_URL = import.meta.env.VITE_API_BASE_URL;

/**
 * Thin wrapper around POST /predict. Normalizes 422/429/500/network
 * failures into one consistent shape so components never branch on
 * raw HTTP status codes themselves.
 *
 * @param {object} applicationData - validated LoanApplication-shaped object
 * @returns {Promise<{data: object|null, error: string|null, status: number|null}>}
 */
export async function predictLoanDefault(applicationData) {
  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(applicationData),
    });

    const body = await response.json().catch(() => null);

    if (!response.ok) {
      return { data: null, status: response.status, error: normalizeErrorMessage(response.status, body) };
    }
    return { data: body, status: response.status, error: null };
  } catch {
    return {
      data: null,
      status: null,
      error: "Could not reach the prediction service. Check your connection and try again.",
    };
  }
}

function normalizeErrorMessage(status, body) {
  if (status === 429) return "Too many requests — please wait a moment before trying again.";
  if (status === 422) return body?.detail ?? "Some inputs couldn't be processed. Check the form and try again.";
  if (status === 503) return "The prediction model isn't ready yet. Try again shortly.";
  return "Something went wrong on our end. Please try again.";
}