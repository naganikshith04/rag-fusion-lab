export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

export async function request(path, options) {
  let res;
  try {
    res = await fetch(API_BASE + path, options);
  } catch {
    throw { stage: "network", message: `Cannot reach the API at ${API_BASE}. Start it with \`make serve\`.` };
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    if (body?.error) throw body.error;
    if (res.status === 422) throw { stage: "validation", message: "The request was rejected: queries must be 1-500 characters." };
    throw { stage: `http_${res.status}`, message: `The API answered ${res.status}.` };
  }
  return body;
}

export function describeError(e) {
  if (e?.stage === "ollama_unreachable") return "Ollama unreachable: start `ollama serve`, or run with 0 variants.";
  return e?.message || "Something went wrong.";
}
