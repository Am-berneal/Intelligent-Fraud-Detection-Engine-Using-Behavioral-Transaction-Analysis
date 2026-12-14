export async function checkTransaction(apiUrl, payload) {
  const base = apiUrl.trim().replace(/\/$/, "");

  const response = await fetch(`${base}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || `Request failed with status ${response.status}`);
  }

  return data;
}

export async function getLedger(apiUrl) {
  const base = apiUrl.trim().replace(/\/$/, "");
  const response = await fetch(`${base}/ledger`);
  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || `Request failed with status ${response.status}`);
  }

  return data;
}

export async function verifyLedger(apiUrl) {
  const base = apiUrl.trim().replace(/\/$/, "");
  const response = await fetch(`${base}/ledger/verify`);
  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || `Request failed with status ${response.status}`);
  }

  return data;
}

export async function getModelLedger(apiUrl) {
  const base = apiUrl.trim().replace(/\/$/, "");
  const response = await fetch(`${base}/model-ledger`);
  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || `Request failed with status ${response.status}`);
  }

  return data;
}

export async function verifyModelLedger(apiUrl) {
  const base = apiUrl.trim().replace(/\/$/, "");
  const response = await fetch(`${base}/model-ledger/verify`);
  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || `Request failed with status ${response.status}`);
  }

  return data;
}
