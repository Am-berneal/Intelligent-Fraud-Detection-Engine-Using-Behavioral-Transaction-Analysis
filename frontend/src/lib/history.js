const STORAGE_KEY = "fraud_check_history_v1";

function outcomeFor(riskLevel) {
  if (riskLevel === "HIGH") return "Blocked";
  if (riskLevel === "MEDIUM") return "OTP Step-up";
  return "Approved";
}

function makeTxnId() {
  const n = Math.floor(1000 + Math.random() * 9000);
  return `TXN-${n}`;
}

export function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export function recordCheck(result) {
  const entry = {
    id: makeTxnId(),
    time: new Date().toISOString(),
    amount: result.transaction.amount,
    is_night: result.transaction.is_night,
    new_device: result.transaction.new_device,
    vpn: result.transaction.vpn,
    failed_login_attempts: result.transaction.failed_login_attempts,
    account_age_days: result.transaction.account_age_days,
    ip_risk_score: result.transaction.ip_risk_score,
    email_is_disposable: result.transaction.email_is_disposable,
    risk_level: result.risk_level,
    fraud_percentage: result.fraud_percentage,
    outcome: result.recommended_action || outcomeFor(result.risk_level),
    flagged_signals: result.flagged_signals || [],
  };

  const history = loadHistory();
  history.unshift(entry);

  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(0, 200)));
  } catch {
    // storage may be unavailable (private browsing, quota) — fail silently
  }

  return entry;
}

export function clearHistory() {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function getStats(history) {
  const total = history.length;
  const flagged = history.filter((h) => h.risk_level === "HIGH").length;
  const avgRisk =
    total === 0
      ? 0
      : history.reduce((sum, h) => sum + h.fraud_percentage, 0) / total;

  return {
    total,
    flagged,
    fraudRate: total === 0 ? 0 : (flagged / total) * 100,
    avgRisk,
  };
}

export function getDistribution(history) {
  const total = history.length;
  const counts = { LOW: 0, MEDIUM: 0, HIGH: 0 };

  history.forEach((h) => {
    if (counts[h.risk_level] !== undefined) counts[h.risk_level] += 1;
  });

  const pct = (n) => (total === 0 ? 0 : (n / total) * 100);

  return {
    low: { count: counts.LOW, pct: pct(counts.LOW) },
    medium: { count: counts.MEDIUM, pct: pct(counts.MEDIUM) },
    high: { count: counts.HIGH, pct: pct(counts.HIGH) },
  };
}
