import { useState } from "react";
import Toggle from "./Toggle.jsx";

function NumberField({ icon, label, value, onChange, min, max, suffix }) {
  return (
    <label className="flex flex-col gap-gutter-sm w-full">
      <span className="font-label text-label-sm text-dark-on-surface-variant flex items-center gap-1.5">
        <span className="material-symbols-outlined text-[15px]" aria-hidden="true">
          {icon}
        </span>
        {label}
      </span>
      <div className="relative flex items-center">
        <input
          type="number"
          inputMode="numeric"
          min={min}
          max={max}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="w-full pr-12 pl-4 py-2.5 rounded-md bg-navy-input border border-navy-border text-dark-on-surface font-mono text-mono-sm tabular-nums focus:outline-none focus:border-electric-blue focus:ring-2 focus:ring-electric-blue/30 transition-colors duration-state-change ease-state-change"
        />
        {suffix && (
          <span className="absolute right-3 font-mono text-mono-sm text-dark-on-surface-variant pointer-events-none">
            {suffix}
          </span>
        )}
      </div>
    </label>
  );
}

function riskTint(score) {
  if (score >= 60) return "accent-dark-error";
  if (score >= 30) return "accent-warning";
  return "accent-success";
}

export default function FraudCheckForm({ apiUrl, setApiUrl, onSubmit, loading }) {
  const [amount, setAmount] = useState("5000");
  const [isNight, setIsNight] = useState(false);
  const [newDevice, setNewDevice] = useState(false);
  const [vpn, setVpn] = useState(false);
  const [failedLogins, setFailedLogins] = useState("0");
  const [accountAge, setAccountAge] = useState("365");
  const [ipRisk, setIpRisk] = useState(15);
  const [disposableEmail, setDisposableEmail] = useState(false);

  function handleSubmit(e) {
    e.preventDefault();
    onSubmit({
      amount: parseFloat(amount),
      is_night: isNight ? 1 : 0,
      new_device: newDevice ? 1 : 0,
      vpn: vpn ? 1 : 0,
      failed_login_attempts: parseInt(failedLogins, 10) || 0,
      account_age_days: parseInt(accountAge, 10) || 0,
      ip_risk_score: Number(ipRisk),
      email_is_disposable: disposableEmail ? 1 : 0,
    });
  }

  return (
    <article className="w-full max-w-[460px] bg-navy-card border border-navy-border rounded-md p-card-pad shadow-2xl shadow-black/30 flex flex-col gap-gutter-lg transition-shadow duration-300 hover:shadow-electric-blue/10 hover:shadow-2xl">
      <header className="flex items-start gap-gutter-md pb-gutter-sm border-b border-navy-border">
        <div className="relative w-11 h-11 shrink-0 rounded-md bg-electric-blue/15 border border-electric-blue/30 flex items-center justify-center text-dark-primary">
          <div className="absolute inset-0 rounded-md animate-glow-pulse" aria-hidden="true" />
          <span
            className="material-symbols-outlined text-[24px]"
            style={{ fontVariationSettings: "'FILL' 1" }}
            aria-hidden="true"
          >
            shield
          </span>
        </div>
        <div className="flex flex-col gap-1">
          <h1 className="font-headline text-headline-lg text-dark-on-surface text-balance">
            Cyber Fraud Detection
          </h1>
          <p className="font-body text-body-md text-dark-on-surface-variant text-pretty">
            Real-time transaction &amp; account risk scoring
          </p>
        </div>
      </header>

      <form onSubmit={handleSubmit} className="flex flex-col gap-gutter-lg" noValidate>
        <label className="flex flex-col gap-gutter-sm w-full">
          <span className="font-label text-label-md text-dark-on-surface">Transaction Amount (₹)</span>
          <div className="relative flex items-center">
            <span
              aria-hidden="true"
              className="absolute left-4 font-mono text-mono-lg text-dark-on-surface-variant pointer-events-none"
            >
              ₹
            </span>
            <input
              type="number"
              inputMode="decimal"
              min="0"
              step="any"
              placeholder="0.00"
              value={amount}
              onChange={(e) => setAmount(e.target.value)}
              required
              className="w-full pl-9 pr-4 py-3 rounded-md bg-navy-input border border-navy-border text-dark-on-surface placeholder-dark-outline font-mono text-mono-lg tabular-nums focus:outline-none focus:border-electric-blue focus:ring-2 focus:ring-electric-blue/30 transition-colors duration-state-change ease-state-change"
            />
          </div>
        </label>

        <fieldset className="flex flex-col gap-3">
          <legend className="font-label text-label-sm text-dark-on-surface-variant mb-0.5">
            Transaction signals
          </legend>
          <Toggle icon="bedtime" label="Night-time transaction" checked={isNight} onChange={setIsNight} />
          <Toggle icon="devices_other" label="New/unrecognized device" checked={newDevice} onChange={setNewDevice} />
          <Toggle icon="vpn_lock" label="VPN detected" checked={vpn} onChange={setVpn} />
        </fieldset>

        <fieldset className="flex flex-col gap-gutter-md">
          <legend className="font-label text-label-sm text-dark-on-surface-variant mb-0.5 flex items-center gap-1.5">
            <span className="material-symbols-outlined text-[15px]" aria-hidden="true">security</span>
            Cyber signals
          </legend>

          <div className="grid grid-cols-2 gap-gutter-md">
            <NumberField
              icon="lock_reset"
              label="Failed logins"
              value={failedLogins}
              onChange={setFailedLogins}
              min={0}
              max={20}
            />
            <NumberField
              icon="badge"
              label="Account age"
              value={accountAge}
              onChange={setAccountAge}
              min={0}
              suffix="days"
            />
          </div>

          <label className="flex flex-col gap-gutter-sm w-full">
            <span className="font-label text-label-sm text-dark-on-surface-variant flex items-center justify-between">
              <span className="flex items-center gap-1.5">
                <span className="material-symbols-outlined text-[15px]" aria-hidden="true">router</span>
                IP reputation risk
              </span>
              <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{ipRisk}</span>
            </span>
            <input
              type="range"
              min="0"
              max="100"
              value={ipRisk}
              onChange={(e) => setIpRisk(e.target.value)}
              className={`w-full h-2 rounded-full bg-navy-input accent-electric-blue cursor-pointer ${riskTint(ipRisk)}`}
            />
          </label>

          <Toggle
            icon="mail"
            label="Disposable / throwaway email"
            checked={disposableEmail}
            onChange={setDisposableEmail}
          />
        </fieldset>

        <button
          type="submit"
          disabled={loading}
          className="group w-full inline-flex items-center justify-center gap-2.5 px-6 py-3.5 rounded-md bg-electric-blue hover:bg-electric-blue-hover disabled:opacity-70 disabled:cursor-wait text-on-electric-blue font-label text-label-lg shadow-lg shadow-electric-blue/25 hover:shadow-electric-blue/40 hover:-translate-y-px active:translate-y-0 transition-all duration-state-change ease-state-change focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-dark-primary focus-visible:ring-offset-2 focus-visible:ring-offset-navy-card"
        >
          {loading ? (
            <span
              className="h-[18px] w-[18px] rounded-full border-2 border-on-electric-blue/30 border-t-on-electric-blue animate-spin"
              aria-hidden="true"
            />
          ) : (
            <span
              className="material-symbols-outlined text-[20px] transition-transform duration-state-change ease-state-change group-hover:scale-110"
              aria-hidden="true"
            >
              lock
            </span>
          )}
          <span>{loading ? "Checking..." : "Check Transaction"}</span>
        </button>

        <label className="flex flex-col gap-gutter-sm w-full">
          <span className="font-label text-label-sm text-dark-on-surface-variant">API base URL</span>
          <input
            type="text"
            value={apiUrl}
            onChange={(e) => setApiUrl(e.target.value)}
            className="w-full px-3 py-2 rounded-md bg-navy-input border border-navy-border text-dark-on-surface-variant font-mono text-mono-sm focus:outline-none focus:border-electric-blue focus:ring-2 focus:ring-electric-blue/30 transition-colors duration-state-change ease-state-change"
          />
        </label>
      </form>

      <footer className="flex items-center justify-between pt-1 text-dark-on-surface-variant">
        <div className="flex items-center gap-1.5">
          <span className="material-symbols-outlined text-[14px]" aria-hidden="true">
            verified_user
          </span>
          <span className="font-label text-label-sm">256-bit encrypted scoring</span>
        </div>
        <span className="font-mono text-mono-sm tabular-nums">MODEL v2.4</span>
      </footer>
    </article>
  );
}
